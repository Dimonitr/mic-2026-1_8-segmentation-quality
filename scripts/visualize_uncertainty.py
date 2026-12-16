"""Visual inspection for segmentation uncertainty, GT comparison, and raw image overlays.

Supports both Phase 2 GT benchmark outputs and Phase 3 full unlabeled/mixed runs.
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segqual.consensus import run_consensus_baselines
from segqual.data_loader import (
    SampleRecord,
    discover_dataset,
    load_mid_slice,
    load_sample,
    load_sampled_slices,
    select_informative_z_indices,
)
from segqual.dino_features import load_dino_cache, score_candidates_from_patch_features
from segqual.metrics import compute_gt_scores, compute_spatial_error_metrics

DEFAULT_DATA_ROOT = Path(
    "/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/"
    "bf-to-fl-translation-pe/MIC_2026/1.8 Datasets"
)

_MULTICLASS_COLORS: Dict[int, Tuple[str, Tuple[float, float, float], float]] = {
    1: ("GIS (1)", (0.965, 0.878, 0.369), 0.55),
    2: ("Lamella (2)", (0.192, 0.510, 0.808), 0.48),
    3: ("Cracks (3)", (0.898, 0.243, 0.243), 0.72),
    4: ("Vacuum (4)", (0.220, 0.698, 0.675), 0.38),
}


def _normalize_gray_2d(raw_2d: np.ndarray) -> np.ndarray:
    """Percentile-clip [1, 99] and scale a 2D image to float32 [0, 1]."""
    arr = np.asarray(raw_2d, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi <= lo:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)


def _upsample_patch_slice(patch_2d: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Bilinearly upsample a single (Gh, Gw) patch map to (target_h, target_w) in [0, 1]."""
    arr = np.asarray(patch_2d, dtype=np.float32)
    gh, gw = arr.shape
    zoomed = ndi.zoom(arr, (target_h / float(gh), target_w / float(gw)), order=1)
    if zoomed.shape != (target_h, target_w):
        fixed = np.zeros((target_h, target_w), dtype=np.float32)
        hh = min(target_h, zoomed.shape[0])
        ww = min(target_w, zoomed.shape[1])
        fixed[:hh, :ww] = zoomed[:hh, :ww]
        zoomed = fixed
    return np.clip(zoomed, 0.0, 1.0).astype(np.float32, copy=False)


def _make_mask_rgba(mask_2d: np.ndarray, is_multiclass: bool) -> np.ndarray:
    """Create an RGBA overlay for either 5-class Cryo-FIB or binary Cryo-ET/sCT masks."""
    h, w = mask_2d.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    if is_multiclass:
        for cls_id, (_, rgb, alpha) in _MULTICLASS_COLORS.items():
            sel = mask_2d == cls_id
            if np.any(sel):
                rgba[sel, :3] = rgb
                rgba[sel, 3] = alpha
    else:
        sel = mask_2d > 0
        if np.any(sel):
            rgba[sel, :3] = (0.0, 0.898, 1.0)
            rgba[sel, 3] = 0.45
    return rgba


def _make_uncertainty_overlay_rgba(
    unc_2d: np.ndarray,
    cmap_name: str = "inferno",
    max_alpha: float = 0.85,
    gamma: float = 0.75,
) -> np.ndarray:
    """Convert a [0, 1] uncertainty map to alpha-weighted RGBA for raw image overlay."""
    u = np.clip(np.asarray(unc_2d, dtype=np.float32), 0.0, 1.0)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(u).astype(np.float32)
    rgba[..., 3] = (u**gamma) * max_alpha
    return rgba


def _draw_binary_contour(
    ax: plt.Axes,
    mask_bool: np.ndarray,
    color: str = "#00f5d4",
    linewidth: float = 0.8,
    alpha: float = 0.9,
) -> None:
    """Safely draw a contour around a boolean mask if both True and False pixels exist."""
    if np.any(mask_bool) and not np.all(mask_bool):
        ax.contour(
            mask_bool.astype(np.float32),
            levels=[0.5],
            colors=[color],
            linewidths=linewidth,
            alpha=alpha,
        )


def _add_mask_legend(ax: plt.Axes, is_multiclass: bool, binary_label: str = "Foreground") -> None:
    if is_multiclass:
        handles = [
            Patch(facecolor=rgb, edgecolor="none", label=lbl)
            for _, (lbl, rgb, _) in _MULTICLASS_COLORS.items()
        ]
    else:
        handles = [Patch(facecolor=(0.0, 0.898, 1.0), edgecolor="none", label=binary_label)]
    ax.legend(
        handles=handles,
        loc="lower right",
        fontsize=6.5,
        framealpha=0.78,
        facecolor="#111111",
        edgecolor="none",
        labelcolor="white",
    )


def _plot_error_panel(
    ax: plt.Axes,
    gray_2d: np.ndarray,
    gt_2d: np.ndarray,
    majority_2d: np.ndarray,
    top1_2d: np.ndarray,
    is_multiclass: bool,
) -> None:
    """Render true errors relative to GT overlaid on the raw microscopy slice."""
    ax.imshow(gray_2d, cmap="gray", vmin=0.0, vmax=1.0)
    h, w = gt_2d.shape
    err_rgba = np.zeros((h, w, 4), dtype=np.float32)
    maj_err = majority_2d != gt_2d
    err_pct = 100.0 * float(np.mean(maj_err))

    if not is_multiclass:
        gt_b = gt_2d > 0
        maj_b = majority_2d > 0
        tp = maj_b & gt_b
        fp = maj_b & (~gt_b)
        fn = (~maj_b) & gt_b
        err_rgba[tp] = (0.180, 0.800, 0.443, 0.35)
        err_rgba[fp] = (1.000, 0.165, 0.522, 0.78)
        err_rgba[fn] = (1.000, 0.690, 0.000, 0.78)
        ax.imshow(err_rgba)
        handles = [
            Patch(facecolor=(0.180, 0.800, 0.443), label="TP (Majority)"),
            Patch(facecolor=(1.000, 0.165, 0.522), label="FP (Majority)"),
            Patch(facecolor=(1.000, 0.690, 0.000), label="FN (Majority)"),
        ]
    else:
        err_rgba[maj_err] = (1.000, 0.133, 0.133, 0.74)
        ax.imshow(err_rgba)
        top1_err = top1_2d != gt_2d
        _draw_binary_contour(ax, top1_err, color="#ffe600", linewidth=0.75, alpha=0.9)
        handles = [
            Patch(facecolor=(1.000, 0.133, 0.133), label="Maj != GT"),
            Patch(facecolor="#ffe600", label="Top-1 != GT (contour)"),
        ]

    ax.legend(
        handles=handles,
        loc="lower right",
        fontsize=6.5,
        framealpha=0.78,
        facecolor="#111111",
        edgecolor="none",
        labelcolor="white",
    )
    ax.set_title(f"True Error vs GT (Maj Err = {err_pct:.2f}%)", fontsize=9.5)


def render_gt_inspection_figure(
    out_path: Path,
    title: str,
    raw_2d: np.ndarray,
    gt_2d: np.ndarray,
    top1_2d: np.ndarray,
    majority_2d: np.ndarray,
    entropy_2d: np.ndarray,
    is_multiclass: bool,
    rca_2d: Optional[np.ndarray] = None,
    fused_2d: Optional[np.ndarray] = None,
    metrics_info: Optional[Dict[str, Any]] = None,
    dpi: int = 180,
) -> None:
    """Render a 2x4 (with DINO RCA) or 2x3 visual inspection figure with GT comparison."""
    info = metrics_info or {}
    gray = _normalize_gray_2d(raw_2d)
    has_dino = rca_2d is not None and fused_2d is not None
    n_cols = 4 if has_dino else 3

    fig, axes = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.2), constrained_layout=True)

    # Row 0: Raw, GT Overlay, Top-1 Overlay, (True Error if 2x4)
    axes[0, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(info.get("raw_title", "Raw Image / Slice"), fontsize=9.5)

    axes[0, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 1].imshow(_make_mask_rgba(gt_2d, is_multiclass=is_multiclass))
    if not is_multiclass:
        _draw_binary_contour(axes[0, 1], gt_2d > 0, color="#00e5ff", linewidth=0.8)
    _add_mask_legend(axes[0, 1], is_multiclass=is_multiclass, binary_label="GT Foreground")
    axes[0, 1].set_title("Ground Truth on Raw", fontsize=9.5)

    axes[0, 2].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 2].imshow(_make_mask_rgba(top1_2d, is_multiclass=is_multiclass))
    if not is_multiclass:
        _draw_binary_contour(axes[0, 2], top1_2d > 0, color="#00e5ff", linewidth=0.8)
    _add_mask_legend(axes[0, 2], is_multiclass=is_multiclass, binary_label="Top-1 Foreground")
    axes[0, 2].set_title(info.get("top1_title", "Phase 2 Top-1 on Raw"), fontsize=9.5)

    if has_dino:
        _plot_error_panel(axes[0, 3], gray, gt_2d, majority_2d, top1_2d, is_multiclass)

        # Row 1 (2x4): Entropy, Entropy Overlay, DINO RCA, Fused Overlay + GT Error Contour
        im_ent = axes[1, 0].imshow(np.clip(entropy_2d, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
        cb0 = fig.colorbar(im_ent, ax=axes[1, 0], fraction=0.046, pad=0.03)
        cb0.set_label("Entropy [0, 1]", fontsize=8)
        axes[1, 0].set_title(info.get("ent_title", "Consensus Vote Entropy"), fontsize=9.5)

        axes[1, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 1].imshow(_make_uncertainty_overlay_rgba(entropy_2d, cmap_name="inferno"))
        sm1 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
        sm1.set_array([])
        cb1 = fig.colorbar(sm1, ax=axes[1, 1], fraction=0.046, pad=0.03)
        cb1.set_label("Uncertainty [0, 1]", fontsize=8)
        axes[1, 1].set_title("Consensus Uncertainty Overlay", fontsize=9.5)

        im_rca = axes[1, 2].imshow(np.clip(rca_2d, 0.0, 1.0), cmap="viridis", vmin=0.0, vmax=1.0)
        cb2 = fig.colorbar(im_rca, ax=axes[1, 2], fraction=0.046, pad=0.03)
        cb2.set_label("DINO RCA [0, 1]", fontsize=8)
        axes[1, 2].set_title(info.get("rca_title", "DINOv2 RCA Residual"), fontsize=9.5)

        axes[1, 3].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 3].imshow(_make_uncertainty_overlay_rgba(fused_2d, cmap_name="inferno"))
        _draw_binary_contour(axes[1, 3], majority_2d != gt_2d, color="#00f5d4", linewidth=0.65, alpha=0.85)
        sm3 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
        sm3.set_array([])
        cb3 = fig.colorbar(sm3, ax=axes[1, 3], fraction=0.046, pad=0.03)
        cb3.set_label("Fused Unc [0, 1]", fontsize=8)
        axes[1, 3].set_title(
            info.get("fused_title", "Fused (0.8·Ent+0.2·RCA) + Err Contour"), fontsize=9.5
        )
    else:
        # Row 1 (2x3): True Error, Consensus Entropy, Consensus Uncertainty Overlay
        _plot_error_panel(axes[1, 0], gray, gt_2d, majority_2d, top1_2d, is_multiclass)

        im_ent = axes[1, 1].imshow(np.clip(entropy_2d, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
        cb1 = fig.colorbar(im_ent, ax=axes[1, 1], fraction=0.046, pad=0.03)
        cb1.set_label("Entropy [0, 1]", fontsize=8)
        axes[1, 1].set_title(info.get("ent_title", "Consensus Vote Entropy"), fontsize=9.5)

        axes[1, 2].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1, 2].imshow(_make_uncertainty_overlay_rgba(entropy_2d, cmap_name="inferno"))
        _draw_binary_contour(axes[1, 2], majority_2d != gt_2d, color="#00f5d4", linewidth=0.65, alpha=0.85)
        sm2 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
        sm2.set_array([])
        cb2 = fig.colorbar(sm2, ax=axes[1, 2], fraction=0.046, pad=0.03)
        cb2.set_label("Uncertainty [0, 1]", fontsize=8)
        axes[1, 2].set_title("Uncertainty Overlay + Err Contour", fontsize=9.5)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def render_unlabeled_inspection_figure(
    out_path: Path,
    title: str,
    raw_2d: np.ndarray,
    top1_2d: np.ndarray,
    entropy_2d: np.ndarray,
    is_multiclass: bool,
    fused_2d: Optional[np.ndarray] = None,
    top1_label: str = "Phase 2 Top-1",
    dpi: int = 180,
) -> None:
    """Render a 1x4 inspection figure for unlabeled Phase 3 samples."""
    gray = _normalize_gray_2d(raw_2d)
    overlay_unc = fused_2d if fused_2d is not None else entropy_2d
    overlay_label = "Fused Unc [0, 1]" if fused_2d is not None else "Entropy [0, 1]"

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.5), constrained_layout=True)

    axes[0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title("Raw Image / Slice", fontsize=9.5)

    axes[1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].imshow(_make_mask_rgba(top1_2d, is_multiclass=is_multiclass))
    if not is_multiclass:
        _draw_binary_contour(axes[1], top1_2d > 0, color="#00e5ff", linewidth=0.8)
    _add_mask_legend(axes[1], is_multiclass=is_multiclass, binary_label="Top-1 Foreground")
    axes[1].set_title(top1_label, fontsize=9.5)

    im2 = axes[2].imshow(np.clip(entropy_2d, 0.0, 1.0), cmap="inferno", vmin=0.0, vmax=1.0)
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03)
    cb2.set_label("Entropy [0, 1]", fontsize=8)
    axes[2].set_title("Consensus Vote Entropy", fontsize=9.5)

    axes[3].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[3].imshow(_make_uncertainty_overlay_rgba(overlay_unc, cmap_name="inferno"))
    sm3 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
    sm3.set_array([])
    cb3 = fig.colorbar(sm3, ax=axes[3], fraction=0.046, pad=0.03)
    cb3.set_label(overlay_label, fontsize=8)
    axes[3].set_title(f"{overlay_label.split()[0]} Uncertainty Overlay", fontsize=9.5)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title, fontsize=11.0, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def render_3d_z_montage(
    out_path: Path,
    title: str,
    raw_slices: Sequence[np.ndarray],
    z_labels: Sequence[int],
    total_z: int,
    unc_slices: Sequence[np.ndarray],
    top1_slices: Sequence[np.ndarray],
    majority_slices: Optional[Sequence[np.ndarray]] = None,
    gt_slices: Optional[Sequence[np.ndarray]] = None,
    dpi: int = 160,
) -> None:
    """Render a multi-Z montage (rows = Z slices, cols = Raw | Uncertainty Overlay | Error or Top-1)."""
    n_rows = len(raw_slices)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 4.1 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx in range(n_rows):
        gray = _normalize_gray_2d(raw_slices[r_idx])
        z_num = int(z_labels[r_idx])

        axes[r_idx, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[r_idx, 0].set_title(f"Raw Slice Z={z_num}/{total_z}", fontsize=9.5)

        axes[r_idx, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
        axes[r_idx, 1].imshow(_make_uncertainty_overlay_rgba(unc_slices[r_idx], cmap_name="inferno"))
        sm = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes[r_idx, 1], fraction=0.046, pad=0.03)
        cb.set_label("Uncertainty [0, 1]", fontsize=8)
        axes[r_idx, 1].set_title(f"Uncertainty Overlay (Z={z_num})", fontsize=9.5)

        if gt_slices is not None and majority_slices is not None:
            _plot_error_panel(
                axes[r_idx, 2],
                gray,
                gt_slices[r_idx],
                majority_slices[r_idx],
                top1_slices[r_idx],
                is_multiclass=False,
            )
        else:
            axes[r_idx, 2].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
            axes[r_idx, 2].imshow(_make_mask_rgba(top1_slices[r_idx], is_multiclass=False))
            _draw_binary_contour(axes[r_idx, 2], top1_slices[r_idx] > 0, color="#00e5ff", linewidth=0.8)
            _add_mask_legend(axes[r_idx, 2], is_multiclass=False, binary_label="Top-1 Foreground")
            axes[r_idx, 2].set_title(f"Top-1 Prediction (Z={z_num})", fontsize=9.5)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def render_uncertainty_calibration_plot(
    out_path: Path,
    dataset_name: str,
    bin_edges: np.ndarray,
    ent_counts: np.ndarray,
    ent_errs: np.ndarray,
    fused_counts: Optional[np.ndarray] = None,
    fused_errs: Optional[np.ndarray] = None,
    dpi: int = 160,
) -> None:
    """Plot empirical error rate vs binned predicted uncertainty across GT samples."""
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 6.4), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
    )

    ent_rate = np.where(ent_counts > 0, ent_errs / np.maximum(ent_counts, 1), np.nan)
    valid_ent = ~np.isnan(ent_rate)
    ax1.plot(
        centers[valid_ent],
        ent_rate[valid_ent],
        marker="o",
        linewidth=2.2,
        color="#d9480f",
        label="Consensus Vote Entropy",
    )

    if fused_counts is not None and fused_errs is not None:
        fused_rate = np.where(fused_counts > 0, fused_errs / np.maximum(fused_counts, 1), np.nan)
        valid_f = ~np.isnan(fused_rate)
        ax1.plot(
            centers[valid_f],
            fused_rate[valid_f],
            marker="s",
            linewidth=2.0,
            color="#2b6cb0",
            label="Fused (0.8·Ent + 0.2·DINO RCA)",
        )

    ax1.plot([0.0, 1.0], [0.0, 1.0], "k--", alpha=0.45, label="Ideal Identity Reference")
    ax1.set_ylim(-0.02, 1.04)
    ax1.set_ylabel("Empirical Error Rate  P(Majority != GT)")
    ax1.set_title(f"{dataset_name.upper()} Uncertainty Calibration (ROI Voxels/Pixels)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)

    width = (bin_edges[1] - bin_edges[0]) * 0.78
    ax2.bar(centers, ent_counts, width=width, color="#718096", alpha=0.85)
    ax2.set_yscale("log")
    ax2.set_xlabel("Predicted Uncertainty Bin [0, 1]")
    ax2.set_ylabel("ROI Count (log)")
    ax2.set_xlim(0.0, 1.0)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _load_results_dataframe(results_dir: Path, dataset_name: str) -> Optional[pd.DataFrame]:
    for fname in (
        f"{dataset_name}_standardized.csv",
        f"{dataset_name}_final_rankings.csv",
        f"{dataset_name}_rankings.csv",
    ):
        p = results_dir / fname
        if p.is_file():
            return pd.read_csv(p)
    return None


def _resolve_score_col(df: Optional[pd.DataFrame], requested: str) -> Optional[str]:
    if df is None:
        return None
    for cand in (requested, "final_score", "zs_balanced_all", "mean_pairwise_dice"):
        if cand in df.columns and not df[cand].isna().all():
            return cand
    return None


def _select_curated_records(
    records: List[SampleRecord],
    df: Optional[pd.DataFrame],
    score_col: Optional[str],
    max_samples: int,
) -> List[SampleRecord]:
    """Select high-uncertainty, Phase-2-improved, and evenly spaced samples."""
    if max_samples <= 0 or max_samples >= len(records):
        return records

    rec_by_id = {r.sample_id: r for r in records}
    if df is None or "disagreement_score" not in df.columns:
        idx = np.linspace(0, len(records) - 1, max_samples, dtype=int)
        return [records[int(i)] for i in idx]

    sample_disagree = (
        df.groupby("sample_id", sort=False)["disagreement_score"].first().to_dict()
    )
    ordered_ids = sorted(
        [r.sample_id for r in records],
        key=lambda sid: float(sample_disagree.get(sid, 0.0)),
        reverse=True,
    )

    n_top_unc = int(math.ceil(max_samples / 3.0))
    chosen: List[str] = ordered_ids[:n_top_unc]
    chosen_set = set(chosen)

    # Samples where Phase 2 score_col outperforms Phase 1 mean_pairwise_dice Top-1 on GT.
    n_improved_cap = int(math.floor(max_samples / 3.0))
    if (
        n_improved_cap > 0
        and score_col is not None
        and score_col != "mean_pairwise_dice"
        and "mean_pairwise_dice" in df.columns
        and "gt_dice" in df.columns
    ):
        improved: List[Tuple[float, str]] = []
        for sid, grp in df.groupby("sample_id", sort=False):
            if sid in chosen_set or grp["gt_dice"].isna().any() or grp[score_col].isna().any():
                continue
            p2_top = grp.loc[grp[score_col].idxmax()]
            p1_top = grp.loc[grp["mean_pairwise_dice"].idxmax()]
            gain = float(p2_top["gt_dice"]) - float(p1_top["gt_dice"])
            if gain > 1e-6:
                improved.append((gain, str(sid)))
        improved.sort(key=lambda t: t[0], reverse=True)
        for _, sid in improved[:n_improved_cap]:
            chosen.append(sid)
            chosen_set.add(sid)

    remaining = [sid for sid in ordered_ids if sid not in chosen_set]
    slots_left = max_samples - len(chosen)
    if slots_left > 0 and remaining:
        pick_idx = np.linspace(0, len(remaining) - 1, min(slots_left, len(remaining)), dtype=int)
        for idx_i in pick_idx:
            chosen.append(remaining[int(idx_i)])

    return [rec_by_id[sid] for sid in chosen if sid in rec_by_id]


def run_visual_inspection(
    data_root: Path,
    results_dir: Path,
    output_dir: Path,
    datasets: Sequence[str],
    gt_only: bool = True,
    score_col: str = "zs_balanced_all",
    dino_cache_dir: Optional[Path] = None,
    max_samples: int = 12,
    slice_mode: str = "max_uncertainty",
    save_3d_montage: bool = True,
    dpi: int = 180,
) -> None:
    """Generate visual inspection figures and calibration curves across requested datasets."""
    cache_roots: List[Path] = [results_dir / "dino_cache"]
    if dino_cache_dir is not None and dino_cache_dir != (results_dir / "dino_cache"):
        cache_roots.append(dino_cache_dir)
    bin_edges = np.linspace(0.0, 1.0, 11, dtype=np.float64)

    for ds in datasets:
        records = discover_dataset(ds, data_root, gt_only=gt_only)
        df = _load_results_dataframe(results_dir, ds)
        resolved_col = _resolve_score_col(df, score_col)
        selected = _select_curated_records(records, df, resolved_col, max_samples=max_samples)
        print(
            f"[viz:{ds}] Rendering {len(selected)}/{len(records)} samples "
            f"(score_col={resolved_col or 'mean_pairwise_dice'})..."
        )

        # Calibration accumulators across selected (or all GT) samples.
        cal_ent_counts = np.zeros(10, dtype=np.int64)
        cal_ent_errs = np.zeros(10, dtype=np.int64)
        cal_fused_counts = np.zeros(10, dtype=np.int64)
        cal_fused_errs = np.zeros(10, dtype=np.int64)
        has_any_fused_cal = False

        ds_out_dir = output_dir / ds
        ds_out_dir.mkdir(parents=True, exist_ok=True)

        for rec in selected:
            _, preds, gt = load_sample(rec, load_image=False)
            cons = run_consensus_baselines(
                preds, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes
            )

            # Determine Top-1 candidate from saved results if available, else mean_pairwise_dice.
            cand_scores = dict(cons.method_scores["mean_pairwise_dice"])
            if df is not None and resolved_col is not None:
                sub = df[df["sample_id"] == rec.sample_id]
                if not sub.empty and not sub[resolved_col].isna().any():
                    cand_scores = dict(
                        zip(sub["candidate"].astype(str), sub[resolved_col].astype(float))
                    )
            top1_cand = max(cand_scores.items(), key=lambda kv: kv[1])[0]
            top1_mask = preds[top1_cand]

            gt_scores = (
                compute_gt_scores(
                    preds, gt, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes
                )
                if gt is not None
                else {}
            )

            ref_shape = top1_mask.shape
            is_3d = len(ref_shape) == 3

            # Load cached DINO patch features if available across cache roots.
            patch_feats: Optional[np.ndarray] = None
            cached_z: Optional[np.ndarray] = None
            for cr in cache_roots:
                cp = cr / ds / f"{rec.sample_id}.npz"
                if cp.is_file():
                    patch_feats, cached_z = load_dino_cache(cp)
                    break

            if is_3d:
                total_z, slice_h, slice_w = ref_shape
                if cached_z is not None and len(cached_z) > 0:
                    z_pool = np.asarray(cached_z, dtype=int)
                else:
                    z_pool = select_informative_z_indices(cons.fg_union_mask, n_slices=16)

                if slice_mode == "max_uncertainty":
                    ent_sums = [float(np.sum(cons.entropy_map[int(z)])) for z in z_pool]
                    pool_pos = int(np.argmax(ent_sums))
                else:
                    pool_pos = len(z_pool) // 2
                chosen_z = int(z_pool[pool_pos])
                raw_2d = load_sampled_slices(rec.image_path, [chosen_z])[0]

                rca_pool: Optional[np.ndarray] = None
                rca_2d: Optional[np.ndarray] = None
                fused_2d: Optional[np.ndarray] = None
                if patch_feats is not None and len(z_pool) == patch_feats.shape[0]:
                    dino_res = score_candidates_from_patch_features(
                        patch_feats=patch_feats,
                        preds_slices={k: v[z_pool] for k, v in preds.items()},
                        is_multiclass=rec.is_multiclass,
                        num_classes=rec.num_classes,
                    )
                    rca_pool = np.stack(
                        [
                            _upsample_patch_slice(dino_res.mean_rca_residual[i], slice_h, slice_w)
                            for i in range(len(z_pool))
                        ],
                        axis=0,
                    )
                    rca_2d = rca_pool[pool_pos]
                    fused_2d = (0.8 * cons.entropy_map[chosen_z] + 0.2 * rca_2d).astype(np.float32)

                ent_2d = cons.entropy_map[chosen_z]
                maj_2d = cons.majority_mask[chosen_z]
                top1_2d = top1_mask[chosen_z]
                gt_2d = gt[chosen_z] if gt is not None else None
                raw_title = f"Raw Slice Z={chosen_z}/{total_z}"
            else:
                slice_h, slice_w = ref_shape
                raw_2d = load_mid_slice(rec.image_path)
                ent_2d = cons.entropy_map
                maj_2d = cons.majority_mask
                top1_2d = top1_mask
                gt_2d = gt
                raw_title = "Raw Microscopy Image"

                if patch_feats is not None:
                    dino_res = score_candidates_from_patch_features(
                        patch_feats=patch_feats,
                        preds_slices=preds,
                        is_multiclass=rec.is_multiclass,
                        num_classes=rec.num_classes,
                    )
                    rca_2d = _upsample_patch_slice(
                        dino_res.mean_rca_residual[0], slice_h, slice_w
                    )
                    fused_2d = (0.8 * ent_2d + 0.2 * rca_2d).astype(np.float32)
                else:
                    rca_2d = None
                    fused_2d = None

            if gt_2d is not None:
                # Compute per-sample spatial & calibration metrics.
                if is_3d:
                    roi_eval = cons.fg_union_mask[z_pool] | (gt[z_pool] > 0)
                    ent_eval = cons.entropy_map[z_pool]
                    err_eval = cons.majority_mask[z_pool] != gt[z_pool]
                else:
                    roi_eval = cons.fg_union_mask | (gt > 0)
                    ent_eval = ent_2d
                    err_eval = maj_2d != gt_2d

                ent_m = compute_spatial_error_metrics(ent_eval, err_eval, roi_mask=roi_eval)
                roi_ent_vals = ent_eval[roi_eval]
                roi_err_vals = err_eval[roi_eval].astype(np.int64)
                b_idx = np.clip(np.digitize(roi_ent_vals, bin_edges, right=False) - 1, 0, 9)
                cal_ent_counts += np.bincount(b_idx, minlength=10)
                cal_ent_errs += np.bincount(b_idx, weights=roi_err_vals, minlength=10).astype(
                    np.int64
                )

                top1_src = rec.slot_sources.get(top1_cand, "") if rec.slot_sources else ""
                src_tag = f" ({top1_src})" if top1_src else ""
                oracle_dice = max(gt_scores.values())
                top1_dice = gt_scores[top1_cand]

                metrics_info: Dict[str, Any] = {
                    "raw_title": raw_title,
                    "top1_title": (
                        f"Top-1: {top1_cand}{src_tag} | Dice={top1_dice:.3f} (Oracle={oracle_dice:.3f})"
                    ),
                    "ent_title": f"Entropy | AUROC={ent_m['auroc']:.3f} AP={ent_m['ap']:.3f}",
                }

                if rca_2d is not None and fused_2d is not None:
                    if is_3d:
                        assert rca_pool is not None
                        fused_eval = (0.8 * ent_eval + 0.2 * rca_pool).astype(np.float32)
                        rca_eval = rca_pool
                    else:
                        fused_eval = fused_2d
                        rca_eval = rca_2d
                    rca_m = compute_spatial_error_metrics(rca_eval, err_eval, roi_mask=roi_eval)
                    fused_m = compute_spatial_error_metrics(fused_eval, err_eval, roi_mask=roi_eval)
                    metrics_info["rca_title"] = (
                        f"DINO RCA | AUROC={rca_m['auroc']:.3f} AP={rca_m['ap']:.3f}"
                    )
                    metrics_info["fused_title"] = (
                        f"Fused Overlay | AUROC={fused_m['auroc']:.3f} AP={fused_m['ap']:.3f}"
                    )

                    roi_fused_vals = fused_eval[roi_eval]
                    bf_idx = np.clip(
                        np.digitize(roi_fused_vals, bin_edges, right=False) - 1, 0, 9
                    )
                    cal_fused_counts += np.bincount(bf_idx, minlength=10)
                    cal_fused_errs += np.bincount(
                        bf_idx, weights=roi_err_vals, minlength=10
                    ).astype(np.int64)
                    has_any_fused_cal = True

                fig_title = (
                    f"{ds.upper()} — {rec.sample_id} | Disagreement="
                    f"{cons.sample_metrics['disagreement_score']:.3f} | "
                    f"Mean FG Entropy={cons.sample_metrics['mean_fg_entropy']:.3f}"
                )
                render_gt_inspection_figure(
                    out_path=ds_out_dir / f"{rec.sample_id}_inspection.png",
                    title=fig_title,
                    raw_2d=raw_2d,
                    gt_2d=gt_2d,
                    top1_2d=top1_2d,
                    majority_2d=maj_2d,
                    entropy_2d=ent_2d,
                    is_multiclass=rec.is_multiclass,
                    rca_2d=rca_2d,
                    fused_2d=fused_2d,
                    metrics_info=metrics_info,
                    dpi=dpi,
                )
            else:
                fig_title = (
                    f"{ds.upper()} — {rec.sample_id} (Unlabeled) | Disagreement="
                    f"{cons.sample_metrics['disagreement_score']:.3f} | "
                    f"Mean FG Entropy={cons.sample_metrics['mean_fg_entropy']:.3f}"
                )
                render_unlabeled_inspection_figure(
                    out_path=ds_out_dir / f"{rec.sample_id}_inspection.png",
                    title=fig_title,
                    raw_2d=raw_2d,
                    top1_2d=top1_2d,
                    entropy_2d=ent_2d,
                    is_multiclass=rec.is_multiclass,
                    fused_2d=fused_2d,
                    top1_label=f"Phase 2 Top-1 ({top1_cand})",
                    dpi=dpi,
                )

            if is_3d and save_3d_montage:
                z_sel_idx = np.linspace(0, len(z_pool) - 1, min(3, len(z_pool)), dtype=int)
                montage_z = [int(z_pool[i]) for i in z_sel_idx]
                raw_m = load_sampled_slices(rec.image_path, montage_z)
                if rca_pool is not None:
                    unc_m = [
                        (0.8 * cons.entropy_map[montage_z[k]] + 0.2 * rca_pool[int(z_sel_idx[k])]).astype(
                            np.float32
                        )
                        for k in range(len(montage_z))
                    ]
                else:
                    unc_m = [cons.entropy_map[z] for z in montage_z]
                render_3d_z_montage(
                    out_path=ds_out_dir / f"{rec.sample_id}_z_montage.png",
                    title=f"{ds.upper()} — {rec.sample_id} Multi-Z Inspection",
                    raw_slices=[raw_m[k] for k in range(len(montage_z))],
                    z_labels=montage_z,
                    total_z=total_z,
                    unc_slices=unc_m,
                    top1_slices=[top1_mask[z] for z in montage_z],
                    majority_slices=[cons.majority_mask[z] for z in montage_z],
                    gt_slices=[gt[z] for z in montage_z] if gt is not None else None,
                    dpi=max(130, dpi - 20),
                )

            del preds, gt, cons, top1_mask
            gc.collect()

        if int(np.sum(cal_ent_counts)) > 0:
            render_uncertainty_calibration_plot(
                out_path=ds_out_dir / f"{ds}_uncertainty_calibration.png",
                dataset_name=ds,
                bin_edges=bin_edges,
                ent_counts=cal_ent_counts,
                ent_errs=cal_ent_errs,
                fused_counts=cal_fused_counts if has_any_fused_cal else None,
                fused_errs=cal_fused_errs if has_any_fused_cal else None,
                dpi=dpi,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize segmentation uncertainty with colorscales, GT comparison, and raw overlays."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "outputs" / "phase2")
    parser.add_argument("--dino-cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cryoet", "sct", "cryofib"],
        choices=["cryoet", "sct", "cryofib"],
    )
    parser.add_argument("--gt-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--score-col", default="zs_balanced_all")
    parser.add_argument("--max-samples", type=int, default=12)
    parser.add_argument(
        "--slice-mode", default="max_uncertainty", choices=["max_uncertainty", "mid"]
    )
    parser.add_argument("--save-3d-montage", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()

    out_dir = args.output_dir if args.output_dir is not None else (args.results_dir / "visual_inspection")
    run_visual_inspection(
        data_root=args.data_root,
        results_dir=args.results_dir,
        output_dir=out_dir,
        datasets=args.datasets,
        gt_only=args.gt_only,
        score_col=args.score_col,
        dino_cache_dir=args.dino_cache_dir,
        max_samples=args.max_samples,
        slice_mode=args.slice_mode,
        save_3d_montage=args.save_3d_montage,
        dpi=args.dpi,
    )
    print(f"Visual inspection saved under: {out_dir}")


if __name__ == "__main__":
    main()
