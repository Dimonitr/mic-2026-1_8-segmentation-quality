"""Generate clean, publication-ready figures for Challenge 1.8 final report."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from segqual.consensus import run_consensus_baselines
from segqual.data_loader import (
    discover_dataset,
    load_mid_slice,
    load_sample,
    load_sampled_slices,
    select_informative_z_indices,
)
from segqual.dino_features import load_dino_cache, score_candidates_from_patch_features
from segqual.metrics import compute_gt_scores, compute_spatial_error_metrics
from visualize_uncertainty import (
    _draw_binary_contour,
    _make_mask_rgba,
    _make_uncertainty_overlay_rgba,
    _normalize_gray_2d,
    _upsample_patch_slice,
)

DEFAULT_DATA_ROOT = Path(
    "/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/"
    "bf-to-fl-translation-pe/MIC_2026/1.8 Datasets"
)

_FAMILY_COLORS = {
    "consensus": "#2b6cb0",
    "image": "#2f855a",
    "morph": "#dd6b20",
    "dino": "#805ad5",
}

_FEATURE_FAMILY_LOOKUP = {
    "mean_pairwise_dice": "consensus",
    "loo_majority_dice": "consensus",
    "staple_soft_dice": "consensus",
    "boundary_grad_contrast": "image",
    "boundary_grad_orient": "image",
    "region_intensity_r2": "image",
    "region_texture_r2": "image",
    "neg_speckle_count_log": "morph",
    "neg_speckle_area_frac": "morph",
    "neg_frag_log": "morph",
    "lamella_largest_cc_frac": "morph",
    "morph_stability": "morph",
    "topology_valid": "morph",
    "neg_boundary_roughness": "morph",
    "dino_compactness": "dino",
    "dino_proto_margin": "dino",
    "dino_boundary_jump": "dino",
    "dino_rca_dice": "dino",
}


def _apply_clean_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _clamp_crop_box(cy: int, cx: int, crop_h: int, crop_w: int, h: int, w: int) -> Tuple[int, int, int, int]:
    y0 = max(0, min(h - crop_h, cy - crop_h // 2))
    x0 = max(0, min(w - crop_w, cx - crop_w // 2))
    return y0, x0, y0 + crop_h, x0 + crop_w


def make_fig1_benchmark(phase2_dir: Path, out_dir: Path, dpi: int) -> None:
    """Figure 1: Phase 1 vs Phase 2 cross-dataset ranking metrics."""
    summary = json.loads((phase2_dir / "overall_summary.json").read_text(encoding="utf-8"))

    specs = [
        (
            "cryoet",
            "Cryo-ET Vesicles (n=5, 8 cands)",
            [
                ("mean_pairwise_dice", "P1 Pairwise"),
                ("fam_consensus", "P2 Cons. Fam"),
                ("zs_balanced_all", "P2 ZS Bal."),
                ("fam_image", "P2 Image Fam"),
            ],
        ),
        (
            "sct",
            "Synchrotron-CT Placenta (n=2, 10 cands)",
            [
                ("mean_pairwise_dice", "P1 Pairwise"),
                ("zs_balanced_all", "P2 ZS Bal."),
                ("dino_rca_dice", "P2 DINO RCA"),
                ("fam_image", "P2 Image Fam"),
            ],
        ),
        (
            "cryofib",
            "Cryo-FIB Lamella (n=169, 4 cands)",
            [
                ("mean_pairwise_dice", "P1 Pairwise"),
                ("staple_soft_dice", "P1 STAPLE"),
                ("zs_balanced_all", "P2 ZS Bal."),
                ("cv_pairwise_allfeat", "P2 7-Fold CV"),
                ("region_texture_r2", "P2 Texture R2"),
            ],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True, constrained_layout=True)
    metric_keys = [
        ("top1_acc", "Top-1 Accuracy", "#2b6cb0"),
        ("mean_spearman_rho", "Mean Spearman rho", "#dd6b20"),
        ("mrr", "Mean Reciprocal Rank", "#2f855a"),
    ]

    for ax, (ds, title, methods) in zip(axes, specs):
        reval = summary[ds]["ranking_eval"]
        present = [(k, lbl) for k, lbl in methods if k in reval]
        x = np.arange(len(present))
        width = 0.25

        for m_idx, (m_key, m_lbl, col) in enumerate(metric_keys):
            vals = [float(reval[k][m_key]) for k, _ in present]
            offset = (m_idx - 1) * width
            bars = ax.bar(x + offset, vals, width=width, color=col, label=m_lbl, alpha=0.92)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    max(0.0, v) + 0.018,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    rotation=90 if len(present) >= 5 else 0,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in present], rotation=20, ha="right", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0.0, 1.18)
        ax.grid(axis="y", alpha=0.28)

    axes[0].set_ylabel("Score (0 – 1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Phase 1 vs Phase 2 Candidate Quality Ranking Across All 3 Datasets", fontsize=13, fontweight="bold", y=1.10)

    out_path = out_dir / "fig1_phase1_vs_phase2_benchmark.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_fig2_cryofib_ablation(phase2_dir: Path, out_dir: Path, dpi: int) -> None:
    """Figure 2: Cryo-FIB single-feature ablation colored by signal family."""
    summary = json.loads((phase2_dir / "overall_summary.json").read_text(encoding="utf-8"))
    reval = summary["cryofib"]["ranking_eval"]

    feats = [k for k in _FEATURE_FAMILY_LOOKUP if k in reval]
    feats_sorted = sorted(feats, key=lambda k: float(reval[k]["top1_acc"]))
    y = np.arange(len(feats_sorted))

    top1 = [float(reval[k]["top1_acc"]) for k in feats_sorted]
    rho = [float(reval[k]["mean_spearman_rho"]) for k in feats_sorted]
    colors = [_FAMILY_COLORS[_FEATURE_FAMILY_LOOKUP[k]] for k in feats_sorted]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.8, 6.8), sharey=True, constrained_layout=True)

    bars0 = ax0.barh(y, top1, color=colors, alpha=0.90)
    ax0.axvline(0.25, color="#4a5568", linestyle="--", linewidth=1.1, label="Random (25%)")
    ax0.set_xlim(0.0, 0.74)
    ax0.set_yticks(y)
    ax0.set_yticklabels(feats_sorted, fontsize=9.2)
    ax0.set_xlabel("Top-1 Accuracy (Proofread Selected #1)")
    ax0.set_title("Standalone Top-1 Accuracy")
    ax0.grid(axis="x", alpha=0.28)
    for bar, v in zip(bars0, top1):
        ax0.text(v + 0.01, bar.get_y() + bar.get_height() / 2.0, f"{v*100:.1f}%", va="center", fontsize=8)

    bars1 = ax1.barh(y, rho, color=colors, alpha=0.90)
    ax1.axvline(0.0, color="#4a5568", linewidth=0.9)
    ax1.set_xlim(0.0, 0.68)
    ax1.set_xlabel("Mean Spearman Rank Correlation (rho)")
    ax1.set_title("Standalone Rank Correlation")
    ax1.grid(axis="x", alpha=0.28)
    for bar, v in zip(bars1, rho):
        ax1.text(v + 0.01, bar.get_y() + bar.get_height() / 2.0, f"{v:.3f}", va="center", fontsize=8)

    ax1.annotate(
        "Binary/tie-heavy morphology flags\nseparate bad models well (high rho)\nbut tie among top masks",
        xy=(0.43, 0.3),
        xytext=(0.28, 2.2),
        arrowprops={"arrowstyle": "->", "color": "#4a5568", "lw": 1.0},
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fffaf0", "ec": "#dd6b20", "alpha": 0.9},
    )

    legend_handles = [
        Patch(facecolor=_FAMILY_COLORS["image"], label="Image Alignment"),
        Patch(facecolor=_FAMILY_COLORS["consensus"], label="Consensus"),
        Patch(facecolor=_FAMILY_COLORS["morph"], label="Morphology & Topology"),
        Patch(facecolor=_FAMILY_COLORS["dino"], label="DINOv2"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.suptitle(
        "Cryo-FIB Lamella (n=169): Single-Feature Ablation by Signal Family",
        fontsize=13,
        fontweight="bold",
        y=1.09,
    )

    out_path = out_dir / "fig2_cryofib_signal_ablation.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_fig3_cryofib_case_study(
    data_root: Path, phase2_dir: Path, out_dir: Path, dpi: int
) -> str:
    """Figure 3: Clean Cryo-FIB 2x3 visual walkthrough where Phase 2 beats Phase 1."""
    df = pd.read_csv(phase2_dir / "cryofib_standardized.csv")
    best_sid = "img_0085"
    best_dis = -1.0
    for sid, grp in df.groupby("sample_id", sort=False):
        p2_row = grp.loc[grp["zs_balanced_all"].idxmax()]
        p1_row = grp.loc[grp["mean_pairwise_dice"].idxmax()]
        if float(p2_row["gt_dice"]) >= 0.9999 and float(p1_row["gt_dice"]) < 0.9999:
            dis = float(grp["disagreement_score"].iloc[0])
            if dis > best_dis:
                best_dis = dis
                best_sid = str(sid)

    records = discover_dataset("cryofib", data_root, gt_only=False)
    rec = next(r for r in records if r.sample_id == best_sid)
    _, preds, gt = load_sample(rec, load_image=False)
    assert gt is not None
    cons = run_consensus_baselines(preds, is_multiclass=True, num_classes=5)
    raw_2d = load_mid_slice(rec.image_path)
    gray = _normalize_gray_2d(raw_2d)

    sub = df[df["sample_id"] == best_sid]
    p2_cand = str(sub.loc[sub["zs_balanced_all"].idxmax(), "candidate"])
    p1_cand = str(sub.loc[sub["mean_pairwise_dice"].idxmax(), "candidate"])
    worst_cand = str(sub.loc[sub["gt_dice"].idxmin(), "candidate"])
    p1_dice = float(sub.loc[sub["candidate"] == p1_cand, "gt_dice"].iloc[0])
    worst_dice = float(sub.loc[sub["candidate"] == worst_cand, "gt_dice"].iloc[0])
    p1_src = rec.slot_sources.get(p1_cand, "") if rec.slot_sources else ""
    p2_src = rec.slot_sources.get(p2_cand, "") if rec.slot_sources else ""

    ent_m = compute_spatial_error_metrics(
        cons.entropy_map, cons.majority_mask != gt, roi_mask=cons.fg_union_mask | (gt > 0)
    )

    h, w = gray.shape
    err_mask = cons.majority_mask != gt
    smooth_err = ndi.gaussian_filter(err_mask.astype(np.float32), sigma=45.0)
    cy, cx = np.unravel_index(int(np.argmax(smooth_err)), smooth_err.shape)
    crop_h = int(round(h * 0.44))
    crop_w = int(round(w * 0.28))
    y0, x0, y1, x1 = _clamp_crop_box(int(cy), int(cx), crop_h, crop_w, h, w)

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4), constrained_layout=True)

    # Row 0: Raw, Worst Candidate, Phase 2 Top-1 (Proofread)
    axes[0, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title(f"Raw SEM Image ({best_sid})", fontsize=10.5)

    axes[0, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 1].imshow(_make_mask_rgba(preds[worst_cand], is_multiclass=True))
    axes[0, 1].set_title(f"Lowest-Ranked Candidate ({worst_cand}) | GT Dice={worst_dice:.3f}", fontsize=10.5)

    axes[0, 2].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 2].imshow(_make_mask_rgba(preds[p2_cand], is_multiclass=True))
    axes[0, 2].set_title(
        f"Phase 2 Top-1: {p2_cand} ({p2_src}, Dice=1.000)\n[Phase 1 picked {p1_cand} ({p1_src}), Dice={p1_dice:.3f}]",
        fontsize=9.8,
    )
    cls_handles = [
        Patch(facecolor=(0.965, 0.878, 0.369), label="GIS (1)"),
        Patch(facecolor=(0.192, 0.510, 0.808), label="Lamella (2)"),
        Patch(facecolor=(0.898, 0.243, 0.243), label="Cracks (3)"),
        Patch(facecolor=(0.220, 0.698, 0.675), label="Vacuum (4)"),
    ]
    axes[0, 2].legend(handles=cls_handles, loc="lower right", fontsize=7.5, framealpha=0.82, facecolor="#111", edgecolor="none", labelcolor="white")

    # Row 1: True Error, Uncertainty Overlay, 2.5x Zoom Comparison
    err_rgba = np.zeros((h, w, 4), dtype=np.float32)
    err_rgba[err_mask] = (1.0, 0.14, 0.14, 0.80)
    axes[1, 0].imshow(gray * 0.72, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 0].imshow(err_rgba)
    axes[1, 0].add_patch(Rectangle((x0, y0), crop_w, crop_h, fill=False, edgecolor="#ffe600", linewidth=1.6, linestyle="--"))
    axes[1, 0].set_title(f"True Errors (Majority != GT, {100*np.mean(err_mask):.2f}% px)", fontsize=10.5)

    axes[1, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 1].imshow(_make_uncertainty_overlay_rgba(cons.entropy_map, cmap_name="inferno"))
    axes[1, 1].add_patch(Rectangle((x0, y0), crop_w, crop_h, fill=False, edgecolor="#ffe600", linewidth=1.6, linestyle="--"))
    sm = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes[1, 1], fraction=0.042, pad=0.025)
    cb.set_label("Uncertainty [0, 1]", fontsize=8.5)
    axes[1, 1].set_title(f"Consensus Uncertainty Overlay (AUROC={ent_m['auroc']:.3f})", fontsize=10.5)

    # Side-by-side zoomed hotspot inside panel (1,2)
    crop_gray = gray[y0:y1, x0:x1]
    crop_err = err_rgba[y0:y1, x0:x1]
    crop_unc = _make_uncertainty_overlay_rgba(cons.entropy_map[y0:y1, x0:x1], cmap_name="inferno")
    # Convert dimmed gray + err and gray + unc to RGB so both halves display cleanly
    rgb_left = np.repeat((crop_gray * 0.72)[..., None], 3, axis=-1)
    rgb_left = rgb_left * (1.0 - crop_err[..., 3:4]) + crop_err[..., :3] * crop_err[..., 3:4]
    rgb_right = np.repeat(crop_gray[..., None], 3, axis=-1)
    rgb_right = rgb_right * (1.0 - crop_unc[..., 3:4]) + crop_unc[..., :3] * crop_unc[..., 3:4]
    divider = np.ones((crop_h, 6, 3), dtype=np.float32)
    combined = np.concatenate([rgb_left, divider, rgb_right], axis=1)
    axes[1, 2].imshow(np.clip(combined, 0.0, 1.0))
    axes[1, 2].set_title("2.5x Hotspot Zoom: True Errors (Left) vs Uncertainty (Right)", fontsize=10.0)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Cryo-FIB Visual Walkthrough ({best_sid}) — Phase 2 Recovers Proofread Mask & Localizes Lamella/GIS Errors",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_cryofib_case_study.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    del preds, gt, cons
    gc.collect()
    return best_sid


def make_fig4_cryoet_zoom(
    data_root: Path, phase2_dir: Path, phase3_dir: Path, out_dir: Path, dpi: int
) -> None:
    """Figure 4: Cryo-ET CryoET024 full slice + 3.2x vesicle zoom."""
    records = discover_dataset("cryoet", data_root, gt_only=True)
    rec = next(r for r in records if r.sample_id == "CryoET024")
    _, preds, gt = load_sample(rec, load_image=False)
    assert gt is not None
    cons = run_consensus_baselines(preds, is_multiclass=False, num_classes=2)

    df_rank = pd.read_csv(phase3_dir / "cryoet_final_rankings.csv")
    sub = df_rank[df_rank["sample_id"] == "CryoET024"]
    top1_cand = str(sub.sort_values("rank").iloc[0]["candidate"])
    top1_mask = preds[top1_cand]
    gt_scores = compute_gt_scores(preds, gt, is_multiclass=False, num_classes=2)

    patch_feats, z_pool = load_dino_cache(phase2_dir / "dino_cache" / "cryoet" / "CryoET024.npz")
    assert z_pool is not None
    dino_res = score_candidates_from_patch_features(
        patch_feats=patch_feats,
        preds_slices={k: v[z_pool] for k, v in preds.items()},
        is_multiclass=False,
        num_classes=2,
    )

    ent_sums = [float(np.sum(cons.entropy_map[int(z)])) for z in z_pool]
    pool_pos = int(np.argmax(ent_sums))
    chosen_z = int(z_pool[pool_pos])
    total_z, h, w = top1_mask.shape

    raw_2d = load_sampled_slices(rec.image_path, [chosen_z])[0]
    gray = _normalize_gray_2d(raw_2d)
    ent_2d = cons.entropy_map[chosen_z]
    maj_2d = cons.majority_mask[chosen_z]
    gt_2d = gt[chosen_z]
    top1_2d = top1_mask[chosen_z]
    rca_2d = _upsample_patch_slice(dino_res.mean_rca_residual[pool_pos], h, w)

    ent_m = compute_spatial_error_metrics(
        cons.entropy_map[z_pool],
        cons.majority_mask[z_pool] != gt[z_pool],
        roi_mask=cons.fg_union_mask[z_pool] | (gt[z_pool] > 0),
    )
    rca_pool = np.stack(
        [_upsample_patch_slice(dino_res.mean_rca_residual[i], h, w) for i in range(len(z_pool))], axis=0
    )
    rca_m = compute_spatial_error_metrics(
        rca_pool,
        cons.majority_mask[z_pool] != gt[z_pool],
        roi_mask=cons.fg_union_mask[z_pool] | (gt[z_pool] > 0),
    )

    smooth_ent = ndi.gaussian_filter(ent_2d, sigma=24.0)
    cy, cx = np.unravel_index(int(np.argmax(smooth_ent)), smooth_ent.shape)
    crop_sz = 160
    y0, x0, y1, x1 = _clamp_crop_box(int(cy), int(cx), crop_sz, crop_sz, h, w)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 10.0), constrained_layout=True)

    # Row 0: Full 512x512 Context
    axes[0, 0].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].add_patch(Rectangle((x0, y0), crop_sz, crop_sz, fill=False, edgecolor="#ffe600", linewidth=1.8, linestyle="--"))
    axes[0, 0].set_title(f"Raw Cryo-ET Slice (Z={chosen_z}/{total_z})", fontsize=10.5)

    im_ent = axes[0, 1].imshow(ent_2d, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0, 1].add_patch(Rectangle((x0, y0), crop_sz, crop_sz, fill=False, edgecolor="#ffe600", linewidth=1.8, linestyle="--"))
    cb1 = fig.colorbar(im_ent, ax=axes[0, 1], fraction=0.046, pad=0.03)
    cb1.set_label("Entropy [0, 1]", fontsize=8.5)
    axes[0, 1].set_title(f"Consensus Entropy (AUROC={ent_m['auroc']:.3f}, AP={ent_m['ap']:.3f})", fontsize=10.0)

    im_rca = axes[0, 2].imshow(rca_2d, cmap="viridis", vmin=0.0, vmax=1.0)
    cb2 = fig.colorbar(im_rca, ax=axes[0, 2], fraction=0.046, pad=0.03)
    cb2.set_label("DINO RCA [0, 1]", fontsize=8.5)
    axes[0, 2].set_title(
        f"DINOv2 RCA (AUROC={rca_m['auroc']:.3f})\n14px ViT patches blur ~15px vesicles",
        fontsize=9.8,
    )

    # Row 1: 3.2x Vesicle Zoom
    z_gray = gray[y0:y1, x0:x1]
    z_gt = gt_2d[y0:y1, x0:x1] > 0
    z_top1 = top1_2d[y0:y1, x0:x1] > 0
    z_maj = maj_2d[y0:y1, x0:x1] > 0
    z_ent = ent_2d[y0:y1, x0:x1]

    axes[1, 0].imshow(z_gray, cmap="gray", vmin=0.0, vmax=1.0)
    _draw_binary_contour(axes[1, 0], z_gt, color="#00e5ff", linewidth=1.4, alpha=0.95)
    _draw_binary_contour(axes[1, 0], z_top1, color="#ffe600", linewidth=1.1, alpha=0.9)
    axes[1, 0].legend(
        handles=[
            Patch(facecolor="#00e5ff", label="GT Vesicles"),
            Patch(facecolor="#ffe600", label=f"Top-1 {top1_cand} (Dice={gt_scores[top1_cand]:.3f})"),
        ],
        loc="lower right",
        fontsize=7.5,
        framealpha=0.82,
        facecolor="#111",
        edgecolor="none",
        labelcolor="white",
    )
    axes[1, 0].set_title("3.2x Zoom: GT vs Top-1 Contours", fontsize=10.5)

    err_rgba = np.zeros((crop_sz, crop_sz, 4), dtype=np.float32)
    err_rgba[z_maj & z_gt] = (0.18, 0.80, 0.44, 0.42)
    err_rgba[z_maj & (~z_gt)] = (1.00, 0.16, 0.52, 0.85)
    err_rgba[(~z_maj) & z_gt] = (1.00, 0.69, 0.00, 0.85)
    axes[1, 1].imshow(z_gray * 0.78, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 1].imshow(err_rgba)
    axes[1, 1].legend(
        handles=[
            Patch(facecolor=(0.18, 0.80, 0.44), label="TP"),
            Patch(facecolor=(1.00, 0.16, 0.52), label="FP"),
            Patch(facecolor=(1.00, 0.69, 0.00), label="FN"),
        ],
        loc="lower right",
        fontsize=7.8,
        framealpha=0.82,
        facecolor="#111",
        edgecolor="none",
        labelcolor="white",
    )
    axes[1, 1].set_title("3.2x Zoom: True Errors (Majority vs GT)", fontsize=10.5)

    axes[1, 2].imshow(z_gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 2].imshow(_make_uncertainty_overlay_rgba(z_ent, cmap_name="inferno", max_alpha=0.90))
    sm3 = ScalarMappable(norm=Normalize(0.0, 1.0), cmap=plt.get_cmap("inferno"))
    sm3.set_array([])
    cb3 = fig.colorbar(sm3, ax=axes[1, 2], fraction=0.046, pad=0.03)
    cb3.set_label("Uncertainty [0, 1]", fontsize=8.5)
    axes[1, 2].set_title("3.2x Zoom: Consensus Uncertainty Overlay", fontsize=10.5)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        "Cryo-ET Synaptic Vesicles (CryoET024) — Consensus Pinpoints Rim Errors While 14px DINOv2 Under-Resolves Small Vesicles",
        fontsize=12.0,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_cryoet_vesicle_zoom.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    del preds, gt, cons
    gc.collect()


def make_fig5_sct_breakthrough(
    data_root: Path, phase2_dir: Path, phase3_dir: Path, out_dir: Path, dpi: int
) -> None:
    """Figure 5: Synchrotron-CT DINOv2 fusion gain (WL011), calibration, and OOD alert (WL006)."""
    gt_recs = discover_dataset("sct", data_root, gt_only=True)
    bin_edges = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    cal_ent_c = np.zeros(10, dtype=np.int64)
    cal_ent_e = np.zeros(10, dtype=np.int64)
    cal_fus_c = np.zeros(10, dtype=np.int64)
    cal_fus_e = np.zeros(10, dtype=np.int64)

    wl11_data: Dict[str, Any] = {}
    for rec in gt_recs:
        _, preds, gt = load_sample(rec, load_image=False)
        assert gt is not None
        cons = run_consensus_baselines(preds, is_multiclass=False, num_classes=2)
        patch_feats, z_pool = load_dino_cache(phase2_dir / "dino_cache" / "sct" / f"{rec.sample_id}.npz")
        assert z_pool is not None
        dino_res = score_candidates_from_patch_features(
            patch_feats=patch_feats,
            preds_slices={k: v[z_pool] for k, v in preds.items()},
            is_multiclass=False,
            num_classes=2,
        )
        h, w = cons.entropy_map.shape[1], cons.entropy_map.shape[2]
        rca_pool = np.stack(
            [_upsample_patch_slice(dino_res.mean_rca_residual[i], h, w) for i in range(len(z_pool))],
            axis=0,
        )
        ent_eval = cons.entropy_map[z_pool]
        fus_eval = (0.8 * ent_eval + 0.2 * rca_pool).astype(np.float32)
        err_eval = cons.majority_mask[z_pool] != gt[z_pool]
        roi_eval = cons.fg_union_mask[z_pool] | (gt[z_pool] > 0)

        roi_ent = ent_eval[roi_eval]
        roi_fus = fus_eval[roi_eval]
        roi_err = err_eval[roi_eval].astype(np.int64)
        b_e = np.clip(np.digitize(roi_ent, bin_edges, right=False) - 1, 0, 9)
        b_f = np.clip(np.digitize(roi_fus, bin_edges, right=False) - 1, 0, 9)
        cal_ent_c += np.bincount(b_e, minlength=10)
        cal_ent_e += np.bincount(b_e, weights=roi_err, minlength=10).astype(np.int64)
        cal_fus_c += np.bincount(b_f, minlength=10)
        cal_fus_e += np.bincount(b_f, weights=roi_err, minlength=10).astype(np.int64)

        if rec.sample_id == "WL011":
            ent_sums = [float(np.sum(cons.entropy_map[int(z)])) for z in z_pool]
            pos = int(np.argmax(ent_sums))
            cz = int(z_pool[pos])
            ent_m = compute_spatial_error_metrics(ent_eval, err_eval, roi_mask=roi_eval)
            fus_m = compute_spatial_error_metrics(fus_eval, err_eval, roi_mask=roi_eval)
            wl11_data = {
                "raw_2d": load_sampled_slices(rec.image_path, [cz])[0],
                "gt_2d": gt[cz],
                "maj_2d": cons.majority_mask[cz],
                "ent_2d": cons.entropy_map[cz],
                "fus_2d": fus_eval[pos],
                "z": cz,
                "total_z": cons.entropy_map.shape[0],
                "ent_auroc": ent_m["auroc"],
                "ent_ap": ent_m["ap"],
                "fus_auroc": fus_m["auroc"],
                "fus_ap": fus_m["ap"],
            }
        del preds, gt, cons
        gc.collect()

    # Load WL006 OOD anomaly slice from Phase 3 uncertainty cache
    all_sct = discover_dataset("sct", data_root, gt_only=False)
    rec06 = next(r for r in all_sct if r.sample_id == "WL006")
    unc06_path = phase3_dir / "uncertainty_maps" / "sct" / "WL006_uncertainty.npz"
    if unc06_path.is_file():
        with np.load(unc06_path) as d06:
            ent_u8 = d06["entropy_u8"]
            z06_pool = d06["z_indices"] if "z_indices" in d06 else np.array([ent_u8.shape[0] // 2])
            pos06 = int(np.argmax([float(np.sum(ent_u8[int(z)])) for z in z06_pool]))
            cz06 = int(z06_pool[pos06])
            wl06_ent = ent_u8[cz06].astype(np.float32) / 255.0
            wl06_total_z = ent_u8.shape[0]
    else:
        _, preds06, _ = load_sample(rec06, load_image=False)
        cons06 = run_consensus_baselines(preds06, is_multiclass=False, num_classes=2)
        z06_pool = select_informative_z_indices(cons06.fg_union_mask, n_slices=16)
        pos06 = int(np.argmax([float(np.sum(cons06.entropy_map[int(z)])) for z in z06_pool]))
        cz06 = int(z06_pool[pos06])
        wl06_ent = cons06.entropy_map[cz06]
        wl06_total_z = cons06.entropy_map.shape[0]
        del preds06, cons06
        gc.collect()
    wl06_raw = load_sampled_slices(rec06.image_path, [cz06])[0]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 10.0), constrained_layout=True)

    # Row 0: WL011 GT error + Entropy + Fused
    g11 = _normalize_gray_2d(wl11_data["raw_2d"])
    maj11 = wl11_data["maj_2d"] > 0
    gt11 = wl11_data["gt_2d"] > 0
    err11 = np.zeros((*g11.shape, 4), dtype=np.float32)
    err11[maj11 & gt11] = (0.18, 0.80, 0.44, 0.36)
    err11[maj11 & (~gt11)] = (1.00, 0.16, 0.52, 0.82)
    err11[(~maj11) & gt11] = (1.00, 0.69, 0.00, 0.82)
    axes[0, 0].imshow(g11 * 0.80, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].imshow(err11)
    axes[0, 0].legend(
        handles=[
            Patch(facecolor=(0.18, 0.80, 0.44), label="TP (Majority)"),
            Patch(facecolor=(1.00, 0.16, 0.52), label="FP"),
            Patch(facecolor=(1.00, 0.69, 0.00), label="FN"),
        ],
        loc="lower right",
        fontsize=7.8,
        framealpha=0.82,
        facecolor="#111",
        edgecolor="none",
        labelcolor="white",
    )
    axes[0, 0].set_title(f"WL011 (Z={wl11_data['z']}/{wl11_data['total_z']}): True Error vs GT", fontsize=10.5)
    axes[0, 0].axis("off")

    im1 = axes[0, 1].imshow(wl11_data["ent_2d"], cmap="inferno", vmin=0.0, vmax=1.0)
    cb1 = fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.03)
    cb1.set_label("Entropy [0, 1]", fontsize=8.5)
    axes[0, 1].set_title(
        f"Consensus Entropy Alone\nAUROC={wl11_data['ent_auroc']:.3f} | AP={wl11_data['ent_ap']:.3f}",
        fontsize=10.0,
    )
    axes[0, 1].axis("off")

    im2 = axes[0, 2].imshow(wl11_data["fus_2d"], cmap="inferno", vmin=0.0, vmax=1.0)
    cb2 = fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.03)
    cb2.set_label("Fused Unc [0, 1]", fontsize=8.5)
    axes[0, 2].set_title(
        f"Fused (0.8·Ent + 0.2·DINO RCA)\nAUROC={wl11_data['fus_auroc']:.3f} | AP={wl11_data['fus_ap']:.3f}",
        fontsize=10.0,
    )
    axes[0, 2].axis("off")

    # Row 1: Calibration curve + WL006 OOD raw + WL006 uncertainty alert
    ax_cal = axes[1, 0]
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    ent_rate = np.where(cal_ent_c > 0, cal_ent_e / np.maximum(cal_ent_c, 1), np.nan)
    fus_rate = np.where(cal_fus_c > 0, cal_fus_e / np.maximum(cal_fus_c, 1), np.nan)
    ve = ~np.isnan(ent_rate)
    vf = ~np.isnan(fus_rate)
    ax_cal.plot(centers[ve], ent_rate[ve], "o-", lw=2.2, color="#d9480f", label="Consensus Entropy")
    ax_cal.plot(centers[vf], fus_rate[vf], "s-", lw=2.2, color="#2b6cb0", label="Fused (0.8·Ent + 0.2·RCA)")
    ax_cal.plot([0.0, 1.0], [0.0, 1.0], "k--", alpha=0.45, label="Ideal Identity")
    ax_cal.annotate(
        "98% error rate\nin [0.9, 1.0] bin",
        xy=(0.95, 0.98),
        xytext=(0.56, 0.86),
        arrowprops={"arrowstyle": "->", "color": "#2b6cb0", "lw": 1.1},
        fontsize=8.2,
    )
    ax_cal.annotate(
        "DINO RCA exposes\ncorrelated errors",
        xy=(0.15, 0.36),
        xytext=(0.24, 0.58),
        arrowprops={"arrowstyle": "->", "color": "#2b6cb0", "lw": 1.1},
        fontsize=8.2,
    )
    ax_cal.set_xlim(0.0, 1.0)
    ax_cal.set_ylim(-0.02, 1.05)
    ax_cal.set_xlabel("Predicted Uncertainty Bin [0, 1]")
    ax_cal.set_ylabel("Empirical Error Rate  P(Majority != GT)")
    ax_cal.set_title("sCT Calibration (WL011 + WL019 ROI)", fontsize=10.5)
    ax_cal.legend(loc="upper left", fontsize=8.5)
    ax_cal.grid(alpha=0.28)

    axes[1, 1].imshow(_normalize_gray_2d(wl06_raw), cmap="gray", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title(
        f"Phase 3 Queue #1 Alert: WL006 (Z={cz06}/{wl06_total_z})\nNoisy Tissue-Free Slice (OOD Input)",
        fontsize=9.8,
    )
    axes[1, 1].axis("off")

    im5 = axes[1, 2].imshow(wl06_ent, cmap="inferno", vmin=0.0, vmax=1.0)
    cb5 = fig.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.03)
    cb5.set_label("Entropy [0, 1]", fontsize=8.5)
    axes[1, 2].set_title(
        "WL006 Uncertainty Map (No GT)\nDisagreement=0.490, FG Vol CV=1.88 -> Flagged #1",
        fontsize=9.8,
    )
    axes[1, 2].axis("off")

    fig.suptitle(
        "Synchrotron-CT Placenta: DINOv2 Semantic Residual Sharpens Error Maps (+9.0 AP pts) & Flags OOD Failures",
        fontsize=12.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig5_sct_dino_fusion_breakthrough.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def make_fig6_review_prioritization(phase3_dir: Path, out_dir: Path, dpi: int) -> None:
    """Figure 6: Phase 3 expert-review prioritization across all 236 samples."""
    q_fib = pd.read_csv(phase3_dir / "cryofib_review_queue.csv")
    df_fib = pd.read_csv(phase3_dir / "cryofib_standardized.csv")
    q_sct = pd.read_csv(phase3_dir / "sct_review_queue.csv")
    q_et = pd.read_csv(phase3_dir / "cryoet_review_queue.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), constrained_layout=True)

    # Panel 0: Cryo-FIB Error Capture
    model_df = df_fib[df_fib["source"].isin(["model_1", "model_2", "model_3"])]
    err_by_sid = (1.0 - model_df.groupby("sample_id")["gt_dice"].mean()).to_dict()
    ordered_errs = np.array([err_by_sid.get(sid, 0.0) for sid in q_fib["sample_id"]], dtype=np.float64)
    total_err = max(float(np.sum(ordered_errs)), 1e-12)
    c_queue = np.cumsum(ordered_errs) / total_err
    c_oracle = np.cumsum(np.sort(ordered_errs)[::-1]) / total_err
    n_fib = len(q_fib)
    fracs = np.arange(1, n_fib + 1, dtype=np.float64) / float(n_fib)
    idx_20 = max(0, int(np.ceil(0.20 * n_fib)) - 1)

    axes[0].fill_between(fracs, fracs, c_queue, color="#e53e3e", alpha=0.10)
    axes[0].plot([0.0, 1.0], [0.0, 1.0], "k--", lw=1.2, label="Random (20.0% @ 20%)")
    axes[0].plot(fracs, c_oracle, ":", color="#4a5568", lw=2.0, label=f"Oracle ({c_oracle[idx_20]*100:.1f}% @ 20%)")
    axes[0].plot(fracs, c_queue, color="#e53e3e", lw=2.4, label=f"Phase 3 Queue ({c_queue[idx_20]*100:.1f}% @ 20%)")
    axes[0].axvline(0.20, color="#718096", linestyle="-.", lw=1.0)
    axes[0].scatter([fracs[idx_20]], [c_queue[idx_20]], color="#e53e3e", s=45, zorder=5)
    axes[0].set_xlabel("Fraction of Cryo-FIB Images Reviewed")
    axes[0].set_ylabel("Cumulative Model Error Captured")
    axes[0].set_title("Cryo-FIB Error Capture (n=169)")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.28)

    # Panel 1: sCT Queue (n=20)
    tier_colors = {"HIGH": "#e53e3e", "MEDIUM": "#dd6b20", "LOW": "#3182ce"}
    axes[1].bar(
        q_sct["priority_rank"],
        q_sct["disagreement_score"],
        color=q_sct["priority_tier"].map(tier_colors),
        width=0.82,
    )
    axes[1].annotate(
        "WL006 & WL007\n(0.49 / 0.47 OOD)",
        xy=(1.5, float(q_sct.iloc[0]["disagreement_score"])),
        xytext=(5.5, 0.42),
        arrowprops={"arrowstyle": "->", "color": "#e53e3e", "lw": 1.2},
        fontsize=8.5,
        fontweight="bold",
        color="#c53030",
    )
    axes[1].set_xlabel("Priority Rank (1 = Review First)")
    axes[1].set_ylabel("Ensemble Disagreement (1 - Dice)")
    axes[1].set_title("sCT Placenta Review Queue (n=20)")
    axes[1].set_ylim(0.0, 0.56)
    axes[1].grid(axis="y", alpha=0.28)

    # Panel 2: Cryo-ET Queue (n=47)
    axes[2].bar(
        q_et["priority_rank"],
        q_et["disagreement_score"],
        color=q_et["priority_tier"].map(tier_colors),
        width=0.82,
    )
    axes[2].set_xlabel("Priority Rank (1 = Review First)")
    axes[2].set_ylabel("Ensemble Disagreement (1 - Dice)")
    axes[2].set_title("Cryo-ET Vesicles Review Queue (n=47)")
    axes[2].set_ylim(0.0, 0.34)
    axes[2].text(
        0.50,
        0.86,
        "Narrow volume range (0.247–0.275):\nbest triaged at vesicle-hotspot level",
        transform=axes[2].transAxes,
        ha="center",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f7fafc", "ec": "#cbd5e0"},
    )
    axes[2].grid(axis="y", alpha=0.28)

    tier_handles = [
        Patch(facecolor="#e53e3e", label="HIGH (Top 20%)"),
        Patch(facecolor="#dd6b20", label="MEDIUM (Next 30%)"),
        Patch(facecolor="#3182ce", label="LOW (Bottom 50%)"),
    ]
    fig.legend(handles=tier_handles, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle(
        "Phase 3 Expert Review Prioritization Across All 236 Samples",
        fontsize=13,
        fontweight="bold",
        y=1.11,
    )

    out_path = out_dir / "fig6_phase3_review_prioritization.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean figures for Challenge 1.8 REPORT.md.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--phase2-dir", type=Path, default=REPO_ROOT / "outputs" / "phase2")
    parser.add_argument("--phase3-dir", type=Path, default=REPO_ROOT / "outputs" / "phase3")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "report_figures")
    parser.add_argument("--dpi", type=int, default=180)
    args = parser.parse_args()

    _apply_clean_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating fig1_phase1_vs_phase2_benchmark.png...")
    make_fig1_benchmark(args.phase2_dir, args.output_dir, args.dpi)

    print("Generating fig2_cryofib_signal_ablation.png...")
    make_fig2_cryofib_ablation(args.phase2_dir, args.output_dir, args.dpi)

    print("Generating fig3_cryofib_case_study.png...")
    sid = make_fig3_cryofib_case_study(args.data_root, args.phase2_dir, args.output_dir, args.dpi)
    print(f"  Cryo-FIB case study selected: {sid}")

    print("Generating fig4_cryoet_vesicle_zoom.png...")
    make_fig4_cryoet_zoom(args.data_root, args.phase2_dir, args.phase3_dir, args.output_dir, args.dpi)

    print("Generating fig5_sct_dino_fusion_breakthrough.png...")
    make_fig5_sct_breakthrough(args.data_root, args.phase2_dir, args.phase3_dir, args.output_dir, args.dpi)

    print("Generating fig6_phase3_review_prioritization.png...")
    make_fig6_review_prioritization(args.phase3_dir, args.output_dir, args.dpi)

    print(f"All 6 report figures saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
