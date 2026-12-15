"""Run Phase 2 image-grounded, morphological, and DINOv2 segmentation quality assessment."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segqual.consensus import run_consensus_baselines
from segqual.data_loader import (
    discover_dataset,
    load_25d_slice_triplets,
    load_mid_slice,
    load_sample,
    load_sampled_slices,
    select_informative_z_indices,
)
from segqual.dino_features import (
    DinoV2Extractor,
    load_dino_cache,
    save_dino_cache,
    score_candidates_from_patch_features,
)
from segqual.fusion import (
    FEATURE_FAMILIES,
    add_family_and_zeroshot_scores,
    evaluate_scoring_columns,
    fit_pairwise_ranker,
    run_groupkfold_ablation,
    standardize_within_sample,
)
from segqual.image_morph import compute_image_morph_features
from segqual.metrics import compute_gt_scores, compute_spatial_error_metrics

DEFAULT_DATA_ROOT = Path(
    "/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/"
    "bf-to-fl-translation-pe/MIC_2026/1.8 Datasets"
)


def _upsample_patch_map(patch_map: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Bilinearly upsample (S, Gh, Gw) patch-grid residual map to (S, target_h, target_w)."""
    arr = np.asarray(patch_map, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    out = np.empty((arr.shape[0], target_h, target_w), dtype=np.float32)
    for s_i in range(arr.shape[0]):
        gh, gw = arr.shape[1], arr.shape[2]
        zoomed = ndi.zoom(arr[s_i], (target_h / float(gh), target_w / float(gw)), order=1)
        if zoomed.shape != (target_h, target_w):
            # Guard against off-by-one rounding in scipy.ndimage.zoom.
            fixed = np.zeros((target_h, target_w), dtype=np.float32)
            hh = min(target_h, zoomed.shape[0])
            ww = min(target_w, zoomed.shape[1])
            fixed[:hh, :ww] = zoomed[:hh, :ww]
            zoomed = fixed
        out[s_i] = np.clip(zoomed, 0.0, 1.0)
    return out


def _save_phase2_spatial_plot(
    out_path: Path,
    title: str,
    raw_2d: np.ndarray,
    majority_2d: np.ndarray,
    entropy_2d: np.ndarray,
    rca_2d: Optional[np.ndarray],
    error_2d: np.ndarray,
) -> None:
    """Save 5-panel figure: Raw, Majority, Consensus Entropy, DINO RCA Residual, True Error."""
    n_cols = 5 if rca_2d is not None else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(4.3 * n_cols, 4.4), constrained_layout=True)

    lo, hi = np.percentile(raw_2d, [1.0, 99.0]) if raw_2d.size > 0 else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    axes[0].imshow(np.clip(raw_2d, lo, hi), cmap="gray")
    axes[0].set_title("Raw Image / Mid-Slice")

    axes[1].imshow(majority_2d, cmap="tab10", vmin=0, vmax=max(4, int(majority_2d.max())))
    axes[1].set_title("Majority-Vote Mask")

    im2 = axes[2].imshow(entropy_2d, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2].set_title("Consensus Entropy")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    if rca_2d is not None:
        im3 = axes[3].imshow(rca_2d, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[3].set_title("DINO RCA Residual")
        fig.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
        err_ax = axes[4]
    else:
        err_ax = axes[3]

    err_ax.imshow(error_2d.astype(np.uint8), cmap="Reds", vmin=0, vmax=1)
    err_ax.set_title("True Error (Majority != GT)")

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_cryofib_comparison_plot(out_path: Path, eval_dict: Dict[str, Dict[str, Any]]) -> None:
    """Plot Phase 1 vs Phase 2 Top-1 Accuracy and Spearman rho on Cryo-FIB."""
    candidates = [
        ("mean_pairwise_dice", "P1: Pairwise Dice"),
        ("staple_soft_dice", "P1: STAPLE"),
        ("fam_morph", "P2: Morph Only"),
        ("fam_image", "P2: Image Only"),
        ("fam_dino", "P2: DINO Only"),
        ("zs_consensus_morph", "P2: ZS Cons+Morph"),
        ("zs_no_dino", "P2: ZS No-DINO"),
        ("zs_balanced_all", "P2: ZS Balanced All"),
        ("cv_pairwise_4fam_nonneg", "P2: 7-Fold 4-Fam"),
        ("cv_pairwise_allfeat", "P2: 7-Fold All-Feat"),
    ]
    present = [(k, lbl) for k, lbl in candidates if k in eval_dict]
    if not present:
        return

    labels = [lbl for _, lbl in present]
    top1 = [eval_dict[k]["top1_acc"] for k, _ in present]
    rho = [eval_dict[k]["mean_spearman_rho"] for k, _ in present]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 5.2), constrained_layout=True)
    ax.bar(x - width / 2, top1, width, label="Top-1 Acc (Proofread)", color="#2b6cb0")
    ax.bar(x + width / 2, rho, width, label="Mean Spearman rho", color="#dd6b20")
    ax.axhline(0.25, color="gray", linestyle=":", linewidth=1.0, label="Random Top-1 (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Cryo-FIB Lamella (n=169): Phase 1 vs Phase 2 Candidate Ranking")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_feature_ablation_plot(
    out_path: Path, eval_dict: Dict[str, Dict[str, Any]], feature_cols: List[str]
) -> None:
    """Plot horizontal bar chart of individual feature Top-1 Accuracy and Spearman rho."""
    present = [c for c in feature_cols if c in eval_dict]
    if not present:
        return

    present_sorted = sorted(present, key=lambda c: eval_dict[c]["top1_acc"])
    y = np.arange(len(present_sorted))
    top1 = [eval_dict[c]["top1_acc"] for c in present_sorted]
    rho = [eval_dict[c]["mean_spearman_rho"] for c in present_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, max(4.5, 0.34 * len(present_sorted))), sharey=True)
    axes[0].barh(y, top1, color="#2f855a")
    axes[0].axvline(0.25, color="gray", linestyle=":", linewidth=1.0)
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(present_sorted, fontsize=9)
    axes[0].set_xlabel("Top-1 Accuracy")
    axes[0].set_title("Single-Feature Top-1 (Cryo-FIB)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y, rho, color="#3182ce")
    axes[1].axvline(0.0, color="gray", linestyle="-", linewidth=0.8)
    axes[1].set_xlim(-0.5, 1.0)
    axes[1].set_xlabel("Mean Spearman rho")
    axes[1].set_title("Single-Feature Spearman rho (Cryo-FIB)")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _extract_dataset_features(
    dataset_name: str,
    args: argparse.Namespace,
    extractor_holder: Dict[str, Optional[DinoV2Extractor]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run consensus + image_morph + DINOv2 extraction across a dataset."""
    t0 = time.perf_counter()
    records = discover_dataset(dataset_name, args.data_root, gt_only=args.gt_only)
    print(f"[{dataset_name}] Discovered {len(records)} samples (gt_only={args.gt_only}).")

    rows: List[Dict[str, Any]] = []
    spatial_records: List[Dict[str, float]] = []
    viz_saved = False
    cache_dir = args.output_dir / "dino_cache" / dataset_name
    ext_cache_dir = (
        args.dino_cache_dir / dataset_name if getattr(args, "dino_cache_dir", None) is not None else None
    )

    for idx, rec in enumerate(records, start=1):
        sample_t0 = time.perf_counter()
        _, preds, gt = load_sample(rec, load_image=False, num_workers=args.num_workers)
        cons = run_consensus_baselines(
            preds, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes, device=args.device
        )

        ref_shape = next(iter(preds.values())).shape
        is_3d = len(ref_shape) == 3

        if is_3d:
            z_indices = select_informative_z_indices(cons.fg_union_mask, n_slices=args.num_3d_slices)
            raw_for_morph = load_sampled_slices(rec.image_path, z_indices)
            preds_for_dino = {k: v[z_indices] for k, v in preds.items()}
            slice_h, slice_w = ref_shape[1], ref_shape[2]
        else:
            z_indices = None
            raw_for_morph = load_mid_slice(rec.image_path)
            preds_for_dino = preds
            slice_h, slice_w = ref_shape[0], ref_shape[1]

        morph_feats = compute_image_morph_features(
            raw_slices=raw_for_morph,
            preds_dict=preds,
            is_multiclass=rec.is_multiclass,
            num_classes=rec.num_classes,
            z_indices=z_indices,
            fg_union_mask=cons.fg_union_mask,
            device=args.device,
            num_workers=args.num_workers,
        )

        dino_res = None
        if not args.skip_dino:
            cache_path = cache_dir / f"{rec.sample_id}.npz"
            patch_feats: Optional[np.ndarray] = None

            if args.use_dino_cache:
                candidate_caches = []
                if ext_cache_dir is not None:
                    candidate_caches.append(ext_cache_dir / f"{rec.sample_id}.npz")
                candidate_caches.append(cache_path)
                for cp in candidate_caches:
                    if cp.is_file():
                        cached_feats, cached_z = load_dino_cache(cp)
                        if z_indices is None or (
                            cached_z is not None and np.array_equal(cached_z, z_indices)
                        ):
                            patch_feats = cached_feats
                            break

            if patch_feats is None:
                if extractor_holder["extractor"] is None:
                    print(
                        f"  Initializing DinoV2Extractor(model={args.dino_model}, "
                        f"device={args.device}, backend={args.dino_backend})..."
                    )
                    extractor_holder["extractor"] = DinoV2Extractor(
                        model_name=args.dino_model,
                        device=args.device,
                        backend=args.dino_backend,
                        local_weights=args.dino_local_weights,
                    )
                    print(
                        f"  Loaded {extractor_holder['extractor'].backend_used} on "
                        f"{extractor_holder['extractor'].device}."
                    )
                ext = extractor_holder["extractor"]
                if is_3d:
                    triplets = load_25d_slice_triplets(rec.image_path, z_indices)  # type: ignore[arg-type]
                    patch_feats = ext.extract_25d_slices(
                        triplets, target_size=args.dino_3d_size, batch_size=args.dino_batch_size
                    )
                else:
                    patch_feats = ext.extract_2d(raw_for_morph, long_side=args.dino_long_side)

                if args.use_dino_cache:
                    save_dino_cache(cache_path, patch_feats, z_indices=z_indices)

            dino_res = score_candidates_from_patch_features(
                patch_feats=patch_feats,
                preds_slices=preds_for_dino,
                is_multiclass=rec.is_multiclass,
                num_classes=rec.num_classes,
                device=args.device,
            )

        gt_scores = (
            compute_gt_scores(preds, gt, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes)
            if gt is not None
            else {}
        )

        for cand in preds.keys():
            row: Dict[str, Any] = {
                "dataset": dataset_name,
                "sample_id": rec.sample_id,
                "batch_id": rec.batch_id or "",
                "candidate": cand,
                "gt_slot": rec.gt_slot or "",
                "source": rec.slot_sources.get(cand, "") if rec.slot_sources else "",
                "gt_dice": gt_scores.get(cand, float("nan")),
                "mean_fg_entropy": cons.sample_metrics["mean_fg_entropy"],
                "disagreement_score": cons.sample_metrics["disagreement_score"],
                "fg_volume_cv": cons.sample_metrics["fg_volume_cv"],
            }
            for method_name, scores in cons.method_scores.items():
                row[method_name] = scores[cand]
            for feat_name, feat_val in morph_feats[cand].items():
                row[feat_name] = feat_val
            if dino_res is not None:
                for feat_name, feat_val in dino_res.candidate_scores[cand].items():
                    row[feat_name] = feat_val
            rows.append(row)

        if gt is not None:
            if is_3d:
                assert z_indices is not None
                ent_eval = cons.entropy_map[z_indices]
                err_eval = cons.majority_mask[z_indices] != gt[z_indices]
                roi_eval = cons.fg_union_mask[z_indices] | (gt[z_indices] > 0)
                full_roi = cons.fg_union_mask | (gt > 0)
                full_ent = compute_spatial_error_metrics(
                    cons.entropy_map, cons.majority_mask != gt, roi_mask=full_roi
                )
            else:
                ent_eval = cons.entropy_map[None, ...]
                err_eval = (cons.majority_mask != gt)[None, ...]
                roi_eval = (cons.fg_union_mask | (gt > 0))[None, ...]
                full_ent = compute_spatial_error_metrics(
                    cons.entropy_map, cons.majority_mask != gt, roi_mask=cons.fg_union_mask | (gt > 0)
                )

            ent_m = compute_spatial_error_metrics(ent_eval, err_eval, roi_mask=roi_eval)
            sp_row: Dict[str, float] = {
                "full_entropy_auroc": full_ent["auroc"],
                "full_entropy_ap": full_ent["ap"],
                "slice_entropy_auroc": ent_m["auroc"],
                "slice_entropy_ap": ent_m["ap"],
            }
            rca_up: Optional[np.ndarray] = None
            if dino_res is not None:
                rca_up = _upsample_patch_map(dino_res.mean_rca_residual, slice_h, slice_w)
                rca_m = compute_spatial_error_metrics(rca_up, err_eval, roi_mask=roi_eval)
                fused_map = (0.8 * ent_eval + 0.2 * rca_up).astype(np.float32)
                fused_m = compute_spatial_error_metrics(fused_map, err_eval, roi_mask=roi_eval)
                sp_row.update(
                    {
                        "slice_dino_rca_auroc": rca_m["auroc"],
                        "slice_dino_rca_ap": rca_m["ap"],
                        "slice_fused_08_02_auroc": fused_m["auroc"],
                        "slice_fused_08_02_ap": fused_m["ap"],
                    }
                )
            spatial_records.append(sp_row)

            if args.save_plots and not viz_saved:
                mid_idx = len(z_indices) // 2 if z_indices is not None else 0
                raw_viz = raw_for_morph[mid_idx] if is_3d else raw_for_morph
                z_viz = int(z_indices[mid_idx]) if z_indices is not None else 0
                maj_viz = cons.majority_mask[z_viz] if is_3d else cons.majority_mask
                ent_viz = cons.entropy_map[z_viz] if is_3d else cons.entropy_map
                err_viz = (cons.majority_mask[z_viz] != gt[z_viz]) if is_3d else (cons.majority_mask != gt)
                rca_viz = rca_up[mid_idx] if rca_up is not None else None
                _save_phase2_spatial_plot(
                    args.output_dir / "plots" / f"{dataset_name}_phase2_spatial_example.png",
                    title=f"{dataset_name.upper()} {rec.sample_id} | Entropy AUROC={ent_m['auroc']:.3f}",
                    raw_2d=raw_viz,
                    majority_2d=maj_viz,
                    entropy_2d=ent_viz,
                    rca_2d=rca_viz,
                    error_2d=err_viz,
                )
                viz_saved = True

        if dataset_name in ("cryoet", "sct") or idx % 25 == 0 or idx == len(records):
            print(
                f"  [{dataset_name}] {idx}/{len(records)} ({rec.sample_id}) "
                f"in {time.perf_counter() - sample_t0:.2f}s"
            )

        del preds, gt, cons, raw_for_morph, preds_for_dino
        gc.collect()

    df_raw = pd.DataFrame(rows)
    spatial_summary: Dict[str, float] = {}
    if spatial_records:
        sp_df = pd.DataFrame(spatial_records)
        spatial_summary = {col: float(sp_df[col].mean()) for col in sp_df.columns}

    meta = {
        "dataset": dataset_name,
        "num_samples": len(records),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "spatial_error_eval": spatial_summary,
    }
    return df_raw, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 segmentation quality pipeline.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cryoet", "sct", "cryofib"],
        choices=["cryoet", "sct", "cryofib"],
    )
    parser.add_argument("--gt-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "phase2")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dino-model", default="dinov2_vitb14_reg")
    parser.add_argument(
        "--dino-backend", default="auto", choices=["auto", "timm", "torch_hub", "transformers"]
    )
    parser.add_argument("--dino-local-weights", type=Path, default=None)
    parser.add_argument("--dino-long-side", type=int, default=770)
    parser.add_argument("--dino-3d-size", type=int, default=518)
    parser.add_argument("--dino-batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--num-3d-slices", type=int, default=16)
    parser.add_argument("--skip-dino", action="store_true")
    parser.add_argument("--use-dino-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--dino-cache-dir",
        type=Path,
        default=None,
        help="Optional existing DINO cache root to read before extracting (e.g. outputs/phase2/dino_cache).",
    )
    parser.add_argument("--norm-mode", default="zscore", choices=["zscore", "rank"])
    parser.add_argument("--save-plots", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_feature_cols = [col for cols in FEATURE_FAMILIES.values() for col in cols]
    extractor_holder: Dict[str, Optional[DinoV2Extractor]] = {"extractor": None}

    raw_by_ds: Dict[str, pd.DataFrame] = {}
    std_by_ds: Dict[str, pd.DataFrame] = {}
    meta_by_ds: Dict[str, Dict[str, Any]] = {}

    for ds in args.datasets:
        df_raw, meta = _extract_dataset_features(ds, args, extractor_holder)
        raw_by_ds[ds] = df_raw
        meta_by_ds[ds] = meta

        df_raw.to_csv(args.output_dir / f"{ds}_features.csv", index=False)

        df_std = standardize_within_sample(df_raw, all_feature_cols, mode=args.norm_mode)
        df_std = add_family_and_zeroshot_scores(df_std)
        std_by_ds[ds] = df_std

    # Cryo-FIB 7-fold GroupKFold ablation and cross-dataset 4-family transfer weights.
    cryofib_fold_info: Dict[str, Any] = {}
    transfer_weights_4fam: Optional[Tuple[List[str], np.ndarray]] = None

    if "cryofib" in std_by_ds:
        df_fib = std_by_ds["cryofib"]
        has_gt = "gt_dice" in df_fib.columns and not df_fib["gt_dice"].isna().all()
        if has_gt:
            fam_cols = [
                c
                for c in ("fam_consensus", "fam_morph", "fam_image", "fam_dino")
                if c in df_fib.columns and not df_fib[c].isna().all()
            ]
            if len(fam_cols) >= 2 and df_fib["batch_id"].nunique() >= 2:
                oof_4fam, folds_4fam = run_groupkfold_ablation(
                    df_fib,
                    feature_cols=fam_cols,
                    group_col="batch_id",
                    target_col="gt_dice",
                    l2_reg=1.0,
                    non_negative=True,
                )
                df_fib["cv_pairwise_4fam_nonneg"] = oof_4fam

                full_w_4fam = fit_pairwise_ranker(
                    df_fib,
                    feature_cols=fam_cols,
                    target_col="gt_dice",
                    l2_reg=1.0,
                    non_negative=True,
                )
                transfer_weights_4fam = (fam_cols, full_w_4fam)
                cryofib_fold_info["cv_pairwise_4fam_nonneg"] = {
                    "features": fam_cols,
                    "full_weights": {c: float(w) for c, w in zip(fam_cols, full_w_4fam)},
                    "folds": folds_4fam,
                }

            present_all_feats = [
                c for c in all_feature_cols if c in df_fib.columns and not df_fib[c].isna().all()
            ]
            if len(present_all_feats) >= 2 and df_fib["batch_id"].nunique() >= 2:
                oof_all, folds_all = run_groupkfold_ablation(
                    df_fib,
                    feature_cols=present_all_feats,
                    group_col="batch_id",
                    target_col="gt_dice",
                    l2_reg=2.0,
                    non_negative=False,
                )
                df_fib["cv_pairwise_allfeat"] = oof_all
                cryofib_fold_info["cv_pairwise_allfeat"] = {
                    "features": present_all_feats,
                    "folds": folds_all,
                }

    overall_summary: Dict[str, Any] = {}
    for ds in args.datasets:
        df_std = std_by_ds[ds]
        if ds != "cryofib" and transfer_weights_4fam is not None:
            fam_cols, w_vec = transfer_weights_4fam
            x_mat = df_std[fam_cols].fillna(0.0).to_numpy(dtype=np.float64)
            df_std["transfer_cryofib_4fam"] = x_mat @ w_vec

        df_std.to_csv(args.output_dir / f"{ds}_standardized.csv", index=False)

        score_cols: List[str] = []
        for c in (
            all_feature_cols
            + [
                "fam_consensus",
                "fam_morph",
                "fam_image",
                "fam_dino",
                "zs_consensus_morph",
                "zs_no_dino",
                "zs_equal_all",
                "zs_balanced_all",
                "cv_pairwise_4fam_nonneg",
                "cv_pairwise_allfeat",
                "transfer_cryofib_4fam",
            ]
        ):
            if c in df_std.columns and not df_std[c].isna().all():
                score_cols.append(c)

        ranking_eval = evaluate_scoring_columns(df_std, score_cols=score_cols)
        ds_summary = dict(meta_by_ds[ds])
        ds_summary["ranking_eval"] = ranking_eval
        if ds == "cryofib" and cryofib_fold_info:
            ds_summary["groupkfold_ablation"] = cryofib_fold_info
        overall_summary[ds] = ds_summary

        if args.save_plots and ds == "cryofib" and ranking_eval:
            _save_cryofib_comparison_plot(
                args.output_dir / "plots" / "cryofib_phase2_comparison.png", ranking_eval
            )
            _save_feature_ablation_plot(
                args.output_dir / "plots" / "cryofib_feature_ablation.png",
                ranking_eval,
                [c for c in all_feature_cols if c in ranking_eval],
            )

    summary_path = args.output_dir / "overall_summary.json"
    summary_path.write_text(json.dumps(overall_summary, indent=2), encoding="utf-8")

    print("\n=== Phase 2 Ranking Highlights ===")
    highlight_cols = [
        "mean_pairwise_dice",
        "staple_soft_dice",
        "fam_morph",
        "fam_image",
        "fam_dino",
        "zs_no_dino",
        "zs_balanced_all",
        "cv_pairwise_4fam_nonneg",
        "cv_pairwise_allfeat",
        "transfer_cryofib_4fam",
    ]
    for ds in args.datasets:
        print(f"\n--- {ds.upper()} ---")
        reval = overall_summary[ds].get("ranking_eval", {})
        for col in highlight_cols:
            if col in reval:
                m = reval[col]
                print(
                    f"  {col:<24s} | rho={m['mean_spearman_rho']:+.4f} "
                    f"| top1={m['top1_acc']:.4f} | mrr={m['mrr']:.4f} "
                    f"| dice={m['mean_selected_gt_dice']:.4f} (gap={m['mean_dice_gap']:.4f})"
                )
        sp = overall_summary[ds].get("spatial_error_eval", {})
        if sp:
            print(f"  Spatial error: {json.dumps({k: round(v, 4) for k, v in sp.items()})}")


if __name__ == "__main__":
    main()
