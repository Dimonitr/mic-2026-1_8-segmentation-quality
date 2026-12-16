"""Run Phase 3 full-dataset inference, rankings, uncertainty maps, review queues, and visual inspection."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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
    save_npz_fast,
    score_candidates_from_patch_features,
)
from segqual.fusion import (
    FEATURE_FAMILIES,
    add_family_and_zeroshot_scores,
    build_review_queue,
    evaluate_scoring_columns,
    standardize_within_sample,
)
from segqual.image_morph import compute_image_morph_features
from segqual.metrics import compute_gt_scores, compute_spatial_error_metrics
from visualize_uncertainty import run_visual_inspection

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
            fixed = np.zeros((target_h, target_w), dtype=np.float32)
            hh = min(target_h, zoomed.shape[0])
            ww = min(target_w, zoomed.shape[1])
            fixed[:hh, :ww] = zoomed[:hh, :ww]
            zoomed = fixed
        out[s_i] = np.clip(zoomed, 0.0, 1.0)
    return out


def _save_review_queue_plot(
    out_path: Path,
    dataset_name: str,
    queue_df: pd.DataFrame,
    df_std: pd.DataFrame,
) -> Dict[str, float]:
    """Plot ranked expert-review queue with tier cutoffs (and error capture on Cryo-FIB)."""
    n = len(queue_df)
    if n == 0:
        return {}

    ranks = queue_df["priority_rank"].to_numpy()
    disagree = queue_df["disagreement_score"].to_numpy()
    high_cut = int(np.sum(queue_df["priority_tier"] == "HIGH"))
    med_cut = int(np.sum(queue_df["priority_tier"].isin(["HIGH", "MEDIUM"])))

    has_cryofib_models = (
        dataset_name == "cryofib"
        and "source" in df_std.columns
        and "gt_dice" in df_std.columns
        and not df_std["gt_dice"].isna().all()
    )

    stats: Dict[str, float] = {
        "n_samples": float(n),
        "n_high_tier": float(high_cut),
        "n_medium_tier": float(med_cut - high_cut),
        "n_low_tier": float(n - med_cut),
        "mean_disagreement_high": float(
            queue_df.loc[queue_df["priority_tier"] == "HIGH", "disagreement_score"].mean()
        ),
        "mean_disagreement_low": float(
            queue_df.loc[queue_df["priority_tier"] == "LOW", "disagreement_score"].mean()
        ),
    }

    n_panels = 2 if has_cryofib_models else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(7.0 * n_panels, 4.8), constrained_layout=True)
    ax0 = axes[0] if n_panels == 2 else axes

    colors = queue_df["priority_tier"].map(
        {"HIGH": "#e53e3e", "MEDIUM": "#dd6b20", "LOW": "#3182ce"}
    )
    ax0.bar(ranks, disagree, color=colors, width=0.85, alpha=0.88)
    ax0.axvline(high_cut + 0.5, color="#e53e3e", linestyle="--", linewidth=1.2, label="Top 20% (HIGH)")
    ax0.axvline(med_cut + 0.5, color="#dd6b20", linestyle=":", linewidth=1.2, label="Top 50% (MEDIUM)")
    ax0.set_xlabel("Expert Review Priority Rank (1 = Review First)")
    ax0.set_ylabel("Ensemble Disagreement (1 - Pairwise Dice)")
    ax0.set_title(f"{dataset_name.upper()} Expert Review Queue (n={n})")
    ax0.legend(loc="upper right", fontsize=8.5)
    ax0.grid(axis="y", alpha=0.3)

    if has_cryofib_models:
        ax1 = axes[1]
        model_df = df_std[df_std["source"].isin(["model_1", "model_2", "model_3"])]
        err_by_sid = (1.0 - model_df.groupby("sample_id")["gt_dice"].mean()).to_dict()
        ordered_errs = np.array(
            [err_by_sid.get(sid, 0.0) for sid in queue_df["sample_id"]], dtype=np.float64
        )
        total_err = max(float(np.sum(ordered_errs)), 1e-12)
        c_queue = np.cumsum(ordered_errs) / total_err
        c_oracle = np.cumsum(np.sort(ordered_errs)[::-1]) / total_err
        fracs = np.arange(1, n + 1, dtype=np.float64) / float(n)
        idx_20 = max(0, int(np.ceil(0.20 * n)) - 1)
        idx_10 = max(0, int(np.ceil(0.10 * n)) - 1)

        stats["capture_at_10pct_queue"] = float(c_queue[idx_10])
        stats["capture_at_20pct_queue"] = float(c_queue[idx_20])
        stats["capture_at_20pct_oracle"] = float(c_oracle[idx_20])
        stats["spearman_priority_vs_model_error"] = float(
            spearmanr(queue_df["review_priority_score"], ordered_errs).statistic
        )

        ax1.plot([0.0, 1.0], [0.0, 1.0], "k--", label="Random Review")
        ax1.plot(fracs, c_oracle, color="gray", linestyle=":", linewidth=2.0, label="Oracle Bound")
        ax1.plot(
            fracs,
            c_queue,
            color="#e53e3e",
            linewidth=2.2,
            label=f"Phase 3 Priority Queue (Top 20% = {stats['capture_at_20pct_queue']*100:.1f}%)",
        )
        ax1.axvline(0.20, color="silver", linestyle="-.", linewidth=1.0)
        ax1.set_xlabel("Fraction of Dataset Reviewed")
        ax1.set_ylabel("Cumulative Model Error Captured")
        ax1.set_title("Cryo-FIB Review Error Capture")
        ax1.legend(loc="lower right", fontsize=8.5)
        ax1.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return stats


def _default_chunk_size(dataset_name: str, override: int) -> int:
    if override > 0:
        return override
    if dataset_name == "sct":
        return 4
    if dataset_name == "cryoet":
        return 8
    return 32


def _ensure_extractor(
    extractor_holder: Dict[str, Optional[DinoV2Extractor]], args: argparse.Namespace
) -> DinoV2Extractor:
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
    return extractor_holder["extractor"]


def _process_dataset_phase3(
    dataset_name: str,
    args: argparse.Namespace,
    extractor_holder: Dict[str, Optional[DinoV2Extractor]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full-dataset Phase 3 inference and export rankings, maps, and review queue."""
    t0 = time.perf_counter()
    records = discover_dataset(dataset_name, args.data_root, gt_only=False)
    print(f"[Phase3:{dataset_name}] Discovered {len(records)} total samples.")

    std_csv = args.output_dir / f"{dataset_name}_standardized.csv"
    rank_csv = args.output_dir / f"{dataset_name}_final_rankings.csv"
    queue_csv = args.output_dir / f"{dataset_name}_review_queue.csv"
    if args.resume and std_csv.is_file() and rank_csv.is_file() and queue_csv.is_file():
        print(f"[Phase3:{dataset_name}] --resume: reusing completed CSV outputs in {args.output_dir}.")
        df_std = pd.read_csv(std_csv)
        df_final = pd.read_csv(rank_csv)
        queue_df = pd.read_csv(queue_csv)
        queue_stats: Dict[str, float] = {}
        q_plot = args.output_dir / "plots" / f"{dataset_name}_review_queue.png"
        if args.save_plots and not queue_df.empty:
            queue_stats = _save_review_queue_plot(
                q_plot, dataset_name=dataset_name, queue_df=queue_df, df_std=df_std
            )
        gt_eval_cols = [
            c
            for c in (
                "mean_pairwise_dice",
                "staple_soft_dice",
                "fam_morph",
                "fam_image",
                "fam_dino",
                "zs_no_dino",
                "zs_equal_all",
                "zs_balanced_all",
                "final_score",
            )
            if c in df_std.columns and not df_std[c].isna().all()
        ]
        gt_eval = evaluate_scoring_columns(df_std, score_cols=gt_eval_cols)
        prev_spatial: Dict[str, float] = {}
        prev_sum = args.output_dir / "phase3_summary.json"
        if prev_sum.is_file():
            try:
                prev_data = json.loads(prev_sum.read_text(encoding="utf-8"))
                prev_spatial = (
                    prev_data.get("datasets", {})
                    .get(dataset_name, {})
                    .get("spatial_error_eval", {})
                )
            except Exception:
                prev_spatial = {}
        summary = {
            "dataset": dataset_name,
            "num_total_samples": len(records),
            "num_gt_samples": int(sum(1 for r in records if r.gt_path is not None)),
            "elapsed_sec": 0.0,
            "spatial_error_eval": prev_spatial,
            "gt_ranking_eval": gt_eval,
            "review_queue_stats": queue_stats,
            "top5_review_samples": queue_df.head(5)[
                ["priority_rank", "sample_id", "priority_tier", "disagreement_score", "top1_candidate"]
            ].to_dict(orient="records")
            if not queue_df.empty
            else [],
        }
        return df_std, df_final, queue_df, summary

    rows: List[Dict[str, Any]] = []
    spatial_records: List[Dict[str, float]] = []

    write_cache_dir = args.output_dir / "dino_cache" / dataset_name
    read_cache_dir = args.dino_cache_dir / dataset_name if args.dino_cache_dir is not None else None
    unc_map_dir = args.output_dir / "uncertainty_maps" / dataset_name

    chunk_size = _default_chunk_size(dataset_name, args.sample_chunk_size)
    io_workers = min(4, max(1, args.num_workers))

    with ThreadPoolExecutor(max_workers=io_workers) as io_pool:
        for chunk_start in range(0, len(records), chunk_size):
            chunk_recs = records[chunk_start : chunk_start + chunk_size]
            chunk_items: List[Dict[str, Any]] = []
            uncached_indices: List[int] = []
            write_futures: List[Future[Any]] = []

            # Stage A: Parallel TIFF load + GPU consensus + cache lookup / slice prep.
            for local_i, rec in enumerate(chunk_recs):
                item_t0 = time.perf_counter()
                _, preds, gt = load_sample(rec, load_image=False, num_workers=args.num_workers)
                cons = run_consensus_baselines(
                    preds,
                    is_multiclass=rec.is_multiclass,
                    num_classes=rec.num_classes,
                    device=args.device,
                )

                ref_shape = next(iter(preds.values())).shape
                is_3d = len(ref_shape) == 3

                if is_3d:
                    z_indices = select_informative_z_indices(
                        cons.fg_union_mask, n_slices=args.num_3d_slices
                    )
                    raw_for_morph = load_sampled_slices(rec.image_path, z_indices)
                    preds_for_dino = {k: v[z_indices] for k, v in preds.items()}
                    slice_h, slice_w = ref_shape[1], ref_shape[2]
                else:
                    z_indices = None
                    raw_for_morph = load_mid_slice(rec.image_path)
                    preds_for_dino = preds
                    slice_h, slice_w = ref_shape[0], ref_shape[1]

                patch_feats: Optional[np.ndarray] = None
                triplets: Optional[np.ndarray] = None
                if not args.skip_dino:
                    candidate_caches: List[Path] = []
                    if read_cache_dir is not None:
                        candidate_caches.append(read_cache_dir / f"{rec.sample_id}.npz")
                    candidate_caches.append(write_cache_dir / f"{rec.sample_id}.npz")

                    for cp in candidate_caches:
                        if cp.is_file():
                            cached_feats, cached_z = load_dino_cache(cp)
                            if z_indices is None or (
                                cached_z is not None and np.array_equal(cached_z, z_indices)
                            ):
                                patch_feats = cached_feats
                                break

                    if patch_feats is None:
                        if is_3d:
                            triplets = load_25d_slice_triplets(rec.image_path, z_indices)  # type: ignore[arg-type]
                        uncached_indices.append(local_i)

                chunk_items.append(
                    {
                        "rec": rec,
                        "t0": item_t0,
                        "preds": preds,
                        "gt": gt,
                        "cons": cons,
                        "is_3d": is_3d,
                        "z_indices": z_indices,
                        "raw_for_morph": raw_for_morph,
                        "preds_for_dino": preds_for_dino,
                        "slice_h": slice_h,
                        "slice_w": slice_w,
                        "patch_feats": patch_feats,
                        "triplets": triplets,
                    }
                )

            # Stage B: Batched GPU DINOv2 extraction across all uncached items in chunk.
            if uncached_indices:
                ext = _ensure_extractor(extractor_holder, args)
                first_is_3d = chunk_items[uncached_indices[0]]["is_3d"]
                if first_is_3d:
                    vol_triplets = [chunk_items[i]["triplets"] for i in uncached_indices]
                    feats_list = ext.extract_25d_volumes(
                        vol_triplets, target_size=args.dino_3d_size, batch_size=args.dino_batch_size
                    )
                else:
                    imgs_2d = [chunk_items[i]["raw_for_morph"] for i in uncached_indices]
                    feats_list = ext.extract_2d_batch(
                        imgs_2d, long_side=args.dino_long_side, batch_size=args.dino_batch_size
                    )

                for i_pos, pf in zip(uncached_indices, feats_list):
                    it = chunk_items[i_pos]
                    it["patch_feats"] = pf
                    it["triplets"] = None
                    rec_u = it["rec"]
                    write_futures.append(
                        io_pool.submit(
                            save_dino_cache,
                            write_cache_dir / f"{rec_u.sample_id}.npz",
                            pf,
                            it["z_indices"],
                            args.compress_level,
                        )
                    )

            # Stage C: GPU DINO RCA + GPU/threaded morphology + async uncertainty map writes.
            for local_i, it in enumerate(chunk_items):
                global_idx = chunk_start + local_i + 1
                rec = it["rec"]
                preds = it["preds"]
                gt = it["gt"]
                cons = it["cons"]
                is_3d = it["is_3d"]
                z_indices = it["z_indices"]
                raw_for_morph = it["raw_for_morph"]
                preds_for_dino = it["preds_for_dino"]
                slice_h = it["slice_h"]
                slice_w = it["slice_w"]
                patch_feats = it["patch_feats"]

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
                mean_rca_scalar = float("nan")
                if patch_feats is not None:
                    dino_res = score_candidates_from_patch_features(
                        patch_feats=patch_feats,
                        preds_slices=preds_for_dino,
                        is_multiclass=rec.is_multiclass,
                        num_classes=rec.num_classes,
                        device=args.device,
                    )
                    mean_rca_scalar = float(np.mean(dino_res.mean_rca_residual))

                if args.save_uncertainty_maps:
                    payload: Dict[str, np.ndarray] = {
                        "entropy_u8": np.clip(np.round(cons.entropy_map * 255.0), 0, 255).astype(
                            np.uint8
                        ),
                        "majority_mask": cons.majority_mask.astype(np.uint8),
                    }
                    if z_indices is not None:
                        payload["z_indices"] = np.asarray(z_indices, dtype=np.int32)
                    if dino_res is not None:
                        payload["dino_rca_u8"] = np.clip(
                            np.round(dino_res.mean_rca_residual * 255.0), 0, 255
                        ).astype(np.uint8)
                    write_futures.append(
                        io_pool.submit(
                            save_npz_fast,
                            unc_map_dir / f"{rec.sample_id}_uncertainty.npz",
                            payload,
                            args.compress_level,
                        )
                    )

                gt_scores = (
                    compute_gt_scores(
                        preds, gt, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes
                    )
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
                        "mean_rca_residual_score": mean_rca_scalar,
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
                        full_ent = compute_spatial_error_metrics(
                            cons.entropy_map,
                            cons.majority_mask != gt,
                            roi_mask=cons.fg_union_mask | (gt > 0),
                        )
                    else:
                        ent_eval = cons.entropy_map[None, ...]
                        err_eval = (cons.majority_mask != gt)[None, ...]
                        roi_eval = (cons.fg_union_mask | (gt > 0))[None, ...]
                        full_ent = compute_spatial_error_metrics(
                            cons.entropy_map,
                            cons.majority_mask != gt,
                            roi_mask=cons.fg_union_mask | (gt > 0),
                        )

                    ent_m = compute_spatial_error_metrics(ent_eval, err_eval, roi_mask=roi_eval)
                    sp_row: Dict[str, float] = {
                        "full_entropy_auroc": full_ent["auroc"],
                        "full_entropy_ap": full_ent["ap"],
                        "slice_entropy_auroc": ent_m["auroc"],
                        "slice_entropy_ap": ent_m["ap"],
                    }
                    if dino_res is not None:
                        rca_up = _upsample_patch_map(dino_res.mean_rca_residual, slice_h, slice_w)
                        rca_m = compute_spatial_error_metrics(rca_up, err_eval, roi_mask=roi_eval)
                        fused_map = (0.8 * ent_eval + 0.2 * rca_up).astype(np.float32)
                        fused_m = compute_spatial_error_metrics(
                            fused_map, err_eval, roi_mask=roi_eval
                        )
                        sp_row.update(
                            {
                                "slice_dino_rca_auroc": rca_m["auroc"],
                                "slice_dino_rca_ap": rca_m["ap"],
                                "slice_fused_08_02_auroc": fused_m["auroc"],
                                "slice_fused_08_02_ap": fused_m["ap"],
                            }
                        )
                    spatial_records.append(sp_row)

                if dataset_name in ("cryoet", "sct") or global_idx % 25 == 0 or global_idx == len(records):
                    print(
                        f"  [{dataset_name}] {global_idx}/{len(records)} ({rec.sample_id}) "
                        f"in {time.perf_counter() - it['t0']:.2f}s"
                    )

                # Release heavy arrays promptly.
                it.clear()

            for fut in write_futures:
                fut.result()
            chunk_items.clear()
            gc.collect()

    all_feature_cols = [col for cols in FEATURE_FAMILIES.values() for col in cols]
    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(args.output_dir / f"{dataset_name}_features.csv", index=False)

    df_std = standardize_within_sample(df_raw, all_feature_cols, mode="zscore")
    df_std = add_family_and_zeroshot_scores(df_std)
    df_std["final_score"] = np.where(
        df_std["zs_balanced_all"].notna(), df_std["zs_balanced_all"], df_std["zs_no_dino"]
    )
    df_std.to_csv(args.output_dir / f"{dataset_name}_standardized.csv", index=False)

    # Export clean per-sample ranked candidate table.
    ranked_parts: List[pd.DataFrame] = []
    for _, grp in df_std.groupby("sample_id", sort=False):
        g_sorted = grp.sort_values("final_score", ascending=False, kind="mergesort").copy()
        g_sorted["rank"] = np.arange(1, len(g_sorted) + 1, dtype=int)
        g_sorted["is_top1"] = g_sorted["rank"] == 1
        ranked_parts.append(g_sorted)
    df_final = pd.concat(ranked_parts, ignore_index=True) if ranked_parts else df_std.copy()
    rank_cols = [
        c
        for c in (
            "dataset",
            "sample_id",
            "batch_id",
            "rank",
            "is_top1",
            "candidate",
            "final_score",
            "fam_consensus",
            "fam_morph",
            "fam_image",
            "fam_dino",
            "zs_balanced_all",
            "zs_equal_all",
            "zs_no_dino",
            "mean_pairwise_dice",
            "loo_majority_dice",
            "staple_soft_dice",
            "gt_dice",
            "source",
        )
        if c in df_final.columns
    ]
    df_final[rank_cols].to_csv(args.output_dir / f"{dataset_name}_final_rankings.csv", index=False)

    queue_df = build_review_queue(df_std, score_col="final_score")
    queue_df.to_csv(args.output_dir / f"{dataset_name}_review_queue.csv", index=False)

    queue_stats: Dict[str, float] = {}
    if args.save_plots and not queue_df.empty:
        queue_stats = _save_review_queue_plot(
            args.output_dir / "plots" / f"{dataset_name}_review_queue.png",
            dataset_name=dataset_name,
            queue_df=queue_df,
            df_std=df_std,
        )

    gt_eval_cols = [
        c
        for c in (
            "mean_pairwise_dice",
            "staple_soft_dice",
            "fam_morph",
            "fam_image",
            "fam_dino",
            "zs_no_dino",
            "zs_equal_all",
            "zs_balanced_all",
            "final_score",
        )
        if c in df_std.columns and not df_std[c].isna().all()
    ]
    gt_eval = evaluate_scoring_columns(df_std, score_cols=gt_eval_cols)
    spatial_summary = (
        {k: float(v) for k, v in pd.DataFrame(spatial_records).mean().items()}
        if spatial_records
        else {}
    )

    summary = {
        "dataset": dataset_name,
        "num_total_samples": len(records),
        "num_gt_samples": int(sum(1 for r in records if r.gt_path is not None)),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "spatial_error_eval": spatial_summary,
        "gt_ranking_eval": gt_eval,
        "review_queue_stats": queue_stats,
        "top5_review_samples": queue_df.head(5)[
            ["priority_rank", "sample_id", "priority_tier", "disagreement_score", "top1_candidate"]
        ].to_dict(orient="records")
        if not queue_df.empty
        else [],
    }
    return df_std, df_final, queue_df, summary


def _write_phase3_report(out_path: Path, summary: Dict[str, Any]) -> None:
    lines: List[str] = [
        "# Challenge 1.8 — Phase 3 Full-Dataset Deliverables Report",
        "",
        "## Dataset Summary & GT Subset Verification",
        "",
        "| Dataset | Total Samples | GT Samples | Top-1 Acc (`final_score`) | Spearman $\\rho$ | Spatial Ent AUROC | Fused AUROC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds, ds_sum in summary.get("datasets", {}).items():
        gt_eval = ds_sum.get("gt_ranking_eval", {}).get("final_score", {})
        sp = ds_sum.get("spatial_error_eval", {})
        top1 = f"{gt_eval['top1_acc']:.3f}" if "top1_acc" in gt_eval else "—"
        rho = f"{gt_eval['mean_spearman_rho']:.3f}" if "mean_spearman_rho" in gt_eval else "—"
        ent_a = f"{sp['slice_entropy_auroc']:.3f}" if "slice_entropy_auroc" in sp else "—"
        fus_a = f"{sp['slice_fused_08_02_auroc']:.3f}" if "slice_fused_08_02_auroc" in sp else "—"
        lines.append(
            f"| `{ds}` | {ds_sum['num_total_samples']} | {ds_sum['num_gt_samples']} | "
            f"{top1} | {rho} | {ent_a} | {fus_a} |"
        )

    lines.extend(["", "## Top-5 Highest-Priority Review Samples per Dataset", ""])
    for ds, ds_sum in summary.get("datasets", {}).items():
        lines.append(f"### `{ds}`")
        for item in ds_sum.get("top5_review_samples", []):
            lines.append(
                f"- **#{item['priority_rank']} `{item['sample_id']}`** (`{item['priority_tier']}`) "
                f"— disagreement={item['disagreement_score']:.4f}, Top-1=`{item['top1_candidate']}`"
            )
        lines.append("")

    lines.extend(
        [
            "## Deliverable Artifacts",
            "- `<dataset>_final_rankings.csv`: ranked candidate predictions (`rank = 1..K`) for every sample.",
            "- `<dataset>_review_queue.csv`: priority-ordered expert review queue (`HIGH` / `MEDIUM` / `LOW`).",
            "- `uncertainty_maps/<dataset>/<sample_id>_uncertainty.npz`: compressed `entropy_u8`, `majority_mask`, and `dino_rca_u8`.",
            "- `visual_inspection/<dataset>/`: colorscale uncertainty overlays, GT error comparisons, 3D Z-montages, and calibration curves.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full Phase 3 inference and generate all Challenge 1.8 deliverables."
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cryoet", "sct", "cryofib"],
        choices=["cryoet", "sct", "cryofib"],
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "phase3")
    parser.add_argument(
        "--dino-cache-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "phase2" / "dino_cache",
        help="Existing DINO cache root to reuse before running GPU inference.",
    )
    parser.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dino-model", default="dinov2_vitb14_reg")
    parser.add_argument(
        "--dino-backend", default="auto", choices=["auto", "timm", "torch_hub", "transformers"]
    )
    parser.add_argument("--dino-local-weights", type=Path, default=None)
    parser.add_argument("--dino-long-side", type=int, default=770)
    parser.add_argument("--dino-3d-size", type=int, default=518)
    parser.add_argument("--dino-batch-size", type=int, default=128)
    parser.add_argument(
        "--sample-chunk-size",
        type=int,
        default=0,
        help="Samples per GPU batch chunk (0 = auto: 8 CryoET, 4 sCT, 32 CryoFIB).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="CPU threads for parallel TIFF loading and morphology.",
    )
    parser.add_argument("--compress-level", type=int, default=1, choices=[0, 1, 6])
    parser.add_argument("--resume", action="store_true", help="Skip datasets with completed CSVs.")
    parser.add_argument("--num-3d-slices", type=int, default=16)
    parser.add_argument("--skip-dino", action="store_true")
    parser.add_argument("--save-uncertainty-maps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-viz-per-dataset", type=int, default=12)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    extractor_holder: Dict[str, Optional[DinoV2Extractor]] = {"extractor": None}

    ds_summaries: Dict[str, Any] = {}
    for ds in args.datasets:
        _, _, _, ds_sum = _process_dataset_phase3(ds, args, extractor_holder)
        ds_summaries[ds] = ds_sum

    if args.save_plots:
        run_visual_inspection(
            data_root=args.data_root,
            results_dir=args.output_dir,
            output_dir=args.output_dir / "visual_inspection",
            datasets=args.datasets,
            gt_only=False,
            score_col="final_score",
            dino_cache_dir=args.dino_cache_dir,
            max_samples=args.max_viz_per_dataset,
            slice_mode="max_uncertainty",
            save_3d_montage=True,
        )

    full_summary = {
        "datasets": ds_summaries,
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "phase3_summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )
    _write_phase3_report(args.output_dir / "phase3_report.md", full_summary)
    print(f"\nPhase 3 deliverables written to: {args.output_dir}")


if __name__ == "__main__":
    main()
