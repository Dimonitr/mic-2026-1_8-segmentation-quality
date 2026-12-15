"""Run Phase 1 consensus-only baselines and evaluation across Challenge 1.8 datasets."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segqual.consensus import run_consensus_baselines
from segqual.data_loader import discover_dataset, load_mid_slice, load_sample
from segqual.metrics import (
    compute_gt_scores,
    compute_ranking_metrics,
    compute_spatial_error_metrics,
)

METHODS = ("mean_pairwise_dice", "loo_majority_dice", "staple_soft_dice")


def _extract_2d_viz(arr: np.ndarray) -> np.ndarray:
    """Return a 2D view/slice (middle Z-slice for 3D volumes)."""
    if arr.ndim == 3:
        return np.asarray(arr[arr.shape[0] // 2])
    return np.asarray(arr)


def _save_uncertainty_plot(
    out_path: Path,
    title: str,
    raw_2d: np.ndarray,
    majority_2d: np.ndarray,
    entropy_2d: np.ndarray,
    error_2d: np.ndarray,
) -> None:
    """Save 4-panel figure: raw image, majority mask, spatial entropy map, true error mask."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5), constrained_layout=True)

    lo, hi = np.percentile(raw_2d, [1.0, 99.0]) if raw_2d.size > 0 else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    axes[0].imshow(np.clip(raw_2d, lo, hi), cmap="gray")
    axes[0].set_title("Raw Image / Mid-Slice")

    axes[1].imshow(majority_2d, cmap="tab10", vmin=0, vmax=max(4, int(majority_2d.max())))
    axes[1].set_title("Majority-Vote Mask")

    im2 = axes[2].imshow(entropy_2d, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2].set_title("Consensus Entropy (0..1)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(error_2d.astype(np.uint8), cmap="Reds", vmin=0, vmax=1)
    axes[3].set_title("True Error (Majority != GT)")

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_review_prioritization_plot(out_path: Path, df_cryofib: pd.DataFrame) -> Dict[str, float]:
    """Plot cumulative error capture curve for CryoFIB expert-review prioritization."""
    sub = df_cryofib.drop_duplicates(subset=["sample_id"]).copy()
    sub["mean_model_error"] = 1.0 - sub["mean_model_dice"]
    total_err = float(sub["mean_model_error"].sum())
    n = len(sub)
    fracs = np.arange(1, n + 1, dtype=np.float64) / float(n)

    def _capture_curve(score_col: str, ascending: bool = False) -> np.ndarray:
        ordered = sub.sort_values(score_col, ascending=ascending, kind="mergesort")
        return np.cumsum(ordered["mean_model_error"].to_numpy()) / max(total_err, 1e-12)

    c_oracle = _capture_curve("mean_model_error", ascending=False)
    c_entropy = _capture_curve("mean_fg_entropy", ascending=False)
    c_disagree = _capture_curve("disagreement_score", ascending=False)
    c_cv = _capture_curve("fg_volume_cv", ascending=False)

    idx_20 = max(0, int(np.ceil(0.20 * n)) - 1)
    idx_10 = max(0, int(np.ceil(0.10 * n)) - 1)
    stats = {
        "capture_at_10pct_entropy": float(c_entropy[idx_10]),
        "capture_at_20pct_entropy": float(c_entropy[idx_20]),
        "capture_at_20pct_disagreement": float(c_disagree[idx_20]),
        "capture_at_20pct_oracle": float(c_oracle[idx_20]),
        "spearman_entropy_vs_model_error": float(
            spearmanr(sub["mean_fg_entropy"], sub["mean_model_error"]).statistic
        ),
        "spearman_disagreement_vs_model_error": float(
            spearmanr(sub["disagreement_score"], sub["mean_model_error"]).statistic
        ),
    }

    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", label="Random Review")
    ax.plot(fracs, c_oracle, color="gray", linestyle=":", linewidth=2, label="Oracle (Upper Bound)")
    ax.plot(
        fracs,
        c_entropy,
        linewidth=2,
        label=f"Mean FG Entropy (Top 20% = {stats['capture_at_20pct_entropy']*100:.1f}% err)",
    )
    ax.plot(
        fracs,
        c_disagree,
        linewidth=2,
        label=f"Disagreement 1-Dice (Top 20% = {stats['capture_at_20pct_disagreement']*100:.1f}% err)",
    )
    ax.plot(fracs, c_cv, linewidth=1.5, alpha=0.8, label="FG Volume CV")
    ax.axvline(0.20, color="silver", linestyle="-.", linewidth=1)
    ax.set_xlabel("Fraction of Images Reviewed (Highest Uncertainty First)")
    ax.set_ylabel("Cumulative Fraction of Total Model Error Captured")
    ax.set_title("Cryo-FIB Expert Review Prioritization (n=169)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return stats


def evaluate_dataset(
    dataset_name: str,
    data_root: Path,
    output_dir: Path,
    gt_only: bool,
    save_plots: bool,
) -> Dict[str, Any]:
    """Run Phase 1 baselines and evaluation on one dataset."""
    t0 = time.perf_counter()
    records = discover_dataset(dataset_name, data_root, gt_only=gt_only)
    print(f"[{dataset_name}] Discovered {len(records)} samples (gt_only={gt_only}).")

    ranking_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []

    best_viz: Dict[str, Any] = {}
    fail_viz: Dict[str, Any] = {}

    for idx, rec in enumerate(records, start=1):
        sample_t0 = time.perf_counter()
        _, preds, gt = load_sample(rec, load_image=False)
        res = run_consensus_baselines(
            preds, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes
        )

        gt_scores = (
            compute_gt_scores(preds, gt, is_multiclass=rec.is_multiclass, num_classes=rec.num_classes)
            if gt is not None
            else {}
        )

        # Candidate-level ranking table.
        for cand in preds.keys():
            row: Dict[str, Any] = {
                "dataset": dataset_name,
                "sample_id": rec.sample_id,
                "batch_id": rec.batch_id or "",
                "candidate": cand,
                "source": rec.slot_sources.get(cand, "") if rec.slot_sources else "",
                "gt_dice": gt_scores.get(cand, float("nan")),
            }
            for method in METHODS:
                row[method] = res.method_scores[method][cand]
            ranking_rows.append(row)

        if gt is not None:
            roi_mask = res.fg_union_mask | (gt > 0)
            maj_err_mask = res.majority_mask != gt
            maj_spatial = compute_spatial_error_metrics(
                res.entropy_map, maj_err_mask, roi_mask=roi_mask
            )

            mean_model_dice = float("nan")
            if rec.slot_sources:
                model_dices = [
                    gt_scores[s] for s, src in rec.slot_sources.items() if src != "proofread"
                ]
                mean_model_dice = float(np.mean(model_dices))

            for method in METHODS:
                pred_scores = res.method_scores[method]
                rmet = compute_ranking_metrics(pred_scores, gt_scores, gt_slot=rec.gt_slot)
                sel_key = str(rmet["selected_key"])
                sel_err_mask = preds[sel_key] != gt
                sel_spatial = compute_spatial_error_metrics(
                    res.entropy_map, sel_err_mask, roi_mask=roi_mask
                )

                eval_rows.append(
                    {
                        "dataset": dataset_name,
                        "sample_id": rec.sample_id,
                        "batch_id": rec.batch_id or "",
                        "method": method,
                        "spearman_rho": rmet["spearman_rho"],
                        "kendall_tau": rmet["kendall_tau"],
                        "top1_hit": rmet["top1_hit"],
                        "mrr": rmet["mrr"],
                        "target_rank": rmet["target_rank"],
                        "selected_key": sel_key,
                        "selected_gt_score": rmet["selected_gt_score"],
                        "oracle_gt_score": rmet["oracle_gt_score"],
                        "mean_gt_score": rmet["mean_gt_score"],
                        "dice_gap": rmet["dice_gap"],
                        "mean_model_dice": mean_model_dice,
                        "selected_err_auroc": sel_spatial["auroc"],
                        "selected_err_ap": sel_spatial["ap"],
                        "majority_err_auroc": maj_spatial["auroc"],
                        "majority_err_ap": maj_spatial["ap"],
                        "mean_fg_entropy": res.sample_metrics["mean_fg_entropy"],
                        "disagreement_score": res.sample_metrics["disagreement_score"],
                        "fg_volume_cv": res.sample_metrics["fg_volume_cv"],
                    }
                )

                if save_plots and method == "staple_soft_dice":
                    if not best_viz:
                        best_viz = {
                            "record": rec,
                            "majority_2d": _extract_2d_viz(res.majority_mask).copy(),
                            "entropy_2d": _extract_2d_viz(res.entropy_map).copy(),
                            "error_2d": _extract_2d_viz(maj_err_mask).copy(),
                            "auroc": maj_spatial["auroc"],
                            "top1_hit": rmet["top1_hit"],
                            "target_rank": int(rmet["target_rank"]),
                        }
                    if rmet["top1_hit"] == 0.0 and (
                        not fail_viz or rmet["target_rank"] > fail_viz["target_rank"]
                    ):
                        fail_viz = {
                            "record": rec,
                            "majority_2d": _extract_2d_viz(res.majority_mask).copy(),
                            "entropy_2d": _extract_2d_viz(res.entropy_map).copy(),
                            "error_2d": _extract_2d_viz(maj_err_mask).copy(),
                            "auroc": maj_spatial["auroc"],
                            "top1_hit": rmet["top1_hit"],
                            "target_rank": int(rmet["target_rank"]),
                        }

        if dataset_name in ("cryoet", "sct") or idx % 50 == 0 or idx == len(records):
            print(
                f"  [{dataset_name}] {idx}/{len(records)} ({rec.sample_id}) "
                f"done in {time.perf_counter() - sample_t0:.2f}s"
            )

        del preds, gt, res
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    df_rank = pd.DataFrame(ranking_rows)
    df_rank.to_csv(output_dir / f"{dataset_name}_rankings.csv", index=False)

    summary: Dict[str, Any] = {
        "dataset": dataset_name,
        "num_samples": len(records),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "methods": {},
    }

    if eval_rows:
        df_eval = pd.DataFrame(eval_rows)
        df_eval.to_csv(output_dir / f"{dataset_name}_per_sample_eval.csv", index=False)

        for method in METHODS:
            m_df = df_eval[df_eval["method"] == method]
            m_sum: Dict[str, Any] = {
                "mean_spearman_rho": float(m_df["spearman_rho"].mean()),
                "mean_kendall_tau": float(m_df["kendall_tau"].mean()),
                "top1_acc": float(m_df["top1_hit"].mean()),
                "mrr": float(m_df["mrr"].mean()),
                "mean_selected_gt_dice": float(m_df["selected_gt_score"].mean()),
                "mean_oracle_gt_dice": float(m_df["oracle_gt_score"].mean()),
                "mean_random_gt_dice": float(m_df["mean_gt_score"].mean()),
                "mean_dice_gap": float(m_df["dice_gap"].mean()),
                "mean_selected_err_auroc": float(m_df["selected_err_auroc"].mean()),
                "mean_selected_err_ap": float(m_df["selected_err_ap"].mean()),
                "mean_majority_err_auroc": float(m_df["majority_err_auroc"].mean()),
                "mean_majority_err_ap": float(m_df["majority_err_ap"].mean()),
            }
            if dataset_name == "cryofib":
                rank_counts = m_df["target_rank"].astype(int).value_counts().sort_index().to_dict()
                m_sum["proofread_rank_counts"] = {str(k): int(v) for k, v in rank_counts.items()}
            summary["methods"][method] = m_sum

        if dataset_name == "cryofib":
            by_src = df_rank.groupby("source")["gt_dice"].mean().to_dict()
            summary["mean_gt_dice_by_source"] = {str(k): float(v) for k, v in by_src.items()}
            if save_plots:
                prio_stats = _save_review_prioritization_plot(
                    output_dir / "plots" / "cryofib_review_prioritization.png", df_eval
                )
            else:
                sub = df_eval.drop_duplicates(subset=["sample_id"]).copy()
                sub["mean_model_error"] = 1.0 - sub["mean_model_dice"]
                total_err = float(sub["mean_model_error"].sum())
                idx_20 = max(0, int(np.ceil(0.20 * len(sub))) - 1)
                c_ent = np.cumsum(
                    sub.sort_values("mean_fg_entropy", ascending=False)["mean_model_error"].to_numpy()
                ) / max(total_err, 1e-12)
                prio_stats = {"capture_at_20pct_entropy": float(c_ent[idx_20])}
            summary["review_prioritization"] = prio_stats

    if save_plots and best_viz:
        rec = best_viz["record"]
        _save_uncertainty_plot(
            output_dir / "plots" / f"{dataset_name}_uncertainty_example.png",
            title=f"{dataset_name.upper()} {rec.sample_id} | Majority Err AUROC={best_viz['auroc']:.3f}",
            raw_2d=load_mid_slice(rec.image_path),
            majority_2d=best_viz["majority_2d"],
            entropy_2d=best_viz["entropy_2d"],
            error_2d=best_viz["error_2d"],
        )
    if save_plots and fail_viz and fail_viz["record"].sample_id != best_viz.get("record", None).sample_id:
        rec = fail_viz["record"]
        _save_uncertainty_plot(
            output_dir / "plots" / f"{dataset_name}_failure_example.png",
            title=(
                f"{dataset_name.upper()} {rec.sample_id} (STAPLE target rank=#{fail_viz['target_rank']}) | "
                f"Majority Err AUROC={fail_viz['auroc']:.3f}"
            ),
            raw_2d=load_mid_slice(rec.image_path),
            majority_2d=fail_viz["majority_2d"],
            entropy_2d=fail_viz["entropy_2d"],
            error_2d=fail_viz["error_2d"],
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 consensus baselines for Challenge 1.8.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"c:\Users\dimon\Downloads\MIC Hackathon 2026\1.8 Datasets"),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cryoet", "sct", "cryofib"],
        choices=["cryoet", "sct", "cryofib"],
    )
    parser.add_argument(
        "--gt-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "phase1",
    )
    parser.add_argument(
        "--save-plots",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    overall: Dict[str, Any] = {}
    for ds in args.datasets:
        overall[ds] = evaluate_dataset(
            dataset_name=ds,
            data_root=args.data_root,
            output_dir=args.output_dir,
            gt_only=args.gt_only,
            save_plots=args.save_plots,
        )

    summary_path = args.output_dir / "overall_summary.json"
    summary_path.write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print("\n=== Phase 1 Summary ===")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
