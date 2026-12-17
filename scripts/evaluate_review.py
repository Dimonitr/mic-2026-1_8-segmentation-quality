#!/usr/bin/env python
"""Evaluate the expert-review outputs: critic error maps (where) and ROI triage (which). CPU, light.

Error map for a candidate m with critic output q (no GT used):
    binary     : |m - q|                     (q = critic foreground probability)
    multiclass : 1 - q[label(m)]             (probability that the pixel's label is wrong)
Scored against the true error (m != GT) with AUROC / AP, inside a GT-free ROI
(3D: the candidate's and critic's foreground dilated by 3 voxels; 2D: whole image).

ROI triage: priority = mean over the ROI's candidates of (1 - critic soft Dice).
Writes outputs/results/review_eval.md and outputs/results/<ds>_review_queue.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.stability import spatial_error_eval  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def spatial_eval(ds: str, data_root: Path, maps_dir: Path, z_step: int) -> list:
    rows = []
    recs = {r.sample_id: r for r in discover_dataset(ds, data_root, gt_only=True)}
    for f in sorted((maps_dir / ds).glob("*.npz")):
        rec = recs.get(f.stem)
        if rec is None:  # unlabeled sample: maps are for figures only
            continue
        _, preds, gt = load_sample(rec)
        maps = np.load(f)
        for cand, mask in preds.items():
            q = maps[cand].astype(np.float32) / 255.0
            m = spatial_error_eval(mask, q, gt, rec.is_multiclass, z_step=z_step)
            rows.append({"dataset": ds, "sample_id": rec.sample_id, "candidate": cand,
                         "source": (rec.slot_sources or {}).get(cand, ""), **m})
        del preds, gt, maps
    return rows


def triage(ds: str, scores_dir: Path) -> tuple:
    """ROI priority = mean estimated error (1 - critic soft Dice) over the ROI's candidates.

    Each candidate's estimate is computed independently (no mask-to-mask comparison); averaging them
    asks "how much of this ROI's segmentation output is likely wrong?".
    """
    df = pd.read_csv(scores_dir / f"{ds}_final_scores.csv", dtype={"candidate": str})
    df["est_err"] = 1.0 - df["crit_soft_dice"]
    score = df["final_oof"].where(df["gt_dice"].notna(), df["final_score"])
    sel = df.loc[score.groupby(df["sample_id"]).idxmax()].set_index("sample_id")
    roi = df.groupby("sample_id").agg(priority=("est_err", "mean"), true_err=("gt_dice", lambda v: (1 - v).mean()))
    roi["selected_file"] = sel["file"]
    roi["selected_est_dice"] = sel["crit_soft_dice"]
    queue = roi.sort_values("priority", ascending=False).reset_index()
    queue.insert(0, "review_rank", np.arange(1, len(queue) + 1))
    queue["mean_true_dice"] = 1 - queue.pop("true_err")
    queue.to_csv(scores_dir / f"{ds}_review_queue.csv", index=False)
    gt = roi[roi["true_err"].notna()]
    stats = {"n_roi": len(roi), "n_gt": len(gt)}
    if len(gt) > 10:
        k = max(1, int(round(0.2 * len(gt))))
        stats["spearman_priority_vs_true_error"] = float(spearmanr(gt["priority"], gt["true_err"]).statistic)
        stats["error_captured_top20pct"] = float(gt.nlargest(k, "priority")["true_err"].sum() / gt["true_err"].sum())
        stats["oracle_top20pct"] = float(gt.nlargest(k, "true_err")["true_err"].sum() / gt["true_err"].sum())
    c = df[df["gt_dice"].notna()]
    stats["pearson_critic_vs_true_dice"] = float(np.corrcoef(c["crit_soft_dice"], c["gt_dice"])[0, 1])
    return stats, queue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "results"))
    ap.add_argument("--z-step", type=int, default=4, help="3D slice subsampling for the map evaluation")
    ap.add_argument("--saved-maps", action="store_true",
                    help="evaluate the individually saved critic maps instead of summarising stability/<ds>_spatial_eval.csv")
    args = ap.parse_args()
    sd = Path(args.scores_dir)

    ap_saved = args.saved_maps
    md = ["# Expert-review outputs", ""]
    if ap_saved:  # per saved map (few samples; loads large npz files)
        md += ["## Critic error maps vs true error (GT samples with saved maps)", "",
               "| dataset | sample | candidate | AUROC | AP | error prevalence |", "|---|---|---|---:|---:|---:|"]
        spatial = []
        for ds in args.datasets:
            rows = spatial_eval(ds, Path(args.data_root), sd / "critic_maps", args.z_step)
            spatial += rows
            for r in rows:
                md.append(f"| {ds} | {r['sample_id']} | {r['candidate']} {r['source']} | {r['auroc']:.3f} | "
                          f"{r['ap']:.3f} | {r['error_rate']:.4f} |")
        sp = pd.DataFrame(spatial)
        if len(sp):
            sp.to_csv(sd / "error_map_eval.csv", index=False)
            md += ["", "Mean per dataset: " + ", ".join(
                f"{d} AUROC {g['auroc'].mean():.3f} / AP {g['ap'].mean():.3f}" for d, g in sp.groupby("dataset")), ""]
    else:  # every GT candidate, from scripts/assess_stability.py
        md += ["## Critic error maps vs true error (every GT candidate with any error; out-of-fold critics)", "",
               "| dataset | candidates | AUROC mean (median) | AP mean (median) | error prevalence |",
               "|---|---:|---:|---:|---:|"]
        for ds in args.datasets:
            f = sd / "stability" / f"{ds}_spatial_eval.csv"
            if f.exists():
                g = pd.read_csv(f).dropna(subset=["auroc"])
                md.append(f"| {ds} | {len(g)} | {g['auroc'].mean():.3f} ({g['auroc'].median():.3f}) | "
                          f"{g['ap'].mean():.3f} ({g['ap'].median():.3f}) | {g['error_rate'].mean():.4f} |")
        md.append("")
    md += ["## ROI triage (priority = mean estimated error of the ROI's candidates)", ""]
    for ds in args.datasets:
        stats, queue = triage(ds, sd)
        md += [f"### {ds}", "", "```", *[f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in stats.items()],
               "```", "", "Top of the review queue:", "", "| rank | ROI | priority | mean true Dice of candidates (if GT) |", "|---:|---|---:|---:|"]
        for r in queue.head(5).itertuples():
            md.append(f"| {r.review_rank} | {r.sample_id} | {r.priority:.3f} | "
                      f"{'' if pd.isna(r.mean_true_dice) else f'{r.mean_true_dice:.3f}'} |")
        md.append("")
    (sd / "review_eval.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
