#!/usr/bin/env python
"""Evaluate the expert-review outputs: critic error maps (where) and ROI triage (which). CPU, light.

Error map for a candidate m with critic output q (no GT used):
    binary     : |m - q|                     (q = critic foreground probability)
    multiclass : 1 - q[label(m)]             (probability that the pixel's label is wrong)
Scored against the true error (m != GT) with AUROC / AP, inside a GT-free ROI
(3D: the candidate's and critic's foreground dilated by 3 voxels; 2D: whole image).

ROI triage: priority = mean over the ROI's candidates of (1 - critic soft Dice).
Writes outputs/phase4/review_eval.md and outputs/phase4/<ds>_review_queue.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.metrics import compute_spatial_error_metrics  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def error_map(mask: np.ndarray, q_u8: np.ndarray, multiclass: bool) -> np.ndarray:
    q = q_u8.astype(np.float32) / 255.0
    if multiclass:
        return 1.0 - np.take_along_axis(q, mask[None].astype(np.int64), axis=0)[0]
    return np.abs(mask.astype(np.float32) - q)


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
            q = maps[cand]
            if mask.ndim == 3:  # subsample slices to stay light on the login node
                mask, q, g = mask[::z_step], q[:, ::z_step] if rec.is_multiclass else q[::z_step], gt[::z_step]
            else:
                g = gt
            err = error_map(mask, q, rec.is_multiclass)
            roi = None
            if not rec.is_multiclass:
                roi = ndi.binary_dilation((mask > 0) | (q > 127), iterations=3)
            m = compute_spatial_error_metrics(err, (mask != g), roi_mask=roi)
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
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--z-step", type=int, default=4, help="3D slice subsampling for the map evaluation")
    args = ap.parse_args()
    sd = Path(args.scores_dir)

    md = ["# Expert-review outputs", "", "## Critic error maps vs true error (GT samples with saved maps)", "",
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
