#!/usr/bin/env python
"""Analyse assess_stability.py outputs on the GT samples (CPU, light). Writes <stability-dir>/stability_eval.md.

Questions:
  A. Does reference stability (agreement under unseen perturbations) predict how accurate the
     reference network really is on an ROI, and how far off the critic's Dice estimates are?
  B. Does the critic's spread over perturbations predict the error of its Dice estimate?
  C. Does averaging the critic over perturbations rank candidates better than the plain critic?
  D. Does adding reference instability to the review priority find errors faster (Cryo-FIB)?
  E. Error maps (critic) vs true errors on every GT candidate: AUROC / AP.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from segqual.ranking import evaluate_scoring_columns  # noqa: E402


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return "n/a"
    return f"Spearman {spearmanr(a[ok], b[ok]).statistic:+.2f}, Pearson {pearsonr(a[ok], b[ok]).statistic:+.2f} (n={ok.sum()})"


def _capture(priority, true_err, frac=0.2):
    k = max(1, int(round(frac * len(priority))))
    order = np.argsort(-priority)[:k]
    return true_err[order].sum() / true_err.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stability-dir", default=str(REPO_ROOT / "outputs" / "results" / "stability"))
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    args = ap.parse_args()
    sd = Path(args.stability_dir)
    md = ["# Augmentation-consistency check (GT samples, out-of-fold models)", ""]

    for ds in args.datasets:
        if not (sd / f"{ds}_stability.csv").exists():
            continue
        roi = pd.read_csv(sd / f"{ds}_stability_roi.csv")
        cand = pd.read_csv(sd / f"{ds}_stability.csv", dtype={"candidate": str})
        roi, cand = roi[roi["ref_true_dice"].notna()], cand[cand["gt_dice"].notna()]
        cand["abs_err"] = (cand["crit_base"] - cand["gt_dice"]).abs()
        per_roi = cand.groupby("sample_id").agg(crit_mae=("abs_err", "mean"), true_err=("gt_dice", lambda v: (1 - v).mean()),
                                                est_err=("crit_base", lambda v: (1 - v).mean()))
        if "crit_aug_mean" in cand:
            per_roi["est_err_aug"] = cand.groupby("sample_id")["crit_aug_mean"].apply(lambda v: (1 - v).mean())
        r = roi.set_index("sample_id").join(per_roi)
        md += [f"## {ds} ({len(r)} GT ROIs, {len(cand)} candidates)", ""]

        md += ["**A. Reference stability vs real reference accuracy / critic error (per ROI)**", ""]
        for col in ["ref_aug_dice_mean", "ref_aug_dice_min", "ref_aug_hard_change"]:
            md.append(f"- `{col}` vs reference true Dice: {_corr(r[col].to_numpy(), r['ref_true_dice'].to_numpy())}; "
                      f"vs critic mean abs. error: {_corr(r[col].to_numpy(), r['crit_mae'].to_numpy())}")
        if len(r) <= 10:
            md += ["", "| ROI | ref_aug_dice_mean | ref_aug_hard_change | ref true Dice | critic MAE |", "|---|---:|---:|---:|---:|"]
            md += [f"| {i} | {x.ref_aug_dice_mean:.3f} | {x.ref_aug_hard_change:.3f} | {x.ref_true_dice:.3f} | {x.crit_mae:.3f} |"
                   for i, x in r.iterrows()]
        md.append("")

        if "crit_aug_std" in cand:
            md += ["**B. Critic spread vs error of its Dice estimate (per candidate)**", "",
                   f"- `crit_aug_std` vs |estimate − true Dice|: {_corr(cand['crit_aug_std'].to_numpy(), cand['abs_err'].to_numpy())}",
                   f"- median spread {cand['crit_aug_std'].median():.4f}, median abs. error {cand['abs_err'].median():.4f}",
                   f"- |aug-mean − base| median {(cand['crit_aug_mean'] - cand['crit_base']).abs().median():.4f}", ""]
            res = evaluate_scoring_columns(cand.assign(dataset=ds), ["crit_base", "crit_aug_mean", "crit_aug_min"])
            md += ["**C. Ranking (per ROI)**", "", "| score | Spearman | Top-1 | MRR |", "|---|---:|---:|---:|"]
            md += [f"| {c} | {v['mean_spearman_rho']:.3f} | {v['top1_acc']:.3f} | {v['mrr']:.3f} |" for c, v in res.items()]
            md.append("")

        if len(r) > 10:
            te = r["true_err"].to_numpy()
            inst = 1 - r["ref_aug_dice_mean"].to_numpy()
            pri = {"mean est. error (current)": r["est_err"].to_numpy(),
                   "reference instability only": inst,
                   "mean est. error + instability (rank-avg)":
                       pd.Series(r["est_err"].to_numpy()).rank().to_numpy() + pd.Series(inst).rank().to_numpy()}
            if "est_err_aug" in r:
                pri["mean aug-averaged est. error"] = r["est_err_aug"].to_numpy()
            md += ["**D. Review priority (per ROI)**", "", "| priority | Spearman vs true error | error in top 20% |",
                   "|---|---:|---:|"]
            for name, p in pri.items():
                md.append(f"| {name} | {spearmanr(p, te).statistic:.3f} | {_capture(p, te):.1%} |")
            md += [f"| perfect ordering | 1.000 | {_capture(te, te):.1%} |", ""]

        spf = sd / f"{ds}_spatial_eval.csv"
        if spf.exists():
            sp = pd.read_csv(spf, dtype={"candidate": str}).dropna(subset=["auroc"])
            md += ["**E. Critic error maps vs true error (all GT candidates with any error)**", "",
                   f"- {len(sp)} candidates: AUROC mean {sp['auroc'].mean():.3f} (median {sp['auroc'].median():.3f}), "
                   f"AP mean {sp['ap'].mean():.3f} (median {sp['ap'].median():.3f}), "
                   f"error prevalence {sp['error_rate'].mean():.3f}"]
            if sp["source"].astype(str).str.len().gt(0).any() and ds == "cryofib":
                for src, g in sp.groupby("source"):
                    md.append(f"  - {src}: AUROC {g['auroc'].mean():.3f}, AP {g['ap'].mean():.3f} (n={len(g)})")
            md.append("")

    out = sd / "stability_eval.md"
    out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
