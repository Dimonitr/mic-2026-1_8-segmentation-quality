#!/usr/bin/env python
"""Fit the final per-dataset scorers, report out-of-fold results, export rankings (CPU, lightweight).

Input : outputs/phase4/<ds>_candidate_scores.csv   (from scripts/score_candidates.py)
        outputs/phase4/features/<ds>_intensity.csv, <ds>_shape_stats.pkl (scripts/compute_prior_features.py;
        needed only if the spec uses intensity-fit / shape-prior features)
Output: outputs/phase4/<ds>_final_scores.csv       final_score (fit on all GT) + final_oof (held-out)
        outputs/phase4/final_models/<ds>.json      weights + standardization statistics
        outputs/phase4/final_models/<ds>_gt_shape_stats.pkl  GT shape statistics (prior for new data)
        outputs/phase4/final_eval.md               out-of-fold metrics
        <export-dir>/<ds>_ranking.csv, <ds>/<ROI>.csv   submission files ("file" column only)

Optional --baseline-dir adds the multi-candidate consensus score (mean pairwise Dice) as a
*reference point only*; it is never used for scoring.

Example:
    python scripts/fit_final_ranker.py --export-dir submission/final
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pickle  # noqa: E402

import pandas as pd  # noqa: E402

from segqual.export import export_rankings  # noqa: E402
from segqual.final_ranker import SPECS, fit, out_of_fold, predict, save_model  # noqa: E402
from segqual.intensity_fit import INTENSITY_FEATURES  # noqa: E402
from segqual.ranking import evaluate_scoring_columns  # noqa: E402
from segqual.shape_prior import PriorContext  # noqa: E402

KEY = ["dataset", "sample_id", "candidate"]
COMPARE = ["final_oof", "crit_soft_dice", "ref_soft_dice", "region_texture_r2", "mean_pairwise_dice"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--baseline-dir", default=str(REPO_ROOT / "outputs" / "phase3"),
                    help="optional <ds>_final_rankings.csv with mean_pairwise_dice (comparison only)")
    ap.add_argument("--features-dir", default=str(REPO_ROOT / "outputs" / "phase4" / "features"))
    ap.add_argument("--export-dir", default=None)
    args = ap.parse_args()
    sd = Path(args.scores_dir)

    md = ["# Final scorers — out-of-fold results on the GT subsets", ""]
    for ds in args.datasets:
        spec = SPECS[ds]
        df = pd.read_csv(sd / f"{ds}_candidate_scores.csv", dtype={"candidate": str, "gt_slot": str})
        df["gt_slot"] = df["gt_slot"].fillna("").astype(str)
        base = Path(args.baseline_dir) / f"{ds}_final_rankings.csv"
        if base.is_file():
            b = pd.read_csv(base, dtype={"candidate": str})[KEY + ["mean_pairwise_dice"]]
            df = df.merge(b, on=KEY, how="left")
        fd = Path(args.features_dir)
        ctx = None
        if any(f in INTENSITY_FEATURES for f in spec.features) or (fd / f"{ds}_intensity.csv").is_file():
            it = pd.read_csv(fd / f"{ds}_intensity.csv", dtype={"candidate": str}).drop(columns=["dataset"])
            df = df.merge(it, on=["sample_id", "candidate"], how="left", validate="1:1")
        if (fd / f"{ds}_shape_stats.pkl").is_file():
            ctx = PriorContext(ds, [fd / f"{ds}_shape_stats.pkl"])
        uses_prior = ctx is not None and any(f in ctx.features for f in spec.features)
        df["final_oof"] = out_of_fold(df, spec, ctx)
        design = ctx.add(df) if uses_prior else df  # GT rows: prior without their own GT; others: all GT
        model = fit(design, spec)
        df["final_score"] = predict(design, model)
        save_model(model, sd / "final_models" / f"{ds}.json")
        if uses_prior:
            with open(sd / "final_models" / f"{ds}_gt_shape_stats.pkl", "wb") as fh:
                pickle.dump({"dataset": ds, "cand": {}, "gt": ctx.gt}, fh)
        df.to_csv(sd / f"{ds}_final_scores.csv", index=False)

        res = evaluate_scoring_columns(df[df["gt_dice"].notna()], [c for c in COMPARE if c in df.columns])
        desc = (f"`{spec.column}`" if spec.kind == "column" else
                f"pairwise ranker, {len(model['features'])} features, {spec.standardize} standardization, "
                f"target `{spec.target}`, held-out groups = `{spec.group_col}`")
        md += [f"## {ds} — {desc}", "",
               "| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |", "|---|---:|---:|---:|---|"]
        for c in COMPARE:
            if c in res:
                r = res[c]
                tag = " *(consensus, reference only)*" if c == "mean_pairwise_dice" else ""
                md.append(f"| `{c}`{tag} | {r['mean_spearman_rho']:.3f} | {r['top1_acc']:.3f} | {r['mrr']:.3f} | "
                          f"{r['mean_selected_gt_dice']:.4f} ({r['mean_oracle_gt_dice']:.4f} / {r['mean_random_gt_dice']:.4f}) |")
        if spec.kind == "pairwise":
            top = sorted(model["weights"].items(), key=lambda kv: -abs(kv[1]))[:6]
            md += ["", "Largest weights (fit on all GT): " + ", ".join(f"`{k}` {v:+.3f}" for k, v in top)]
        md.append("")
        if args.export_dir:
            export_rankings(df, "final_score", ds, args.export_dir)
        print(f"{ds}: {len(df)} candidates, {df['sample_id'].nunique()} ROIs")
    (sd / "final_eval.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
