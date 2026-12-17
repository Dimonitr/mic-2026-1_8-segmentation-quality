#!/usr/bin/env python
"""Apply a fitted final scorer to new data and export the ranking CSVs (CPU, seconds).

Needs the per-candidate table from scripts/score_candidates.py (--ensemble-all) and, if the scorer
uses intensity-fit / shape-prior features, the output of scripts/compute_prior_features.py for the
same data. Shape priors are fitted on all training GT (models/final_rankers/<ds>_gt_shape_stats.pkl).

Example (held-out Cryo-FIB set):
    python -u scripts/score_candidates.py --dataset cryofib --data-root /path/heldout --ensemble-all --output-dir outputs/heldout
    python -u scripts/compute_prior_features.py --dataset cryofib --data-root /path/heldout --output-dir outputs/heldout/features
    python scripts/apply_final_ranker.py --dataset cryofib --scores-dir outputs/heldout --export-dir submission/heldout
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from segqual.export import export_rankings  # noqa: E402
from segqual.final_ranker import load_model, predict  # noqa: E402
from segqual.shape_prior import PriorContext  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--scores-dir", required=True, help="directory with <ds>_candidate_scores.csv")
    ap.add_argument("--features-dir", default=None, help="default: <scores-dir>/features")
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models" / "final_rankers"))
    ap.add_argument("--export-dir", required=True)
    args = ap.parse_args()
    ds, sd = args.dataset, Path(args.scores_dir)
    fd = Path(args.features_dir) if args.features_dir else sd / "features"
    model = load_model(Path(args.models_dir) / f"{ds}.json")
    df = pd.read_csv(sd / f"{ds}_candidate_scores.csv", dtype={"candidate": str, "gt_slot": str})
    df["gt_dice"] = float("nan")  # new data: treat every row as unlabeled (prior = all training GT)
    feats = model.get("features", [])
    if (fd / f"{ds}_intensity.csv").is_file():
        it = pd.read_csv(fd / f"{ds}_intensity.csv", dtype={"candidate": str}).drop(columns=["dataset"])
        df = df.merge(it, on=["sample_id", "candidate"], how="left", validate="1:1")
    gt_pkl = Path(args.models_dir) / f"{ds}_gt_shape_stats.pkl"
    if gt_pkl.is_file() and (fd / f"{ds}_shape_stats.pkl").is_file():
        ctx = PriorContext(ds, [fd / f"{ds}_shape_stats.pkl", gt_pkl], gt_from=[gt_pkl])
        if any(f in ctx.features for f in feats):
            df = ctx.add(df)
    df["final_score"] = predict(df, model)
    target = sd / f"{ds}_final_scores.csv"
    if target.is_file() and "final_oof" in pd.read_csv(target, nrows=1).columns:
        raise SystemExit(f"{target} holds the training results (from fit_final_ranker.py); "
                         "point --scores-dir at a directory for the new data instead")
    df.to_csv(target, index=False)
    w = export_rankings(df, "final_score", ds, args.export_dir)
    print(f"{ds}: {len(df)} candidates, {df['sample_id'].nunique()} ROIs -> {w['combined']}")


if __name__ == "__main__":
    main()
