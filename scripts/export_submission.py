#!/usr/bin/env python
"""Export challenge ranking CSVs (single ``file`` column, best->worst per ROI). CPU, lightweight.

Sources:
  --source phase4   : outputs/phase4/<dataset>_ref_scores.csv, column --score-col (default ref_soft_dice)
  --source phase3   : fallback consensus-free score from Phase 3 features:
                      zs_single_mask = mean(fam_image, fam_morph, fam_dino)

Example:
    python scripts/export_submission.py --source phase3 --out-dir submission/fallback_phase3
    python scripts/export_submission.py --source phase4 --table final_scores --score-col final_score --out-dir submission/phase4_final
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from segqual.data_loader import discover_dataset  # noqa: E402
from segqual.export import candidate_file_names, export_rankings  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    ap.add_argument("--source", choices=["phase4", "phase3"], default="phase4")
    ap.add_argument("--score-col", default="ref_soft_dice")
    ap.add_argument("--table", default="ref_scores", help="phase4 table: <dataset>_<table>.csv (e.g. final_scores)")
    ap.add_argument("--scores-dir", default=None, help="default: outputs/<source>")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    scores_dir = Path(args.scores_dir or REPO_ROOT / "outputs" / args.source)

    for ds in args.datasets:
        records = discover_dataset(ds, args.data_root, gt_only=False)
        names = candidate_file_names(records)
        expected = {(r.sample_id, c) for r in records for c in r.pred_paths}
        if args.source == "phase3":
            df = pd.read_csv(scores_dir / f"{ds}_final_rankings.csv", dtype={"candidate": str})
            df["zs_single_mask"] = df[["fam_image", "fam_morph", "fam_dino"]].mean(axis=1, skipna=True)
            score_col = "zs_single_mask"
        else:
            df = pd.read_csv(scores_dir / f"{ds}_{args.table}.csv", dtype={"candidate": str})
            score_col = args.score_col
        df["file"] = [names[(s, c)] for s, c in zip(df["sample_id"], df["candidate"])]
        got = set(zip(df["sample_id"], df["candidate"]))
        if got != expected:
            raise RuntimeError(f"{ds}: scores cover {len(got)} candidates, dataset has {len(expected)} "
                               f"(missing e.g. {sorted(expected - got)[:3]})")
        written = export_rankings(df, score_col, ds, args.out_dir)
        print(f"{ds}: {df['sample_id'].nunique()} ROIs, {len(df)} files -> {written['combined']}")


if __name__ == "__main__":
    main()
