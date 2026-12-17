#!/usr/bin/env python
"""Consensus reference score (mean pairwise Dice between an ROI's candidates). Comparison only.

Combining candidates is not allowed in our scorers; this baseline is computed only so that the
evaluation tables and figures can show how a voting approach would have done. Reads masks slab by
slab (low memory, CPU, minutes). Output: <out>/<ds>_consensus.csv
(dataset, sample_id, candidate, mean_pairwise_dice), picked up by scripts/fit_final_ranker.py.

    python -u scripts/compute_consensus_reference.py --dataset cryofib
    python -u scripts/compute_consensus_reference.py --dataset cryoet --all   # also ROIs without GT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402

from segqual.data_loader import _normalize_mask, discover_dataset  # noqa: E402
from segqual.metrics import mean_pairwise_dice, pairwise_overlap_counts  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def roi_scores(rec, slab: int = 8) -> dict:
    names = sorted(rec.pred_paths)
    c = rec.num_classes if rec.is_multiclass else 2
    files = [tifffile.TiffFile(rec.pred_paths[n]) for n in names]
    try:
        n_pages = len(files[0].pages)
        size = inter = 0
        for z0 in range(0, n_pages, slab):
            zz = range(z0, min(z0 + slab, n_pages))
            masks = [_normalize_mask(f.asarray(key=list(zz)) if n_pages > 1 else f.asarray(), rec.is_multiclass)
                     for f in files]
            s, i = pairwise_overlap_counts(masks, c)
            size, inter = size + s, inter + i
    finally:
        for f in files:
            f.close()
    return dict(zip(names, mean_pairwise_dice(size, inter)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "phase4" / "features"))
    ap.add_argument("--all", action="store_true", help="all ROIs, not only those with GT")
    args = ap.parse_args()
    recs = discover_dataset(args.dataset, args.data_root, gt_only=not args.all)
    rows = []
    for n, rec in enumerate(recs, 1):
        rows += [{"dataset": args.dataset, "sample_id": rec.sample_id, "candidate": c, "mean_pairwise_dice": v}
                 for c, v in roi_scores(rec).items()]
        if n % 20 == 0 or n == len(recs):
            print(f"[{n}/{len(recs)}] {rec.sample_id}", flush=True)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{args.dataset}_consensus.csv", index=False)
    print(f"-> {out / f'{args.dataset}_consensus.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
