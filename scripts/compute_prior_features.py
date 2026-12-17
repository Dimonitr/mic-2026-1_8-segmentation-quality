#!/usr/bin/env python
"""Intensity-fit features + raw shape statistics for every candidate (CPU; parallel over samples).

Per candidate (image + that one mask only):
  * intensity-fit features (segqual.intensity_fit), written as columns keyed on
    (dataset, sample_id, candidate) -> <out>/<ds>_intensity.csv
  * raw shape statistics (segqual.shape_prior; Cryo-ET vesicles, Cryo-FIB layout) for candidates
    and, where available, the GT -> <out>/<ds>_shape_stats.pkl
    The priors themselves are fitted later, per CV fold (scripts/ablate_priors.py, fit_final_ranker.py).

Memory: sCT volumes are 512^3; budget ~5 GB per worker there (~1.5 GB for Cryo-ET, <0.5 GB Cryo-FIB).

Examples (CPU node):
    python -u scripts/compute_prior_features.py --dataset cryofib --workers 16
    python -u scripts/compute_prior_features.py --dataset cryoet  --workers 16
    python -u scripts/compute_prior_features.py --dataset sct     --workers 8
    # new / held-out data
    python -u scripts/compute_prior_features.py --dataset cryofib --data-root /path/heldout --output-dir outputs/heldout/features
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.intensity_fit import image_channels, intensity_fit_features  # noqa: E402
from segqual.reference_seg import load_image_normalized  # noqa: E402
from segqual.shape_prior import STATS_FN  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def process(rec):
    t0 = time.time()
    ds = rec.dataset
    image = load_image_normalized(rec)
    _, preds, gt = load_sample(rec, load_image=False)
    channels = image_channels(image, ds)
    del image
    rows, cstats, gstats = [], {}, None
    for cand, mask in preds.items():
        rows.append({"dataset": ds, "sample_id": rec.sample_id, "candidate": cand,
                     **intensity_fit_features(channels, mask, ds, rec.num_classes)})
        if ds in STATS_FN:
            cstats[(rec.sample_id, cand)] = STATS_FN[ds](mask)
    if ds in STATS_FN and gt is not None:
        gstats = STATS_FN[ds](gt)
    return rec.sample_id, rows, cstats, gstats, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "results" / "features"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = discover_dataset(args.dataset, args.data_root, gt_only=False)
    if args.limit:
        records = records[: args.limit]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.dataset}: {len(records)} samples, {args.workers} workers", flush=True)

    rows, cand_stats, gt_stats, t_all = [], {}, {}, time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process, r) for r in records]
        for n, f in enumerate(as_completed(futs), start=1):
            sid, r, cs, gs, dt = f.result()
            rows += r
            cand_stats.update(cs)
            if gs is not None:
                gt_stats[sid] = gs
            print(f"[{n}/{len(records)}] {sid} {dt:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values(["sample_id", "candidate"])
    df.to_csv(out / f"{args.dataset}_intensity.csv", index=False)
    if cand_stats:
        with open(out / f"{args.dataset}_shape_stats.pkl", "wb") as fh:
            pickle.dump({"dataset": args.dataset, "cand": cand_stats, "gt": gt_stats}, fh)
    print(f"Wrote {out}/{args.dataset}_intensity.csv ({len(df)} rows)"
          + (f" + shape stats ({len(cand_stats)} candidates, {len(gt_stats)} GT)" if cand_stats else "")
          + f" in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
