#!/usr/bin/env python
"""Score every candidate mask of a dataset (GPU; run on a compute node).

Per candidate: agreement with the reference segmenter (ref_*), agreement with the critic's
correction of that candidate (crit_*), and classical single-mask image/shape features.

Training data (default): GT samples are scored only with the fold model that never saw them
(out-of-fold), unlabeled samples with the ensemble of all fold models.
New data (--ensemble-all): every sample uses the full ensemble. Final scores and ranking CSVs are
then produced by scripts/compute_prior_features.py + scripts/apply_final_ranker.py.

Examples:
    # training data -> outputs/results/cryoet_candidate_scores.csv
    python -u scripts/score_candidates.py --dataset cryoet

    # new data, e.g. the organisers' held-out Cryo-FIB set (directory containing data.csv)
    python -u scripts/score_candidates.py --dataset cryofib --data-root /path/to/heldout --ensemble-all \
        --output-dir outputs/heldout
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.export import candidate_file_names  # noqa: E402
from segqual.pipeline import FoldModels, score_sample  # noqa: E402
from segqual.reference_seg import load_image_normalized  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"
DEFAULT_MODELS = REPO_ROOT / "outputs" / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--ref-models", default=str(DEFAULT_MODELS / "models"))
    ap.add_argument("--critic-models", default=str(DEFAULT_MODELS / "critic_models"))
    ap.add_argument("--output-dir", default=str(DEFAULT_MODELS))
    ap.add_argument("--ensemble-all", action="store_true", help="new data: use all fold models for every sample")
    ap.add_argument("--n-3d-slices", type=int, default=32, help="evenly spaced Z-slices for 3D image/shape features")
    ap.add_argument("--no-ref-tta", action="store_true")
    ap.add_argument("--save-ref-prob", action="store_true", help="save reference probability maps (uint8 npz)")
    ap.add_argument("--save-critic-maps", nargs="*", default=[], help="sample ids whose critic maps to save")
    ap.add_argument("--limit", type=int, default=0, help="first N samples only (smoke test)")
    ap.add_argument("--ids", nargs="*", default=[], help="score only these sample ids (e.g. to save their maps)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = discover_dataset(args.dataset, args.data_root, gt_only=False)
    ref = FoldModels(args.ref_models, args.dataset, device)
    crit = FoldModels(args.critic_models, args.dataset, device)
    if not args.ensemble_all:
        ref.enable_out_of_fold(records, args.dataset)
        crit.enable_out_of_fold(records, args.dataset)
    names = candidate_file_names(records)
    if args.ids:
        records = [r for r in records if r.sample_id in set(args.ids)]
    if args.limit:
        records = records[: args.limit]
    print(f"{args.dataset}: {len(records)} samples | ref folds {ref.fold_keys} | critic folds {crit.fold_keys}", flush=True)

    rows, t_all = [], time.time()
    for n, rec in enumerate(records, start=1):
        t0 = time.time()
        _, preds, gt = load_sample(rec, load_image=False, num_workers=4)
        rows += score_sample(
            rec, load_image_normalized(rec), preds, gt, ref, crit, device,
            tta_ref=not args.no_ref_tta, feature_device=args.device, n_3d_slices=args.n_3d_slices,
            save_ref_prob=out_dir / "prob_maps" / args.dataset / f"{rec.sample_id}.npz" if args.save_ref_prob else None,
            save_crit_maps=(out_dir / "critic_maps" / args.dataset / f"{rec.sample_id}.npz"
                            if rec.sample_id in args.save_critic_maps else None),
        )
        print(f"[{n}/{len(records)}] {rec.sample_id} ({rows[-1]['ref_mode']}) {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df["file"] = [names[(s, c)] for s, c in zip(df["sample_id"], df["candidate"])]
    out_csv = out_dir / f"{args.dataset}_candidate_scores.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} rows) in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
