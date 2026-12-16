#!/usr/bin/env python
"""Score every candidate mask against Phase 4 reference segmenters (GPU; compute node).

For GT-bearing training samples only the *out-of-fold* model (never trained on that sample) is
used, so GT-subset evaluation is honest. All other samples (unlabeled 3D volumes, or an external
held-out Cryo-FIB set via --data-root) use the ensemble of all fold models.

Outputs (in --output-dir):
  <dataset>_ref_scores.csv                     per-candidate scores (+ gt_dice where GT exists)
  prob_maps/<dataset>/<sample_id>.npz          uint8 reference probabilities (optional)

With --critic, each candidate is passed through the critic together with the image and scored by
agreement with the critic's corrected segmentation (columns prefixed crit_; <dataset>_critic_scores.csv).

Examples:
    python -u scripts/score_reference.py --dataset cryoet
    python -u scripts/score_reference.py --dataset cryoet --critic
    python -u scripts/score_reference.py --dataset cryofib --data-root /path/to/heldout --ensemble-all \
        --output-dir outputs/phase4_heldout
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.export import candidate_file_names  # noqa: E402
from segqual.metrics import dice_binary, multiclass_dice  # noqa: E402
from segqual.reference_seg import (  # noqa: E402
    load_checkpoint,
    load_image_normalized,
    make_folds,
    predict_prob,
    score_binary_candidate,
    score_multiclass_candidate,
)

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--models-dir", default=None, help="default: outputs/phase4/{models|critic_models}")
    ap.add_argument("--critic", action="store_true", help="score with critic models (image + candidate input)")
    ap.add_argument("--output-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--ensemble-all", action="store_true",
                    help="use all fold models for every sample (external/held-out data)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--no-save-prob", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N samples (smoke test)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    if args.models_dir is None:
        args.models_dir = str(REPO_ROOT / "outputs" / "phase4" / ("critic_models" if args.critic else "models"))
    if args.critic:
        args.no_save_prob = True  # one map per candidate would be too large
    out_dir = Path(args.output_dir)
    prob_dir = out_dir / "prob_maps" / args.dataset
    prob_dir.mkdir(parents=True, exist_ok=True)

    ckpt_paths = sorted((Path(args.models_dir) / args.dataset).glob("fold*.pt"), key=lambda p: int(p.stem[4:]))
    if not ckpt_paths:
        raise FileNotFoundError(f"No checkpoints in {Path(args.models_dir) / args.dataset}")
    models, cfg, fold_keys = [], None, []
    for p in ckpt_paths:
        m, cfg, ck = load_checkpoint(p, device)
        models.append(m)
        fold_keys.append(str(ck["held_out_key"]))
    print(f"Loaded {len(models)} fold models for {args.dataset}: held-out keys {fold_keys}", flush=True)

    records = discover_dataset(args.dataset, args.data_root, gt_only=False)
    # Out-of-fold map keyed by image path (robust to repeated image ids in external sets).
    oof_model = {}
    if not args.ensemble_all:
        expected = [f["held_out_key"] for f in make_folds(records, args.dataset)]
        if expected != fold_keys:
            raise RuntimeError(f"Fold definition mismatch: checkpoints {fold_keys} vs data {expected}")
        for i, f in enumerate(make_folds(records, args.dataset)):
            for r in f["val"]:
                oof_model[str(r.image_path.resolve())] = i
    names = candidate_file_names(records)
    if args.limit:
        records = records[: args.limit]

    rows = []
    t_all = time.time()
    for n, rec in enumerate(records, start=1):
        t0 = time.time()
        fold_i = oof_model.get(str(rec.image_path.resolve()))
        use = [models[fold_i]] if fold_i is not None else models
        image = load_image_normalized(rec)
        _, preds, gt = load_sample(rec, load_image=False, num_workers=4)
        prob = None if cfg.critic else predict_prob(use, image, cfg, device, tta=not args.no_tta)
        prob_t = None if cfg.critic else torch.from_numpy(prob).to(device)
        for cand, mask in preds.items():
            if cfg.critic:
                prob_t = torch.from_numpy(
                    predict_prob(use, image, cfg, device, tta=not args.no_tta, cond_mask=mask)).to(device)
            mask_t = torch.from_numpy(mask).to(device)
            if rec.is_multiclass:
                sc = score_multiclass_candidate(mask_t, prob_t)
                gd = multiclass_dice(mask, gt, num_classes=rec.num_classes)[0] if gt is not None else np.nan
            else:
                sc = score_binary_candidate(mask_t, prob_t)
                gd = dice_binary(mask, gt) if gt is not None else np.nan
            rows.append({
                "dataset": rec.dataset, "sample_id": rec.sample_id, "batch_id": rec.batch_id,
                "candidate": cand, "file": names[(rec.sample_id, cand)],
                "gt_slot": rec.gt_slot or "", "source": (rec.slot_sources or {}).get(cand, ""),
                "ref_mode": "oof" if fold_i is not None else f"ensemble{len(use)}",
                "gt_dice": gd, **({k.replace("ref_", "crit_", 1): v for k, v in sc.items()} if cfg.critic else sc),
            })
        if not args.no_save_prob:
            np.savez_compressed(prob_dir / f"{rec.sample_id}.npz", prob_u8=np.round(prob * 255).astype(np.uint8))
        del prob, prob_t, preds, gt
        print(f"[{n}/{len(records)}] {rec.sample_id} ({rows[-1]['ref_mode']}) {time.time() - t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    out_csv = out_dir / f"{args.dataset}_{'critic' if cfg.critic else 'ref'}_scores.csv"
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} rows) in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
