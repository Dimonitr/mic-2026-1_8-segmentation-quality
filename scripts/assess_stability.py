#!/usr/bin/env python
"""Augmentation-consistency of the reference and critic networks + full error-map evaluation (GPU).

For every sample: K perturbed copies (in-plane rotation, gamma, noise, blur; see segqual.stability)
are run through the reference network and, per candidate, through the critic. Outputs are rotated
back and compared with the unperturbed output.

Writes to --output-dir:
  <ds>_stability_roi.csv   per ROI : ref_aug_dice_mean/min, ref_aug_hard_change, ref_true_dice (GT only)
  <ds>_stability.csv       per cand: crit_base, crit_aug_mean/std/min, gt_dice
  <ds>_spatial_eval.csv    per cand of GT samples: AUROC / AP of the critic error map vs true error

GT samples use their out-of-fold models (as in score_candidates.py).

Example:
    python -u scripts/assess_stability.py --dataset cryofib            # GT samples only (default)
    python -u scripts/assess_stability.py --dataset sct --all-samples  # also unlabeled ROIs
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.metrics import dice_binary, multiclass_dice  # noqa: E402
from segqual.pipeline import FoldModels  # noqa: E402
from segqual.reference_seg import (  # noqa: E402
    load_image_normalized,
    predict_prob,
    score_binary_candidate,
    score_multiclass_candidate,
)
from segqual.stability import (  # noqa: E402
    predict_perturbed,
    prob_agreement,
    sample_perturbations,
    spatial_error_eval,
    valid_region,
)

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"
DEFAULT_MODELS = REPO_ROOT / "outputs" / "results"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cryoet", "sct", "cryofib"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--ref-models", default=str(DEFAULT_MODELS / "models"))
    ap.add_argument("--critic-models", default=str(DEFAULT_MODELS / "critic_models"))
    ap.add_argument("--output-dir", default=str(DEFAULT_MODELS / "stability"))
    ap.add_argument("--k", type=int, default=6, help="perturbed copies per sample")
    ap.add_argument("--max-angle", type=float, default=30.0)
    ap.add_argument("--all-samples", action="store_true", help="include unlabeled samples (fold ensemble)")
    ap.add_argument("--no-critic-aug", action="store_true", help="reference stability + spatial eval only")
    ap.add_argument("--z-step", type=int, default=4, help="3D spatial eval: every n-th slice")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_records = discover_dataset(args.dataset, args.data_root, gt_only=False)
    ref = FoldModels(args.ref_models, args.dataset, device)
    crit = FoldModels(args.critic_models, args.dataset, device)
    ref.enable_out_of_fold(all_records, args.dataset)
    crit.enable_out_of_fold(all_records, args.dataset)
    records = all_records if args.all_samples else [r for r in all_records if r.gt_path is not None]
    if args.limit:
        records = records[: args.limit]
    C = ref.cfg.num_classes
    sd = ref.cfg.spatial_dims
    score = score_multiclass_candidate if C > 2 else score_binary_candidate
    print(f"{args.dataset}: {len(records)} samples, K={args.k}", flush=True)

    roi_rows, cand_rows, sp_rows, t_all = [], [], [], time.time()
    for n, rec in enumerate(records, start=1):
        t0 = time.time()
        image = load_image_normalized(rec)
        _, preds, gt = load_sample(rec, load_image=False, num_workers=4)
        ref_models, ref_mode = ref.for_record(rec)
        crit_models, _ = crit.for_record(rec)
        img_t = torch.from_numpy(image).to(device)
        seed = zlib.crc32(rec.sample_id.encode())
        perts = sample_perturbations(args.k, seed, args.max_angle)
        valids = [valid_region(image.shape, p, sd, device) for p in perts]

        # ---- reference stability
        p0 = torch.from_numpy(predict_prob(ref_models, image, ref.cfg, device, tta=False)).to(device)
        agr = [prob_agreement(p0, predict_perturbed(ref_models, img_t, ref.cfg, device, p, seed + k), v, C)
               for k, (p, v) in enumerate(zip(perts, valids))]
        roi = {"dataset": rec.dataset, "sample_id": rec.sample_id, "batch_id": rec.batch_id, "ref_mode": ref_mode,
               "ref_aug_dice_mean": float(np.mean([a["soft_dice"] for a in agr])),
               "ref_aug_dice_min": float(np.min([a["soft_dice"] for a in agr])),
               "ref_aug_hard_change": float(np.mean([a["hard_change"] for a in agr])),
               "ref_true_dice": np.nan}
        if gt is not None:
            if C > 2:
                roi["ref_true_dice"] = multiclass_dice(p0.argmax(0).cpu().numpy(), gt, num_classes=C)[0]
            else:
                roi["ref_true_dice"] = dice_binary((p0 > 0.5).cpu().numpy(), gt)
        del p0

        # ---- critic: base estimate, spatial eval, spread over perturbations
        for cand, mask in preds.items():
            mask_t = torch.from_numpy(mask).to(device)
            q0 = predict_prob(crit_models, image, crit.cfg, device, tta=False, cond_mask=mask)
            row = {"dataset": rec.dataset, "sample_id": rec.sample_id, "batch_id": rec.batch_id, "candidate": cand,
                   "source": (rec.slot_sources or {}).get(cand, ""),
                   "crit_base": score(mask_t, torch.from_numpy(q0).to(device))["ref_soft_dice"],
                   "gt_dice": np.nan}
            if gt is not None:
                row["gt_dice"] = (multiclass_dice(mask, gt, num_classes=C)[0] if C > 2 else dice_binary(mask, gt))
                sp_rows.append({"dataset": rec.dataset, "sample_id": rec.sample_id, "candidate": cand,
                                "source": row["source"], "gt_dice": row["gt_dice"],
                                **spatial_error_eval(mask, q0, gt, C > 2, z_step=args.z_step)})
            del q0
            if not args.no_critic_aug:
                vals = []
                for k, (p, v) in enumerate(zip(perts, valids)):
                    qk = predict_perturbed(crit_models, img_t, crit.cfg, device, p, seed + k, cond_mask_t=mask_t)
                    vals.append(score(mask_t[v], qk[:, v] if C > 2 else qk[v])["ref_soft_dice"])
                row.update(crit_aug_mean=float(np.mean(vals)), crit_aug_std=float(np.std(vals)),
                           crit_aug_min=float(np.min(vals)))
            cand_rows.append(row)
        roi["seconds"] = time.time() - t0
        roi_rows.append(roi)
        print(f"[{n}/{len(records)}] {rec.sample_id} ({ref_mode}) ref_aug_dice {roi['ref_aug_dice_mean']:.3f} "
              f"ref_true {roi['ref_true_dice']:.3f} | {roi['seconds']:.1f}s", flush=True)
        del preds, gt, valids
        torch.cuda.empty_cache()

    ds = args.dataset
    pd.DataFrame(roi_rows).to_csv(out_dir / f"{ds}_stability_roi.csv", index=False)
    pd.DataFrame(cand_rows).to_csv(out_dir / f"{ds}_stability.csv", index=False)
    if sp_rows:
        pd.DataFrame(sp_rows).to_csv(out_dir / f"{ds}_spatial_eval.csv", index=False)
    print(f"Wrote {out_dir}/{ds}_stability*.csv in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
