#!/usr/bin/env python
"""Train one held-out fold of the reference segmenter (or, with --critic, the critic) (GPU; run on a compute node).

Folds: Cryo-ET leave-one-volume-out (5), sCT leave-one-volume-out (2), Cryo-FIB 7 lamella-grouped
folds (splits/cryofib_lamella_groups.csv: repeated images of one lamella stay in one fold).
The held-out fold is never used for model selection: we train a fixed number of steps and only
*report* held-out Dice at the end.

With --critic the network instead sees [image, candidate mask] and predicts the GT; it is trained on
the real candidate masks of the GT samples (plus the GT itself for 3D), one random candidate per crop.

Example:
    python -u scripts/train_reference.py --dataset cryoet --fold 0
    python -u scripts/train_reference.py --dataset cryofib --fold all --critic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from scipy.stats import spearmanr  # noqa: E402

from segqual.data_loader import discover_dataset, load_sample  # noqa: E402
from segqual.metrics import dice_binary, multiclass_dice  # noqa: E402
from segqual.reference_seg import (  # noqa: E402
    CONFIGS,
    amp_dtype,
    apply_per_sample,
    as_critic,
    critic_input,
    build_gpu_intensity_transforms,
    build_model,
    build_train_transforms,
    load_image_normalized,
    load_target,
    make_folds,
    predict_prob,
    save_checkpoint,
    score_binary_candidate,
    score_multiclass_candidate,
)

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def _load_item(rec, cfg):
    item = {"image": load_image_normalized(rec)[None], "label": load_target(rec)[None]}
    if cfg.critic:
        _, preds, gt = load_sample(rec, load_image=False, num_workers=4)
        cands = list(preds.values())
        if not rec.is_multiclass:  # Cryo-FIB already contains the proofread (= GT) mask
            cands.append(gt)
        item["cands"] = np.stack(cands).astype(np.uint8)
    return item


def _critic_val_spearman(model, rec, cfg, device):
    """Report-only: Spearman between critic soft Dice and true Dice over the held-out candidates."""
    image = load_image_normalized(rec)
    _, preds, gt = load_sample(rec, load_image=False, num_workers=4)
    est, true = [], []
    for mask in preds.values():
        prob = predict_prob([model], image, cfg, device, tta=False, cond_mask=mask)
        if rec.is_multiclass:
            est.append(score_multiclass_candidate(mask, prob)["ref_soft_dice"])
            true.append(multiclass_dice(mask, gt, num_classes=cfg.num_classes)[0])
        else:
            est.append(score_binary_candidate(mask, prob)["ref_soft_dice"])
            true.append(dice_binary(mask, gt))
    return float(spearmanr(est, true).statistic) if np.std(true) > 0 else float("nan")


def train_fold(args, cfg, fold_idx, fold, device):
    import torch
    from monai.data import CacheDataset, DataLoader, list_data_collate
    from monai.losses import DiceCELoss
    from monai.utils import set_determinism

    set_determinism(seed=args.seed + fold_idx)
    steps = args.steps or cfg.steps
    out_path = Path(args.models_dir) / cfg.dataset / f"fold{fold_idx}.pt"
    if out_path.exists() and not args.overwrite:
        print(f"[skip] {out_path} exists (use --overwrite)")
        return

    t0 = time.time()
    data = [_load_item(r, cfg) for r in fold["train"]]
    print(f"[{cfg.dataset} fold {fold_idx}] held-out={fold['held_out_key']} train={len(data)} val={len(fold['val'])} "
          f"load {time.time() - t0:.1f}s", flush=True)

    ds = CacheDataset(data, transform=build_train_transforms(cfg), cache_rate=1.0, num_workers=min(4, len(data)), copy_cache=False)
    sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=steps * cfg.items_per_batch)
    loader = DataLoader(ds, batch_size=cfg.items_per_batch, sampler=sampler, num_workers=args.num_workers,
                        collate_fn=list_data_collate, pin_memory=True, persistent_workers=args.num_workers > 0)

    model = build_model(cfg, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.05)
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    gpu_aug = build_gpu_intensity_transforms()
    dtype = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    model.train()
    t0, running = time.time(), 0.0
    for step, batch in enumerate(loader, start=1):
        x = apply_per_sample(gpu_aug, batch["image"].to(device, non_blocking=True))
        if cfg.critic:  # one random candidate per crop as the mask to judge
            c = batch["cands"].to(device, non_blocking=True)
            pick = torch.randint(0, c.shape[1], (c.shape[0],), device=device)
            x = critic_input(x, c[torch.arange(c.shape[0], device=device), pick][:, None], cfg)
        y = batch["label"].to(device, non_blocking=True).long()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(x)
        loss = loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        running = running + loss.detach()  # stays on GPU: no per-step host sync
        if step % args.log_every == 0 or step == steps:
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            print(f"  step {step}/{steps} loss {float(running) / args.log_every:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{(time.time() - t0) / step:.3f}s/step peak_mem {mem:.1f}GiB", flush=True)
            running = 0.0

    # Report-only held-out evaluation (never used for selection).
    model.eval()
    val_scores = {}
    for r in fold["val"]:
        if cfg.critic:
            val_scores[r.sample_id] = _critic_val_spearman(model, r, cfg, device)
            continue
        prob = predict_prob([model], load_image_normalized(r), cfg, device, tta=False)
        tgt = load_target(r)
        if cfg.num_classes == 2:
            val_scores[r.sample_id] = dice_binary(prob > 0.5, tgt)
        else:
            val_scores[r.sample_id] = multiclass_dice(prob.argmax(0), tgt, num_classes=cfg.num_classes)[0]
    mean_val = float(np.nanmean(list(val_scores.values())))
    what = "critic Spearman(soft Dice vs GT Dice)" if cfg.critic else "reference Dice"
    print(f"[{cfg.dataset} fold {fold_idx}] held-out {what} = {mean_val:.4f} "
          f"(train {time.time() - t0:.0f}s)", flush=True)

    save_checkpoint(out_path, model, cfg, fold_idx, fold["held_out_key"],
                    extra={"steps": steps, "val_dice": val_scores, "train_ids": [r.sample_id for r in fold["train"]]})
    log = Path(args.models_dir) / cfg.dataset / f"fold{fold_idx}_log.json"
    log.write_text(json.dumps({"held_out_key": fold["held_out_key"], "steps": steps, "mean_val_dice": mean_val,
                               "val_dice": val_scores}, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--fold", default="all", help="fold index or 'all'")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--models-dir", default=None, help="default: outputs/results/{models|critic_models}")
    ap.add_argument("--critic", action="store_true", help="train the (image, candidate) -> GT critic")
    ap.add_argument("--steps", type=int, default=0, help="override config steps (e.g. 50 for a smoke test)")
    ap.add_argument("--patch-size", type=int, nargs="+", default=None, help="override patch size, e.g. 64 192 192")
    ap.add_argument("--crops-per-item", type=int, default=0, help="override random crops per sampled image/volume")
    ap.add_argument("--items-per-batch", type=int, default=0, help="override images/volumes per batch")
    ap.add_argument("--lr", type=float, default=0.0, help="override peak learning rate")
    ap.add_argument("--num-workers", type=int, default=1, help="CPU loader workers (crops/flips only)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device)
    cfg = as_critic(CONFIGS[args.dataset]) if args.critic else CONFIGS[args.dataset]
    if args.models_dir is None:
        args.models_dir = str(REPO_ROOT / "outputs" / "results" / ("critic_models" if args.critic else "models"))
    overrides = {k: v for k, v in {
        "patch_size": tuple(args.patch_size) if args.patch_size else None,
        "crops_per_item": args.crops_per_item or None,
        "items_per_batch": args.items_per_batch or None,
        "lr": args.lr or None,
    }.items() if v is not None}
    cfg = replace(cfg, **overrides)
    print(f"config: {cfg} | batch = {cfg.items_per_batch * cfg.crops_per_item}", flush=True)
    folds = make_folds(discover_dataset(args.dataset, args.data_root, gt_only=True), args.dataset)
    idxs = range(len(folds)) if args.fold == "all" else [int(args.fold)]
    for i in idxs:
        train_fold(args, cfg, i, folds[i], device)


if __name__ == "__main__":
    main()
