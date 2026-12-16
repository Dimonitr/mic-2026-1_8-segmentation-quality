"""Phase 4: domain-specific reference segmenters + consensus-free per-candidate scoring.

Idea: train a small segmentation network per dataset on the provided ground truth
(Cryo-ET 5 vols, sCT 2 vols, Cryo-FIB 169 proofread masks), with strict held-out folds
(leave-one-volume-out for 3D, leave-one-batch-out for Cryo-FIB). Each candidate mask is then
scored *independently* by its agreement with the reference probability map -- no candidate
ever sees another candidate, so scores do not depend on which other candidates exist.

Libraries: MONAI (3D UNet, losses, transforms, sliding-window inference) and
segmentation_models_pytorch (ImageNet-pretrained 2D UNet for Cryo-FIB).
Heavy imports (torch/monai/smp) are lazy so CPU-only analysis code can import this module.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .data_loader import SampleRecord


# --------------------------------------------------------------------------------------
# Configuration & folds
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RefConfig:
    dataset: str
    spatial_dims: int
    num_classes: int
    patch_size: Tuple[int, ...]
    crops_per_item: int  # random crops drawn from each sampled image/volume
    items_per_batch: int  # images/volumes per batch -> batch = items * crops
    steps: int
    lr: float
    sw_batch_size: int
    flip_axes: Tuple[int, ...]  # spatial axes (channel-less) used for flip aug and TTA
    rot90_axes: Optional[Tuple[int, int]]
    # Critic mode: input = [image, candidate mask (binary or one-hot)], target = GT.
    critic: bool = False

    @property
    def in_channels(self) -> int:
        if not self.critic:
            return 1
        return 2 if self.num_classes == 2 else 1 + self.num_classes


def as_critic(cfg: "RefConfig") -> "RefConfig":
    from dataclasses import replace

    return replace(cfg, critic=True)


CONFIGS: Dict[str, RefConfig] = {
    # Anisotropic (missing wedge): flip/rotate only in XY. Vesicles ~20-30 px wide.
    "cryoet": RefConfig("cryoet", 3, 2, (64, 160, 160), 4, 4, 4000, 1e-3, 32, (1, 2), (1, 2)),
    # Isotropic X-ray tissue, foreground ~85% of the volume.
    "sct": RefConfig("sct", 3, 2, (128, 128, 128), 4, 2, 3000, 1e-3, 16, (0, 1, 2), (1, 2)),
    # 2D SEM with a fixed vertical layout (GIS above lamella): horizontal flip only.
    "cryofib": RefConfig("cryofib", 2, 5, (512, 512), 8, 4, 3000, 1e-3, 4, (1,), None),
}


def make_folds(records: Sequence[SampleRecord], dataset: str) -> List[Dict[str, List[SampleRecord]]]:
    """Deterministic held-out folds over GT-bearing records.

    3D: leave-one-volume-out (sorted sample ids). Cryo-FIB: leave-one-batch-out.
    """
    gt = [r for r in records if r.gt_path is not None]
    if not gt:
        raise ValueError(f"No GT records for {dataset}")
    if dataset == "cryofib":
        keys = sorted({str(r.batch_id) for r in gt})
        key_of = lambda r: str(r.batch_id)  # noqa: E731
    else:
        keys = sorted({r.sample_id for r in gt})
        key_of = lambda r: r.sample_id  # noqa: E731
    return [
        {
            "held_out_key": k,
            "train": [r for r in gt if key_of(r) != k],
            "val": [r for r in gt if key_of(r) == k],
        }
        for k in keys
    ]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------


def normalize_image(img: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> np.ndarray:
    """Robust per-image percentile scaling to [0, 1] (percentiles from a strided subsample)."""
    img = np.squeeze(np.asarray(img))
    if img.ndim == 3 and img.shape[-1] in (3, 4) and img.shape[0] > 4:  # RGB(A) 2D image
        img = img[..., :3].mean(axis=-1)
    step = max(1, int(round((img.size / 4e6) ** (1.0 / img.ndim))))
    sub = img[tuple(slice(None, None, step) for _ in range(img.ndim))]
    lo, hi = np.percentile(sub, [lower, upper])
    out = (img.astype(np.float32) - np.float32(lo)) / np.float32(max(hi - lo, 1e-6))
    np.clip(out, 0.0, 1.0, out=out)
    return out


def load_image_normalized(record: SampleRecord) -> np.ndarray:
    import tifffile

    return normalize_image(tifffile.imread(record.image_path))


def load_target(record: SampleRecord) -> np.ndarray:
    import tifffile

    arr = np.squeeze(tifffile.imread(record.gt_path))
    return arr.astype(np.uint8) if record.is_multiclass else (arr > 0).astype(np.uint8)


def build_train_transforms(cfg: RefConfig):
    """MONAI dict transforms. Deterministic index precomputation is cached by CacheDataset."""
    from monai import transforms as T

    keys = ["image", "label"] + (["cands"] if cfg.critic else [])
    if cfg.dataset == "cryoet":
        crop = [
            T.FgBgToIndicesd(keys="label"),
            T.RandCropByPosNegLabeld(
                keys=keys, label_key="label", spatial_size=cfg.patch_size, pos=1, neg=1,
                num_samples=cfg.crops_per_item, fg_indices_key="label_fg_indices",
                bg_indices_key="label_bg_indices", allow_smaller=False,
            ),
        ]
    elif cfg.dataset == "cryofib":
        crop = [
            T.ClassesToIndicesd(keys="label", num_classes=cfg.num_classes, max_samples_per_class=20000),
            T.RandCropByLabelClassesd(
                keys=keys, label_key="label", spatial_size=cfg.patch_size, num_classes=cfg.num_classes,
                ratios=[1, 1, 1, 2, 1], num_samples=cfg.crops_per_item, indices_key="label_cls_indices",
                warn=False,
            ),
        ]
    else:  # sct: foreground-dominant, uniform crops (no huge index arrays for 512^3)
        crop = [T.RandSpatialCropSamplesd(keys=keys, roi_size=cfg.patch_size, num_samples=cfg.crops_per_item, random_size=False)]

    aug = [T.RandFlipd(keys=keys, spatial_axis=ax, prob=0.5) for ax in cfg.flip_axes]
    if cfg.rot90_axes is not None:
        aug.append(T.RandRotate90d(keys=keys, prob=0.5, spatial_axes=cfg.rot90_axes))
    aug += [
        T.DeleteItemsd(keys=["label_fg_indices", "label_bg_indices", "label_cls_indices"]),  # missing keys are ignored
        T.EnsureTyped(keys=keys, track_meta=False),
    ]
    return T.Compose(crop + aug)


def build_gpu_intensity_transforms():
    """Per-sample intensity augmentation (MONAI array transforms), applied to CUDA tensors in the
    training loop so CPU workers only do cheap crops/flips (CPU is the bottleneck with many folds
    sharing one GPU)."""
    from monai import transforms as T

    return T.Compose([
        T.RandScaleIntensity(factors=0.15, prob=0.5),
        T.RandShiftIntensity(offsets=0.1, prob=0.5),
        T.RandAdjustContrast(gamma=(0.7, 1.5), prob=0.3),
        T.RandGaussianSmooth(prob=0.2),
    ])


def apply_per_sample(transform, batch, noise_std: float = 0.05, noise_prob: float = 0.3):
    """Apply a per-sample (C, ...) transform to each element of a (B, C, ...) tensor, then add
    batched Gaussian noise on-device. (MONAI's RandGaussianNoise samples float64 noise with NumPy on
    the CPU, which would stall the training process; this is the same x + U(0, std) * N(0, 1).)"""
    import torch

    out = torch.stack([torch.as_tensor(transform(x)) for x in batch])
    b = out.shape[0]
    sigma = torch.rand(b, device=out.device) * noise_std * (torch.rand(b, device=out.device) < noise_prob)
    return out + torch.randn_like(out) * sigma.view(b, *([1] * (out.ndim - 1)))


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


def build_model(cfg: RefConfig, pretrained: bool = True):
    if cfg.spatial_dims == 3:
        from monai.networks.nets import UNet

        return UNet(
            spatial_dims=3, in_channels=cfg.in_channels, out_channels=cfg.num_classes,
            channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=2, norm="instance",
        )
    import segmentation_models_pytorch as smp

    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, in_channels=cfg.in_channels, classes=cfg.num_classes)


def amp_dtype(device) -> "torch.dtype":  # noqa: F821
    import torch

    if getattr(device, "type", str(device)) != "cuda":
        return torch.bfloat16
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def save_checkpoint(path: Path, model, cfg: RefConfig, fold: int, held_out_key: str, extra: Optional[dict] = None) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "cfg": asdict(cfg), "fold": fold, "held_out_key": held_out_key, **(extra or {})},
        path,
    )


def load_checkpoint(path: Path, device):
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RefConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ckpt["cfg"].items()})
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg, ckpt


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------


def _tta_flip_sets(cfg: RefConfig, tta: bool) -> List[Tuple[int, ...]]:
    """Flip combinations over (up to) the last two flip axes, as tensor dims (B, C, ...)."""
    if not tta:
        return [()]
    axes = [a + 2 for a in cfg.flip_axes[-2:]]
    return [c for r in range(len(axes) + 1) for c in itertools.combinations(axes, r)]


def critic_input(image, mask, cfg: RefConfig):
    """Stack image (B,1,...) with the candidate mask (B,1,...) -> binary: 2 ch; multiclass: 1 + C one-hot."""
    import torch
    import torch.nn.functional as F

    if cfg.num_classes == 2:
        return torch.cat([image, (mask > 0).to(image.dtype)], dim=1)
    oh = F.one_hot(mask[:, 0].long().clamp(0, cfg.num_classes - 1), cfg.num_classes)
    oh = oh.movedim(-1, 1).to(image.dtype)
    return torch.cat([image, oh], dim=1)


def predict_prob(models: Sequence, image: np.ndarray, cfg: RefConfig, device, tta: bool = True, stitch_device=None,
                 cond_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Ensemble/TTA-averaged softmax probabilities.

    For critic configs pass ``cond_mask`` (the candidate being judged).
    Returns float32 array: binary -> foreground prob with image shape; multiclass -> (C, *shape).
    """
    import torch

    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None, None].to(device)
    if cfg.critic:
        if cond_mask is None:
            raise ValueError("critic config requires cond_mask")
        m = torch.from_numpy(np.ascontiguousarray(cond_mask, dtype=np.uint8))[None, None].to(device)
        x = critic_input(x, m, cfg)
    dtype = amp_dtype(device)
    acc = None
    n = 0
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
        for model in models:
            for flips in _tta_flip_sets(cfg, tta):
                xi = torch.flip(x, flips) if flips else x
                if cfg.spatial_dims == 3:
                    from monai.inferers import sliding_window_inference

                    prob = sliding_window_inference(
                        xi, roi_size=cfg.patch_size, sw_batch_size=cfg.sw_batch_size,
                        predictor=lambda t, m=model: torch.softmax(m(t).float(), dim=1),
                        overlap=0.25, mode="gaussian", device=stitch_device,
                    )
                else:
                    prob = _predict_2d_padded(model, xi)
                prob = prob.float()
                if flips:
                    prob = torch.flip(prob, flips)
                acc = prob if acc is None else acc + prob
                n += 1
    acc = (acc / n)[0]
    out = acc[1] if cfg.num_classes == 2 else acc
    return out.cpu().numpy().astype(np.float32, copy=False)


def _predict_2d_padded(model, x):
    """Full-image 2D forward pass, padding H/W to a multiple of 32 (UNet requirement)."""
    import torch
    import torch.nn.functional as F

    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
    return torch.softmax(model(xp).float(), dim=1)[..., :h, :w]


# --------------------------------------------------------------------------------------
# Consensus-free candidate scoring (torch; works on CPU or CUDA tensors)
# --------------------------------------------------------------------------------------

_EPS = 1e-6


def score_binary_candidate(mask, prob) -> Dict[str, float]:
    """Agreement of one binary mask with the reference foreground probability.

    ref_soft_dice : soft Dice(mask, p)
    ref_hard_dice : Dice(mask, p > 0.5)
    ref_conf_dice : Dice weighted by reference confidence |2p - 1| (ignores ambiguous voxels)
    ref_fp_frac   : expected false-positive mass  sum(m (1-p)) / sum(p)
    ref_fn_frac   : expected false-negative mass  sum((1-m) p) / sum(p)
    """
    import torch

    m = torch.as_tensor(mask).to(torch.bool)
    p = torch.as_tensor(prob).float().to(m.device)
    mf = m.float()
    sm, sp = mf.sum(), p.sum()
    inter = (p * mf).sum()
    h = p > 0.5
    hf = h.float()
    inter_h = (m & h).float().sum()
    w = (2.0 * p - 1.0).abs()
    wm, wh, wmh = (w * mf).sum(), (w * hf).sum(), (w * (m & h).float()).sum()
    vals = {
        "ref_soft_dice": 2 * inter / (sm + sp + _EPS),
        "ref_hard_dice": 2 * inter_h / (sm + hf.sum() + _EPS),
        "ref_conf_dice": 2 * wmh / (wm + wh + _EPS),
        "ref_fp_frac": (sm - inter) / (sp + _EPS),
        "ref_fn_frac": (sp - inter) / (sp + _EPS),
    }
    out = {k: float(v) for k, v in vals.items()}
    out["ref_neg_err_frac"] = -(out["ref_fp_frac"] + out["ref_fn_frac"])
    return out


def score_multiclass_candidate(mask, prob, ignore_background: bool = True) -> Dict[str, float]:
    """Agreement of one label map (H, W) with reference class probabilities (C, H, W).

    Macro over classes present in the mask or the reference argmax (mirrors metrics.multiclass_dice).
    """
    import torch

    p = torch.as_tensor(prob).float()
    m = torch.as_tensor(mask).long().to(p.device)
    C = p.shape[0]
    h = p.argmax(0)
    conf = p.max(0).values
    start = 1 if ignore_background else 0
    soft, hard, confd = [], [], []
    out: Dict[str, float] = {}
    for c in range(start, C):
        mc = (m == c).float()
        hc = (h == c).float()
        pc = p[c]
        if mc.sum() == 0 and hc.sum() == 0:
            out[f"ref_dice_c{c}"] = float("nan")
            continue
        s = float(2 * (mc * pc).sum() / (mc.sum() + pc.sum() + _EPS))
        soft.append(s)
        hard.append(float(2 * (mc * hc).sum() / (mc.sum() + hc.sum() + _EPS)))
        confd.append(float(2 * (conf * mc * hc).sum() / ((conf * mc).sum() + (conf * hc).sum() + _EPS)))
        out[f"ref_dice_c{c}"] = s
    out["ref_soft_dice"] = float(np.mean(soft)) if soft else 1.0
    out["ref_hard_dice"] = float(np.mean(hard)) if hard else 1.0
    out["ref_conf_dice"] = float(np.mean(confd)) if confd else 1.0
    # Expected pixel error: mean over pixels of (1 - p[label]).
    p_lbl = torch.gather(p, 0, m.clamp(0, C - 1)[None])[0]
    out["ref_neg_err_frac"] = -float((1.0 - p_lbl).mean())
    return out


REF_SCORE_COLUMNS = ("ref_soft_dice", "ref_hard_dice", "ref_conf_dice", "ref_neg_err_frac")
