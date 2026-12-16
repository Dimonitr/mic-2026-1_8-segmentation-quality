"""Augmentation-consistency checks of our own networks (after Sayed et al., Tomography 2024).

The networks are run on perturbed copies of the image (an in-plane rotation plus intensity changes
outside the training augmentation range), the outputs are rotated back, and compared with the
unperturbed output inside the region that stayed in the field of view.

* Reference stability (per ROI): how much the reference segmentation changes. Low agreement means
  the reference network, and the critic built on the same data, may be unreliable for that ROI.
* Critic spread (per candidate): spread of the critic-estimated Dice over perturbations, i.e. an
  error bar on the quality estimate.

Training augmentations were flips, 90-degree rotations, intensity scale +-15%, shift +-0.1,
gamma 0.7-1.5, light Gaussian smoothing and noise (std 0.05). The perturbations below use arbitrary
angles, and gamma/noise ranges that extend beyond those.

Spatial error-map evaluation against GT (AUROC/AP of the critic error map) also lives here so the
review script and the stability script share one definition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

from .metrics import compute_spatial_error_metrics
from .reference_seg import RefConfig, critic_input


@dataclass
class Perturbation:
    angle_deg: float
    gamma: float
    noise_std: float
    blur_sigma: float


def sample_perturbations(k: int, seed: int, max_angle: float = 30.0) -> List[Perturbation]:
    """k perturbations; angle magnitude >= 5 degrees so every copy is geometrically different."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        angle = rng.uniform(5.0, max_angle) * rng.choice([-1.0, 1.0])
        gamma = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        noise = rng.uniform(0.03, 0.12)
        blur = rng.uniform(0.5, 1.5) if rng.random() < 0.5 else 0.0
        out.append(Perturbation(float(angle), gamma, float(noise), float(blur)))
    return out


def _rotate(t, angle_deg: float, spatial_dims: int, mode: str):
    """In-plane rotation (last two axes) of a channel-first tensor (C, *spatial) with MONAI."""
    from monai.transforms import Rotate

    a = np.deg2rad(angle_deg)
    angle = a if spatial_dims == 2 else (a, 0.0, 0.0)
    r = Rotate(angle=angle, keep_size=True, mode=mode, padding_mode="zeros", align_corners=False)
    out = r(t)
    return out.as_tensor() if hasattr(out, "as_tensor") else out


def perturb_image(img, p: Perturbation, spatial_dims: int, seed: int):
    """img: (1, *spatial) float tensor in [0, 1] on the GPU -> perturbed, rotated copy."""
    import torch
    from monai.transforms import GaussianSmooth

    x = img.clamp(0, 1) ** p.gamma
    if p.blur_sigma > 0:
        x = GaussianSmooth(sigma=p.blur_sigma)(x)
        x = x.as_tensor() if hasattr(x, "as_tensor") else x
    g = torch.Generator(device=x.device).manual_seed(seed)
    x = x + p.noise_std * torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)
    return _rotate(x.clamp(0, 1), p.angle_deg, spatial_dims, "bilinear")


def valid_region(shape, p: Perturbation, spatial_dims: int, device, erode: int = 4):
    """Voxels that stay inside the field of view after rotating there and back (bool, spatial)."""
    import torch
    import torch.nn.functional as F

    ones = torch.ones((1, *shape), device=device)
    v = _rotate(_rotate(ones, p.angle_deg, spatial_dims, "bilinear"), -p.angle_deg, spatial_dims, "bilinear")
    v = v > 0.999
    if erode:  # drop the interpolation rim
        k = 2 * erode + 1
        if spatial_dims == 2:
            v = -F.max_pool2d(-(v.float()[None]), k, 1, erode)[0] > 0.5
        else:  # in-plane erosion only
            vf = v.float()[0][:, None]  # (Z, 1, Y, X)
            v = (-F.max_pool2d(-vf, k, 1, erode) > 0.5)[:, 0][None]
    return v[0]


def predict_perturbed(models, image_t, cfg: RefConfig, device, p: Perturbation, seed: int,
                      cond_mask_t=None):
    """Run models on a perturbed copy and rotate the probabilities back.

    image_t: (*spatial) float tensor on device; cond_mask_t: (*spatial) uint8 for critic configs.
    Returns probabilities in the original frame: binary (*spatial) / multiclass (C, *spatial).
    """
    import torch

    sd = cfg.spatial_dims
    x = perturb_image(image_t[None].float(), p, sd, seed)  # (1, *spatial)
    if cfg.critic:
        m = _rotate(cond_mask_t[None].float(), p.angle_deg, sd, "nearest").round().to(torch.uint8)
        x = critic_input(x[None], m[None], cfg)[0]
    prob = _forward(models, x[None], cfg, device)[0]  # (C, *spatial)
    back = _rotate(prob, -p.angle_deg, sd, "bilinear")
    back = back / back.sum(0, keepdim=True).clamp_min(1e-6)
    return back[1] if cfg.num_classes == 2 else back


def _forward(models, x, cfg: RefConfig, device):
    """Ensemble-mean softmax for a prepared network input x (1, in_ch, *spatial); no TTA."""
    import torch

    from .reference_seg import _predict_2d_padded, amp_dtype

    acc = None
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype(device),
                                                enabled=device.type == "cuda"):
        for model in models:
            if cfg.spatial_dims == 3:
                from monai.inferers import sliding_window_inference

                prob = sliding_window_inference(
                    x, roi_size=cfg.patch_size, sw_batch_size=cfg.sw_batch_size,
                    predictor=lambda t, m=model: torch.softmax(m(t).float(), dim=1),
                    overlap=0.25, mode="gaussian",
                )
            else:
                prob = _predict_2d_padded(model, x)
            prob = prob.float()
            acc = prob if acc is None else acc + prob
    return acc / len(models)


def prob_agreement(p0, p1, valid, num_classes: int) -> Dict[str, float]:
    """Soft Dice between two probability outputs (binary: macro over foreground classes otherwise)
    and the fraction of foreground voxels whose hard label changes, inside `valid`."""
    import torch

    eps = 1e-6
    if num_classes == 2:
        a, b = p0[valid], p1[valid]
        soft = float(2 * (a * b).sum() / (a.sum() + b.sum() + eps))
        ha, hb = a > 0.5, b > 0.5
        fg = (ha | hb).sum().clamp_min(1)
        return {"soft_dice": soft, "hard_change": float((ha ^ hb).sum() / fg)}
    a, b = p0[:, valid], p1[:, valid]
    dices = []
    for c in range(1, num_classes):
        s = a[c].sum() + b[c].sum()
        if s > 1.0:
            dices.append(float(2 * (a[c] * b[c]).sum() / (s + eps)))
    ha, hb = a.argmax(0), b.argmax(0)
    fg = ((ha > 0) | (hb > 0)).sum().clamp_min(1)
    return {"soft_dice": float(np.mean(dices)) if dices else 1.0,
            "hard_change": float(((ha != hb) & ((ha > 0) | (hb > 0))).sum() / fg)}


# --------------------------------------------------------------------------------------
# Spatial evaluation of critic error maps against GT
# --------------------------------------------------------------------------------------

def error_map(mask: np.ndarray, q: np.ndarray, multiclass: bool) -> np.ndarray:
    """Critic-estimated error probability of a candidate. q: float probs (binary: fg prob with mask's
    shape; multiclass: (C, *shape))."""
    if multiclass:
        return 1.0 - np.take_along_axis(q, mask[None].astype(np.int64), axis=0)[0]
    return np.abs(mask.astype(np.float32) - q)


def spatial_error_eval(mask: np.ndarray, q: np.ndarray, gt: np.ndarray, multiclass: bool,
                       z_step: int = 4) -> Dict[str, float]:
    """AUROC/AP of the critic error map vs the true error (mask != GT).

    3D: every z_step-th slice. Binary ROI: candidate or critic foreground, dilated by 3 voxels (no GT
    involved), so the huge, trivially-correct background does not inflate the numbers.
    """
    from scipy import ndimage as ndi

    if mask.ndim == 3:
        mask, g = mask[::z_step], gt[::z_step]
        q = q[:, ::z_step] if multiclass else q[::z_step]
    else:
        g = gt
    err = error_map(mask, q, multiclass)
    roi = None if multiclass else ndi.binary_dilation((mask > 0) | (q > 0.5), iterations=3)
    return compute_spatial_error_metrics(err, mask != g, roi_mask=roi)


def perturbation_record(p: Perturbation) -> Dict[str, float]:
    return asdict(p)


__all__ = [
    "Perturbation", "sample_perturbations", "perturb_image", "valid_region", "predict_perturbed",
    "prob_agreement", "error_map", "spatial_error_eval", "perturbation_record",
]
