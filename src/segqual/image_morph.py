"""Phase 2 raw image-to-mask alignment and 2D/3D morphological/topological quality signals.

Strictly unsupervised: never accesses ground truth or candidate source metadata.
All returned metrics are oriented so that HIGHER values indicate BETTER predicted quality.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from .metrics import dice_binary

_STRUCT_3X3 = np.ones((3, 3), dtype=bool)
_STRUCT_4CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass
class _SliceImageStats:
    """Precomputed per-slice derivatives and texture maps shared across all K candidates."""

    img_norm: np.ndarray
    grad_mag: np.ndarray
    uy: np.ndarray
    ux: np.ndarray
    texture_stack: np.ndarray


def _robust_normalize_2d(img: np.ndarray) -> np.ndarray:
    """Percentile-clip [1, 99] and scale a 2D slice into float32 [0, 1]."""
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo, hi = np.percentile(arr, [1.0, 99.0])
    if hi <= lo:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = np.clip((arr - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
    return out.astype(np.float32, copy=False)


def _precompute_slice_stats(img_2d: np.ndarray) -> _SliceImageStats:
    """Precompute multi-scale image gradients and local texture descriptors once per slice."""
    img_norm = _robust_normalize_2d(img_2d)

    g_mags: List[np.ndarray] = []
    for sigma in (1.0, 2.0):
        gy = ndi.gaussian_filter(img_norm, sigma=sigma, order=[1, 0])
        gx = ndi.gaussian_filter(img_norm, sigma=sigma, order=[0, 1])
        mag = np.hypot(gx, gy)
        std = float(np.std(mag))
        if std > 1e-8:
            mag = (mag - float(np.mean(mag))) / std
        else:
            mag = mag - float(np.mean(mag))
        g_mags.append(mag.astype(np.float32, copy=False))
    grad_mag = (0.5 * (g_mags[0] + g_mags[1])).astype(np.float32, copy=False)

    gy15 = ndi.gaussian_filter(img_norm, sigma=1.5, order=[1, 0])
    gx15 = ndi.gaussian_filter(img_norm, sigma=1.5, order=[0, 1])
    norm15 = np.hypot(gx15, gy15) + np.float32(1e-8)
    uy = (gy15 / norm15).astype(np.float32, copy=False)
    ux = (gx15 / norm15).astype(np.float32, copy=False)

    local_mean = ndi.uniform_filter(img_norm, size=5).astype(np.float32, copy=False)
    local_sq = ndi.uniform_filter(img_norm * img_norm, size=5).astype(np.float32, copy=False)
    local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0)).astype(
        np.float32, copy=False
    )
    texture_stack = np.stack([local_mean, local_std, grad_mag], axis=0)

    return _SliceImageStats(
        img_norm=img_norm,
        grad_mag=grad_mag,
        uy=uy,
        ux=ux,
        texture_stack=texture_stack,
    )


def _label_transition_boundary(mask_2d: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels adjacent to a 4-neighbor label transition."""
    boundary = np.zeros(mask_2d.shape, dtype=bool)
    if mask_2d.shape[0] > 1:
        diff_y = mask_2d[:-1, :] != mask_2d[1:, :]
        boundary[:-1, :] |= diff_y
        boundary[1:, :] |= diff_y
    if mask_2d.shape[1] > 1:
        diff_x = mask_2d[:, :-1] != mask_2d[:, 1:]
        boundary[:, :-1] |= diff_x
        boundary[:, 1:] |= diff_x
    return boundary


def _region_r2(values: np.ndarray, labels: np.ndarray, num_classes: int) -> float:
    """Compute variance explained R^2 = 1 - SS_within / SS_total across present classes."""
    n = int(values.size)
    if n < 2:
        return 0.0
    v = values.astype(np.float64, copy=False)
    ss_total = float(np.sum((v - np.mean(v)) ** 2))
    if ss_total <= 1e-8:
        return 0.0

    counts = np.bincount(labels, minlength=num_classes)
    present = np.flatnonzero(counts)
    if len(present) < 2:
        return 0.0

    sums = np.bincount(labels, weights=v, minlength=num_classes)
    sum_sq = np.bincount(labels, weights=v * v, minlength=num_classes)
    ss_within = float(np.sum(sum_sq[present] - (sums[present] ** 2) / counts[present]))
    r2 = 1.0 - (ss_within / (ss_total + 1e-8))
    return float(np.clip(r2, 0.0, 1.0))


def _score_slice_image_alignment(
    stats: _SliceImageStats,
    mask_2d: np.ndarray,
    is_multiclass: bool,
    num_classes: int,
    roi_mask: Optional[np.ndarray],
) -> Dict[str, float]:
    """Compute classical image-to-mask gradient and region alignment on a single 2D slice."""
    boundary = _label_transition_boundary(mask_2d)
    if not np.any(boundary):
        return {
            "boundary_grad_contrast": 0.0,
            "boundary_grad_orient": 0.0,
            "region_intensity_r2": 0.0,
            "region_texture_r2": 0.0,
        }

    d2 = ndi.binary_dilation(boundary, iterations=2)
    d6 = ndi.binary_dilation(boundary, iterations=6)
    flank = d6 & (~d2)
    if np.any(flank):
        b_vals = stats.grad_mag[boundary]
        f_vals = stats.grad_mag[flank]
        grad_contrast = float((np.mean(b_vals) - np.mean(f_vals)) / (np.std(f_vals) + 1e-6))
    else:
        grad_contrast = 0.0

    # Gradient orientation alignment |(grad_mask . grad_image)| on boundary pixels.
    if is_multiclass:
        cls_orients: List[float] = []
        for cls_id in range(1, num_classes):
            ind = (mask_2d == cls_id).astype(np.float32)
            if not np.any(ind):
                continue
            gy_m = ndi.sobel(ind, axis=0)
            gx_m = ndi.sobel(ind, axis=1)
            norm_m = np.hypot(gx_m, gy_m)
            valid = boundary & (norm_m > 1e-6)
            if np.any(valid):
                cos_val = np.abs(
                    (gy_m[valid] * stats.uy[valid] + gx_m[valid] * stats.ux[valid]) / norm_m[valid]
                )
                cls_orients.append(float(np.mean(cos_val)))
        grad_orient = float(np.mean(cls_orients)) if cls_orients else 0.0
    else:
        ind = (mask_2d > 0).astype(np.float32)
        gy_m = ndi.sobel(ind, axis=0)
        gx_m = ndi.sobel(ind, axis=1)
        norm_m = np.hypot(gx_m, gy_m)
        valid = boundary & (norm_m > 1e-6)
        if np.any(valid):
            cos_val = np.abs(
                (gy_m[valid] * stats.uy[valid] + gx_m[valid] * stats.ux[valid]) / norm_m[valid]
            )
            grad_orient = float(np.mean(cos_val))
        else:
            grad_orient = 0.0

    if roi_mask is not None and np.any(roi_mask):
        labels_roi = mask_2d[roi_mask].astype(np.int64, copy=False)
        int_vals = stats.img_norm[roi_mask]
        tex_vals = [stats.texture_stack[c][roi_mask] for c in range(stats.texture_stack.shape[0])]
    else:
        labels_roi = mask_2d.ravel().astype(np.int64, copy=False)
        int_vals = stats.img_norm.ravel()
        tex_vals = [stats.texture_stack[c].ravel() for c in range(stats.texture_stack.shape[0])]

    intensity_r2 = _region_r2(int_vals, labels_roi, num_classes=num_classes)
    texture_r2 = float(
        np.mean([_region_r2(tv, labels_roi, num_classes=num_classes) for tv in tex_vals])
    )

    return {
        "boundary_grad_contrast": grad_contrast,
        "boundary_grad_orient": grad_orient,
        "region_intensity_r2": intensity_r2,
        "region_texture_r2": texture_r2,
    }


def _compute_2d_multiclass_morphology(mask_2d: np.ndarray, num_classes: int) -> Dict[str, float]:
    """Compute 2D multiclass morphology, speckle, smoothness, and Cryo-FIB topological priors."""
    total_cc = 0
    n_tiny = 0
    tiny_area = 0
    total_fg = 0

    cls_areas: Dict[int, int] = {}
    cls_labels: Dict[int, Tuple[np.ndarray, int, np.ndarray]] = {}
    morph_dices: List[float] = []
    roughness_vals: List[float] = []

    for cls_id in range(1, num_classes):
        m_c = mask_2d == cls_id
        area_c = int(np.count_nonzero(m_c))
        cls_areas[cls_id] = area_c
        if area_c == 0:
            continue
        total_fg += area_c

        lbl, n_comp = ndi.label(m_c, structure=_STRUCT_3X3)
        sizes = np.bincount(lbl.ravel())[1:]
        cls_labels[cls_id] = (lbl, n_comp, sizes)

        total_cc += n_comp
        tiny_mask = sizes <= 128
        n_tiny += int(np.count_nonzero(tiny_mask))
        tiny_area += int(np.sum(sizes[tiny_mask]))

        # Exact per-class binary open-then-close stability (never median-filter categorical IDs).
        cleaned = ndi.binary_closing(
            ndi.binary_opening(m_c, structure=_STRUCT_3X3), structure=_STRUCT_3X3
        )
        morph_dices.append(dice_binary(m_c, cleaned))

        # Interior boundary pixels relative to sqrt(area).
        eroded = ndi.binary_erosion(m_c, structure=_STRUCT_4CONN, border_value=1)
        boundary_px = int(np.count_nonzero(m_c & (~eroded)))
        roughness_vals.append(boundary_px / (float(np.sqrt(area_c)) + 1e-6))

    lamella_largest_frac = 0.0
    if 2 in cls_labels and cls_areas.get(2, 0) > 0:
        _, _, lam_sizes = cls_labels[2]
        lamella_largest_frac = float(np.max(lam_sizes)) / float(cls_areas[2])

    # Topology check: cracks (3) and GIS (1) should be adjacent to lamella (2), not floating.
    has_lamella = cls_areas.get(2, 0) > 0
    if has_lamella:
        lam_dil = ndi.binary_dilation(mask_2d == 2, iterations=3)
    else:
        lam_dil = None

    def _floating_frac(cls_id: int) -> float:
        if cls_id not in cls_labels or cls_areas.get(cls_id, 0) == 0:
            return 0.0
        if lam_dil is None:
            return 1.0
        lbl, n_comp, sizes = cls_labels[cls_id]
        touched = np.unique(lbl[lam_dil])
        touched_fg = touched[touched > 0]
        is_touched = np.zeros(n_comp + 1, dtype=bool)
        is_touched[touched_fg] = True
        floating_area = int(np.sum(sizes[~is_touched[1:]]))
        return float(floating_area) / float(cls_areas[cls_id])

    floating_crack_frac = _floating_frac(3)
    floating_gis_frac = _floating_frac(1)
    topology_valid = 1.0 - 0.5 * (floating_crack_frac + floating_gis_frac)

    return {
        "neg_speckle_count_log": -float(np.log1p(n_tiny)),
        "neg_speckle_area_frac": -float(tiny_area / max(total_fg, 1)),
        "neg_frag_log": -float(np.log1p(total_cc)),
        "lamella_largest_cc_frac": lamella_largest_frac,
        "morph_stability": float(np.mean(morph_dices)) if morph_dices else 1.0,
        "topology_valid": float(topology_valid),
        "neg_boundary_roughness": -float(np.mean(roughness_vals)) if roughness_vals else 0.0,
    }


def _compute_3d_surface_to_volume_ratio(mask_3d: np.ndarray) -> float:
    """Compute exact 6-neighbor surface-area-to-volume ratio slice-by-slice without 3D copies."""
    z_dim = mask_3d.shape[0]
    m = mask_3d > 0
    vol = int(np.count_nonzero(m))
    if vol == 0:
        return 0.0

    area = 0
    for z in range(z_dim):
        sl = m[z]
        if sl.shape[0] > 1:
            area += int(np.count_nonzero(sl[1:, :] != sl[:-1, :]))
        if sl.shape[1] > 1:
            area += int(np.count_nonzero(sl[:, 1:] != sl[:, :-1]))
        area += int(np.count_nonzero(sl[0, :])) + int(np.count_nonzero(sl[-1, :]))
        area += int(np.count_nonzero(sl[:, 0])) + int(np.count_nonzero(sl[:, -1]))
        if z + 1 < z_dim:
            area += int(np.count_nonzero(m[z + 1] != sl))

    area += int(np.count_nonzero(m[0])) + int(np.count_nonzero(m[-1]))
    return float(area) / float(vol)


def _resolve_cuda_device(device: str) -> Any:
    if not device or not device.strip().lower().startswith("cuda"):
        return None
    try:
        import torch

        if torch.cuda.is_available():
            return torch.device(device)
    except Exception:
        return None
    return None


def _compute_3d_z_cont_and_sv_gpu(
    names: List[str],
    preds_dict: Dict[str, np.ndarray],
    torch_device: Any,
) -> Dict[str, Tuple[float, float]]:
    """Compute exact z_slice_continuity and 6-neighbor surface/volume ratio on GPU for all K masks."""
    import torch

    k = len(names)
    ref_shape = preds_dict[names[0]].shape
    z_dim, h, w = ref_shape

    m = torch.empty((k, z_dim, h, w), dtype=torch.bool, device=torch_device)
    for i, name in enumerate(names):
        arr = np.ascontiguousarray(preds_dict[name] > 0, dtype=bool)
        m[i].copy_(torch.from_numpy(arr))

    if z_dim > 1:
        a = m[:, :-1]
        b = m[:, 1:]
        sa = a.sum(dim=(2, 3), dtype=torch.float32)
        sb = b.sum(dim=(2, 3), dtype=torch.float32)
        inter = (a & b).sum(dim=(2, 3), dtype=torch.float32)
        denom = sa + sb
        valid = denom > 0
        dices = torch.where(valid, (2.0 * inter) / denom.clamp_min(1.0), torch.zeros_like(denom))
        n_valid = valid.sum(dim=1)
        z_cont = torch.where(
            n_valid > 0, dices.sum(dim=1) / n_valid.clamp_min(1).float(), torch.ones(k, device=torch_device)
        )
        del a, b, sa, sb, inter, denom, valid, dices, n_valid
    else:
        z_cont = torch.ones(k, dtype=torch.float32, device=torch_device)

    vol = m.sum(dim=(1, 2, 3), dtype=torch.float64)
    area = torch.zeros(k, dtype=torch.float64, device=torch_device)
    if h > 1:
        area += (m[:, :, 1:, :] != m[:, :, :-1, :]).sum(dim=(1, 2, 3), dtype=torch.float64)
    if w > 1:
        area += (m[:, :, :, 1:] != m[:, :, :, :-1]).sum(dim=(1, 2, 3), dtype=torch.float64)
    if z_dim > 1:
        area += (m[:, 1:, :, :] != m[:, :-1, :, :]).sum(dim=(1, 2, 3), dtype=torch.float64)
    area += m[:, :, 0, :].sum(dim=(1, 2), dtype=torch.float64) + m[:, :, -1, :].sum(
        dim=(1, 2), dtype=torch.float64
    )
    area += m[:, :, :, 0].sum(dim=(1, 2), dtype=torch.float64) + m[:, :, :, -1].sum(
        dim=(1, 2), dtype=torch.float64
    )
    area += m[:, 0, :, :].sum(dim=(1, 2), dtype=torch.float64) + m[:, -1, :, :].sum(
        dim=(1, 2), dtype=torch.float64
    )
    sv = torch.where(vol > 0, area / vol.clamp_min(1.0), torch.zeros_like(vol))
    del m, vol, area

    z_cont_cpu = z_cont.cpu().numpy()
    sv_cpu = sv.cpu().numpy()
    del z_cont, sv
    return {name: (float(z_cont_cpu[i]), float(sv_cpu[i])) for i, name in enumerate(names)}


def _compute_3d_binary_morphology(
    mask_3d: np.ndarray,
    sampled_z: Sequence[int],
    precomputed_z_cont: Optional[float] = None,
    precomputed_sv: Optional[float] = None,
) -> Dict[str, float]:
    """Compute 3D Z-continuity, surface/volume ratio, 2D slice stability, and speckle metrics."""
    z_dim = mask_3d.shape[0]

    if precomputed_z_cont is not None:
        z_continuity = precomputed_z_cont
    else:
        pair_dices: List[float] = []
        for z in range(z_dim - 1):
            a = mask_3d[z] > 0
            b = mask_3d[z + 1] > 0
            if not np.any(a) and not np.any(b):
                continue
            pair_dices.append(dice_binary(a, b))
        z_continuity = float(np.mean(pair_dices)) if pair_dices else 1.0

    sv_ratio = precomputed_sv if precomputed_sv is not None else _compute_3d_surface_to_volume_ratio(mask_3d)

    # 2D morphological stability on sampled slices containing foreground.
    stab_vals: List[float] = []
    slice_speckle_fracs: List[float] = []
    for z in sampled_z:
        sl = mask_3d[int(z)] > 0
        sl_area = int(np.count_nonzero(sl))
        if sl_area == 0:
            continue
        cleaned = ndi.binary_closing(
            ndi.binary_opening(sl, structure=_STRUCT_3X3), structure=_STRUCT_3X3
        )
        stab_vals.append(dice_binary(sl, cleaned))

        lbl2, _ = ndi.label(sl, structure=_STRUCT_3X3)
        sizes2 = np.bincount(lbl2.ravel())[1:]
        tiny2 = int(np.sum(sizes2[sizes2 <= 32]))
        slice_speckle_fracs.append(float(tiny2) / float(sl_area))
    morph_stability = float(np.mean(stab_vals)) if stab_vals else 1.0

    if mask_3d.size <= 40_000_000:
        lbl3, n_comp = ndi.label(mask_3d > 0)
        sizes3 = np.bincount(lbl3.ravel())[1:]
        total_fg = int(np.sum(sizes3))
        tiny_mask = sizes3 <= 64
        n_tiny = int(np.count_nonzero(tiny_mask))
        tiny_area = int(np.sum(sizes3[tiny_mask]))
        speckle_area_frac = float(tiny_area / max(total_fg, 1))
    else:
        sub = mask_3d[::2, ::2, ::2] > 0
        lbl3, n_comp = ndi.label(sub)
        sizes3 = np.bincount(lbl3.ravel())[1:]
        total_fg = int(np.sum(sizes3))
        tiny_mask = sizes3 <= 16
        n_tiny = int(np.count_nonzero(tiny_mask))
        tiny_area = int(np.sum(sizes3[tiny_mask]))
        sub_frac = float(tiny_area / max(total_fg, 1))
        if slice_speckle_fracs:
            speckle_area_frac = 0.5 * (sub_frac + float(np.mean(slice_speckle_fracs)))
        else:
            speckle_area_frac = sub_frac

    return {
        "z_slice_continuity": z_continuity,
        "neg_surface_vol_ratio": -sv_ratio,
        "morph_stability": morph_stability,
        "neg_speckle_count_log": -float(np.log1p(n_tiny)),
        "neg_speckle_area_frac": -speckle_area_frac,
        "neg_frag_log": -float(np.log1p(n_comp)),
    }


def compute_image_morph_features(
    raw_slices: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    is_multiclass: bool,
    num_classes: int = 2,
    z_indices: Optional[np.ndarray] = None,
    fg_union_mask: Optional[np.ndarray] = None,
    device: str = "cpu",
    num_workers: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Compute raw-image alignment and morphological/topological quality features per candidate.

    Args:
        raw_slices: Raw image (H, W) or (1, H, W) for 2D, or (S, H, W) matching `z_indices` for 3D.
        preds_dict: Candidate segmentation masks {name: ndarray} of shape (H, W) or (Z, H, W).
        is_multiclass: Whether masks contain categorical class IDs.
        num_classes: Number of classes (2 for binary, 5 for Cryo-FIB).
        z_indices: Indices along Z corresponding to `raw_slices` when masks are 3D.
        fg_union_mask: Optional candidate-union foreground mask used to define local ROIs in 3D.
        device: 'cpu' or 'cuda' (accelerates 3D Z-continuity and surface/volume computation).
        num_workers: Number of worker threads for per-candidate scipy/numpy computation.

    Returns:
        Dictionary mapping candidate name -> feature dictionary (higher = better quality).
    """
    names = list(preds_dict.keys())
    if not names:
        return {}
    ref_mask = preds_dict[names[0]]

    if ref_mask.ndim == 2:
        raw_2d = np.squeeze(raw_slices)
        if raw_2d.ndim == 3 and raw_2d.shape[0] == 1:
            raw_2d = raw_2d[0]
        if raw_2d.shape[:2] != ref_mask.shape:
            raise ValueError(
                f"2D raw_slices shape {raw_2d.shape} does not match mask shape {ref_mask.shape}."
            )
        slice_stats = _precompute_slice_stats(raw_2d)

        roi_2d: Optional[np.ndarray] = None
        if not is_multiclass:
            union_2d = (
                fg_union_mask
                if fg_union_mask is not None
                else np.any(np.stack([preds_dict[n] > 0 for n in names], axis=0), axis=0)
            )
            if np.any(union_2d):
                roi_2d = ndi.binary_dilation(union_2d, iterations=12)

        def _worker_2d(name: str) -> Dict[str, float]:
            m = preds_dict[name]
            img_feats = _score_slice_image_alignment(
                slice_stats, m, is_multiclass=is_multiclass, num_classes=num_classes, roi_mask=roi_2d
            )
            if is_multiclass:
                morph_feats = _compute_2d_multiclass_morphology(m, num_classes=num_classes)
            else:
                m_bin = m > 0
                lbl, n_comp = ndi.label(m_bin, structure=_STRUCT_3X3)
                sizes = np.bincount(lbl.ravel())[1:]
                total_fg = int(np.sum(sizes))
                tiny_mask = sizes <= 32
                cleaned = ndi.binary_closing(
                    ndi.binary_opening(m_bin, structure=_STRUCT_3X3), structure=_STRUCT_3X3
                )
                morph_feats = {
                    "morph_stability": dice_binary(m_bin, cleaned),
                    "neg_speckle_count_log": -float(np.log1p(np.count_nonzero(tiny_mask))),
                    "neg_speckle_area_frac": -float(np.sum(sizes[tiny_mask]) / max(total_fg, 1)),
                    "neg_frag_log": -float(np.log1p(n_comp)),
                }
            return {**img_feats, **morph_feats}

        if num_workers > 1 and len(names) > 1:
            with ThreadPoolExecutor(max_workers=min(num_workers, len(names))) as pool:
                vals = list(pool.map(_worker_2d, names))
            return {name: val for name, val in zip(names, vals)}
        return {name: _worker_2d(name) for name in names}

    if ref_mask.ndim == 3:
        slices_3d = np.asarray(raw_slices)
        if slices_3d.ndim == 2:
            slices_3d = slices_3d[None, ...]
        if z_indices is None:
            if slices_3d.shape[0] == ref_mask.shape[0]:
                z_idx_arr = np.arange(ref_mask.shape[0], dtype=int)
            else:
                raise ValueError(
                    "z_indices must be provided when raw_slices is a subset of 3D slices."
                )
        else:
            z_idx_arr = np.asarray(z_indices, dtype=int)

        if slices_3d.shape[0] != len(z_idx_arr):
            raise ValueError(
                f"raw_slices count ({slices_3d.shape[0]}) != len(z_indices) ({len(z_idx_arr)})."
            )

        stats_list = [_precompute_slice_stats(slices_3d[i]) for i in range(len(z_idx_arr))]
        roi_list: List[Optional[np.ndarray]] = []
        for z in z_idx_arr:
            if fg_union_mask is not None:
                u2 = fg_union_mask[int(z)] > 0
            else:
                u2 = np.any(np.stack([preds_dict[n][int(z)] > 0 for n in names], axis=0), axis=0)
            roi_list.append(ndi.binary_dilation(u2, iterations=12) if np.any(u2) else None)

        torch_device = _resolve_cuda_device(device)
        gpu_3d_stats = (
            _compute_3d_z_cont_and_sv_gpu(names, preds_dict, torch_device)
            if torch_device is not None
            else {}
        )

        def _worker_3d(name: str) -> Dict[str, float]:
            vol = preds_dict[name]
            slice_aligns: List[Dict[str, float]] = []
            for s_i, z in enumerate(z_idx_arr):
                m2 = vol[int(z)]
                if not np.any(m2) and roi_list[s_i] is None:
                    continue
                slice_aligns.append(
                    _score_slice_image_alignment(
                        stats_list[s_i],
                        m2,
                        is_multiclass=is_multiclass,
                        num_classes=num_classes,
                        roi_mask=roi_list[s_i],
                    )
                )

            if slice_aligns:
                align_agg = {
                    k: float(np.mean([d[k] for d in slice_aligns]))
                    for k in slice_aligns[0].keys()
                }
            else:
                align_agg = {
                    "boundary_grad_contrast": 0.0,
                    "boundary_grad_orient": 0.0,
                    "region_intensity_r2": 0.0,
                    "region_texture_r2": 0.0,
                }

            zc, sv = gpu_3d_stats.get(name, (None, None))
            morph_3d = _compute_3d_binary_morphology(
                vol, z_idx_arr, precomputed_z_cont=zc, precomputed_sv=sv
            )
            return {**align_agg, **morph_3d}

        if num_workers > 1 and len(names) > 1:
            with ThreadPoolExecutor(max_workers=min(num_workers, len(names))) as pool:
                vals = list(pool.map(_worker_3d, names))
            return {name: val for name, val in zip(names, vals)}
        return {name: _worker_3d(name) for name in names}

    raise ValueError(f"Unsupported mask dimensionality {ref_mask.ndim}; expected 2 or 3.")
