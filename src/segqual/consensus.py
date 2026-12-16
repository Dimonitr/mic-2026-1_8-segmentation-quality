"""Phase 1 consensus-only segmentation quality baselines (strictly no ground-truth access)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class ConsensusResult:
    """Outputs of Phase 1 consensus baselines for a single sample."""

    method_scores: Dict[str, Dict[str, float]]
    entropy_map: np.ndarray
    fg_union_mask: np.ndarray
    majority_mask: np.ndarray
    staple_mask: np.ndarray
    sample_metrics: Dict[str, float]
    staple_params: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _binary_entropy_lut(num_raters: int) -> np.ndarray:
    """Build normalized [0, 1] binary entropy lookup table indexed by vote_sum."""
    probs = np.arange(num_raters + 1, dtype=np.float64) / float(num_raters)
    lut = np.zeros(num_raters + 1, dtype=np.float32)
    valid = (probs > 0.0) & (probs < 1.0)
    p = probs[valid]
    lut[valid] = (-(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))).astype(np.float32)
    return lut


def _binary_entropy_map(vote_sum: np.ndarray, num_raters: int) -> np.ndarray:
    """Compute normalized [0, 1] binary vote entropy via a fast lookup table."""
    return _binary_entropy_lut(num_raters)[vote_sum]


def _multiclass_entropy_map(
    counts: np.ndarray, num_raters: int, num_classes: int
) -> np.ndarray:
    """Compute normalized [0, 1] multiclass vote entropy from (C, H, W) vote counts."""
    probs = counts.astype(np.float32) / float(num_raters)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(probs > 0, np.log2(probs), 0.0)
    entropy = -np.sum(probs * log_p, axis=0)
    max_bits = float(np.log2(min(num_raters, num_classes)))
    if max_bits > 0.0:
        entropy /= max_bits
    return np.clip(entropy, 0.0, 1.0).astype(np.float32, copy=False)


def _pairwise_dice_from_patterns(
    obs_active: np.ndarray,
    weights: np.ndarray,
    is_multiclass: bool,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact K x K pairwise Dice matrix and per-rater foreground counts from pattern histogram."""
    k = obs_active.shape[0]
    fg_volumes = np.array(
        [float(np.sum(weights[obs_active[i] > 0])) for i in range(k)], dtype=np.float64
    )
    mat = np.eye(k, dtype=np.float64)

    if not is_multiclass:
        for i in range(k):
            pi = obs_active[i] > 0
            vi = fg_volumes[i]
            for j in range(i + 1, k):
                pj = obs_active[j] > 0
                vj = fg_volumes[j]
                if vi == 0.0 and vj == 0.0:
                    d = 1.0
                elif vi == 0.0 or vj == 0.0:
                    d = 0.0
                else:
                    inter = float(np.sum(weights[pi & pj]))
                    d = (2.0 * inter) / (vi + vj)
                mat[i, j] = d
                mat[j, i] = d
        return mat, fg_volumes

    for i in range(k):
        oi = obs_active[i]
        for j in range(i + 1, k):
            oj = obs_active[j]
            cls_scores = []
            for cls_id in range(1, num_classes):
                ci = oi == cls_id
                cj = oj == cls_id
                si = float(np.sum(weights[ci]))
                sj = float(np.sum(weights[cj]))
                if si == 0.0 and sj == 0.0:
                    continue
                inter = float(np.sum(weights[ci & cj]))
                cls_scores.append((2.0 * inter) / (si + sj))
            d = float(np.mean(cls_scores)) if cls_scores else 1.0
            mat[i, j] = d
            mat[j, i] = d
    return mat, fg_volumes


def _staple_binary_weighted(
    obs_active: np.ndarray,
    weights: np.ndarray,
    total_voxels: int,
    max_iter: int = 30,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact log-space binary STAPLE EM over compressed observation patterns.

    Args:
        obs_active: uint8 array of shape (K, M) with values in {0, 1}.
        weights: float64 voxel counts per pattern, shape (M,).
        total_voxels: Sum of weights across all patterns.

    Returns:
        w_pat: Posterior P(T=1 | pattern) of shape (M,).
        p: Estimated sensitivity per rater, shape (K,).
        q: Estimated specificity per rater, shape (K,).
    """
    k, m_count = obs_active.shape
    fg_counts = np.array(
        [float(np.sum(weights[obs_active[i] > 0])) for i in range(k)], dtype=np.float64
    )
    if float(np.sum(fg_counts)) == 0.0:
        return (
            np.zeros(m_count, dtype=np.float64),
            np.ones(k, dtype=np.float64),
            np.ones(k, dtype=np.float64),
        )

    p = np.full(k, 0.85, dtype=np.float64)
    q = np.full(k, 0.98, dtype=np.float64)
    pi = float(np.clip(np.mean(fg_counts) / float(total_voxels), 1e-5, 0.5))

    w_pat = np.zeros(m_count, dtype=np.float64)
    for _ in range(max_iter):
        p_old = p.copy()
        q_old = q.copy()

        log_p = np.log(p)
        log_1mp = np.log(1.0 - p)
        log_q = np.log(q)
        log_1mq = np.log(1.0 - q)

        log_a = np.full(m_count, np.log(pi), dtype=np.float64)
        log_b = np.full(m_count, np.log(1.0 - pi), dtype=np.float64)
        for idx in range(k):
            pos = obs_active[idx] > 0
            log_a += np.where(pos, log_p[idx], log_1mp[idx])
            log_b += np.where(pos, log_1mq[idx], log_q[idx])

        diff = np.clip(log_b - log_a, -60.0, 60.0)
        w_pat = 1.0 / (1.0 + np.exp(diff))

        weighted_t1 = weights * w_pat
        weighted_t0 = weights * (1.0 - w_pat)
        sum_t1 = float(np.sum(weighted_t1))
        sum_t0 = float(np.sum(weighted_t0))

        pi = float(np.clip(sum_t1 / float(total_voxels), 1e-6, 1.0 - 1e-6))

        for idx in range(k):
            pos = obs_active[idx] > 0
            tp_i = float(np.sum(weighted_t1[pos]))
            tn_i = float(np.sum(weighted_t0[~pos]))
            p[idx] = np.clip(tp_i / max(sum_t1, 1e-12), 1e-4, 1.0 - 1e-4)
            q[idx] = np.clip(tn_i / max(sum_t0, 1e-12), 1e-4, 1.0 - 1e-4)

        if max(float(np.max(np.abs(p - p_old))), float(np.max(np.abs(q - q_old)))) < tol:
            break

    return w_pat, p, q


def _staple_multiclass_weighted(
    obs_active: np.ndarray,
    weights: np.ndarray,
    total_pixels: int,
    num_classes: int,
    max_iter: int = 30,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact log-space multiclass STAPLE EM over compressed observation patterns."""
    k, m_count = obs_active.shape

    class_counts = np.zeros(num_classes, dtype=np.float64)
    for idx in range(k):
        for cls_id in range(num_classes):
            class_counts[cls_id] += float(np.sum(weights[obs_active[idx] == cls_id]))
    pi = np.clip(class_counts / float(k * total_pixels), 1e-5, 1.0)
    pi /= np.sum(pi)

    theta = np.full(
        (k, num_classes, num_classes), 0.15 / max(num_classes - 1, 1), dtype=np.float64
    )
    for idx in range(k):
        np.fill_diagonal(theta[idx], 0.85)

    w_pat = np.zeros((m_count, num_classes), dtype=np.float64)
    for _ in range(max_iter):
        theta_old = theta.copy()

        log_theta = np.log(np.clip(theta, 1e-8, 1.0))
        log_w = np.broadcast_to(np.log(np.clip(pi, 1e-8, 1.0)), (m_count, num_classes)).copy()
        for idx in range(k):
            log_w += log_theta[idx][:, obs_active[idx]].T

        log_w -= np.max(log_w, axis=1, keepdims=True)
        np.exp(log_w, out=log_w)
        log_w /= np.sum(log_w, axis=1, keepdims=True)
        w_pat = log_w

        weighted_w = w_pat * weights[:, None]
        class_mass = np.sum(weighted_w, axis=0)
        pi = np.clip(class_mass / float(total_pixels), 1e-6, 1.0)
        pi /= np.sum(pi)

        for idx in range(k):
            obs_k = obs_active[idx]
            for obs_c in range(num_classes):
                mask_c = obs_k == obs_c
                if np.any(mask_c):
                    theta[idx, :, obs_c] = np.sum(weighted_w[mask_c], axis=0)
                else:
                    theta[idx, :, obs_c] = 0.0
            theta[idx] = theta[idx] / np.maximum(class_mass[:, None], 1e-12)
            theta[idx] = np.clip(theta[idx], 1e-4, 1.0)
            theta[idx] /= np.sum(theta[idx], axis=1, keepdims=True)

        if float(np.max(np.abs(theta - theta_old))) < tol:
            break

    return w_pat, theta


def _compute_binary_pattern_stats(
    names: List[str],
    pattern_counts: np.ndarray,
    total_voxels: int,
) -> Tuple[Dict[str, Dict[str, float]], float, float, np.ndarray, Dict[str, Dict[str, float]]]:
    """Compute binary pairwise Dice, LOO Dice, STAPLE scores, and STAPLE LUT from pattern counts."""
    k = len(names)
    num_patterns = 1 << k
    active_codes = np.flatnonzero(pattern_counts)
    active_counts = pattern_counts[active_codes].astype(np.float64)
    obs_active = np.stack(
        [((active_codes >> i) & 1).astype(np.uint8) for i in range(k)], axis=0
    )

    pair_mat, fg_volumes = _pairwise_dice_from_patterns(
        obs_active, active_counts, is_multiclass=False, num_classes=2
    )
    mean_pairwise_scores: Dict[str, float] = {}
    off_diag_vals: List[float] = []
    for i, name in enumerate(names):
        others = [pair_mat[i, j] for j in range(k) if j != i]
        mean_pairwise_scores[name] = float(np.mean(others))
        off_diag_vals.extend(others)
    disagreement_score = 1.0 - float(np.mean(off_diag_vals))
    fg_volume_cv = float(np.std(fg_volumes) / (np.mean(fg_volumes) + 1e-8))

    active_votes = np.sum(obs_active, axis=0)
    loo_thresh = k // 2
    loo_scores: Dict[str, float] = {}
    for i, name in enumerate(names):
        c_pos = obs_active[i] > 0
        l_pos = (active_votes - obs_active[i]) >= loo_thresh
        c_sum = float(np.sum(active_counts[c_pos]))
        l_sum = float(np.sum(active_counts[l_pos]))
        if c_sum == 0.0 and l_sum == 0.0:
            loo_scores[name] = 1.0
        elif c_sum == 0.0 or l_sum == 0.0:
            loo_scores[name] = 0.0
        else:
            inter = float(np.sum(active_counts[c_pos & l_pos]))
            loo_scores[name] = (2.0 * inter) / (c_sum + l_sum)

    w_pat, sens, spec = _staple_binary_weighted(
        obs_active, active_counts, total_voxels=total_voxels
    )
    weighted_w = active_counts * w_pat
    sum_w_total = float(np.sum(weighted_w))

    staple_scores: Dict[str, float] = {}
    staple_params: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(names):
        c_pos = obs_active[i] > 0
        c_sum = fg_volumes[i]
        if sum_w_total + c_sum == 0.0:
            staple_scores[name] = 1.0
        else:
            inter = float(np.sum(weighted_w[c_pos]))
            staple_scores[name] = (2.0 * inter) / (sum_w_total + c_sum)
        staple_params[name] = {"sensitivity": float(sens[i]), "specificity": float(spec[i])}

    staple_lut = np.zeros(num_patterns, dtype=np.uint8)
    staple_lut[active_codes] = (w_pat >= 0.5).astype(np.uint8)
    method_scores = {
        "mean_pairwise_dice": mean_pairwise_scores,
        "loo_majority_dice": loo_scores,
        "staple_soft_dice": staple_scores,
    }
    return method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params


def _run_binary_consensus(
    names: List[str], masks: List[np.ndarray]
) -> ConsensusResult:
    """Memory-safe binary consensus via slice-wise K-bit pattern histogram compression."""
    k = len(masks)
    if k > 16:
        raise ValueError(f"Binary pattern compression supports up to 16 raters, got {k}.")

    shape = masks[0].shape
    total_voxels = int(masks[0].size)
    num_patterns = 1 << k

    vote_sum = np.zeros(shape, dtype=np.uint8)
    pattern_counts = np.zeros(num_patterns, dtype=np.int64)

    slices = [z for z in range(shape[0])] if len(shape) == 3 else [slice(None)]
    for sl in slices:
        sub_shape = masks[0][sl].shape
        code = np.zeros(sub_shape, dtype=np.uint16)
        vs = np.zeros(sub_shape, dtype=np.uint8)
        for i in range(k):
            mi = masks[i][sl]
            vs += mi
            code |= mi.astype(np.uint16) << i
        vote_sum[sl] = vs
        pattern_counts += np.bincount(code.ravel(), minlength=num_patterns)

    method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params = (
        _compute_binary_pattern_stats(names, pattern_counts, total_voxels=total_voxels)
    )

    staple_mask = np.zeros(shape, dtype=np.uint8)
    for sl in slices:
        sub_shape = masks[0][sl].shape
        code = np.zeros(sub_shape, dtype=np.uint16)
        for i in range(k):
            code |= masks[i][sl].astype(np.uint16) << i
        staple_mask[sl] = staple_lut[code]

    fg_union_mask = vote_sum > 0
    maj_thresh = (k // 2) + 1 if k % 2 == 0 else (k + 1) // 2
    majority_mask = (vote_sum >= maj_thresh).astype(np.uint8)
    entropy_map = _binary_entropy_map(vote_sum, num_raters=k)

    n_fg = int(np.count_nonzero(fg_union_mask))
    mean_fg_entropy = float(np.mean(entropy_map[fg_union_mask])) if n_fg > 0 else 0.0

    return ConsensusResult(
        method_scores=method_scores,
        entropy_map=entropy_map,
        fg_union_mask=fg_union_mask,
        majority_mask=majority_mask,
        staple_mask=staple_mask,
        sample_metrics={
            "mean_fg_entropy": mean_fg_entropy,
            "disagreement_score": disagreement_score,
            "fg_volume_cv": fg_volume_cv,
            "fg_union_fraction": float(n_fg / float(total_voxels)),
        },
        staple_params=staple_params,
    )


def _run_binary_consensus_gpu(
    names: List[str], masks: List[np.ndarray], torch_device: Any
) -> ConsensusResult:
    """GPU-accelerated binary consensus via K-bit pattern compression in PyTorch."""
    import torch

    k = len(masks)
    if k > 16:
        raise ValueError(f"Binary pattern compression supports up to 16 raters, got {k}.")

    shape = masks[0].shape
    total_voxels = int(masks[0].size)
    num_patterns = 1 << k

    m_gpu = torch.empty((k, *shape), dtype=torch.uint8, device=torch_device)
    for i, mask in enumerate(masks):
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        m_gpu[i].copy_(torch.from_numpy(arr))

    vote_sum = m_gpu.sum(dim=0, dtype=torch.uint8)
    code = torch.zeros(shape, dtype=torch.int32, device=torch_device)
    for i in range(k):
        code.bitwise_or_(m_gpu[i].to(torch.int32) << i)
    del m_gpu

    pattern_counts = torch.bincount(code.reshape(-1), minlength=num_patterns).cpu().numpy()
    method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params = (
        _compute_binary_pattern_stats(names, pattern_counts, total_voxels=total_voxels)
    )

    staple_lut_gpu = torch.from_numpy(staple_lut).to(device=torch_device)
    staple_mask = staple_lut_gpu[code.to(torch.int64)].cpu().numpy()
    del code, staple_lut_gpu

    fg_union_gpu = vote_sum > 0
    maj_thresh = (k // 2) + 1 if k % 2 == 0 else (k + 1) // 2
    majority_mask = (vote_sum >= maj_thresh).to(torch.uint8).cpu().numpy()

    ent_lut_gpu = torch.from_numpy(_binary_entropy_lut(k)).to(device=torch_device)
    entropy_gpu = ent_lut_gpu[vote_sum.to(torch.int64)]
    del vote_sum, ent_lut_gpu

    n_fg = int(torch.count_nonzero(fg_union_gpu).item())
    mean_fg_entropy = float(entropy_gpu[fg_union_gpu].mean().item()) if n_fg > 0 else 0.0
    entropy_map = entropy_gpu.cpu().numpy().astype(np.float32, copy=False)
    fg_union_mask = fg_union_gpu.cpu().numpy()
    del fg_union_gpu, entropy_gpu

    return ConsensusResult(
        method_scores=method_scores,
        entropy_map=entropy_map,
        fg_union_mask=fg_union_mask,
        majority_mask=majority_mask,
        staple_mask=staple_mask,
        sample_metrics={
            "mean_fg_entropy": mean_fg_entropy,
            "disagreement_score": disagreement_score,
            "fg_volume_cv": fg_volume_cv,
            "fg_union_fraction": float(n_fg / float(total_voxels)),
        },
        staple_params=staple_params,
    )


def _compute_multiclass_pattern_stats(
    names: List[str],
    pattern_counts: np.ndarray,
    total_pixels: int,
    num_classes: int,
) -> Tuple[Dict[str, Dict[str, float]], float, float, np.ndarray, Dict[str, Dict[str, float]]]:
    """Compute multiclass pairwise Dice, LOO Dice, STAPLE scores, and STAPLE LUT from pattern counts."""
    k = len(names)
    num_patterns = num_classes**k
    active_codes = np.flatnonzero(pattern_counts)
    active_counts = pattern_counts[active_codes].astype(np.float64)

    obs_active = np.empty((k, len(active_codes)), dtype=np.uint8)
    rem = active_codes.copy()
    for i in range(k):
        obs_active[i] = (rem % num_classes).astype(np.uint8)
        rem //= num_classes

    pair_mat, fg_volumes = _pairwise_dice_from_patterns(
        obs_active, active_counts, is_multiclass=True, num_classes=num_classes
    )
    mean_pairwise_scores: Dict[str, float] = {}
    off_diag_vals: List[float] = []
    for i, name in enumerate(names):
        others = [pair_mat[i, j] for j in range(k) if j != i]
        mean_pairwise_scores[name] = float(np.mean(others))
        off_diag_vals.extend(others)
    disagreement_score = 1.0 - float(np.mean(off_diag_vals))
    fg_volume_cv = float(np.std(fg_volumes) / (np.mean(fg_volumes) + 1e-8))

    pat_class_votes = np.zeros((num_classes, len(active_codes)), dtype=np.int16)
    for i in range(k):
        for cls_id in range(num_classes):
            pat_class_votes[cls_id] += obs_active[i] == cls_id

    loo_scores: Dict[str, float] = {}
    for i, name in enumerate(names):
        loo_votes = pat_class_votes.copy()
        for cls_id in range(num_classes):
            loo_votes[cls_id] -= obs_active[i] == cls_id
        loo_cls = np.argmax(loo_votes, axis=0)

        cls_scores = []
        for cls_id in range(1, num_classes):
            ci = obs_active[i] == cls_id
            cl = loo_cls == cls_id
            si = float(np.sum(active_counts[ci]))
            sl = float(np.sum(active_counts[cl]))
            if si == 0.0 and sl == 0.0:
                continue
            inter = float(np.sum(active_counts[ci & cl]))
            cls_scores.append((2.0 * inter) / (si + sl))
        loo_scores[name] = float(np.mean(cls_scores)) if cls_scores else 1.0

    w_pat, theta = _staple_multiclass_weighted(
        obs_active, active_counts, total_pixels=total_pixels, num_classes=num_classes
    )
    weighted_w = w_pat * active_counts[:, None]
    w_sums = np.sum(weighted_w, axis=0)

    staple_scores: Dict[str, float] = {}
    staple_params: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(names):
        cls_scores = []
        for cls_id in range(1, num_classes):
            ci = obs_active[i] == cls_id
            p_sum = float(np.sum(active_counts[ci]))
            w_sum = float(w_sums[cls_id])
            if p_sum == 0.0 and w_sum < 1e-6:
                continue
            inter = float(np.sum(weighted_w[ci, cls_id]))
            cls_scores.append((2.0 * inter) / (w_sum + p_sum))
        staple_scores[name] = float(np.mean(cls_scores)) if cls_scores else 1.0
        diag_fg = [float(theta[i, c, c]) for c in range(1, num_classes)]
        staple_params[name] = {
            "mean_fg_sensitivity": float(np.mean(diag_fg)),
            "bg_specificity": float(theta[i, 0, 0]),
        }

    staple_lut = np.zeros(num_patterns, dtype=np.uint8)
    staple_lut[active_codes] = np.argmax(w_pat, axis=1).astype(np.uint8)
    method_scores = {
        "mean_pairwise_dice": mean_pairwise_scores,
        "loo_majority_dice": loo_scores,
        "staple_soft_dice": staple_scores,
    }
    return method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params


def _run_multiclass_consensus(
    names: List[str], masks: List[np.ndarray], num_classes: int
) -> ConsensusResult:
    """Multiclass consensus via base-C pattern compression (C^K <= 65536)."""
    k = len(masks)
    num_patterns = num_classes**k
    if num_patterns > 65536:
        raise ValueError(
            f"Multiclass pattern compression requires C^K <= 65536, got {num_classes}^{k}."
        )

    shape = masks[0].shape
    total_pixels = int(masks[0].size)

    counts = np.zeros((num_classes,) + shape, dtype=np.uint8)
    fg_union_mask = np.zeros(shape, dtype=bool)
    code = np.zeros(shape, dtype=np.int32)
    stride = 1
    for i in range(k):
        mi = masks[i]
        fg_union_mask |= mi > 0
        code += mi.astype(np.int32) * stride
        stride *= num_classes
        for cls_id in range(num_classes):
            counts[cls_id] += mi == cls_id

    majority_mask = np.argmax(counts, axis=0).astype(np.uint8)
    entropy_map = _multiclass_entropy_map(counts, num_raters=k, num_classes=num_classes)
    pattern_counts = np.bincount(code.ravel(), minlength=num_patterns)

    method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params = (
        _compute_multiclass_pattern_stats(
            names, pattern_counts, total_pixels=total_pixels, num_classes=num_classes
        )
    )
    staple_mask = staple_lut[code]

    n_fg = int(np.count_nonzero(fg_union_mask))
    mean_fg_entropy = float(np.mean(entropy_map[fg_union_mask])) if n_fg > 0 else 0.0

    return ConsensusResult(
        method_scores=method_scores,
        entropy_map=entropy_map,
        fg_union_mask=fg_union_mask,
        majority_mask=majority_mask,
        staple_mask=staple_mask,
        sample_metrics={
            "mean_fg_entropy": mean_fg_entropy,
            "disagreement_score": disagreement_score,
            "fg_volume_cv": fg_volume_cv,
            "fg_union_fraction": float(n_fg / float(total_pixels)),
        },
        staple_params=staple_params,
    )


def _run_multiclass_consensus_gpu(
    names: List[str], masks: List[np.ndarray], num_classes: int, torch_device: Any
) -> ConsensusResult:
    """GPU-accelerated multiclass consensus via base-C pattern compression in PyTorch."""
    import torch

    k = len(masks)
    num_patterns = num_classes**k
    if num_patterns > 65536:
        raise ValueError(
            f"Multiclass pattern compression requires C^K <= 65536, got {num_classes}^{k}."
        )

    shape = masks[0].shape
    total_pixels = int(masks[0].size)

    m_gpu = torch.empty((k, *shape), dtype=torch.uint8, device=torch_device)
    for i, mask in enumerate(masks):
        arr = np.ascontiguousarray(mask, dtype=np.uint8)
        m_gpu[i].copy_(torch.from_numpy(arr))

    counts = torch.empty((num_classes, *shape), dtype=torch.uint8, device=torch_device)
    for cls_id in range(num_classes):
        counts[cls_id] = (m_gpu == cls_id).sum(dim=0, dtype=torch.uint8)

    fg_union_gpu = (m_gpu > 0).any(dim=0)
    code = torch.zeros(shape, dtype=torch.int32, device=torch_device)
    stride = 1
    for i in range(k):
        code.add_(m_gpu[i].to(torch.int32) * stride)
        stride *= num_classes
    del m_gpu

    majority_mask = torch.argmax(counts.to(torch.int16), dim=0).to(torch.uint8).cpu().numpy()
    probs = counts.to(torch.float32) / float(k)
    del counts
    log_p = torch.where(probs > 0, torch.log2(probs.clamp_min(1e-12)), torch.zeros_like(probs))
    entropy_gpu = -(probs * log_p).sum(dim=0)
    del probs, log_p
    max_bits = float(np.log2(min(k, num_classes)))
    if max_bits > 0.0:
        entropy_gpu.div_(max_bits)
    entropy_gpu.clamp_(0.0, 1.0)

    pattern_counts = torch.bincount(code.reshape(-1), minlength=num_patterns).cpu().numpy()
    method_scores, disagreement_score, fg_volume_cv, staple_lut, staple_params = (
        _compute_multiclass_pattern_stats(
            names, pattern_counts, total_pixels=total_pixels, num_classes=num_classes
        )
    )

    staple_lut_gpu = torch.from_numpy(staple_lut).to(device=torch_device)
    staple_mask = staple_lut_gpu[code.to(torch.int64)].cpu().numpy()
    del code, staple_lut_gpu

    n_fg = int(torch.count_nonzero(fg_union_gpu).item())
    mean_fg_entropy = float(entropy_gpu[fg_union_gpu].mean().item()) if n_fg > 0 else 0.0
    entropy_map = entropy_gpu.cpu().numpy().astype(np.float32, copy=False)
    fg_union_mask = fg_union_gpu.cpu().numpy()
    del fg_union_gpu, entropy_gpu

    return ConsensusResult(
        method_scores=method_scores,
        entropy_map=entropy_map,
        fg_union_mask=fg_union_mask,
        majority_mask=majority_mask,
        staple_mask=staple_mask,
        sample_metrics={
            "mean_fg_entropy": mean_fg_entropy,
            "disagreement_score": disagreement_score,
            "fg_volume_cv": fg_volume_cv,
            "fg_union_fraction": float(n_fg / float(total_pixels)),
        },
        staple_params=staple_params,
    )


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


def run_consensus_baselines(
    preds_dict: Dict[str, np.ndarray],
    is_multiclass: bool,
    num_classes: int = 2,
    device: str = "cpu",
) -> ConsensusResult:
    """Run consensus-only quality scoring, uncertainty mapping, and priority metrics.

    Strictly receives only candidate prediction masks (no ground truth or metadata).
    """
    names = list(preds_dict.keys())
    k = len(names)
    if k < 2:
        raise ValueError(f"Consensus baselines require at least 2 predictions, got {k}.")
    masks = [preds_dict[n] for n in names]
    torch_device = _resolve_cuda_device(device)
    if torch_device is not None:
        if is_multiclass:
            return _run_multiclass_consensus_gpu(
                names, masks, num_classes=num_classes, torch_device=torch_device
            )
        return _run_binary_consensus_gpu(names, masks, torch_device=torch_device)
    if is_multiclass:
        return _run_multiclass_consensus(names, masks, num_classes=num_classes)
    return _run_binary_consensus(names, masks)
