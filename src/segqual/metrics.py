"""Evaluation metrics for ranking, segmentation agreement, and spatial error maps."""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


def dice_binary(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary Dice coefficient in a memory-safe way for 2D/3D arrays."""
    p = pred.astype(bool, copy=False)
    t = target.astype(bool, copy=False)
    p_sum = int(np.count_nonzero(p))
    t_sum = int(np.count_nonzero(t))
    if p_sum == 0 and t_sum == 0:
        return 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(p & t))
    return (2.0 * inter) / (p_sum + t_sum)


def iou_binary(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary Intersection-over-Union (Jaccard) coefficient."""
    p = pred.astype(bool, copy=False)
    t = target.astype(bool, copy=False)
    p_sum = int(np.count_nonzero(p))
    t_sum = int(np.count_nonzero(t))
    if p_sum == 0 and t_sum == 0:
        return 1.0
    if p_sum == 0 or t_sum == 0:
        return 0.0
    inter = int(np.count_nonzero(p & t))
    union = p_sum + t_sum - inter
    return inter / union


def multiclass_dice(
    pred: np.ndarray,
    target: np.ndarray,
    num_classes: int = 5,
    ignore_background: bool = True,
) -> Tuple[float, Dict[int, float]]:
    """Compute macro Dice across classes present in either pred or target."""
    start_cls = 1 if ignore_background else 0
    per_class: Dict[int, float] = {}
    present_scores = []

    for cls_id in range(start_cls, num_classes):
        p_cls = pred == cls_id
        t_cls = target == cls_id
        p_sum = int(np.count_nonzero(p_cls))
        t_sum = int(np.count_nonzero(t_cls))
        if p_sum == 0 and t_sum == 0:
            per_class[cls_id] = float("nan")
            continue
        inter = int(np.count_nonzero(p_cls & t_cls))
        score = (2.0 * inter) / (p_sum + t_sum)
        per_class[cls_id] = score
        present_scores.append(score)

    macro = float(np.mean(present_scores)) if present_scores else 1.0
    return macro, per_class


def compute_gt_scores(
    preds_dict: Dict[str, np.ndarray],
    gt: np.ndarray,
    is_multiclass: bool,
    num_classes: int = 2,
) -> Dict[str, float]:
    """Score each candidate prediction against ground truth."""
    scores: Dict[str, float] = {}
    for name, mask in preds_dict.items():
        if is_multiclass:
            macro, _ = multiclass_dice(mask, gt, num_classes=num_classes, ignore_background=True)
            scores[name] = macro
        else:
            scores[name] = dice_binary(mask, gt)
    return scores


def _safe_corr(fn, x: np.ndarray, y: np.ndarray) -> float:
    """Compute rank correlation, returning NaN when either vector is constant."""
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fn(x, y)
    val = float(res.statistic)
    return val


def compute_ranking_metrics(
    pred_scores: Dict[str, float],
    gt_scores: Dict[str, float],
    gt_slot: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate unsupervised candidate ranking against ground-truth scores."""
    keys = list(pred_scores.keys())
    if set(keys) != set(gt_scores.keys()):
        raise ValueError("pred_scores and gt_scores must have identical candidate keys.")

    p_vec = np.array([pred_scores[k] for k in keys], dtype=np.float64)
    g_vec = np.array([gt_scores[k] for k in keys], dtype=np.float64)

    spearman_rho = _safe_corr(spearmanr, p_vec, g_vec)
    kendall_tau = _safe_corr(kendalltau, p_vec, g_vec)

    oracle_gt_score = float(np.max(g_vec))
    mean_gt_score = float(np.mean(g_vec))

    if gt_slot is not None:
        target_keys = {gt_slot}
    else:
        target_keys = {k for k in keys if abs(gt_scores[k] - oracle_gt_score) <= 1e-9}

    # Conservative tie handling: if multiple candidates share the top score,
    # require all tied top candidates to be valid targets for top1_hit.
    max_pred = float(np.max(p_vec))
    top_tied = [k for k in keys if abs(pred_scores[k] - max_pred) <= 1e-12]
    selected_key = sorted(top_tied)[0]
    selected_gt_score = float(np.mean([gt_scores[k] for k in top_tied]))
    top1_hit = 1.0 if all(k in target_keys for k in top_tied) else 0.0

    # Conservative worst-case 1-based rank among target candidates.
    best_rank = min(
        1 + sum(1 for ok in keys if ok not in target_keys and pred_scores[ok] >= pred_scores[tk] - 1e-12)
        for tk in target_keys
    )
    mrr = 1.0 / best_rank
    dice_gap = oracle_gt_score - selected_gt_score

    return {
        "spearman_rho": spearman_rho,
        "kendall_tau": kendall_tau,
        "top1_hit": top1_hit,
        "mrr": mrr,
        "target_rank": float(best_rank),
        "selected_gt_score": selected_gt_score,
        "oracle_gt_score": oracle_gt_score,
        "mean_gt_score": mean_gt_score,
        "dice_gap": dice_gap,
        "selected_key": selected_key,
    }


def compute_spatial_error_metrics(
    uncertainty_map: np.ndarray,
    error_mask: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    max_samples: int = 1_000_000,
    subsample_size: int = 500_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute AUROC and Average Precision of uncertainty_map predicting error_mask."""
    rng = np.random.default_rng(seed)

    if roi_mask is not None and roi_mask.ndim == 3:
        roi = roi_mask.astype(bool, copy=False)
        slice_counts = [int(np.count_nonzero(roi[z])) for z in range(roi.shape[0])]
        n_roi = sum(slice_counts)
        if n_roi > max_samples:
            chosen = np.sort(rng.choice(n_roi, size=subsample_size, replace=False))
            scores_parts = []
            labels_parts = []
            offset = 0
            cursor = 0
            for z, cnt in enumerate(slice_counts):
                end_offset = offset + cnt
                next_cursor = int(np.searchsorted(chosen, end_offset, side="left"))
                if next_cursor > cursor and cnt > 0:
                    local_ranks = chosen[cursor:next_cursor] - offset
                    roi_idx = np.flatnonzero(roi[z])[local_ranks]
                    scores_parts.append(uncertainty_map[z].ravel()[roi_idx].astype(np.float64))
                    labels_parts.append((error_mask[z].ravel()[roi_idx] != 0).astype(np.uint8))
                offset = end_offset
                cursor = next_cursor
            scores = np.concatenate(scores_parts)
            labels = np.concatenate(labels_parts)
            n = subsample_size
        else:
            scores = np.asarray(uncertainty_map[roi], dtype=np.float64)
            labels = np.asarray(error_mask[roi] != 0, dtype=np.uint8)
            n = scores.shape[0]
    elif roi_mask is not None:
        roi = roi_mask.astype(bool, copy=False)
        scores = np.asarray(uncertainty_map[roi], dtype=np.float64)
        labels = np.asarray(error_mask[roi] != 0, dtype=np.uint8)
        n = scores.shape[0]
        if n > max_samples:
            idx = rng.choice(n, size=subsample_size, replace=False)
            scores = scores[idx]
            labels = labels[idx]
            n = subsample_size
    elif uncertainty_map.ndim == 3 and uncertainty_map.size > max_samples:
        flat_idx = rng.choice(uncertainty_map.size, size=subsample_size, replace=False)
        scores = uncertainty_map.ravel()[flat_idx].astype(np.float64)
        labels = (error_mask.ravel()[flat_idx] != 0).astype(np.uint8)
        n = subsample_size
    else:
        scores = np.asarray(uncertainty_map, dtype=np.float64).ravel()
        labels = np.asarray(error_mask != 0, dtype=np.uint8).ravel()
        n = scores.shape[0]
        if n > max_samples:
            idx = rng.choice(n, size=subsample_size, replace=False)
            scores = scores[idx]
            labels = labels[idx]
            n = subsample_size

    n_pos = int(np.count_nonzero(labels))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return {
            "auroc": float("nan"),
            "ap": float("nan"),
            "error_rate": float(n_pos / n) if n > 0 else float("nan"),
            "n_eval_voxels": float(n),
        }

    # Exact Mann-Whitney U AUROC (handles ties via average ranks).
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(np.sum(ranks[labels == 1]))
    auroc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)

    # Average Precision with tie-aware grouping at distinct score thresholds.
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order].astype(np.float64)
    cum_tp = np.cumsum(sorted_labels)
    distinct_idx = np.where(np.diff(sorted_scores) != 0)[0]
    threshold_idx = np.append(distinct_idx, n - 1)
    tps = cum_tp[threshold_idx]
    fps = (threshold_idx + 1) - tps
    precisions = tps / (tps + fps)
    recalls = tps / n_pos
    prev_recalls = np.concatenate(([0.0], recalls[:-1]))
    ap = float(np.sum((recalls - prev_recalls) * precisions))

    return {
        "auroc": float(auroc),
        "ap": ap,
        "error_rate": float(n_pos / n),
        "n_eval_voxels": float(n),
    }


# --------------------------------------------------------------------------------------
# Consensus reference (comparison only; never used by our scorers)
# --------------------------------------------------------------------------------------
def pairwise_overlap_counts(masks: list, num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class sizes [K, C] and pairwise intersections [K, K, C] of K label masks (one chunk).

    Sum the outputs over chunks (e.g. Z slabs) to handle volumes that don't fit in memory.
    """
    k = len(masks)
    flat = [np.asarray(m).ravel() for m in masks]
    size = np.stack([np.bincount(f, minlength=num_classes)[:num_classes] for f in flat]).astype(np.float64)
    inter = np.zeros((k, k, num_classes), dtype=np.float64)
    for i in range(k):
        inter[i, i] = size[i]
        for j in range(i + 1, k):
            same = flat[i][flat[i] == flat[j]]
            inter[i, j] = inter[j, i] = np.bincount(same, minlength=num_classes)[:num_classes]
    return size, inter


def mean_pairwise_dice(size: np.ndarray, inter: np.ndarray) -> np.ndarray:
    """Mean Dice of each mask with every other mask (the multi-candidate consensus baseline).

    Dice per pair = mean over foreground classes 1..C-1 present in either mask (binary: class 1);
    1.0 if both masks are empty.
    """
    k = size.shape[0]
    out = np.zeros(k)
    for i in range(k):
        vals = []
        for j in range(k):
            if j == i:
                continue
            s = size[i, 1:] + size[j, 1:]
            present = s > 0
            vals.append(float(np.mean(2.0 * inter[i, j, 1:][present] / s[present])) if present.any() else 1.0)
        out[i] = np.mean(vals)
    return out
