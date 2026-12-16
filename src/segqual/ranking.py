"""Candidate ranking utilities: within-sample standardization, pairwise ranker, ranking evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .metrics import compute_ranking_metrics

def standardize_within_sample(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    mode: str = "zscore",
) -> pd.DataFrame:
    """Standardize candidate features strictly within each sample (zero GT access).

    Args:
        df: Candidate-level DataFrame containing `sample_id` (and optionally `dataset`).
        feature_cols: Feature column names to standardize.
        mode: 'zscore' or 'rank' (fractional rank mapped to [-1, 1]).
    """
    if mode not in ("zscore", "rank"):
        raise ValueError(f"Unsupported standardization mode '{mode}'; expected 'zscore' or 'rank'.")

    out = df.copy()
    group_cols = ["dataset", "sample_id"] if "dataset" in out.columns else ["sample_id"]
    present_cols = [c for c in feature_cols if c in out.columns]
    if not present_cols:
        return out

    grouped = out.groupby(group_cols, sort=False)
    for col in present_cols:
        vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
        std_vals = np.full(len(out), np.nan, dtype=np.float64)

        for _, idx in grouped.indices.items():
            sub = vals[idx]
            valid = ~np.isnan(sub)
            n_valid = int(np.count_nonzero(valid))
            if n_valid == 0:
                continue
            v = sub[valid]
            if mode == "zscore":
                sd = float(np.std(v))
                if sd < 1e-10:
                    res = np.zeros(n_valid, dtype=np.float64)
                else:
                    res = (v - float(np.mean(v))) / sd
            else:
                if n_valid <= 1 or np.allclose(v, v[0]):
                    res = np.zeros(n_valid, dtype=np.float64)
                else:
                    ranks = rankdata(v, method="average")
                    res = 2.0 * (ranks - 1.0) / float(n_valid - 1) - 1.0

            sub_out = np.full(len(idx), np.nan, dtype=np.float64)
            sub_out[valid] = res
            std_vals[idx] = sub_out

        out[col] = std_vals

    return out


def fit_pairwise_ranker(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    target_col: str = "gt_dice",
    l2_reg: float = 1.0,
    non_negative: bool = False,
    min_margin: float = 1e-4,
) -> np.ndarray:
    """Fit an L2-regularized pairwise logistic ranking model using L-BFGS-B.

    Each sample contributes equal total weight regardless of how many candidates K it has.
    """
    cols = list(feature_cols)
    if not cols:
        return np.zeros(0, dtype=np.float64)

    group_cols = ["dataset", "sample_id"] if "dataset" in df.columns else ["sample_id"]
    diffs: List[np.ndarray] = []
    pair_weights: List[float] = []

    x_all = df[cols].fillna(0.0).to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)

    for _, idx in df.groupby(group_cols, sort=False).indices.items():
        idx_arr = np.asarray(idx, dtype=np.int64)
        valid = ~np.isnan(y_all[idx_arr])
        idx_arr = idx_arr[valid]
        if len(idx_arr) < 2:
            continue

        sample_diffs: List[np.ndarray] = []
        for a_pos in range(len(idx_arr)):
            ia = idx_arr[a_pos]
            for b_pos in range(a_pos + 1, len(idx_arr)):
                ib = idx_arr[b_pos]
                dy = y_all[ia] - y_all[ib]
                if dy > min_margin:
                    sample_diffs.append(x_all[ia] - x_all[ib])
                elif -dy > min_margin:
                    sample_diffs.append(x_all[ib] - x_all[ia])

        if sample_diffs:
            w_sample = 1.0 / float(len(sample_diffs))
            diffs.extend(sample_diffs)
            pair_weights.extend([w_sample] * len(sample_diffs))

    if not diffs:
        return np.zeros(len(cols), dtype=np.float64)

    d_mat = np.stack(diffs, axis=0)
    w_vec = np.asarray(pair_weights, dtype=np.float64)
    w_vec /= max(float(np.sum(w_vec)), 1e-12)

    def _loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = d_mat @ w
        loss = float(np.sum(w_vec * np.logaddexp(0.0, -z)) + 0.5 * l2_reg * np.dot(w, w))
        p_err = expit(-z)
        grad = -(d_mat.T @ (w_vec * p_err)) + l2_reg * w
        return loss, grad

    bounds = [(0.0, None)] * len(cols) if non_negative else None
    w0 = np.zeros(len(cols), dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        w0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
    )
    return np.asarray(res.x, dtype=np.float64)


def evaluate_scoring_columns(
    df: pd.DataFrame,
    score_cols: Sequence[str],
    gt_col: str = "gt_dice",
    gt_slot_col: str = "gt_slot",
) -> Dict[str, Dict[str, Any]]:
    """Evaluate ranking performance of candidate scoring columns against ground-truth Dice."""
    if gt_col not in df.columns:
        return {}

    group_cols = ["dataset", "sample_id"] if "dataset" in df.columns else ["sample_id"]
    results: Dict[str, Dict[str, Any]] = {}

    for col in score_cols:
        if col not in df.columns:
            continue
        per_sample: List[Dict[str, Any]] = []
        for _, grp in df.groupby(group_cols, sort=False):
            if grp[gt_col].isna().any() or grp[col].isna().any():
                continue
            pred_scores = dict(zip(grp["candidate"].astype(str), grp[col].astype(float)))
            gt_scores = dict(zip(grp["candidate"].astype(str), grp[gt_col].astype(float)))
            gt_slot: Optional[str] = None
            if gt_slot_col in grp.columns:
                raw_slot = str(grp[gt_slot_col].iloc[0]).strip()
                if raw_slot and raw_slot.lower() != "nan":
                    gt_slot = raw_slot
            per_sample.append(compute_ranking_metrics(pred_scores, gt_scores, gt_slot=gt_slot))

        if not per_sample:
            continue
        m_df = pd.DataFrame(per_sample)
        summary: Dict[str, Any] = {
            "num_samples": int(len(m_df)),
            "mean_spearman_rho": float(m_df["spearman_rho"].mean()),
            "mean_kendall_tau": float(m_df["kendall_tau"].mean()),
            "top1_acc": float(m_df["top1_hit"].mean()),
            "mrr": float(m_df["mrr"].mean()),
            "mean_selected_gt_dice": float(m_df["selected_gt_score"].mean()),
            "mean_oracle_gt_dice": float(m_df["oracle_gt_score"].mean()),
            "mean_random_gt_dice": float(m_df["mean_gt_score"].mean()),
            "mean_dice_gap": float(m_df["dice_gap"].mean()),
        }
        if gt_slot_col in df.columns and df[gt_slot_col].astype(str).str.strip().ne("").any():
            rank_counts = m_df["target_rank"].astype(int).value_counts().sort_index().to_dict()
            summary["target_rank_counts"] = {str(k): int(v) for k, v in rank_counts.items()}
        results[col] = summary

    return results
