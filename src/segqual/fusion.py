"""Phase 2 signal standardization, zero-shot multi-family fusion, and GroupKFold rankers.

Standardization, family aggregation, and zero-shot fusion strictly never access ground truth.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .metrics import compute_ranking_metrics

FEATURE_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "consensus": (
        "mean_pairwise_dice",
        "loo_majority_dice",
        "staple_soft_dice",
    ),
    "morph": (
        "neg_speckle_count_log",
        "neg_speckle_area_frac",
        "neg_frag_log",
        "morph_stability",
        "lamella_largest_cc_frac",
        "topology_valid",
        "neg_boundary_roughness",
        "z_slice_continuity",
        "neg_surface_vol_ratio",
    ),
    "image": (
        "boundary_grad_contrast",
        "boundary_grad_orient",
        "region_intensity_r2",
        "region_texture_r2",
    ),
    "dino": (
        "dino_compactness",
        "dino_proto_margin",
        "dino_boundary_jump",
        "dino_rca_dice",
    ),
}

BALANCED_FAMILY_WEIGHTS: Dict[str, float] = {
    "fam_consensus": 0.30,
    "fam_morph": 0.25,
    "fam_image": 0.20,
    "fam_dino": 0.25,
}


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


def _weighted_nanmean(df: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """Compute row-wise weighted mean over available non-NaN columns."""
    cols = [c for c in weights.keys() if c in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)

    mat = df[cols].to_numpy(dtype=np.float64)
    w_vec = np.array([weights[c] for c in cols], dtype=np.float64)
    valid = ~np.isnan(mat)
    w_mat = np.where(valid, w_vec[None, :], 0.0)
    w_sum = np.sum(w_mat, axis=1)
    num = np.sum(np.where(valid, mat * w_vec[None, :], 0.0), axis=1)
    out = np.where(w_sum > 0.0, num / np.maximum(w_sum, 1e-12), np.nan)
    return pd.Series(out, index=df.index, dtype=np.float64)


def add_family_and_zeroshot_scores(df_std: pd.DataFrame) -> pd.DataFrame:
    """Aggregate standardized features into 4 family scores and zero-shot composite scores."""
    out = df_std.copy()

    for fam_name, cols in FEATURE_FAMILIES.items():
        present = [c for c in cols if c in out.columns]
        fam_col = f"fam_{fam_name}"
        if present:
            out[fam_col] = out[present].mean(axis=1, skipna=True)
        else:
            out[fam_col] = np.nan

    out["zs_consensus_morph"] = out[["fam_consensus", "fam_morph"]].mean(axis=1, skipna=True)
    out["zs_no_dino"] = out[["fam_consensus", "fam_morph", "fam_image"]].mean(
        axis=1, skipna=True
    )
    out["zs_equal_all"] = out[
        ["fam_consensus", "fam_morph", "fam_image", "fam_dino"]
    ].mean(axis=1, skipna=True)
    out["zs_balanced_all"] = _weighted_nanmean(out, BALANCED_FAMILY_WEIGHTS)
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


def run_groupkfold_ablation(
    df_std: pd.DataFrame,
    feature_cols: Sequence[str],
    group_col: str = "batch_id",
    target_col: str = "gt_dice",
    l2_reg: float = 1.0,
    non_negative: bool = False,
) -> Tuple[pd.Series, List[Dict[str, Any]]]:
    """Run exact leave-one-group-out CV over `group_col` (e.g., Cryo-FIB batch_01..batch_07)."""
    if group_col not in df_std.columns:
        raise ValueError(f"Group column '{group_col}' not found in DataFrame.")

    cols = [c for c in feature_cols if c in df_std.columns]
    groups = sorted(g for g in df_std[group_col].dropna().unique() if str(g).strip() != "")
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 distinct non-empty groups in '{group_col}', got {groups}.")

    oof_preds = pd.Series(np.nan, index=df_std.index, dtype=np.float64)
    fold_weights: List[Dict[str, Any]] = []

    for val_group in groups:
        val_mask = df_std[group_col] == val_group
        tr_mask = ~val_mask

        tr_groups = set(df_std.loc[tr_mask, group_col].dropna().unique())
        assert val_group not in tr_groups, f"Batch leakage detected for group '{val_group}'."

        tr_df = df_std.loc[tr_mask]
        val_df = df_std.loc[val_mask]
        w = fit_pairwise_ranker(
            tr_df,
            feature_cols=cols,
            target_col=target_col,
            l2_reg=l2_reg,
            non_negative=non_negative,
        )
        x_val = val_df[cols].fillna(0.0).to_numpy(dtype=np.float64)
        oof_preds.loc[val_mask] = x_val @ w

        fold_weights.append(
            {
                "val_group": str(val_group),
                "n_train_rows": int(len(tr_df)),
                "n_val_rows": int(len(val_df)),
                "weights": {c: float(wi) for c, wi in zip(cols, w)},
            }
        )

    return oof_preds, fold_weights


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


def _zscore_series(series: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    valid = ~np.isnan(vals)
    out = np.zeros(len(vals), dtype=np.float64)
    if int(np.count_nonzero(valid)) < 2:
        return out
    v = vals[valid]
    sd = float(np.std(v))
    if sd < 1e-10:
        return out
    out[valid] = (v - float(np.mean(v))) / sd
    return out


def build_review_queue(
    df_std: pd.DataFrame,
    score_col: str = "zs_balanced_all",
    residual_col: str = "mean_rca_residual_score",
) -> pd.DataFrame:
    """Build an unsupervised expert-review prioritization queue sorted highest priority first.

    Strictly never uses ground truth to compute `review_priority_score` or `priority_rank`.
    """
    if df_std.empty:
        return pd.DataFrame()

    use_score_col = score_col
    if use_score_col not in df_std.columns or df_std[use_score_col].isna().all():
        for fallback in ("final_score", "zs_balanced_all", "zs_no_dino", "mean_pairwise_dice"):
            if fallback in df_std.columns and not df_std[fallback].isna().all():
                use_score_col = fallback
                break

    group_cols = ["dataset", "sample_id"] if "dataset" in df_std.columns else ["sample_id"]
    rows: List[Dict[str, Any]] = []
    for _, grp in df_std.groupby(group_cols, sort=False):
        ordered = grp.sort_values(use_score_col, ascending=False, kind="mergesort")
        top1_row = ordered.iloc[0]
        top1_score = float(top1_row[use_score_col])
        second_score = float(ordered.iloc[1][use_score_col]) if len(ordered) > 1 else top1_score
        top1_margin = top1_score - second_score

        has_gt = "gt_dice" in grp.columns and not grp["gt_dice"].isna().all()
        sel_gt = float(top1_row["gt_dice"]) if has_gt else float("nan")
        oracle_gt = float(grp["gt_dice"].max()) if has_gt else float("nan")

        row: Dict[str, Any] = {
            "dataset": str(top1_row["dataset"]) if "dataset" in grp.columns else "",
            "sample_id": str(top1_row["sample_id"]),
            "batch_id": str(top1_row["batch_id"]) if "batch_id" in grp.columns else "",
            "num_candidates": int(len(grp)),
            "top1_candidate": str(top1_row["candidate"]),
            "top1_score": top1_score,
            "top1_margin": top1_margin,
            "disagreement_score": float(top1_row.get("disagreement_score", 0.0)),
            "mean_fg_entropy": float(top1_row.get("mean_fg_entropy", 0.0)),
            "fg_volume_cv": float(top1_row.get("fg_volume_cv", 0.0)),
            "has_gt": bool(has_gt),
            "selected_gt_dice": sel_gt,
            "oracle_gt_dice": oracle_gt,
        }
        if residual_col in grp.columns:
            row[residual_col] = float(top1_row[residual_col])
        rows.append(row)

    q_df = pd.DataFrame(rows)
    z_dis = _zscore_series(q_df["disagreement_score"])
    z_ent = _zscore_series(q_df["mean_fg_entropy"])
    if residual_col in q_df.columns and not q_df[residual_col].isna().all():
        z_res = _zscore_series(q_df[residual_col])
        q_df["review_priority_score"] = 0.60 * z_dis + 0.25 * z_ent + 0.15 * z_res
    else:
        q_df["review_priority_score"] = 0.70 * z_dis + 0.30 * z_ent

    q_df = q_df.sort_values(
        ["review_priority_score", "disagreement_score", "mean_fg_entropy"],
        ascending=[False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(q_df)
    ranks = np.arange(1, n + 1, dtype=int)
    high_cut = max(1, int(np.ceil(0.20 * n)))
    med_cut = max(high_cut, int(np.ceil(0.50 * n)))
    tiers = [
        "HIGH" if r <= high_cut else ("MEDIUM" if r <= med_cut else "LOW")
        for r in ranks
    ]
    q_df.insert(0, "priority_rank", ranks)
    q_df.insert(1, "priority_tier", tiers)
    return q_df
