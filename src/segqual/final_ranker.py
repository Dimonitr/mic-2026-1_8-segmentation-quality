"""Final per-dataset candidate scorers (consensus-free), selected by out-of-fold evaluation.

* sct     : critic soft Dice directly (no fitting; only 2 GT volumes).
* cryoet  : linear pairwise ranker (ranking.fit_pairwise_ranker) on critic scores + classical
            single-mask image/shape features, *globally* standardized with training-set
            statistics -> each candidate's score depends only on its own mask and image.
* cryofib : linear pairwise ranker trained to put the proofread mask first, on features
            standardized *within each image* (z-score across that image's candidates). This
            uses no mask-to-mask agreement, but the score is relative to the other candidates'
            own feature values (needed: texture R^2 differs ~1e-3 between candidates but much
            more between images).

Features come from scripts/score_candidates.py (segqual.pipeline). Out-of-fold results on the GT
subsets: outputs/results/final_eval.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .ranking import fit_pairwise_ranker, standardize_within_sample
from .splits import add_cv_group_column

CRIT = ["crit_soft_dice", "crit_hard_dice", "crit_conf_dice", "crit_fp_frac", "crit_fn_frac", "crit_neg_err_frac"]
REF_2D = ["ref_soft_dice", "ref_hard_dice", "ref_conf_dice", "ref_neg_err_frac",
          "ref_dice_c1", "ref_dice_c2", "ref_dice_c3", "ref_dice_c4"]
CRIT_2D = ["crit_soft_dice", "crit_hard_dice", "crit_conf_dice", "crit_neg_err_frac",
           "crit_dice_c1", "crit_dice_c2", "crit_dice_c3", "crit_dice_c4"]
SHAPE_3D = ["boundary_grad_contrast", "boundary_grad_orient", "region_intensity_r2", "region_texture_r2",
         "neg_speckle_count_log", "neg_speckle_area_frac", "neg_frag_log", "morph_stability",
         "z_slice_continuity", "neg_surface_vol_ratio"]
SHAPE_2D = ["boundary_grad_contrast", "boundary_grad_orient", "region_intensity_r2", "region_texture_r2",
         "neg_speckle_count_log", "neg_speckle_area_frac", "neg_frag_log", "morph_stability",
         "lamella_largest_cc_frac", "topology_valid", "neg_boundary_roughness"]


@dataclass
class FinalSpec:
    kind: str  # "column" | "pairwise"
    column: Optional[str] = None
    features: List[str] = field(default_factory=list)
    standardize: str = "global"  # "global" | "within"
    target: str = "gt_dice"  # "gt_dice" | "is_proofread"
    group_col: str = "cv_group"  # CV grouping for out-of-fold evaluation (segqual.splits)
    l2: float = 1.0


# Training-free intensity fit (segqual.intensity_fit) and GT shape priors (segqual.shape_prior).
HIST = ["nmi_int", "mib_int", "xmi_joint", "js_int"]
PRIOR_3D = ["sp_pass_frac_comp", "sp_pass_frac_vox", "sp_neg_small_log", "sp_neg_large_vox_frac",
            "sp_neg_dxy_w1", "sp_neg_dxy_logratio", "sp_psi_median"]
PRIOR_2D = ["lp_neg_frac_z", "lp_neg_rare_adj", "lp_neg_adj_l1", "lp_neg_profile_l1",
            "lp_neg_ncc_z", "lp_neg_small_frag", "lp_crack_in_lamella"]

# Base features + intensity fit + shape priors (scripts/ablate_priors.py: on Cryo-FIB better than the
# base set on Spearman, Top-1 and MRR; on Cryo-ET equal Spearman/Top-1, MRR 0.700 -> 0.667).
SPECS: Dict[str, FinalSpec] = {
    "sct": FinalSpec(kind="column", column="crit_soft_dice"),
    "cryoet": FinalSpec(kind="pairwise", features=CRIT + SHAPE_3D + HIST + PRIOR_3D, standardize="global"),
    "cryofib": FinalSpec(kind="pairwise", features=CRIT_2D + REF_2D + SHAPE_2D + HIST + PRIOR_2D, standardize="within",
                         target="is_proofread"),
}
BASE_FEATURES = {"cryoet": CRIT + SHAPE_3D, "cryofib": CRIT_2D + REF_2D + SHAPE_2D}


def _with_target(df: pd.DataFrame, spec: FinalSpec) -> pd.DataFrame:
    out = df.copy()
    if spec.target == "is_proofread":
        out["is_proofread"] = (out["source"].astype(str) == "proofread").astype(float)
        out.loc[out["gt_dice"].isna(), "is_proofread"] = np.nan
    return out


def _design(df: pd.DataFrame, feats: Sequence[str], spec: FinalSpec, stats: Optional[dict]) -> pd.DataFrame:
    if spec.standardize == "within":
        x = standardize_within_sample(df[["dataset", "sample_id"] + list(feats)], feats, mode="zscore")[list(feats)]
    else:
        x = (df[list(feats)] - pd.Series(stats["mu"])) / pd.Series(stats["sd"])
    return x.fillna(0.0)


def fit(df_train: pd.DataFrame, spec: FinalSpec) -> dict:
    """Fit on GT-bearing rows; returns a JSON-serializable model."""
    if spec.kind == "column":
        return {"spec": asdict(spec)}
    feats = [c for c in spec.features if c in df_train.columns]
    tr = _with_target(df_train[df_train["gt_dice"].notna()], spec)
    stats = None
    if spec.standardize == "global":
        sd = tr[feats].std().replace(0.0, 1.0).fillna(1.0)
        stats = {"mu": tr[feats].mean().to_dict(), "sd": sd.to_dict()}
    x = _design(tr, feats, spec, stats)
    w = fit_pairwise_ranker(pd.concat([tr[["dataset", "sample_id", spec.target]], x], axis=1), feats,
                            target_col=spec.target, l2_reg=spec.l2)
    return {"spec": asdict(spec), "features": feats, "weights": dict(zip(feats, map(float, w))), "stats": stats}


def predict(df: pd.DataFrame, model: dict) -> pd.Series:
    spec = FinalSpec(**model["spec"])
    if spec.kind == "column":
        return df[spec.column].astype(float)
    feats = model["features"]
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise KeyError(f"Model needs features missing from the table: {missing}. Intensity-fit / shape-prior "
                       "features come from scripts/compute_prior_features.py; use scripts/apply_final_ranker.py.")
    x = _design(df, feats, spec, model["stats"])
    return pd.Series(x.to_numpy() @ np.array([model["weights"][c] for c in feats]), index=df.index)


def _needs_prior(spec: FinalSpec, ctx) -> bool:
    return ctx is not None and any(f in ctx.features for f in spec.features)


def out_of_fold(df: pd.DataFrame, spec: FinalSpec, ctx=None) -> pd.Series:
    """Leave-one-group-out predictions on GT rows (NaN elsewhere).

    ctx (shape_prior.PriorContext): when the spec uses GT-fitted shape-prior features, they are
    recomputed per held-out group so that neither the held-out GT nor a row's own GT is in its prior.
    """
    if spec.group_col not in df.columns:
        df = add_cv_group_column(df, spec.group_col)
    gt = df[df["gt_dice"].notna()]
    oof = pd.Series(np.nan, index=df.index)
    if spec.kind == "column":
        oof.loc[gt.index] = gt[spec.column].astype(float)
        return oof
    for g in sorted(gt[spec.group_col].astype(str).unique()):
        te = gt[spec.group_col].astype(str) == g
        tr, ts = gt[~te], gt[te]
        if _needs_prior(spec, ctx):
            tr, ts = ctx.add(tr, {g}), ctx.add(ts, {g})
        model = fit(tr, spec)
        oof.loc[gt.index[te]] = predict(ts, model).to_numpy()
    return oof


def save_model(model: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2))


def load_model(path: Path) -> dict:
    return json.loads(Path(path).read_text())
