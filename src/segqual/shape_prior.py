"""Shape priors learned from GT, applied to ONE candidate mask at a time.

Two stages, so the prior can be refit inside every cross-validation fold without touching images:
  1. ``*_stats(mask)``: raw per-mask statistics (computed once for every candidate and GT mask).
  2. ``fit_*_prior(gt_stats)`` + ``*_prior_features(stats, prior)``: a prior fitted on the GT stats of
     the *allowed* samples only (never the held-out fold, never the candidate's own GT), then
     features comparing a candidate's stats with it.

Cryo-ET (binary 3D vesicles). The GT was post-processed with a 3D sphericity threshold and a
minimum size (Glyn et al. 2025). Per 26-connected component: volume V, voxel-face surface A,
sphericity psi = pi^(1/3) (6V)^(2/3) / A (face counts overestimate the area, but the bias is shared
by GT and candidates), largest in-plane cross-section -> in-plane diameter d_xy (robust to the
missing wedge), Z extent.

Cryo-FIB (5-class 2D layout). Class area fractions, class adjacency (which classes touch), vertical
profile of every class, connected-component counts and sizes per class, cracks inside the lamella.

All features: higher = more GT-like.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import wasserstein_distance

# ----------------------------------------------------------------------------------------------
# Cryo-ET: component statistics
# ----------------------------------------------------------------------------------------------


def vesicle_stats(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-component statistics of a binary 3D mask (Z, Y, X)."""
    m = np.asarray(mask) > 0
    lab, n = ndi.label(m, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        z = np.zeros(0, np.float32)
        return {"V": z, "psi": z, "dxy": z, "zext": z, "fg": 0}
    V = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.float64)
    A = np.zeros(n + 1, np.float64)
    for ax in range(3):
        a = np.moveaxis(lab, ax, 0)
        diff = a[1:] != a[:-1]
        A += np.bincount(a[1:][diff], minlength=n + 1) + np.bincount(a[:-1][diff], minlength=n + 1)
        A += np.bincount(a[0].ravel(), minlength=n + 1) + np.bincount(a[-1].ravel(), minlength=n + 1)
    A = A[1:]
    psi = np.pi ** (1 / 3) * (6 * V) ** (2 / 3) / np.maximum(A, 1)
    per_z = np.stack([np.bincount(lab[z].ravel(), minlength=n + 1)[1:] for z in range(lab.shape[0])], axis=1)
    dxy = 2 * np.sqrt(per_z.max(1) / np.pi)
    zext = (per_z > 0).sum(1)
    f = np.float32
    return {"V": V.astype(f), "psi": psi.astype(f), "dxy": dxy.astype(f), "zext": zext.astype(f), "fg": int(m.sum())}


def fit_vesicle_prior(gt_stats: Sequence[dict], max_ref: int = 20000, seed: int = 0) -> dict:
    V = np.concatenate([s["V"] for s in gt_stats])
    psi = np.concatenate([s["psi"] for s in gt_stats])
    dxy = np.concatenate([s["dxy"] for s in gt_stats])
    rng = np.random.default_rng(seed)
    ref = dxy if len(dxy) <= max_ref else rng.choice(dxy, max_ref, replace=False)
    return {"v_min": float(np.quantile(V, 0.01)), "v_max": float(np.quantile(V, 0.99)),
            "psi_min": float(np.quantile(psi, 0.01)), "dxy_ref": ref, "dxy_med": float(np.median(dxy)),
            "n_gt_volumes": len(gt_stats)}


VESICLE_PRIOR_FEATURES = ["sp_pass_frac_comp", "sp_pass_frac_vox", "sp_neg_small_log", "sp_neg_large_vox_frac",
                          "sp_neg_dxy_w1", "sp_neg_dxy_logratio", "sp_psi_median"]


def vesicle_prior_features(s: dict, prior: dict) -> Dict[str, float]:
    V, psi, dxy = s["V"], s["psi"], s["dxy"]
    if len(V) == 0:
        return {"sp_pass_frac_comp": 0.0, "sp_pass_frac_vox": 0.0, "sp_neg_small_log": 0.0,
                "sp_neg_large_vox_frac": 0.0, "sp_neg_dxy_w1": -prior["dxy_med"], "sp_neg_dxy_logratio": -5.0,
                "sp_psi_median": 0.0}
    small = V < prior["v_min"]
    large = V > prior["v_max"]
    ok = ~small & ~large & (psi >= prior["psi_min"])
    sized = ~small if (~small).any() else np.ones_like(small)
    return {
        "sp_pass_frac_comp": float(ok.mean()),
        "sp_pass_frac_vox": float(V[ok].sum() / V.sum()),
        "sp_neg_small_log": -float(np.log1p(small.sum())),
        "sp_neg_large_vox_frac": -float(V[large].sum() / V.sum()),
        "sp_neg_dxy_w1": -float(wasserstein_distance(dxy[sized], prior["dxy_ref"])),
        "sp_neg_dxy_logratio": -float(abs(np.log(max(np.median(dxy[sized]), 1e-3) / prior["dxy_med"]))),
        "sp_psi_median": float(np.median(psi[sized])),
    }


# ----------------------------------------------------------------------------------------------
# Cryo-FIB: layout statistics
# ----------------------------------------------------------------------------------------------

N_FIB = 5  # 0 background, 1 GIS, 2 lamella, 3 cracks & holes, 4 vacuum
N_BANDS = 16


def layout_stats(mask: np.ndarray) -> dict:
    m = np.asarray(mask).astype(np.int64)
    h, w = m.shape
    frac = np.bincount(m.ravel(), minlength=N_FIB)[:N_FIB] / m.size
    adj = np.zeros((N_FIB, N_FIB))
    for a, b in ((m[1:], m[:-1]), (m[:, 1:], m[:, :-1])):
        d = a != b
        lo, hi = np.minimum(a[d], b[d]), np.maximum(a[d], b[d])
        adj += np.bincount(lo * N_FIB + hi, minlength=N_FIB * N_FIB).reshape(N_FIB, N_FIB)
    adj = adj / max(adj.sum(), 1.0)
    band = np.minimum(np.arange(h) * N_BANDS // h, N_BANDS - 1)
    prof = np.zeros((N_FIB, N_BANDS))
    np.add.at(prof, (m, np.broadcast_to(band[:, None], m.shape)), 1)
    prof = prof / np.maximum(prof.sum(1, keepdims=True), 1)
    ncc, sizes = np.zeros(N_FIB), {}
    for c in range(1, N_FIB):
        lab, n = ndi.label(m == c, structure=np.ones((3, 3), bool))
        ncc[c] = n
        sizes[c] = np.bincount(lab.ravel())[1:].astype(np.float32) if n else np.zeros(0, np.float32)
    cracks = m == 3
    crack_in = 1.0 if not cracks.any() else float(
        (cracks & ndi.binary_dilation(m == 2, iterations=3)).sum() / cracks.sum())
    return {"frac": frac, "adj": adj, "prof": prof, "ncc": ncc, "sizes": sizes, "crack_in_lamella": crack_in}


def fit_layout_prior(gt_stats: Sequence[dict]) -> dict:
    frac = np.stack([s["frac"] for s in gt_stats])
    adj = np.stack([s["adj"] for s in gt_stats])
    prof = np.stack([s["prof"] for s in gt_stats])
    lncc = np.log1p(np.stack([s["ncc"] for s in gt_stats]))
    min_size = {}
    for c in range(1, N_FIB):
        allz = np.concatenate([s["sizes"][c] for s in gt_stats])
        min_size[c] = float(np.quantile(allz, 0.01)) if len(allz) else 0.0
    present = (frac > 0).mean(0)
    return {"frac_mu": frac.mean(0), "frac_sd": frac.std(0) + 1e-3, "adj_mu": adj.mean(0),
            "adj_seen": (adj > 0).mean(0), "prof_mu": prof.mean(0), "class_present": present,
            "lncc_mu": lncc.mean(0), "lncc_sd": lncc.std(0) + 0.1, "min_size": min_size,
            "n_gt_images": len(gt_stats)}


LAYOUT_PRIOR_FEATURES = ["lp_neg_frac_z", "lp_neg_rare_adj", "lp_neg_adj_l1", "lp_neg_profile_l1",
                         "lp_neg_ncc_z", "lp_neg_small_frag", "lp_crack_in_lamella"]


def layout_prior_features(s: dict, prior: dict) -> Dict[str, float]:
    cls = [c for c in range(1, N_FIB) if prior["class_present"][c] > 0.5]  # classes usually present in GT
    fz = ((s["frac"] - prior["frac_mu"]) / prior["frac_sd"])[1:]
    rare = prior["adj_seen"] < 0.02  # class pairs that (almost) never touch in GT
    nz = ((np.log1p(s["ncc"]) - prior["lncc_mu"]) / prior["lncc_sd"])[1:]
    small_px = sum(float(sz[sz < prior["min_size"][c]].sum()) for c, sz in s["sizes"].items())
    all_px = sum(float(sz.sum()) for sz in s["sizes"].values())
    return {
        "lp_neg_frac_z": -float(np.mean(np.minimum(fz ** 2, 100.0))),
        "lp_neg_rare_adj": -float(s["adj"][rare].sum()),
        "lp_neg_adj_l1": -float(np.abs(s["adj"] - prior["adj_mu"]).sum()),
        "lp_neg_profile_l1": -float(np.mean([np.abs(s["prof"][c] - prior["prof_mu"][c]).sum() for c in cls])) if cls else 0.0,
        "lp_neg_ncc_z": -float(np.mean(np.minimum(nz ** 2, 100.0))),
        "lp_neg_small_frag": -small_px / max(all_px, 1.0),  # share of class pixels in undersized fragments
        "lp_crack_in_lamella": float(s["crack_in_lamella"]),
    }


# ----------------------------------------------------------------------------------------------
# Dispatch + fold-aware feature tables
# ----------------------------------------------------------------------------------------------

STATS_FN = {"cryoet": vesicle_stats, "cryofib": layout_stats}
FIT_FN = {"cryoet": fit_vesicle_prior, "cryofib": fit_layout_prior}
FEAT_FN = {"cryoet": vesicle_prior_features, "cryofib": layout_prior_features}
PRIOR_FEATURES = {"cryoet": VESICLE_PRIOR_FEATURES, "cryofib": LAYOUT_PRIOR_FEATURES}


def prior_feature_rows(dataset: str, rows: List[tuple], cand_stats: dict, gt_stats: dict, gt_group: dict,
                       held_out: frozenset) -> List[Dict[str, float]]:
    """Prior features for rows [(sample_id, candidate, own_group_or_None)].

    For each row the prior is fitted on GT samples whose CV group is neither held out nor the row's
    own group, so no row is ever compared with a prior containing its own GT or the held-out GT.
    """
    cache: Dict[frozenset, dict] = {}
    out = []
    for sid, cand, own in rows:
        excl = held_out | ({own} if own is not None else frozenset())
        if excl not in cache:
            allowed = [gt_stats[s] for s in gt_stats if gt_group[s] not in excl]
            if not allowed:
                raise ValueError(f"No GT left to fit the prior (excluded {sorted(excl)})")
            cache[excl] = FIT_FN[dataset](allowed)
        out.append(FEAT_FN[dataset](cand_stats[(sid, cand)], cache[excl]))
    return out


class PriorContext:
    """Adds fold-aware prior features to candidate rows.

    cand_pkls: one or more outputs of scripts/compute_prior_features.py (training data, and new data
    when ranking it); GT stats are taken from the training pickle(s) only.
    """

    def __init__(self, dataset: str, cand_pkls: Sequence, gt_from: Sequence = ()):
        import pickle

        from .splits import cv_group

        self.dataset = dataset
        self.features = PRIOR_FEATURES[dataset]
        self.cand, self.gt = {}, {}
        for p in cand_pkls:
            with open(p, "rb") as fh:
                d = pickle.load(fh)
            self.cand.update(d["cand"])
            if not gt_from or p in gt_from:
                self.gt.update(d["gt"])
        self.gt_group = {s: cv_group(dataset, s) for s in self.gt}

    def add(self, df, held_out=frozenset()):
        """Copy of df with prior feature columns. GT rows never see a prior containing their own GT."""
        import pandas as pd

        rows = [(s, str(c), self.gt_group.get(s) if (pd.notna(g) and s in self.gt_group) else None)
                for s, c, g in zip(df["sample_id"], df["candidate"], df["gt_dice"])]
        feats = prior_feature_rows(self.dataset, rows, self.cand, self.gt, self.gt_group, frozenset(held_out))
        out = df.copy()
        for k in self.features:
            out[k] = [f[k] for f in feats]
        return out
