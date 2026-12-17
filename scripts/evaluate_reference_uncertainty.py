#!/usr/bin/env python
"""Does the reference network's uncertainty point to where the candidates are wrong? (CPU)

For every candidate of every GT sample, compares the true error (candidate != GT) with two maps
derived from the reference network alone (out-of-fold probability maps saved by
`score_candidates.py --save-ref-prob`):

  * uncertainty   1 - |2p - 1| (binary) or 1 - max_c p_c (multi-class): where the reference is
                  unsure, regardless of the candidate ("hard regions")
  * disagreement  |m - p| (binary) or 1 - p[label(m)] (multi-class): where the candidate differs
                  from the reference
  * boundary      exp(-d / 2), d = in-plane distance to the candidate's own class boundary: a
                  trivial baseline (errors sit on boundaries), to check that uncertainty adds to it

Same protocol as the critic error-map evaluation (segqual.stability.spatial_error_eval): 3D on
every 4th slice inside the candidate/reference foreground dilated by 3 voxels; 2D on the whole
image. Also reports, per ROI, mean uncertainty vs mean candidate error (Spearman).

    python scripts/evaluate_reference_uncertainty.py --datasets cryoet sct
    python scripts/evaluate_reference_uncertainty.py --datasets cryofib --prob-dir outputs/results/prob_maps
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from segqual.data_loader import _normalize_mask, discover_dataset  # noqa: E402
from segqual.metrics import compute_spatial_error_metrics  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"


def read_slices(path, multiclass: bool, z_step: int):
    with tifffile.TiffFile(path) as f:
        n = len(f.pages)
        arr = f.asarray(key=list(range(0, n, z_step))) if n > 1 else f.asarray()
    return _normalize_mask(arr, multiclass)


def boundary_map(mask: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """exp(-distance to the nearest label change), per 2D slice (no GT, no network)."""
    m = mask if mask.ndim == 3 else mask[None]
    out = np.empty(m.shape, np.float32)
    for k, s in enumerate(m):
        edge = np.zeros(s.shape, bool)
        edge[1:] |= s[1:] != s[:-1]
        edge[:-1] |= s[1:] != s[:-1]
        edge[:, 1:] |= s[:, 1:] != s[:, :-1]
        edge[:, :-1] |= s[:, 1:] != s[:, :-1]
        out[k] = np.exp(-ndi.distance_transform_edt(~edge) / scale) if edge.any() else 0.0
    return out if mask.ndim == 3 else out[0]


def reference_maps(prob: np.ndarray, mask: np.ndarray, multiclass: bool):
    if multiclass:
        unc = 1.0 - prob.max(axis=0)
        dis = 1.0 - np.take_along_axis(prob, mask[None].astype(np.int64), axis=0)[0]
        return unc, dis, None
    unc = 1.0 - np.abs(2.0 * prob - 1.0)
    dis = np.abs(mask.astype(np.float32) - prob)
    return unc, dis, (prob > 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct"])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--prob-dir", default=str(REPO_ROOT / "outputs" / "results" / "prob_maps"))
    ap.add_argument("--spatial-dir", default=str(REPO_ROOT / "outputs" / "results" / "stability"),
                    help="<ds>_spatial_eval.csv with the critic error-map results, for comparison")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "results"))
    ap.add_argument("--z-step", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out_dir)
    md = ["# Reference-network uncertainty vs candidate errors (out-of-fold, GT samples)", ""]
    for ds in args.datasets:
        rows, roi_rows = [], []
        for rec in discover_dataset(ds, args.data_root, gt_only=True):
            pf = Path(args.prob_dir) / ds / f"{rec.sample_id}.npz"
            if not pf.is_file():
                continue
            mc = rec.is_multiclass
            prob = np.load(pf)["prob_u8"]
            prob = (prob[:, ::args.z_step] if mc and prob.ndim == 4 else prob if mc
                    else prob[::args.z_step] if prob.ndim == 3 else prob).astype(np.float32) / 255.0
            gt = read_slices(rec.gt_path, mc, args.z_step)
            errs, uncs = [], None
            for cand, path in sorted(rec.pred_paths.items()):
                if rec.gt_slot and cand == rec.gt_slot:
                    continue  # the proofread mask is the GT itself
                m = read_slices(path, mc, args.z_step)
                err = m != gt
                if not err.any():
                    continue
                unc, dis, ref_fg = reference_maps(prob, m, mc)
                roi = None if mc else ndi.binary_dilation((m > 0) | ref_fg, iterations=3)
                r_unc = compute_spatial_error_metrics(unc, err, roi_mask=roi)
                r_dis = compute_spatial_error_metrics(dis, err, roi_mask=roi)
                r_bnd = compute_spatial_error_metrics(boundary_map(m), err, roi_mask=roi)
                rows.append({"sample_id": rec.sample_id, "candidate": cand,
                             "unc_auroc": r_unc["auroc"], "unc_ap": r_unc["ap"],
                             "dis_auroc": r_dis["auroc"], "dis_ap": r_dis["ap"],
                             "bnd_auroc": r_bnd["auroc"], "bnd_ap": r_bnd["ap"],
                             "error_rate": float(err[roi].mean() if roi is not None else err.mean())})
                errs.append(float(err.mean()))
                uncs = unc
            if errs:
                roi_rows.append({"sample_id": rec.sample_id, "mean_uncertainty": float(uncs.mean()),
                                 "mean_candidate_error": float(np.mean(errs))})
            print(f"{ds} {rec.sample_id}: {len(errs)} candidates", flush=True)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(out / f"{ds}_reference_uncertainty_eval.csv", index=False)
        crit = Path(args.spatial_dir) / f"{ds}_spatial_eval.csv"
        c = pd.read_csv(crit, dtype={"candidate": str}) if crit.is_file() else None
        md += [f"## {ds} ({len(df)} candidates, {df.sample_id.nunique()} GT ROIs)", "",
               "| map (no GT) | AUROC mean | AP mean |", "|---|---:|---:|",
               f"| candidate's own boundary (trivial baseline, no network) | {df.bnd_auroc.mean():.3f} | {df.bnd_ap.mean():.3f} |",
               f"| reference uncertainty (hard regions) | {df.unc_auroc.mean():.3f} | {df.unc_ap.mean():.3f} |",
               f"| reference disagreement with the candidate | {df.dis_auroc.mean():.3f} | {df.dis_ap.mean():.3f} |"]
        if c is not None:
            md.append(f"| critic error map (for comparison) | {c.auroc.mean():.3f} | {c.ap.mean():.3f} |")
        md.append(f"\nMean error prevalence in the evaluated region: {df.error_rate.mean():.4f}")
        r = pd.DataFrame(roi_rows)
        if len(r) >= 5:
            rho = spearmanr(r.mean_uncertainty, r.mean_candidate_error).statistic
            md.append(f"\nPer ROI, mean reference uncertainty vs mean candidate error: Spearman {rho:+.2f} (n={len(r)})")
        md.append("")
    (out / "reference_uncertainty_eval.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
