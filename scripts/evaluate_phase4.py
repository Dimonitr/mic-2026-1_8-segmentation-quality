#!/usr/bin/env python
"""Evaluate Phase 4 reference scores vs Phase 1-3 baselines on the GT subsets (CPU, lightweight).

Reads outputs/phase4/<dataset>_ref_scores.csv (from score_reference.py) and
outputs/phase3/<dataset>_{final_rankings,features}.csv (baselines), then reports per-dataset
ranking metrics and per-sample Spearman. For Cryo-FIB it additionally fits single-mask
gradient-boosted rankers with leave-one-batch-out CV (out-of-fold predictions only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from segqual.fusion import evaluate_scoring_columns  # noqa: E402
from segqual.reference_seg import REF_SCORE_COLUMNS  # noqa: E402

KEY = ["dataset", "sample_id", "candidate"]
BASELINES = ["mean_pairwise_dice", "fam_consensus", "zs_balanced_all", "fam_image", "fam_morph", "fam_dino", "zs_single_mask"]
CRIT_SCORE_COLUMNS = tuple(c.replace("ref_", "crit_", 1) for c in REF_SCORE_COLUMNS)
FIB_SINGLE_FEATURES = ["region_texture_r2", "region_intensity_r2", "morph_stability"]
CONSENSUS_FREE = {"fam_image", "fam_morph", "fam_dino", "zs_single_mask", "gbdt_ref", "gbdt_ref_plus_p3",
                  "gbdt_all_single_mask", *REF_SCORE_COLUMNS, *CRIT_SCORE_COLUMNS, *FIB_SINGLE_FEATURES}
P3_SINGLE_MASK_FEATURES = [
    "boundary_grad_contrast", "boundary_grad_orient", "region_intensity_r2", "region_texture_r2",
    "neg_speckle_count_log", "neg_speckle_area_frac", "neg_frag_log", "morph_stability",
    "lamella_largest_cc_frac", "topology_valid", "neg_boundary_roughness",
    "dino_compactness", "dino_proto_margin", "dino_boundary_jump", "dino_rca_dice",
]


def load(dataset: str, p4_dir: Path, p3_dir: Path) -> pd.DataFrame:
    ref = pd.read_csv(p4_dir / f"{dataset}_ref_scores.csv", dtype={"candidate": str})
    ref = ref[ref["gt_dice"].notna()].copy()
    p3 = pd.read_csv(p3_dir / f"{dataset}_final_rankings.csv", dtype={"candidate": str})
    p3["zs_single_mask"] = p3[["fam_image", "fam_morph", "fam_dino"]].mean(axis=1, skipna=True)
    df = ref.merge(p3[KEY + [c for c in BASELINES if c in p3.columns]], on=KEY, how="left")
    crit_path = p4_dir / f"{dataset}_critic_scores.csv"
    if crit_path.is_file():
        crit = pd.read_csv(crit_path, dtype={"candidate": str})
        df = df.merge(crit[KEY + [c for c in crit.columns if c.startswith("crit_") and c != "crit_mode"]], on=KEY, how="left")
    feats_path = p3_dir / f"{dataset}_features.csv"
    if feats_path.is_file():
        f = pd.read_csv(feats_path, dtype={"candidate": str})
        cols = [c for c in P3_SINGLE_MASK_FEATURES if c in f.columns]
        df = df.merge(f[KEY + cols], on=KEY, how="left")
    return df


def add_cryofib_gbdt(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Leave-one-batch-out HistGradientBoosting on raw single-mask features -> OOF scores."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import LeaveOneGroupOut

    num = lambda pre: [c for c in df.columns if c.startswith(pre) and pd.api.types.is_numeric_dtype(df[c])]  # noqa: E731
    ref_feats, crit_feats = num("ref_"), num("crit_")
    p3_feats = [c for c in P3_SINGLE_MASK_FEATURES if c in df.columns]
    sets = {"gbdt_ref": ref_feats, "gbdt_ref_plus_p3": ref_feats + p3_feats}
    if crit_feats:
        sets["gbdt_all_single_mask"] = ref_feats + crit_feats + p3_feats
    y = df["gt_dice"].to_numpy()
    groups = df["batch_id"].astype(str).to_numpy()
    for name, cols in sets.items():
        X = df[cols].to_numpy(dtype=float)
        oof = np.full(len(df), np.nan)
        for tr, te in LeaveOneGroupOut().split(X, y, groups):
            model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                  min_samples_leaf=10, l2_regularization=1.0, random_state=seed)
            model.fit(X[tr], y[tr])
            oof[te] = model.predict(X[te])
        df[name] = oof
    return df


def per_sample_spearman(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("sample_id"):
        r = {"sample_id": sid}
        for c in cols:
            if c in g and g[c].notna().all():
                r[c] = g[c].rank().corr(g["gt_dice"].rank())
        rows.append(r)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    return [head, sep] + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    ap.add_argument("--phase4-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--phase3-dir", default=str(REPO_ROOT / "outputs" / "phase3"))
    args = ap.parse_args()
    p4, p3 = Path(args.phase4_dir), Path(args.phase3_dir)

    summary, md = {}, ["# Phase 4 evaluation (GT subsets, out-of-fold)", ""]
    for ds in args.datasets:
        if not (p4 / f"{ds}_ref_scores.csv").is_file():
            print(f"[skip] no scores for {ds}")
            continue
        df = load(ds, p4, p3)
        if ds == "cryofib":
            df = add_cryofib_gbdt(df)
        extra = FIB_SINGLE_FEATURES if ds == "cryofib" else []
        cols = [c for c in list(REF_SCORE_COLUMNS) + list(CRIT_SCORE_COLUMNS) + extra
                + ["gbdt_ref", "gbdt_ref_plus_p3", "gbdt_all_single_mask"] + BASELINES if c in df.columns]
        res = evaluate_scoring_columns(df, cols)
        summary[ds] = res
        n = df["sample_id"].nunique()
        md += [f"## {ds} (n={n} samples)", "",
               "| score | consensus-free | Spearman | Top-1 | MRR | selected Dice (oracle / random) |",
               "|---|:---:|---:|---:|---:|---|"]
        for c, r in sorted(res.items(), key=lambda kv: -np.nan_to_num(kv[1]["mean_spearman_rho"], nan=-9)):
            md.append(f"| `{c}` | {'yes' if c in CONSENSUS_FREE else 'no'} | {r['mean_spearman_rho']:.3f} | "
                      f"{r['top1_acc']:.3f} | {r['mrr']:.3f} | {r['mean_selected_gt_dice']:.4f} "
                      f"({r['mean_oracle_gt_dice']:.4f} / {r['mean_random_gt_dice']:.4f}) |")
        md.append("")
        if ds != "cryofib":
            ps = per_sample_spearman(df, ["ref_soft_dice", "crit_soft_dice", "mean_pairwise_dice", "zs_single_mask"])
            md += ["Per-sample Spearman:", "", *_md_table(ps.round(3)), ""]
        df.to_csv(p4 / f"{ds}_eval_merged.csv", index=False)
        print("\n".join(md[-(len(res) + 6):]))

    (p4 / "phase4_eval.json").write_text(json.dumps(summary, indent=2))
    (p4 / "phase4_eval.md").write_text("\n".join(md))
    print(f"\nWrote {p4 / 'phase4_eval.md'}")


if __name__ == "__main__":
    main()
