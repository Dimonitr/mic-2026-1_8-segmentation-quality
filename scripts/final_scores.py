#!/usr/bin/env python
"""Fit the final consensus-free scorers and write per-candidate final scores (CPU, lightweight).

Inputs : outputs/phase4/<ds>_{ref,critic}_scores.csv, outputs/phase3/<ds>_features.csv
Outputs: outputs/phase4/<ds>_final_scores.csv   (final_score = model fit on all GT; final_oof = held-out)
         outputs/phase4/final_models/<ds>.json  (weights + standardization stats)
         outputs/phase4/phase4_final_eval.md    (out-of-fold metrics vs baselines)

Then export: python scripts/export_submission.py --source phase4 --table final_scores \
                 --score-col final_score --out-dir submission/phase4_final
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import pandas as pd  # noqa: E402

from segqual.final_ranker import SPECS, fit, out_of_fold, predict, save_model  # noqa: E402
from segqual.fusion import evaluate_scoring_columns  # noqa: E402

KEY = ["dataset", "sample_id", "candidate"]
COMPARE = ["final_oof", "crit_soft_dice", "ref_soft_dice", "region_texture_r2", "mean_pairwise_dice", "zs_balanced_all"]


def load_all(ds: str, p4: Path, p3: Path) -> pd.DataFrame:
    ref = pd.read_csv(p4 / f"{ds}_ref_scores.csv", dtype={"candidate": str})
    crit = pd.read_csv(p4 / f"{ds}_critic_scores.csv", dtype={"candidate": str})
    feats = pd.read_csv(p3 / f"{ds}_features.csv", dtype={"candidate": str})
    df = ref.merge(crit[KEY + [c for c in crit.columns if c.startswith("crit_")]], on=KEY, how="left")
    df = df.merge(feats.drop(columns=[c for c in feats.columns if c in df.columns and c not in KEY]), on=KEY, how="left")
    base = pd.read_csv(p3 / f"{ds}_final_rankings.csv", dtype={"candidate": str})
    df = df.merge(base[KEY + ["zs_balanced_all"]], on=KEY, how="left")
    if len(df) != len(ref):
        raise RuntimeError(f"{ds}: merge changed row count {len(ref)} -> {len(df)}")
    df["gt_slot"] = df["gt_slot"].fillna("").astype(str)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "sct", "cryofib"])
    ap.add_argument("--phase4-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--phase3-dir", default=str(REPO_ROOT / "outputs" / "phase3"))
    args = ap.parse_args()
    p4, p3 = Path(args.phase4_dir), Path(args.phase3_dir)

    md = ["# Phase 4 final scorers (out-of-fold on GT subsets)", ""]
    for ds in args.datasets:
        spec = SPECS[ds]
        df = load_all(ds, p4, p3)
        df["final_oof"] = out_of_fold(df, spec)
        model = fit(df, spec)
        df["final_score"] = predict(df, model)
        save_model(model, p4 / "final_models" / f"{ds}.json")
        df.to_csv(p4 / f"{ds}_final_scores.csv", index=False)

        res = evaluate_scoring_columns(df[df["gt_dice"].notna()], [c for c in COMPARE if c in df.columns])
        md += [f"## {ds} — {spec.kind}" + (f" ({spec.column})" if spec.column else
                                           f" ({len(model['features'])} features, {spec.standardize} standardization, target {spec.target})"),
               "", "| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |", "|---|---:|---:|---:|---|"]
        for c in COMPARE:
            if c in res:
                r = res[c]
                md.append(f"| `{c}` | {r['mean_spearman_rho']:.3f} | {r['top1_acc']:.3f} | {r['mrr']:.3f} | "
                          f"{r['mean_selected_gt_dice']:.4f} ({r['mean_oracle_gt_dice']:.4f} / {r['mean_random_gt_dice']:.4f}) |")
        if spec.kind == "pairwise":
            top = sorted(model["weights"].items(), key=lambda kv: -abs(kv[1]))[:6]
            md += ["", "Largest weights (full-GT fit): " + ", ".join(f"`{k}` {v:+.3f}" for k, v in top)]
        md.append("")
        print(f"{ds}: wrote {p4 / f'{ds}_final_scores.csv'} ({len(df)} rows)")
    (p4 / "phase4_final_eval.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
