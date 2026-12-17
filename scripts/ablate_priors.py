#!/usr/bin/env python
"""Do intensity-fit and shape-prior features improve the final scorer? (CPU, minutes)

Pre-declared variants (fixed before looking at results):
  base         current final ranker features (final_ranker.SPECS)
  +hist        base + compact intensity-fit set (HIST)
  +prior       base + GT shape-prior features
  +hist+prior  base + both
Analysis only (not selectable): trainfree = classical + HIST + prior features (no networks).

Reported:
  1. each new feature alone (prior features with a prior that excludes the row's own GT);
  2. plain out-of-fold result of every variant (same held-out groups as the final scorer);
  3. NESTED selection: inside each outer fold, the variant with the best inner out-of-fold
     score ((Spearman + MRR) / 2) is chosen using the training groups only, then evaluated on the
     held-out group. This is the honest estimate of "pick the best variant", free of the
     selection optimism of reading (2).

Shape priors are refit for every (outer, inner) split: a row's prior never contains the held-out
GT or its own GT (shape_prior.PriorContext).

Inputs: outputs/phase4/<ds>_candidate_scores.csv, outputs/phase4/features/<ds>_intensity.csv,
        outputs/phase4/features/<ds>_shape_stats.pkl
Output: outputs/phase4/features/ablation_<ds>.md
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from segqual.final_ranker import SPECS, SHAPE_2D, SHAPE_3D, fit, out_of_fold, predict  # noqa: E402
from segqual.intensity_fit import INTENSITY_FEATURES  # noqa: E402
from segqual.ranking import evaluate_scoring_columns  # noqa: E402
from segqual.shape_prior import PRIOR_FEATURES, PriorContext  # noqa: E402
from segqual.splits import add_cv_group_column  # noqa: E402

HIST = ["nmi_int", "mib_int", "xmi_joint", "js_int"]


def load(ds: str, scores_dir: Path, feat_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(scores_dir / f"{ds}_candidate_scores.csv", dtype={"candidate": str, "gt_slot": str})
    df["gt_slot"] = df["gt_slot"].fillna("")
    it = pd.read_csv(feat_dir / f"{ds}_intensity.csv", dtype={"candidate": str})
    df = df.merge(it.drop(columns=["dataset"]), on=["sample_id", "candidate"], how="left", validate="1:1")
    assert df[INTENSITY_FEATURES].notna().all().all(), "missing intensity features"
    return add_cv_group_column(df)


def variants(ds: str, has_prior: bool) -> dict:
    base = list(SPECS[ds].features)
    v = {"base": base, "+hist": base + HIST}
    if has_prior:
        v["+prior"] = base + PRIOR_FEATURES[ds]
        v["+hist+prior"] = base + HIST + PRIOR_FEATURES[ds]
    return v


def _metrics(df, col):
    r = evaluate_scoring_columns(df, [col])[col]
    return r["mean_spearman_rho"], r["top1_acc"], r["mrr"]


def nested(gt: pd.DataFrame, ds: str, var: dict, ctx) -> tuple:
    spec0 = SPECS[ds]
    groups = sorted(gt["cv_group"].astype(str).unique())
    pred = pd.Series(np.nan, index=gt.index)
    chosen = {}
    for k in groups:
        te = gt["cv_group"].astype(str) == k
        inner = gt[~te]
        best, best_score = None, -np.inf
        for name, feats in var.items():
            spec = replace(spec0, features=feats)
            ip = pd.Series(np.nan, index=inner.index)
            for i in sorted(inner["cv_group"].astype(str).unique()):
                ti = inner["cv_group"].astype(str) == i
                tr, ts = inner[~ti], inner[ti]
                if ctx is not None and any(f in ctx.features for f in feats):
                    tr, ts = ctx.add(tr, {k, i}), ctx.add(ts, {k, i})
                ip.loc[ts.index] = predict(ts, fit(tr, spec)).to_numpy()
            rho, _, mrr = _metrics(inner.assign(_p=ip), "_p")
            if (rho + mrr) / 2 > best_score + 1e-12:
                best, best_score = name, (rho + mrr) / 2
        spec = replace(spec0, features=var[best])
        tr, ts = gt[~te], gt[te]
        if ctx is not None and any(f in ctx.features for f in var[best]):
            tr, ts = ctx.add(tr, {k}), ctx.add(ts, {k})
        pred.loc[ts.index] = predict(ts, fit(tr, spec)).to_numpy()
        chosen[k] = best
    return pred, chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["cryoet", "cryofib", "sct"])
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--features-dir", default=str(REPO_ROOT / "outputs" / "phase4" / "features"))
    args = ap.parse_args()
    sd, fd = Path(args.scores_dir), Path(args.features_dir)

    for ds in args.datasets:
        df = load(ds, sd, fd)
        gt = df[df["gt_dice"].notna()].copy()
        pkl = fd / f"{ds}_shape_stats.pkl"
        ctx = PriorContext(ds, [pkl]) if pkl.exists() else None
        md = [f"# Prior-feature ablation: {ds} ({gt['sample_id'].nunique()} GT ROIs, {len(gt)} candidates, "
              f"{gt['cv_group'].nunique()} held-out groups)", ""]

        # 1. single features
        single = gt if ctx is None else ctx.add(gt)  # prior excludes each row's own GT
        cols = INTENSITY_FEATURES + (ctx.features if ctx else []) + [c for c in ["crit_soft_dice", "region_texture_r2"] if c in gt]
        res = evaluate_scoring_columns(single, cols)
        md += ["## 1. Single features (higher score = better candidate)", "", "| feature | Spearman | Top-1 | MRR |",
               "|---|---:|---:|---:|"]
        md += [f"| {c} | {v['mean_spearman_rho']:.3f} | {v['top1_acc']:.3f} | {v['mrr']:.3f} |" for c, v in res.items()]
        md.append("")

        if ds == "sct":  # 2 GT volumes: nothing to fit; analysis only
            (fd / f"ablation_{ds}.md").write_text("\n".join(md) + "\n")
            print("\n".join(md))
            continue

        # 2. plain OOF per variant (+ analysis-only training-free variant)
        var = variants(ds, ctx is not None)
        extra = {"trainfree (analysis)": (SHAPE_3D if ds == "cryoet" else SHAPE_2D) + HIST + (ctx.features if ctx else [])}
        md += ["## 2. Out-of-fold per variant (reads optimistic if you pick the max)", "",
               "| variant | #feat | Spearman | Top-1 | MRR |", "|---|---:|---:|---:|---:|"]
        for name, feats in {**var, **extra}.items():
            gt[f"v_{name}"] = out_of_fold(gt, replace(SPECS[ds], features=feats), ctx)
            rho, t1, mrr = _metrics(gt, f"v_{name}")
            md.append(f"| {name} | {len(feats)} | {rho:.3f} | {t1:.3f} | {mrr:.3f} |")
        md.append("")

        # 3. nested selection
        gt["nested"], chosen = nested(gt, ds, var, ctx)
        rho, t1, mrr = _metrics(gt, "nested")
        b_rho, b_t1, b_mrr = _metrics(gt, "v_base")
        md += ["## 3. Nested selection (honest estimate of choosing among the variants)", "",
               f"- nested: Spearman {rho:.3f}, Top-1 {t1:.3f}, MRR {mrr:.3f}  (base: {b_rho:.3f} / {b_t1:.3f} / {b_mrr:.3f})",
               f"- chosen per outer fold: {chosen}", ""]
        per = gt.groupby("cv_group").apply(lambda g: pd.Series({n: _metrics(g, f"v_{n}")[0] for n in var}))
        md += ["Per held-out group Spearman:", "", per.round(3).to_markdown() if hasattr(per, "to_markdown") and _has_tabulate()
               else per.round(3).to_string(), ""]
        (fd / f"ablation_{ds}.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
