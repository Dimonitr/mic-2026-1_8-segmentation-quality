#!/usr/bin/env python
"""Render the REPORT.md figures from outputs/phase4 (CPU, lightweight; static PNG, light mode).

Palette (reference categorical slots, fixed order): final ranker = blue, critic = orange,
reference = aqua; the multi-candidate consensus baseline is neutral grey + hatched (reference only).
Error maps use one sequential hue (light -> dark blue).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from segqual.data_loader import discover_dataset  # noqa: E402
from segqual.ranking import evaluate_scoring_columns  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": GREY, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white",
})
DS_LABEL = {"cryoet": "Cryo-ET\n(5 GT volumes)", "sct": "Synchrotron CT\n(2 GT volumes)", "cryofib": "Cryo-FIB\n(169 GT images)"}


def _load_scores(sd: Path, ds: str) -> pd.DataFrame:
    df = pd.read_csv(sd / f"{ds}_final_scores.csv", dtype={"candidate": str, "gt_slot": str})
    df["gt_slot"] = df["gt_slot"].fillna("")
    return df


def fig_results(sd: Path, out: Path) -> None:
    methods = [("final_oof", "Final ranker (ours)", BLUE, None), ("crit_soft_dice", "Critic alone", ORANGE, None),
               ("ref_soft_dice", "Reference alone", AQUA, None),
               ("mean_pairwise_dice", "Consensus (not used; reference only)", GREY, "///")]
    res = {ds: evaluate_scoring_columns(_load_scores(sd, ds), [m[0] for m in methods]) for ds in DS_LABEL}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (key, title) in zip(axes, [("mean_spearman_rho", "Rank correlation with true Dice (Spearman, per ROI)"),
                                       ("top1_acc", "Best candidate ranked first (Top-1)")]):
        x = np.arange(len(DS_LABEL))
        w = 0.2
        for i, (col, label, color, hatch) in enumerate(methods):
            vals = [res[ds][col][key] for ds in DS_LABEL]
            bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=color if not hatch else "white",
                          edgecolor=color, hatch=hatch, linewidth=1.2, label=label)
            if i == 0:  # direct-label our method only
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                            fontsize=8.5, color=TEXT)
        ax.set_xticks(x, [DS_LABEL[d] for d in DS_LABEL])
        ax.set_ylim(0, 1.1)
        ax.set_title(title, loc="left", color=TEXT)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.22), ncol=4, frameon=False)
    fig.savefig(out / "fig1_results.png")
    plt.close(fig)


def fig_calibration(sd: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, ds in zip(axes, DS_LABEL):
        df = _load_scores(sd, ds)
        df = df[df["gt_dice"].notna()]
        r = np.corrcoef(df["crit_soft_dice"], df["gt_dice"])[0, 1]
        lo = min(df["crit_soft_dice"].min(), df["gt_dice"].min()) - 0.01
        ax.plot([lo, 1], [lo, 1], color=GREY, lw=1, ls="--", zorder=1)
        ax.scatter(df["crit_soft_dice"], df["gt_dice"], s=16 if ds == "cryofib" else 28, color=BLUE,
                   edgecolor="white", linewidth=0.6, alpha=0.8, zorder=2)
        ax.set_xlim(lo, 1.0)
        ax.set_ylim(lo, 1.0)
        ax.set_title(f"{DS_LABEL[ds].splitlines()[0]}  (Pearson r = {r:.2f})", loc="left", color=TEXT)
        ax.set_xlabel("Critic-estimated Dice (no GT)")
        ax.grid(True, color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("True Dice")
    fig.text(0.5, -0.04, "Each dot is one candidate mask of a GT sample, scored by the fold model that never saw it; "
             "dashed line = perfect estimate.", ha="center", color=TEXT2, fontsize=9)
    fig.savefig(out / "fig2_critic_calibration.png")
    plt.close(fig)


def _err_map(mask, q_u8, multiclass):
    q = q_u8.astype(np.float32) / 255.0
    if multiclass:
        return 1.0 - np.take_along_axis(q, mask[None].astype(np.int64), axis=0)[0]
    return np.abs(mask.astype(np.float32) - q)


def _norm(img):
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def _contour(ax, mask, color, lw=1.0):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def fig_binary_case(sd: Path, data_root: Path, out: Path, ds: str, sid: str, cands, fname: str,
                    crop=None, z=None, title=""):
    rec = {r.sample_id: r for r in discover_dataset(ds, data_root)}[sid]
    gt_vol = tifffile.imread(rec.gt_path) > 0
    maps = np.load(sd / "critic_maps" / ds / f"{sid}.npz")
    scores = _load_scores(sd, ds).set_index(["sample_id", "candidate"])
    if z is None:  # slice with the most GT foreground
        z = int(np.argmax(gt_vol.reshape(gt_vol.shape[0], -1).sum(1)))
    img = _norm(tifffile.imread(rec.image_path, key=z).astype(np.float32))
    cs = crop or (slice(None), slice(None))
    fig, axes = plt.subplots(len(cands), 3, figsize=(11.5, 4.0 * len(cands)), gridspec_kw={"wspace": 0.08, "hspace": 0.25})
    for row, cand in zip(np.atleast_2d(axes), cands):
        mask = tifffile.imread(rec.pred_paths[cand], key=z) > 0
        err_est = _err_map(mask, maps[cand][z], False)
        err_true = mask ^ gt_vol[z]
        s = scores.loc[(sid, cand)]
        row[0].imshow(img[cs], cmap="gray")
        _contour(row[0], gt_vol[z][cs], "white", 1.2)
        _contour(row[0], mask[cs], ORANGE, 1.0)
        row[0].set_title(f"{cand}\ntrue Dice {s['gt_dice']:.3f} | critic estimate {s['crit_soft_dice']:.3f}",
                         loc="left", fontsize=9.5)
        im = row[1].imshow(err_est[cs], cmap=SEQ, vmin=0, vmax=1)
        row[1].set_title("Critic-estimated error\nprobability (no GT)", loc="left", fontsize=9.5)
        row[2].imshow(err_true[cs], cmap=SEQ, vmin=0, vmax=1)
        row[2].set_title("True error\n(candidate ≠ GT)", loc="left", fontsize=9.5)
        for a in row:
            a.set_xticks([]), a.set_yticks([])
            a.spines[:].set_visible(False)
    fig.colorbar(im, ax=np.atleast_2d(axes)[:, 1:].ravel().tolist(), fraction=0.025, pad=0.01)
    handles = [Patch(facecolor="none", edgecolor="white", label="GT (outline)"),
               Patch(facecolor="none", edgecolor=ORANGE, label="Candidate (outline)")]
    leg = np.atleast_2d(axes)[0, 0].legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.85)
    leg.get_frame().set_facecolor("#333333")
    for t in leg.get_texts():
        t.set_color("white")
    fig.suptitle(f"{title} (slice z={z})", x=0.02, ha="left", fontsize=11.5)
    fig.savefig(out / fname)
    plt.close(fig)


def fig_cryofib_case(sd: Path, data_root: Path, out: Path, sid: str, fname: str) -> None:
    rec = {r.sample_id: r for r in discover_dataset("cryofib", data_root)}[sid]
    img = _norm(tifffile.imread(rec.image_path).astype(np.float32))
    df = _load_scores(sd, "cryofib")
    d = df[df["sample_id"] == sid].set_index("candidate")
    ours = d["final_oof"].idxmax()
    cons = d["mean_pairwise_dice"].idxmax() if "mean_pairwise_dice" in d else None
    gt = tifffile.imread(rec.gt_path)
    maps = np.load(sd / "critic_maps" / "cryofib" / f"{sid}.npz")
    cls_cmap = ListedColormap([(0, 0, 0, 0), BLUE, ORANGE, AQUA, YELLOW])
    names = ["GIS (Pt layer)", "Lamella", "Cracks & holes", "Vacuum"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), gridspec_kw={"wspace": 0.05, "hspace": 0.22})
    axes = axes.ravel()
    for ax, cand, label in [(axes[0], ours, "Our first choice"), (axes[1], cons, "Consensus first choice")]:
        m = tifffile.imread(rec.pred_paths[cand])
        ax.imshow(img, cmap="gray")
        ax.imshow(m, cmap=cls_cmap, vmin=0, vmax=4, alpha=0.45, interpolation="nearest")
        ax.set_title(f"{label}: label {cand} ({d.loc[cand, 'source']})\ntrue Dice {d.loc[cand, 'gt_dice']:.3f}",
                     loc="left", fontsize=9.5)
    m = tifffile.imread(rec.pred_paths[cons])
    im = axes[2].imshow(_err_map(m, maps[cons], True), cmap=SEQ, vmin=0, vmax=1)
    axes[2].set_title(f"Critic-estimated error of label {cons}\n(no GT used)", loc="left", fontsize=9.5)
    axes[3].imshow(m != gt, cmap=SEQ, vmin=0, vmax=1)
    axes[3].set_title(f"True error of label {cons}\n(vs proofread mask)", loc="left", fontsize=9.5)
    for a in axes:
        a.set_xticks([]), a.set_yticks([])
        a.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes[2:].tolist(), fraction=0.025, pad=0.01)
    axes[0].legend(handles=[Patch(color=c, label=n) for c, n in zip([BLUE, ORANGE, AQUA, YELLOW], names)],
                   loc="lower left", fontsize=7.5, framealpha=0.85)
    fig.savefig(out / fname)
    plt.close(fig)


def fig_sct_outlier(sd: Path, data_root: Path, out: Path, sid: str = "WL006", normal: str = "WL011",
                    z: int = 256) -> None:
    recs = {r.sample_id: r for r in discover_dataset("sct", data_root)}
    scores = _load_scores(sd, "sct").set_index(["sample_id", "candidate"])
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), gridspec_kw={"wspace": 0.05, "hspace": 0.2})
    for row, s_id, note in [(axes[0], normal, "GT available"), (axes[1], sid, "no GT; review priority #1")]:
        rec = recs[s_id]
        maps = np.load(sd / "critic_maps" / "sct" / f"{s_id}.npz")
        d = scores.loc[s_id]
        cand = d["crit_soft_dice"].idxmin()  # show the candidate the critic distrusts most
        img = _norm(tifffile.imread(rec.image_path, key=z).astype(np.float32))
        m = tifffile.imread(rec.pred_paths[cand], key=z) > 0
        row[0].imshow(img, cmap="gray")
        row[0].set_title(f"{s_id} ({note})\nimage, z={z}", loc="left", fontsize=9.5)
        row[1].imshow(img, cmap="gray")
        row[1].imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([ORANGE]), alpha=0.45, interpolation="nearest")
        gt_txt = "" if pd.isna(d.loc[cand, "gt_dice"]) else f" | true Dice {d.loc[cand, 'gt_dice']:.3f}"
        row[1].set_title(f"candidate {cand} (orange = tissue)\ncritic estimate {d.loc[cand, 'crit_soft_dice']:.3f}{gt_txt}",
                         loc="left", fontsize=9.5)
        im = row[2].imshow(_err_map(m, maps[cand][z], False), cmap=SEQ, vmin=0, vmax=1)
        row[2].set_title("critic-estimated error\n(no GT used)", loc="left", fontsize=9.5)
        for a in row:
            a.set_xticks([]), a.set_yticks([])
            a.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes[:, 2].tolist(), fraction=0.04, pad=0.01)
    fig.savefig(out / "fig6_sct_normal_vs_outlier.png")
    plt.close(fig)


def fig_triage(sd: Path, out: Path) -> None:
    q = pd.read_csv(sd / "cryofib_review_queue.csv")
    err = 1 - q["mean_true_dice"]
    frac = np.arange(1, len(q) + 1) / len(q)
    ours = np.cumsum(err.to_numpy()) / err.sum()
    oracle = np.cumsum(np.sort(err.to_numpy())[::-1]) / err.sum()
    s = pd.read_csv(sd / "sct_review_queue.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.plot(frac, ours, color=BLUE, lw=2, label="Our priority")
    ax.plot(frac, oracle, color=GREY, lw=2, ls="--", label="Perfect ordering (uses GT)")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls=":", label="Random order")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.axvline(0.2, color=GRID, lw=1)
    k = int(round(0.2 * len(q))) - 1
    ax.annotate(f"{ours[k]:.0%} of error\nin top 20%", (0.2, ours[k]), xytext=(0.32, ours[k] - 0.22),
                arrowprops=dict(arrowstyle="-", color=TEXT2), fontsize=9, color=TEXT)
    ax.set_xlabel("Fraction of Cryo-FIB images reviewed (highest priority first)")
    ax.set_ylabel("Share of total candidate error found")
    ax.set_title("Cryo-FIB review queue (169 GT images)", loc="left")
    ax.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax = axes[1]
    s = s.sort_values("priority", ascending=True)
    colors = [BLUE if r <= 2 else "#a9c9f0" for r in s["review_rank"]]
    ax.barh(s["sample_id"], s["priority"], color=colors, height=0.7)
    for y, (sid, p, r) in enumerate(zip(s["sample_id"], s["priority"], s["review_rank"])):
        if r <= 2:
            ax.text(p + 0.01, y, f"{p:.2f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Priority = mean estimated error of the volume's candidates")
    ax.set_title("Synchrotron-CT review queue (20 volumes)", loc="left")
    ax.tick_params(axis="y", labelsize=8)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "fig5_review_queue.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "phase4"))
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "report_figures"))
    args = ap.parse_args()
    sd, dr, out = Path(args.scores_dir), Path(args.data_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_results(sd, out)
    fig_calibration(sd, out)
    fig_binary_case(sd, dr, out, "cryoet", "CryoET024", ["pred_039", "pred_238"], "fig3_cryoet_error_maps.png",
                    crop=(slice(128, 384), slice(128, 384)), title="Cryo-ET CryoET024: eroded vs dilated candidate")
    fig_cryofib_case(sd, dr, out, "img_0101", "fig4_cryofib_case.png")
    fig_sct_outlier(sd, dr, out)
    fig_triage(sd, out)
    print(f"Figures -> {out}")


if __name__ == "__main__":
    main()
