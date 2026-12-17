#!/usr/bin/env python
"""Figures that only the video slides need (CPU, light): dataset strip, method diagram, leakage check.

Same palette as the report (scripts/make_report_figures.py). Output: presentation/figures/.
"""

from __future__ import annotations

import argparse
import json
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from segqual.data_loader import discover_dataset  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, TEXT, TEXT2, GRID = "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def _norm(img):
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


def _off(ax):
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines[:].set_visible(False)


def dataset_strip(dr: Path, out: Path) -> None:
    """One image per dataset with its GT outlined: what a candidate mask looks like."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.05})
    et = {r.sample_id: r for r in discover_dataset("cryoet", dr, gt_only=True)}["CryoET024"]
    sct = {r.sample_id: r for r in discover_dataset("sct", dr, gt_only=True)}["WL011"]
    fib = {r.sample_id: r for r in discover_dataset("cryofib", dr, gt_only=True)}["img_0101"]
    z_et = 50
    panels = [
        (_norm(tifffile.imread(et.image_path, key=z_et)[128:384, 128:384].astype(np.float32)),
         tifffile.imread(et.gt_path, key=z_et)[128:384, 128:384] > 0, "Cryo-ET: synaptic vesicles\n47 tomograms x 8 masks"),
        (_norm(tifffile.imread(sct.image_path, key=256).astype(np.float32)),
         tifffile.imread(sct.gt_path, key=256) > 0, "Synchrotron CT: placenta tissue\n20 volumes x 10 masks"),
    ]
    for ax, (img, gt, title) in zip(axes[:2], panels):
        ax.imshow(img, cmap="gray")
        ax.contour(gt.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.0)
        ax.set_title(title, loc="left", fontsize=12)
        _off(ax)
    img = _norm(tifffile.imread(fib.image_path).astype(np.float32))
    gt = tifffile.imread(fib.gt_path)
    axes[2].imshow(img, cmap="gray")
    axes[2].imshow(gt, cmap=ListedColormap([(0, 0, 0, 0), BLUE, ORANGE, AQUA, YELLOW]), vmin=0, vmax=4, alpha=0.4,
                   interpolation="nearest")
    axes[2].set_title("Cryo-FIB: lamella layout (5 classes)\n169 images x 4 masks", loc="left", fontsize=12)
    _off(axes[2])
    fig.savefig(out / "slide_datasets.png")
    plt.close(fig)


def method_diagram(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0.3, 5.5)
    ax.axis("off")

    def box(x, y, w, h, text, color, fc="white", bold=False, fs=11.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    ec=color, fc=fc, lw=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT,
                fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, color=TEXT2, lw=1.5))

    box(0.1, 1.85, 2.5, 1.5, "image\n+ ONE candidate mask\n(never compared with\nother candidates)", GREY, fs=11)
    rows = [(3.75, "Reference network\nsegments the image itself", AQUA),
            (2.3, "Critic network\nimage + candidate -> corrected mask\n= Dice estimate + error map", ORANGE),
            (0.85, "Explainable features\nintensity fit (mutual information),\nshape priors from GT, morphology", YELLOW)]
    for y, text, color in rows:
        box(3.2, y, 4.1, 1.15, text, color, fs=11)
        arrow(2.65, 2.6, 3.15, y + 0.57)
        arrow(7.35, y + 0.57, 7.95, 2.6)
    box(8.0, 1.95, 2.1, 1.3, "Pairwise ranker\n(per dataset)", BLUE, bold=True)
    for y, text in [(3.75, "Ranking of\ncandidates"), (2.3, "Error map:\nwhere it is wrong"), (0.85, "Review priority\nper ROI")]:
        box(10.8, y, 2.6, 1.0, text, BLUE, fc="#eef5fd", fs=11)
        arrow(10.15, 2.6, 10.75, y + 0.5)
    ax.text(3.2, 5.35, "Trained only on the GT samples provided, evaluated on held-out folds "
            "(one volume / one physical lamella group at a time)", fontsize=10.5, color=TEXT2, va="top")
    fig.savefig(out / "slide_method.png")
    plt.close(fig)


def leakage(dr: Path, out: Path, backup: Path) -> None:
    """Same lamella in two batches + effect on held-out reference Dice under the old batch split."""
    recs = {r.sample_id: r for r in discover_dataset("cryofib", dr, gt_only=True)}
    g = pd.read_csv(REPO_ROOT / "splits" / "cryofib_lamella_groups.csv", dtype=str)
    batch = dict(zip(g["sample_id"], g["batch_id"]))
    grp = dict(zip(g["sample_id"], g["lamella_group"]))
    seen = {s: any(grp[o] == grp[s] and batch[o] != batch[s] for o in grp) for s in grp}
    ref = {}
    for f in sorted((backup / "models" / "cryofib").glob("fold*_log.json")):
        ref.update(json.loads(f.read_text())["val_dice"])
    r = pd.Series(ref)
    s = pd.Series(seen)
    vals = [r[s[s].index].mean(), r[s[~s].index].mean()]
    ns = [int(s.sum()), int((~s).sum())]

    fig = plt.figure(figsize=(13, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.12)
    for k, sid in enumerate(["img_0060", "img_0076"]):
        ax = fig.add_subplot(gs[k])
        ax.imshow(_norm(tifffile.imread(recs[sid].image_path).astype(np.float32))[100:700, 300:1200], cmap="gray")
        ax.set_title(f"{sid}  ({batch[sid].replace('_', ' ')})", loc="left", fontsize=12)
        _off(ax)
    ax = fig.add_subplot(gs[2])
    ax.set_position(ax.get_position().translated(0.06, 0))
    bars = ax.bar([0, 1], vals, width=0.55, color=[GREY, BLUE])
    for b, v, n in zip(bars, vals, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=12, color=TEXT)
    ax.set_xticks([0, 1], [f"same lamella\nin training ({ns[0]})", f"lamella not\nin training ({ns[1]})"])
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("held-out reference Dice")
    ax.set_title("Old batch split: inflated scores", loc="left", fontsize=12)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    fig.savefig(out / "slide_leakage.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--backup-dir", default=str(REPO_ROOT / "outputs" / "phase4_batchsplit_backup"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "presentation" / "figures"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dr = Path(args.data_root)
    dataset_strip(dr, out)
    method_diagram(out)
    leakage(dr, out, Path(args.backup_dir))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
