#!/usr/bin/env python
"""Explainer figures for the report, plus optional fly-through GIFs and galleries (CPU, lightweight).

Writes to report_figures/ (the first five are in REPORT.md and are made by default):
  mi_concept.png              intensity fit on a synthetic vesicle (too small / right / too big)
  mi_real_cryoet.png          the same measurement on a real Cryo-ET crop (GT, eroded, dilated)
  vesicle_prior_cryoet.png    shape prior: vesicle diameters of two candidates vs the training GT
  layout_prior_cryofib.png    layout prior: vertical class profile of a candidate vs the training GT
  reference_maps_cryoet.png   reference uncertainty vs reference disagreement vs critic vs true error
  flythrough_cryoet.gif       Z fly-through: candidate, reference confidence, critic error, true error
  flythrough_sct.gif          the same for the lowest-ranked sCT candidate of WL011
  gallery_cryofib.png         four images across the review queue (needs critic maps of those images)
  gallery_cryoet.png          all five labelled tomograms (needs critic maps of all five)

Every prior shown is fit without the sample on display (as in cross-validation). Numbers printed
on the figures are computed here, from the data shown.

    python scripts/make_explainer_figures.py            # the five report figures
    python scripts/make_explainer_figures.py --only flythrough_cryoet gallery_cryofib
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.font_manager import findfont  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from sklearn.metrics import mutual_info_score  # noqa: E402

from make_report_figures import (AQUA, BLUE, GREY, ORANGE, SEQ, TEXT, TEXT2, YELLOW,  # noqa: E402
                                 _clean, _contour, _err_map, _load_scores, _norm)
from segqual.data_loader import discover_dataset  # noqa: E402
from segqual.shape_prior import fit_layout_prior, fit_vesicle_prior, vesicle_prior_features  # noqa: E402
from segqual.splits import cv_group  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT.parent / "1.8 Datasets"
GREEN = "#23a691"  # slide accent (teal)


# ----------------------------------------------------------------------------- intensity fit
def mi_bits(image: np.ndarray, labels: np.ndarray, n_bins: int = 64) -> float:
    """MI between label and equal-frequency intensity bin (as in segqual.intensity_fit), in bits."""
    edges = np.unique(np.quantile(image, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return mutual_info_score(labels.ravel(), np.digitize(image, edges).ravel()) / np.log(2)


def _mirrored_hist(ax, image, inside, bins):
    out_h, _ = np.histogram(image[~inside], bins=bins)
    in_h, _ = np.histogram(image[inside], bins=bins)
    w = np.diff(bins)
    ax.bar(bins[:-1], out_h, width=w, align="edge", color=GREY, edgecolor="none")
    ax.bar(bins[:-1], -in_h, width=w, align="edge", color=ORANGE, edgecolor="none")
    ax.axhline(0, color=TEXT2, lw=0.8)
    m = max(out_h.max(), in_h.max())
    ax.set_ylim(-1.05 * m, 1.05 * m)
    ax.axis("off")


def _three_masks_figure(img, masks, titles, highlight, bins, note, fname, out, gt=None):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), gridspec_kw={"height_ratios": [1.25, 0.75], "hspace": 0.05})
    for k, (m, t) in enumerate(zip(masks, titles)):
        a = axes[0, k]
        a.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        if gt is not None:
            _contour(a, gt, "white", 1.0)
        _contour(a, m, ORANGE, 2.0)
        a.set_title(t, fontsize=13, color=GREEN if k == highlight else TEXT,
                    fontweight="bold" if k == highlight else "normal")
        _mirrored_hist(axes[1, k], img, m, bins)
        mi = mi_bits(img, m)
        axes[1, k].text(0.5, -0.12, f"MI = {mi:.2f} bits", transform=axes[1, k].transAxes, ha="center",
                        va="top", fontsize=13, color=GREEN if k == highlight else TEXT,
                        fontweight="bold" if k == highlight else "normal")
    axes[1, 0].text(0.0, 0.75, "outside", transform=axes[1, 0].transAxes, color=TEXT2, fontsize=10)
    axes[1, 0].text(0.0, 0.12, "inside", transform=axes[1, 0].transAxes, color=ORANGE, fontsize=10)
    _clean(axes[0])
    fig.text(0.5, 0.0, note, ha="center", fontsize=9, color=TEXT2)
    fig.savefig(out / fname)
    plt.close(fig)


def fig_mi_concept(out: Path, **_):
    rng = np.random.default_rng(0)
    n, r0 = 48, 11.5
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    rr = np.hypot(yy, xx)
    img = np.where(rr <= r0, 0.25, 0.70) + rng.normal(0, 0.07, (n, n))
    img = np.clip(ndi.gaussian_filter(img, 0.6), 0, 1)
    masks = [rr <= r for r in (6.5, r0, 16.5)]
    _three_masks_figure(img, masks, ["Too small", "Right size", "Too big"], 1, np.linspace(0, 1, 41),
                        "Illustration on a synthetic image. Histograms: image intensity outside (grey) and inside "
                        "(orange) the mask; MI over 64 equal-frequency bins.", "mi_concept.png", out)


def fig_mi_real_cryoet(out: Path, data_root: Path, sd: Path, **_):
    sid, cands = "CryoET024", ["pred_039", "pred_238"]
    rec = {r.sample_id: r for r in discover_dataset("cryoet", data_root)}[sid]
    gt = tifffile.imread(rec.gt_path) > 0
    z = int(np.argmax(gt.reshape(gt.shape[0], -1).sum(1)))
    g = gt[z]
    win = 160  # window with the most GT vesicle pixels
    dens = ndi.uniform_filter(g.astype(np.float32), win)
    cy, cx = np.unravel_index(np.argmax(dens[win // 2:-win // 2, win // 2:-win // 2]), (g.shape[0] - win, g.shape[1] - win))
    cs = (slice(cy, cy + win), slice(cx, cx + win))
    img = _norm(tifffile.imread(rec.image_path, key=z).astype(np.float32))[cs]
    ms = [tifffile.imread(rec.pred_paths[cands[0]], key=z)[cs] > 0, g[cs],
          tifffile.imread(rec.pred_paths[cands[1]], key=z)[cs] > 0]
    sc = _load_scores(sd, "cryoet").set_index(["sample_id", "candidate"])
    titles = [f"Eroded (Dice {sc.loc[(sid, cands[0]), 'gt_dice']:.2f})", "Ground truth",
              f"Dilated (Dice {sc.loc[(sid, cands[1]), 'gt_dice']:.2f})"]
    _three_masks_figure(img, ms, titles, 1, np.linspace(0, 1, 41),
                        f"Real data: {sid}, slice z={z}, {win}x{win} px crop; MI computed on this crop. On whole "
                        "tomograms the differences are much smaller, so this feature is weak on its own for Cryo-ET.",
                        "mi_real_cryoet.png", out)


# ----------------------------------------------------------------------------- shape priors
def fig_vesicle_prior(out: Path, sd: Path, **_):
    sid, cands = "CryoET024", {"pred_039": ("Eroded candidate", ORANGE), "pred_238": ("Dilated candidate", BLUE)}
    st = pickle.load(open(sd / "features" / "cryoet_shape_stats.pkl", "rb"))
    prior = fit_vesicle_prior([v for k, v in st["gt"].items() if k != sid])
    sc = _load_scores(sd, "cryoet").set_index(["sample_id", "candidate"])
    all_dxy = np.concatenate([v["dxy"] for k, v in st["gt"].items() if k != sid])
    bins = np.linspace(0, np.quantile(all_dxy, 0.995) * 1.6, 45)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.55})
    a.hist(all_dxy, bins=bins, density=True, color="#d9d9d9", label="Training GT (other 4 tomograms)")
    rows = [("This tomogram's GT", -vesicle_prior_features(st["gt"][sid], prior)["sp_neg_dxy_w1"], GREEN)]
    for cand, (lab, col) in cands.items():
        s = st["cand"][(sid, cand)]
        a.hist(s["dxy"], bins=bins, density=True, histtype="step", lw=2, color=col,
               label=f"{lab} (Dice {sc.loc[(sid, cand), 'gt_dice']:.2f})")
        rows.append((lab, -vesicle_prior_features(s, prior)["sp_neg_dxy_w1"], col))
    a.set_xlabel("In-plane vesicle diameter (px)")
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_title(f"{sid}: vesicle diameters vs the shape prior", loc="left")
    a.legend(frameon=False, fontsize=9)
    y = np.arange(len(rows))[::-1]
    b.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yy, r in zip(y, rows):
        b.text(r[1] + 0.05, yy, f"{r[1]:.2f} px", va="center", fontsize=10, color=TEXT)
    b.set_yticks(y, [r[0] for r in rows])
    b.set_xlabel("Distance from the prior's diameter distribution (px)")
    b.set_title("Shape-prior feature (lower = more plausible)", loc="left")
    b.set_xlim(0, max(r[1] for r in rows) * 1.35)
    fig.savefig(out / "vesicle_prior_cryoet.png")
    plt.close(fig)


def fig_layout_prior(out: Path, data_root: Path, sd: Path, **_):
    st = pickle.load(open(sd / "features" / "cryofib_shape_stats.pkl", "rb"))
    df = _load_scores(sd, "cryofib")
    ml = df[(df["source"] != "proofread") & (df["gt_dice"] < 0.9)].copy()
    priors = {}

    def prior_for(sid):  # fit without the image's own lamella fold, as in cross-validation
        g = cv_group("cryofib", sid)
        if g not in priors:
            priors[g] = fit_layout_prior([v for k, v in st["gt"].items() if cv_group("cryofib", k) != g])
        return priors[g]

    ml["prof_l1"] = [np.abs(st["cand"][(s, c)]["prof"][1:] - prior_for(s)["prof_mu"][1:]).sum()
                     for s, c in zip(ml["sample_id"], ml["candidate"])]
    pick = ml.sort_values("prof_l1").iloc[-1]  # most unusual vertical layout among clearly wrong masks
    sid, cand = pick["sample_id"], pick["candidate"]
    prior = prior_for(sid)
    rec = {r.sample_id: r for r in discover_dataset("cryofib", data_root)}[sid]
    img = _norm(tifffile.imread(rec.image_path).astype(np.float32))
    m = tifffile.imread(rec.pred_paths[cand])
    prof = st["cand"][(sid, cand)]["prof"]
    from matplotlib.colors import ListedColormap
    cls_cmap = ListedColormap([(0, 0, 0, 0), BLUE, ORANGE, AQUA, YELLOW])
    names = {1: "GIS (Pt layer)", 2: "Lamella", 3: "Cracks & holes", 4: "Vacuum"}
    fig = plt.figure(figsize=(11.5, 4.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[2.2, 1, 1, 1, 1], wspace=0.25)
    a = fig.add_subplot(gs[0])
    a.imshow(img, cmap="gray")
    a.imshow(m, cmap=cls_cmap, vmin=0, vmax=4, alpha=0.45, interpolation="nearest")
    a.set_title(f"{sid}, ML mask {cand} (Dice {pick['gt_dice']:.2f})", loc="left", fontsize=10)
    _clean(a)
    y = (np.arange(prof.shape[1]) + 0.5) / prof.shape[1]
    for k, c in enumerate(range(1, 5)):
        b = fig.add_subplot(gs[k + 1])
        col = [BLUE, ORANGE, AQUA, YELLOW][k]
        b.fill_betweenx(y, 0, prior["prof_mu"][c], color="#d9d9d9", label="training GT (mean)")
        b.plot(prof[c], y, color=col, lw=2, label="this mask")
        b.set_ylim(1, 0)
        b.set_title(names[c], fontsize=9.5, loc="left")
        b.set_xticks([])
        b.set_yticks([0, 1], ["top", "bottom"] if k == 0 else ["", ""])
        if k == 0:
            fig.legend(*b.get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper left",
                       bbox_to_anchor=(0.02, 0.92))
    fig.text(0.42, 0.02, "Where each class sits, top to bottom of the image (share of the class per horizontal band). "
             "Prior fit without this image's lamella group.", fontsize=9, color=TEXT2)
    fig.savefig(out / "layout_prior_cryofib.png")
    plt.close(fig)
    print(f"layout prior example: {sid} {cand} (Dice {pick['gt_dice']:.3f})")


# ----------------------------------------------------------------------------- reference vs critic
def _ref_unc(p):
    return 1.0 - np.abs(2.0 * p - 1.0)


def fig_reference_maps(out: Path, data_root: Path, sd: Path, **_):
    sid, cand = "CryoET024", "pred_039"
    rec = {r.sample_id: r for r in discover_dataset("cryoet", data_root)}[sid]
    gt = tifffile.imread(rec.gt_path) > 0
    z = int(np.argmax(gt.reshape(gt.shape[0], -1).sum(1)))
    cs = (slice(128, 384), slice(128, 384))
    img = _norm(tifffile.imread(rec.image_path, key=z).astype(np.float32))
    m = tifffile.imread(rec.pred_paths[cand], key=z) > 0
    p = np.load(sd / "prob_maps" / "cryoet" / f"{sid}.npz")["prob_u8"][z].astype(np.float32) / 255
    q = np.load(sd / "critic_maps" / "cryoet" / f"{sid}.npz")[cand][z]
    ev = sd / "reference_uncertainty_eval.md"
    au = {}
    if (sd / "cryoet_reference_uncertainty_eval.csv").is_file():
        r = pd.read_csv(sd / "cryoet_reference_uncertainty_eval.csv")
        au = {"unc": r.unc_auroc.mean(), "dis": r.dis_auroc.mean()}
    c = pd.read_csv(sd / "stability" / "cryoet_spatial_eval.csv")
    au["crit"] = c.auroc.mean()
    panels = [(_ref_unc(p), "Reference uncertainty", au.get("unc")),
              (np.abs(m - p), "Reference disagreement", au.get("dis")),
              (_err_map(m, q, False), "Critic error estimate", au.get("crit")),
              (m ^ gt[z], "True error", None)]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), gridspec_kw={"wspace": 0.05})
    axes[0].imshow(img[cs], cmap="gray")
    _contour(axes[0], gt[z][cs], "white", 1.0)
    _contour(axes[0], m[cs], ORANGE, 1.0)
    axes[0].set_title("Eroded candidate (orange),\nGT (white)", loc="left", fontsize=10)
    for a, (mp, t, v) in zip(axes[1:], panels):
        a.imshow(mp[cs], cmap=SEQ, vmin=0, vmax=1)
        a.set_title(t + (f"\nAUROC {v:.2f}" if v is not None else "\n "), loc="left", fontsize=10)
    _clean(axes)
    fig.text(0.13, 0.0, f"{sid}, slice z={z}. No ground truth is used for the first three maps. "
             "Dark blue = likely error. AUROC: mean over all 40 labelled Cryo-ET candidates.",
             fontsize=9, color=TEXT2)
    fig.savefig(out / "reference_maps_cryoet.png")
    plt.close(fig)
    _ = ev


# ----------------------------------------------------------------------------- GIFs
def _font(size):
    return ImageFont.truetype(findfont("DejaVu Sans"), size)


def _gray_rgb(img):
    g = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def _outline(rgb, mask, color):
    edge = mask & ~ndi.binary_erosion(mask)
    rgb[edge] = color
    return rgb


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def _cmap_rgb(x, name=SEQ):
    return (matplotlib.colormaps[name](np.clip(x, 0, 1))[..., :3] * 255).astype(np.uint8)


def _overlay(img, heat, color):
    base = _gray_rgb(img).astype(np.float32)
    a = np.clip(heat, 0, 1)[..., None] * 0.85
    return (base * (1 - a) + np.array(_hex(color), np.float32) * a).astype(np.uint8)


def _write_gif(frames_panels, titles, header, path, scale=1, fps=8):
    h, w = frames_panels[0][0].shape[:2]
    pad, top = 6, 58
    width = len(titles) * (w * scale + pad) + pad
    f_title, f_head = _font(15), _font(13)
    frames = []
    for k, panels in enumerate(frames_panels):
        canvas = Image.new("RGB", (width, top + h * scale + pad), (250, 250, 248))
        d = ImageDraw.Draw(canvas)
        d.text((pad, 6), header(k), fill=(102, 102, 102), font=f_head)
        for i, (p, t) in enumerate(zip(panels, titles)):
            x = pad + i * (w * scale + pad)
            d.text((x, 28), t, fill=(25, 25, 25), font=f_title)
            im = Image.fromarray(p)
            if scale != 1:
                im = im.resize((w * scale, h * scale), Image.NEAREST)
            canvas.paste(im, (x, top))
        frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=255))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"-> {path} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


def _flythrough(out, data_root, sd, ds, sid, cand, z_step, crop, fname, fps, fill=False):
    rec = {r.sample_id: r for r in discover_dataset(ds, data_root)}[sid]
    with tifffile.TiffFile(rec.image_path) as f:
        nz = len(f.pages)
    zs = list(range(0, nz, z_step))
    cs = (slice(None),) + crop
    img = tifffile.imread(rec.image_path, key=zs).astype(np.float32)[cs]
    lo, hi = np.percentile(img, [1, 99])
    img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    m = tifffile.imread(rec.pred_paths[cand], key=zs)[cs] > 0
    gt = tifffile.imread(rec.gt_path, key=zs)[cs] > 0
    p = np.load(sd / "prob_maps" / ds / f"{sid}.npz")["prob_u8"][zs][cs].astype(np.float32) / 255
    q = np.load(sd / "critic_maps" / ds / f"{sid}.npz")[cand][zs][cs]
    sc = _load_scores(sd, ds).set_index(["sample_id", "candidate"]).loc[(sid, cand)]
    frames = []
    for k in range(len(zs)):
        if fill:  # candidate as a translucent fill, GT as outline
            a = _outline(_overlay(img[k], m[k] * 0.55, ORANGE), gt[k], (255, 255, 255))
        else:
            a = _outline(_gray_rgb(img[k]), gt[k], (255, 255, 255))
            a = _outline(a, m[k], _hex(ORANGE))
        frames.append([a, _overlay(img[k], _ref_unc(p[k]), YELLOW), _cmap_rgb(_err_map(m[k], q[k], False)),
                       _cmap_rgb((m[k] ^ gt[k]).astype(np.float32))])
    titles = ["Candidate (orange), GT (white)", "Reference uncertainty", "Critic error estimate", "True error"]
    if fill:
        titles[0] = "Candidate (orange fill), GT (white)"
    head = (lambda k: f"{sid} · candidate {cand} · true Dice {sc['gt_dice']:.3f}, critic estimate "
            f"{sc['crit_soft_dice']:.3f} · slice {zs[k]}/{nz - 1} · first three panels use no ground truth")
    _write_gif(frames, titles, head, out / fname, fps=fps)


def gif_cryoet(out, data_root, sd, **_):
    _flythrough(out, data_root, sd, "cryoet", "CryoET024", "pred_039", 2, (slice(40, 296), slice(256, 512)),
                "flythrough_cryoet.gif", 8)


def gif_sct(out, data_root, sd, **_):
    df = _load_scores(sd, "sct")
    worst = df[df.sample_id == "WL011"].sort_values("final_score").iloc[0]["candidate"]
    _flythrough(out, data_root, sd, "sct", "WL011", worst, 8, (slice(128, 384), slice(128, 384)),
                "flythrough_sct.gif", 8, fill=True)


# ----------------------------------------------------------------------------- galleries
def _missing(paths):
    miss = [str(x) for x in paths if not Path(x).is_file()]
    if miss:
        print("  skipped, critic maps missing (run scripts/score_candidates.py --save-critic-maps on a GPU):", ", ".join(miss[:4]))
    return bool(miss)


def _rgba(color, alpha):
    rgba = np.zeros(alpha.shape + (4,), np.float32)
    rgba[..., :3] = np.array(_hex(color)) / 255.0
    rgba[..., 3] = np.clip(alpha, 0, 1) * 0.95
    return rgba


def gallery_cryofib(out, data_root, sd, **_):
    """Four images from the top fifth of the review queue: first choice, lowest-ranked mask, its critic error,
    true error (the top fifth holds 65% of all candidate error, so the errors are visible)."""
    from matplotlib.colors import ListedColormap
    q = pd.read_csv(sd / "cryofib_review_queue.csv").sort_values("review_rank")
    n = len(q)
    picks = q.iloc[[0, n // 20, n // 10, n // 6]]
    if _missing([sd / "critic_maps" / "cryofib" / f"{s}.npz" for s in picks.sample_id]):
        return
    df = _load_scores(sd, "cryofib")
    recs = {r.sample_id: r for r in discover_dataset("cryofib", data_root)}
    cls_cmap = ListedColormap([(0, 0, 0, 0), BLUE, ORANGE, AQUA, YELLOW])
    fig, axes = plt.subplots(3, 4, figsize=(16, 8.4), gridspec_kw={"wspace": 0.04, "hspace": 0.28})
    for col, (_, row) in enumerate(picks.iterrows()):
        sid = row.sample_id
        rec = recs[sid]
        d = df[df.sample_id == sid].sort_values("final_score", ascending=False)
        first, last = d.iloc[0], d.iloc[-1]
        img = _norm(tifffile.imread(rec.image_path).astype(np.float32))
        gt = tifffile.imread(rec.gt_path)
        m1, m2 = (tifffile.imread(rec.pred_paths[c]) for c in (first.candidate, last.candidate))
        est = _err_map(m2, np.load(sd / "critic_maps" / "cryofib" / f"{sid}.npz")[last.candidate], True)
        axes[0, col].imshow(img, cmap="gray")
        axes[0, col].imshow(m1, cmap=cls_cmap, vmin=0, vmax=4, alpha=0.45, interpolation="nearest")
        src = "proofread" if first.source == "proofread" else f"ML mask, Dice {first.gt_dice:.2f}"
        axes[0, col].set_title(f"{sid} · review rank {int(row.review_rank)}/{n}\nranked 1st: {src}",
                               loc="left", fontsize=10)
        axes[1, col].imshow(img, cmap="gray")
        axes[1, col].imshow(_rgba(AQUA, np.where(est > 0.15, est, 0)))
        axes[1, col].set_title(f"Ranked last ({last.source}, Dice {last.gt_dice:.2f}):\ncritic error estimate, no GT",
                               loc="left", fontsize=10)
        axes[2, col].imshow(img, cmap="gray")
        axes[2, col].imshow(_rgba(AQUA, (m2 != gt).astype(np.float32)))
        axes[2, col].set_title("True error of that mask", loc="left", fontsize=10)
    _clean(axes)
    fig.text(0.125, 0.06, "Four images from the top fifth of the Cryo-FIB review queue, which holds 65% of all "
             "candidate error. Aqua = error. Out-of-fold models.", fontsize=9.5, color=TEXT2)
    fig.savefig(out / "gallery_cryofib.png")
    plt.close(fig)


def gallery_cryoet(out, data_root, sd, **_):
    """All five labelled tomograms: lowest-ranked candidate, critic error, true error."""
    st = sorted(r.sample_id for r in discover_dataset("cryoet", data_root, gt_only=True))
    if _missing([sd / "critic_maps" / "cryoet" / f"{s}.npz" for s in st]):
        return
    df = _load_scores(sd, "cryoet")
    recs = {r.sample_id: r for r in discover_dataset("cryoet", data_root)}
    fig, axes = plt.subplots(3, len(st), figsize=(3.3 * len(st), 10), gridspec_kw={"wspace": 0.04, "hspace": 0.2})
    for col, sid in enumerate(st):
        rec = recs[sid]
        last = df[df.sample_id == sid].sort_values("final_score").iloc[0]
        gt = tifffile.imread(rec.gt_path) > 0
        z = int(np.argmax(gt.reshape(gt.shape[0], -1).sum(1)))
        g = gt[z]
        del gt
        win = 200
        dens = ndi.uniform_filter(g.astype(np.float32), win)
        cy, cx = np.unravel_index(np.argmax(dens[win // 2:-win // 2, win // 2:-win // 2]),
                                  (g.shape[0] - win, g.shape[1] - win))
        cs = (slice(cy, cy + win), slice(cx, cx + win))
        img = _norm(tifffile.imread(rec.image_path, key=z).astype(np.float32))[cs]
        m = tifffile.imread(rec.pred_paths[last.candidate], key=z)[cs] > 0
        q = np.load(sd / "critic_maps" / "cryoet" / f"{sid}.npz")[last.candidate][z][cs]
        axes[0, col].imshow(img, cmap="gray")
        _contour(axes[0, col], g[cs], "white", 1.0)
        _contour(axes[0, col], m, ORANGE, 1.0)
        axes[0, col].set_title(f"{sid}, ranked last\ntrue Dice {last.gt_dice:.3f}, est. {last.crit_soft_dice:.3f}",
                               loc="left", fontsize=10)
        axes[1, col].imshow(_err_map(m, q, False), cmap=SEQ, vmin=0, vmax=1)
        axes[1, col].set_title("Critic error estimate (no GT)", loc="left", fontsize=10)
        axes[2, col].imshow(m ^ g[cs], cmap=SEQ, vmin=0, vmax=1)
        axes[2, col].set_title("True error", loc="left", fontsize=10)
    _clean(axes)
    fig.text(0.125, 0.07, "All five labelled tomograms, each with its lowest-ranked candidate (orange) and GT (white); "
             "out-of-fold models.", fontsize=9.5, color=TEXT2)
    fig.savefig(out / "gallery_cryoet.png")
    plt.close(fig)


JOBS = {"mi_concept": fig_mi_concept, "mi_real_cryoet": fig_mi_real_cryoet, "vesicle_prior": fig_vesicle_prior,
        "layout_prior": fig_layout_prior, "reference_maps": fig_reference_maps,
        "flythrough_cryoet": gif_cryoet, "flythrough_sct": gif_sct,
        "gallery_cryofib": gallery_cryofib, "gallery_cryoet": gallery_cryoet}
REPORT_JOBS = ["mi_concept", "mi_real_cryoet", "vesicle_prior", "layout_prior", "reference_maps"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "results"))
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "report_figures"))
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--only", nargs="*", default=REPORT_JOBS, choices=list(JOBS))
    args = ap.parse_args()
    plt.rcParams["savefig.dpi"] = args.dpi
    plt.rcParams["savefig.facecolor"] = "#fafaf8"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        JOBS[name](out=out, data_root=Path(args.data_root), sd=Path(args.scores_dir))
        print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()
