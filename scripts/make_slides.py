#!/usr/bin/env python
"""Build the 2-3 minute video deck (16:9 .pptx) from the result files (CPU, seconds).

Every number on the slides and in the speaker notes is computed from outputs/results, so re-running
after a refit updates the deck. Figures: presentation/figures (make_slide_figures.py) and
presentation/figures/report (make_report_figures.py --dpi 200 --out-dir presentation/figures/report).

    python scripts/make_slides.py --code-link https://github.com/...
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from segqual.ranking import evaluate_scoring_columns  # noqa: E402

BLUE = RGBColor(0x25, 0x7D, 0xE0)
TEXT = RGBColor(0x19, 0x19, 0x19)
TEXT2 = RGBColor(0x66, 0x66, 0x66)
W, H = 13.333, 7.5


# ---------------------------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------------------------

def compute_numbers(sd: Path) -> dict:
    n = {}
    for ds in ["cryoet", "sct", "cryofib"]:
        df = pd.read_csv(sd / f"{ds}_final_scores.csv", dtype={"candidate": str, "gt_slot": str})
        df["gt_slot"] = df["gt_slot"].fillna("")
        gt = df[df["gt_dice"].notna()]
        cols = ["final_oof"] + (["mean_pairwise_dice"] if "mean_pairwise_dice" in gt else [])
        r = evaluate_scoring_columns(gt, cols)
        n[f"{ds}_rho"] = r["final_oof"]["mean_spearman_rho"]
        n[f"{ds}_top1"] = r["final_oof"]["top1_acc"]
        n[f"{ds}_nroi"] = gt["sample_id"].nunique()
        if "mean_pairwise_dice" in r:
            n[f"{ds}_cons_top1"] = r["mean_pairwise_dice"]["top1_acc"]
        sp = sd / "stability" / f"{ds}_spatial_eval.csv"
        if sp.exists():
            n[f"{ds}_auroc"] = pd.read_csv(sp)["auroc"].dropna().mean()
    q = pd.read_csv(sd / "cryofib_review_queue.csv")
    err = (1 - q["mean_true_dice"]).to_numpy()
    k = int(round(0.2 * len(q)))
    n["fib_capture20"] = err[:k].sum() / err.sum()
    return n


# ---------------------------------------------------------------------------------------------
# pptx helpers
# ---------------------------------------------------------------------------------------------

def crop(src: Path, box, dst: Path) -> Path:
    """box = (left, top, right, bottom) as fractions of the image."""
    im = Image.open(src)
    w, h = im.size
    im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))).save(dst)
    return dst


def add_text(slide, x, y, w, h, paragraphs, size=18, color=TEXT, bullet=False, space=8):
    """paragraphs: list of strings; **bold** spans supported."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, ptxt in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if bullet:
            ptxt = "\u2022  " + ptxt
        for j, part in enumerate(re.split(r"\*\*", ptxt)):
            if not part:
                continue
            run = p.add_run()
            run.text = part
            run.font.size = Pt(size)
            run.font.color.rgb = BLUE if (j % 2 == 1) else color
            run.font.bold = j % 2 == 1
    return tb


def add_image(slide, path: Path, x, y, w, h):
    """Fit inside the box, keep the aspect ratio, centre."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    dw, dh = iw * s, ih * s
    slide.shapes.add_picture(str(path), Inches(x + (w - dw) / 2), Inches(y + (h - dh) / 2), Inches(dw), Inches(dh))


def new_slide(prs, title, subtitle=None, number=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.42), Inches(0.08), Inches(0.62))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    add_text(s, 0.65, 0.3, 12.2, 0.7, [title], size=30, space=0).text_frame.paragraphs[0].runs[0].font.bold = True
    if subtitle:
        add_text(s, 0.65, 0.95, 12.2, 0.5, [subtitle], size=16, color=TEXT2, space=0)
    if number:
        add_text(s, 0.45, 7.0, 8, 0.35, ["MIC Hackathon 2026 \u00b7 Challenge 1.8 \u00b7 Segmentation quality without GT"],
                 size=10, color=TEXT2, space=0)
        add_text(s, 12.3, 7.0, 0.6, 0.35, [str(number)], size=10, color=TEXT2, space=0)
    return s


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------------------------
# deck
# ---------------------------------------------------------------------------------------------

def build(sd: Path, figs: Path, out: Path, code_link: str, team: str):
    n = compute_numbers(sd)
    rep = figs / "report"
    crops = figs / "crops"
    crops.mkdir(parents=True, exist_ok=True)
    pct = lambda v: f"{100 * v:.0f}%"  # noqa: E731

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)

    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_text(s, 0.7, 0.8, 12, 1.0, ["Which segmentation can I trust?"], size=40).text_frame.paragraphs[0].runs[0].font.bold = True
    add_text(s, 0.7, 1.75, 12, 0.6, ["Ranking candidate masks and finding their errors, without ground truth"], size=22, color=TEXT2)
    add_text(s, 0.7, 2.4, 12, 0.9, ["MIC Hackathon 2026 \u00b7 Challenge 1.8", team], size=16, color=TEXT2)
    add_image(s, figs / "slide_datasets.png", 0.6, 3.35, 12.1, 3.45)
    add_text(s, 0.7, 6.9, 12, 0.4, [code_link], size=12, color=BLUE)
    notes(s, "When several pipelines segment the same image, which result should you trust, and where is it wrong? "
             "Without ground truth. We tackled this for three microscopy modalities.")

    # 2 problem
    s = new_slide(prs, "The problem: many candidate masks, unknown quality",
                  "4\u201310 candidate segmentations per image; ground truth only for a few", 2)
    add_text(s, 0.65, 1.7, 4.3, 4.8, [
        "Cryo-ET vesicles \u00b7 synchrotron-CT placenta \u00b7 Cryo-FIB lamella layout",
        "Shortcut: let the candidates **vote**",
        "But models share mistakes: the majority can be wrong",
        "Our rule: judge **one image + one mask** at a time",
    ], size=18, bullet=True, space=14)
    add_image(s, crop(rep / "fig4_cryofib_case.png", (0, 0, 0.815, 0.335), crops / "fig4_top.png"), 5.1, 1.6, 7.9, 4.6)
    add_text(s, 5.1, 6.25, 7.9, 0.6, ["Cryo-FIB: three ML models make the same error; voting picks one of them, "
                                      "we pick the human-proofread mask."], size=13, color=TEXT2)
    notes(s, "Each image comes with four to ten candidate segmentations. The obvious shortcut is to let the candidates "
             "vote, but that rewards shared mistakes. Here, three Cryo-FIB models make the same error and outvote the "
             "human-proofread mask. So we judge every candidate on its own: one image, one mask, no comparison with the others.")

    # 3 method
    s = new_slide(prs, "Method: learn what a correct mask looks like",
                  "Per dataset, trained only on the ground truth provided", 3)
    add_image(s, figs / "slide_method.png", 0.5, 1.5, 12.3, 4.7)
    add_text(s, 0.65, 6.25, 12.2, 0.6, ["Critic = U-Net that sees image + candidate and predicts the corrected mask "
                                        "\u2192 estimated Dice and a per-pixel error map, for every candidate independently."],
             size=15, color=TEXT2)
    notes(s, "For each dataset we train two small U-Nets on the ground truth that was provided. A reference network "
             "segments the image itself. A critic network looks at the image together with one candidate and predicts "
             "the corrected mask, which gives both an estimated Dice score and a map of likely errors. We add explainable "
             "features: how well the mask explains the image intensities, and shape priors learned from the ground "
             "truth. A small ranker combines them.")

    # 4 results
    s = new_slide(prs, "Ranking: held-out results", "Measured only on data the networks never saw", 4)
    add_image(s, rep / "fig1_results.png", 0.5, 1.45, 12.3, 4.35)
    et_hits = int(round(n["cryoet_top1"] * n["cryoet_nroi"]))
    sct_hits = int(round(n["sct_top1"] * n["sct_nroi"]))
    add_text(s, 0.65, 5.9, 12.2, 1.0, [
        f"Cryo-ET: rank correlation **{n['cryoet_rho']:.2f}** with true quality \u00b7 "
        f"sCT: best mask first in **{sct_hits} of {n['sct_nroi']}** volumes \u00b7 "
        f"Cryo-FIB: proofread mask first in **{pct(n['cryofib_top1'])}** of images (voting: {pct(n.get('cryofib_cons_top1', np.nan))})",
    ], size=16)
    notes(s, f"All numbers are measured on held-out data that the networks never saw. On Cryo-ET our ranking correlates "
             f"{n['cryoet_rho']:.2f} with the true quality. On synchrotron CT the best mask is ranked first in "
             f"{'both' if sct_hits == n['sct_nroi'] == 2 else sct_hits} labelled volumes. On Cryo-FIB we put the "
             f"human-proofread mask first in {pct(n['cryofib_top1'])} of images, where voting manages only "
             f"{pct(n.get('cryofib_cons_top1', np.nan))}. (Cryo-ET: best mask first in {et_hits} of {n['cryoet_nroi']}.)")

    # 5 error maps
    s = new_slide(prs, "Where is it wrong? Estimated error maps", "No ground truth used to draw the middle column", 5)
    add_image(s, rep / "fig3_cryoet_error_maps.png", 0.45, 1.45, 8.3, 5.45)
    au = [f"{lbl} **{n[k]:.2f}**" for k, lbl in [("cryoet_auroc", "Cryo-ET"), ("sct_auroc", "sCT"),
                                                  ("cryofib_auroc", "Cryo-FIB")] if k in n]
    add_text(s, 8.95, 1.7, 4.1, 5.0, [
        "Two vesicle masks, same Dice (0.80), opposite damage: missing rims vs added halos",
        "The critic's error map matches the true error",
        "Error-map AUROC over all labelled candidates: " + " \u00b7 ".join(au),
    ], size=17, bullet=True, space=16)
    notes(s, "A score alone is not enough for an expert, so the critic also shows where a mask is wrong. These two vesicle "
             "masks have the same Dice but opposite damage: missing rims and added halos. The estimated error map matches "
             f"the true error, with AUROC from {min(n[k] for k in n if k.endswith('_auroc')):.2f} to "
             f"{max(n[k] for k in n if k.endswith('_auroc')):.2f}.")

    # 6 review queue
    s = new_slide(prs, "What should an expert review first?",
                  "Priority = how much of an image's segmentation output is estimated to be wrong", 6)
    add_image(s, rep / "fig5_review_queue.png", 0.45, 1.45, 12.4, 4.3)
    add_text(s, 0.65, 5.85, 12.2, 1.1, [
        f"Cryo-FIB: the top 20% of the queue holds **{pct(n['fib_capture20'])}** of all candidate errors",
        "sCT WL006 is flagged first: 8 of 10 pipelines failed there, yet the 2 good masks are still ranked on top",
    ], size=16, bullet=True, space=6)
    notes(s, f"Finally, a review queue. Images where most candidates look wrong go to the expert first. On Cryo-FIB, the "
             f"top 20 percent of the queue contains {pct(n['fib_capture20'])} of all errors. On synchrotron CT it flags a "
             f"volume where eight of ten pipelines failed, while still picking the two good masks.")

    # 7 honest evaluation
    s = new_slide(prs, "Honest evaluation: we found and fixed a leak",
                  "The same physical lamella is imaged in several Cryo-FIB batches", 7)
    add_image(s, figs / "slide_leakage.png", 0.45, 1.45, 12.4, 3.9)
    add_text(s, 0.65, 5.45, 12.2, 1.5, [
        "Batch-wise validation trained on near-copies of held-out images \u2192 optimistic scores",
        "Fix: detect repeated lamellae, hold out whole lamella groups, retrain \u2192 **every number shown is leak-free**",
        f"Limitations: only 5 + 2 labelled 3D volumes \u00b7 code and run instructions: {code_link}",
    ], size=16, bullet=True, space=6)
    notes(s, "One lesson. The same physical lamella appears in several Cryo-FIB batches, so batch-wise validation inflated "
             "our scores. We detected the repeats, regrouped the folds by lamella and retrained, so every number you saw "
             "is leak-free. Code and instructions are linked. Thank you.")

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores-dir", default=str(REPO_ROOT / "outputs" / "results"))
    ap.add_argument("--figures-dir", default=str(REPO_ROOT / "presentation" / "figures"))
    ap.add_argument("--out", default=str(REPO_ROOT / "presentation" / "challenge_1_8_video.pptx"))
    ap.add_argument("--code-link", default="github.com/Dimonitr/mic-2026-1_8-segmentation-quality")
    ap.add_argument("--team", default="Dmytro Fedorenko (McGill University) \u00b7 Ekaterina Sedykh (University of Bern)")
    args = ap.parse_args()
    n = build(Path(args.scores_dir), Path(args.figures_dir), Path(args.out), args.code_link, args.team)
    print({k: round(float(v), 3) for k, v in n.items()})
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
