# Brief: slide deck for the Challenge 1.8 video (2–3 minutes)

This file is for whoever builds the deck (Claude Code on a local machine with Node.js, `pptxgenjs`
and LibreOffice). It holds everything needed; the cluster workspace where the project was done is
not reachable from there.

## 1. Task

Build a redesigned PowerPoint deck for a **2–3 minute recorded video** about our MIC Hackathon 2026
entry for **Challenge 1.8: segmentation quality assessment without ground truth**.

- Output: `presentation/challenge_1_8_video.pptx` (replaces the current, plain python-pptx deck).
- Generator: `presentation/build_deck.js` (pptxgenjs, a structured deck as the pptx skill describes:
  theme, layouts, sections, speaker notes). Delete `scripts/make_slides.py` in the same commit so
  only one script writes the deck.
- 7 slides, 16:9 (`LAYOUT_WIDE`, 13.33" × 7.5"). Narration goes into the speaker notes, verbatim
  from Section 4.
- Run the pptx skill's QA: `slide_text.py`, `validate.py`, render to images and inspect every slide.
- Work on a branch, commit, merge into `main` only after QA passes (`main` must stay stable).
- **Deadline: Thursday 2026-12-17, 11:59 PM EST.** Prefer a clean, finished deck over an ambitious
  unfinished one.

The current deck has the right content but looks plain: one figure per slide plus bullets, white
background, grey footer. Keep the story and numbers; redesign the presentation.

## 2. Audience and tone

- Judges and participants of a microscopy hackathon: imaging scientists and ML people. They know
  what segmentation, Dice and ground truth are; they do not know our datasets in detail.
- The video is narrated over the slides, so slides carry **few words and strong visuals**. One
  message per slide. The narration carries the explanation.
- Tone: plain and factual. No hype ("revolutionary", "state-of-the-art"). Microscopy-focused judges
  value methods that are explainable and evaluated honestly; the deck should show both.

## 3. Project in brief

**Task given by the organisers.** Three datasets, each with several candidate segmentations per
region of interest (ROI). Rank the candidates of each ROI, show where a candidate is likely wrong,
and decide which ROIs an expert should review first, without ground truth (GT) at inference time.

| Dataset | ROIs | Candidates per ROI | Labelled (GT) ROIs we could use |
|---|---:|---:|---:|
| Cryo-ET, synaptic vesicles (3D, binary) | 47 tomograms | 8 | 5 |
| Synchrotron CT (sCT), placenta tissue (3D, binary) | 20 volumes | 10 | 2 |
| Cryo-FIB SEM, lamella layout (2D, 5 classes) | 169 images | 4 (3 ML models + 1 human-proofread) | 169 |

**Rule we followed: no voting between candidates.** Combining candidates to approximate the GT
(majority vote, STAPLE, pairwise agreement) is not allowed in our scorer, because models often
share the same mistake and the majority is then wrong. Every candidate is judged from **the image
and that one mask only**. Consensus appears in our figures only as a hatched grey reference bar.

**Method.**
1. *Reference network* (U-Net) segments the image itself.
2. *Critic network* (U-Net) sees the image **and one candidate mask** and predicts the corrected
   mask. This gives an estimated Dice for the candidate and a per-pixel error map.
3. *Explainable, training-free features*: how well the mask labels explain the image intensities
   (mutual information between labels and image), shape priors learned from the GT (vesicle size
   and sphericity for Cryo-ET; class layout of the lamella for Cryo-FIB), morphology.
4. A small linear *pairwise ranker* per dataset combines them. For sCT the critic's Dice alone is
   the score (only 2 GT volumes, nothing to fit).
5. *Review priority* of an ROI = mean estimated error over its candidates.

All networks are trained only on the GT that was provided (the organisers allowed this) and every
number is measured on held-out data: leave-one-volume-out for 3D, and for Cryo-FIB 7 folds that
hold out whole physical lamellae (see the leak below).

**The leak we found and fixed.** The same physical Cryo-FIB lamella was imaged in several milling
batches (145 of 169 images have a repeat; 64 lamella groups, 36 of them span more than one batch).
Our first split held out whole batches, so most "held-out" images had a near-copy in training.
Held-out reference Dice was 0.957 on images whose lamella was also in training (137 images) and
0.833 on the rest (32 images). We regrouped the folds by lamella and retrained all Cryo-FIB
networks. **Every number in this brief is from the corrected, leak-free protocol.**

## 4. Slide plan with narration

About 365 spoken words at ~150 words per minute ≈ 2.5 minutes. Put each narration block in the
speaker notes of its slide, unchanged. On-slide text below is a suggestion; keep it at least as
short.

### Slide 1 · Title (0:00–0:12)

- Title: **Which segmentation can I trust?**
- Subtitle: Ranking candidate masks and finding their errors, without ground truth
- MIC Hackathon 2026 · Challenge 1.8
- Dmytro Fedorenko (McGill University) · Ekaterina Sedykh (University of Bern)
- github.com/Dimonitr/mic-2026-1_8-segmentation-quality
- Visual: `presentation/figures/slide_datasets.png` (the three modalities with an overlay).

> When several pipelines segment the same image, which result should you trust, and where is it
> wrong? Without ground truth. We tackled this for three microscopy modalities.

### Slide 2 · The problem: voting fails when models share mistakes (0:12–0:35)

- Three small dataset cards: Cryo-ET vesicles · synchrotron-CT placenta · Cryo-FIB lamella, with
  the counts from the table in Section 3.
- Key line: **No voting between candidates. Judge one image + one mask at a time.**
- Visual: the mask row of `presentation/figures/crops/fig4_top.png`: left, our first choice
  (label B, the human-proofread mask, true Dice 1.000); right, the consensus first choice
  (label D, an ML mask, true Dice 0.855).

> Each image comes with four to ten candidate segmentations. The obvious shortcut is to let the
> candidates vote, but that rewards shared mistakes. Here, three Cryo-FIB models make the same
> error and outvote the human-proofread mask. So we judge every candidate on its own: one image,
> one mask, no comparison with the others.

### Slide 3 · Method (0:35–1:05)

- Visual: `presentation/figures/slide_method.png` (flow: image + one candidate → reference
  network / critic network / explainable features → pairwise ranker → ranking, error map, review
  priority). You may rebuild it natively from shapes for a cleaner look; keep the same boxes and
  colours (reference = aqua, critic = orange, features = yellow, ranker and outputs = blue).
- Short labels only; the narration explains.

> For each dataset we train two small U-Nets on the ground truth that was provided. A reference
> network segments the image itself. A critic network looks at the image together with one
> candidate and predicts the corrected mask, which gives both an estimated Dice score and a map of
> likely errors. We add explainable features: how well the mask explains the image intensities,
> and shape priors learned from the ground truth. A small ranker combines them.

### Slide 4 · Ranking results (1:05–1:30)

- Large stat callouts work well here, one per dataset:
  - Cryo-ET: **0.82** rank correlation with true quality
  - sCT: best mask first in **2 / 2** volumes
  - Cryo-FIB: proofread mask first in **64%** of images (voting: 27%)
- Supporting visual: either `presentation/figures/report/fig1_results.png`, or native charts built
  from the data in Section 5 (the pptx skill prefers native charts).
- Footnote: measured on held-out data the networks never saw.

> All numbers are measured on held-out data that the networks never saw. On Cryo-ET our ranking
> correlates 0.82 with the true quality. On synchrotron CT the best mask is ranked first in both
> labelled volumes. On Cryo-FIB we put the human-proofread mask first in 64 percent of images,
> where voting manages only 27 percent.

### Slide 5 · Where is it wrong? (1:30–1:50)

- Visual: `presentation/figures/report/fig3_cryoet_error_maps.png`. Two Cryo-ET candidates with
  the same true Dice (0.804) and opposite damage: eroded (misses vesicle rims, top row) vs dilated
  (adds a halo and false blobs, bottom row). Columns: candidate, critic-estimated error (no GT),
  true error.
- Callout: error-map AUROC over all labelled candidates: Cryo-ET 0.98 · sCT 0.97 · Cryo-FIB 0.99.

> A score alone is not enough for an expert, so the critic also shows where a mask is wrong. These
> two vesicle masks have the same Dice but opposite damage: missing rims and added halos. The
> estimated error map matches the true error, with AUROC of 0.97 to 0.99.

### Slide 6 · What to review first (1:50–2:10)

- Stat callout: **Top 20% of the Cryo-FIB review queue holds 65% of all candidate errors**
  (perfect ordering: 72%, random: 20%). A native bar chart of these three values works well.
- Second visual: the bottom row of `presentation/figures/report/fig6_sct_normal_vs_outlier.png`
  (WL006, no GT): two candidates found tissue (estimated Dice 0.94 and 0.93, ranked 1st and 2nd),
  the other eight marked ~1% of the volume (estimated 0.02–0.04). Crop it by inspection. Or use the
  left panel of `fig5_review_queue.png`.

> Finally, a review queue. Images where most candidates look wrong go to the expert first. On
> Cryo-FIB, the top 20 percent of the queue contains 65 percent of all errors. On synchrotron CT
> it flags a volume where eight of ten pipelines failed, while still picking the two good masks.

### Slide 7 · Honest evaluation + close (2:10–2:30)

- Visual: `presentation/figures/slide_leakage.png` (the same lamella in batch 03 and batch 04,
  plus a bar chart 0.957 vs 0.833). The two images can also be placed separately and the bar chart
  rebuilt natively (data in Section 5).
- Found: the same physical lamella appears in several batches, so batch-wise validation was
  optimistic. Fixed: folds hold out whole lamella groups, networks retrained; all numbers shown
  are leak-free.
- Limitation: only 5 + 2 labelled 3D volumes.
- Close: code, models and run instructions: github.com/Dimonitr/mic-2026-1_8-segmentation-quality
  · team names.

> One lesson. The same physical lamella appears in several Cryo-FIB batches, so batch-wise
> validation inflated our scores. We detected the repeats, regrouped the folds by lamella and
> retrained, so every number you saw is leak-free. Code and instructions are linked. Thank you.

If the recording runs long, shorten slide 5 first.

## 5. Numbers (source of truth)

All out-of-fold on the GT ROIs. Do not round differently from the slides above, and do not add
numbers that are not here.

**Ranking** (Spearman = rank correlation of score with true Dice within each ROI, averaged; Top-1
= share of ROIs whose best candidate is ranked first; for Cryo-FIB, best = the proofread mask).

| Dataset | Score | Spearman | Top-1 | MRR |
|---|---|---:|---:|---:|
| Cryo-ET (5) | **Ours (final ranker)** | 0.82 | 0.40 | 0.67 |
| | Critic alone | 0.71 | 0.00 | 0.38 |
| | Reference alone | 0.46 | 0.00 | 0.26 |
| | Consensus (not used) | 0.82 | 0.40 | 0.60 |
| sCT (2) | **Ours (= critic)** | 0.83 | 1.00 | 1.00 |
| | Reference alone | 0.80 | 0.50 | 0.67 |
| | Consensus (not used) | 0.76 | 0.00 | 0.42 |
| Cryo-FIB (169) | **Ours (final ranker)** | 0.52 | 0.64 | 0.79 |
| | Critic alone | 0.35 | 0.19 | 0.50 |
| | Reference alone | 0.20 | 0.17 | 0.49 |
| | Consensus (not used) | 0.55 | 0.27 | 0.55 |

**Error maps vs true error** (every labelled candidate): AUROC / AP = Cryo-ET 0.98 / 0.87 (40
candidates), sCT 0.97 / 0.87 (20), Cryo-FIB 0.99 / 0.45 (507; only 0.5% of pixels are wrong, so AP
is the harder number).

**Critic's estimated Dice vs true Dice** (Pearson r): Cryo-ET 0.83, sCT 0.92, Cryo-FIB 0.76.

**Review queue, Cryo-FIB**: top 20% of images by priority hold 65% of all candidate error
(perfect ordering 72%, random 20%); priority vs true error Spearman 0.81.
**sCT queue**: WL006 first (priority 0.79), WL007 second (0.76).

**Leak** (old batch split, held-out reference Dice): same lamella in training 0.957 (137 images),
lamella not in training 0.833 (32 images).

**Explainable features alone** (if a slide needs it): on Cryo-FIB the intensity fit alone, with no
network, puts the proofread mask first in 54% of images.

## 6. Do not claim

- That we beat consensus on Cryo-FIB rank correlation (0.52 vs 0.55: we do not). Our Cryo-FIB win
  is Top-1 (64% vs 27%).
- That the shape priors improve the scores. They are kept because they are deterministic and
  explainable; the gain comes mostly from the intensity-fit features.
- Any old, pre-fix Cryo-FIB numbers (Spearman 0.59, reference Dice 0.93, 61%). They were inflated
  by the leak.
- Generalisation to the hidden test GT. The 3D results rest on 5 and 2 labelled volumes.
- DINO or any general-purpose foundation model: it is not part of the method.

## 7. Assets in the repository

All paths relative to the repo root. All PNG, white background.

| File | Pixels | Content |
|---|---|---|
| `presentation/figures/slide_datasets.png` | 1540×579 | Three modalities side by side with overlays (title slide) |
| `presentation/figures/slide_method.png` | 1724×653 | Method flow diagram |
| `presentation/figures/slide_leakage.png` | 1658×644 | Same lamella in two batches + leak bar chart |
| `presentation/figures/crops/fig4_top.png` | crop | Cryo-FIB img_0101: ours (B, proofread) vs consensus (D, ML) masks, no class legend |
| `presentation/figures/report/fig1_results.png` | 1809×858 | Spearman and Top-1 bars per dataset (ours, critic, reference, hatched consensus) |
| `presentation/figures/report/fig2_critic_calibration.png` | 1888×749 | Estimated vs true Dice scatter, three datasets |
| `presentation/figures/report/fig3_cryoet_error_maps.png` | 2128×1432 | Cryo-ET eroded vs dilated candidate, estimated and true error |
| `presentation/figures/report/fig4_cryofib_case.png` | 1860×1681 | Full Cryo-FIB case: masks, estimated error, true error |
| `presentation/figures/report/fig5_review_queue.png` | 2174×740 | Left: Cryo-FIB error captured vs share reviewed; right: sCT queue |
| `presentation/figures/report/fig6_sct_normal_vs_outlier.png` | 2620×1178 | Top: sCT GT volume WL011; bottom: WL006 outlier (no GT) |

Figure colours (reuse them in the deck so charts and slides match): blue `257DE0` (ours), orange
`F47230` (critic), aqua `00B894` (reference), yellow `F2A600`, grey `9C9C9C` (consensus, hatched),
text `191919`, secondary text `666666`, grid `E6E6E6`. Error maps use a white-to-dark-blue scale.

Other context in the repo if needed: `REPORT.md` (full write-up, figure captions),
`presentation/video_script.md` (same storyboard as Section 4), `submission/*.md` (evaluation tables).

## 8. Design notes

- The figures have white backgrounds, so content slides should be white or very light. A dark
  title and closing slide is fine.
- Build the palette from the figure colours above, with blue as the dominant accent, so the
  figures don't clash with the slides.
- Microscopy images are the strongest visuals; give them space and don't shrink them below
  legibility. Crop figures to the panel that carries the message instead of showing whole
  multi-panel figures.
- Keep text at 14 pt or larger on content slides (it is a video; viewers may watch small).
- Speaker notes = the narration in Section 4, so the presenter can read while recording.
