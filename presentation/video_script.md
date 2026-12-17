# Video: Challenge 1.8, segmentation quality without ground truth (2.5 min)

Seven slides, about 365 spoken words (about 150 words per minute).
Numbers are the leak-free out-of-fold results (lamella-grouped Cryo-FIB folds). Team: Dmytro Fedorenko (McGill University) · Ekaterina Sedykh (University of Bern).

---

## Slide 1 · Title (0:00–0:12)

**On slide**
- *Which segmentation can I trust?*
- Ranking candidate masks without ground truth. MIC Hackathon 2026, Challenge 1.8
- Team names · code link
- Visual: `figures/slide_datasets.png`

**Narration (30 words)**
> When several pipelines segment the same image, which result should you trust, and where is it
> wrong? Without ground truth. We tackled this for three microscopy modalities.

---

## Slide 2 · The problem (0:12–0:35)

**On slide**
- Cryo-ET vesicles · synchrotron-CT placenta · Cryo-FIB lamella layout
- 4–10 candidate masks per image, quality unknown
- **No voting between candidates:** when models share a mistake, the majority is wrong
- Visual: top row of `../report_figures/fig4_cryofib_case.png`. Consensus picks an ML mask
  (Dice 0.855); we pick the human-proofread mask.

**Narration (58 words)**
> Each image comes with four to ten candidate segmentations. The obvious shortcut is to let the
> candidates vote, but that rewards shared mistakes. Here, three Cryo-FIB models make the same
> error and outvote the human-proofread mask. So we judge every candidate on its own: one image,
> one mask, no comparison with the others.

---

## Slide 3 · Method (0:35–1:05)

**On slide**
- Visual: `figures/slide_method.png`
- Reference network: segments the image itself
- Critic network: sees image + candidate and predicts the corrected mask, giving an estimated Dice and a per-pixel error map
- Explainable features: how well the mask explains the image (mutual information), shape priors learned from GT (vesicle size and sphericity, lamella layout), morphology
- Pairwise ranker per dataset

**Narration (75 words)**
> For each dataset we train two small U-Nets on the ground truth that was provided. A reference
> network segments the image itself. A critic network looks at the image together with one candidate
> and predicts the corrected mask, which gives both an estimated Dice score and a map of likely
> errors. We add explainable features: how well the mask explains the image intensities, and shape
> priors learned from the ground truth. A small ranker combines them.

---

## Slide 4 · Ranking results (1:05–1:30)

**On slide**
- Visual: `../report_figures/fig1_results.png` (regenerated after refit)
- Cryo-ET: Spearman 0.82, best mask first in 2 of 5 tomograms
- sCT: best mask first in 2 of 2 volumes
- Cryo-FIB: proofread mask first in **64%** of images (consensus: 27%)

**Narration (60 words)**
> All numbers are measured on held-out data that the networks never saw. On Cryo-ET our ranking
> correlates 0.82 with the true quality. On synchrotron CT the best mask is ranked first in both
> labelled volumes. On Cryo-FIB we put the human-proofread mask first in 64 percent of images,
> where voting manages only 27 percent.

---

## Slide 5 · Where is it wrong? (1:30–1:50)

**On slide**
- Visual: `../report_figures/fig3_cryoet_error_maps.png`
- Error map vs true error, over all labelled candidates. AUROC: Cryo-ET 0.98 · sCT 0.97 · Cryo-FIB: AP **0.45** (twice a trivial boundary map, 0.22)
- Same Dice, opposite damage: eroded rims vs dilated halos

**Narration (48 words)**
> A score alone is not enough for an expert, so the critic also shows where a mask is wrong. These
> two vesicle masks have the same Dice but opposite damage: missing rims and added halos. The
> estimated error map matches the true error, with an area under the ROC curve of 0.98 in 3D.

---

## Slide 6 · What to review first (1:50–2:10)

**On slide**
- Visual: `../report_figures/fig5_review_queue.png` (left panel) + bottom row of `fig6`
- Cryo-FIB: top 20% of the queue holds **65%** of all errors
- sCT WL006: 8 of 10 pipelines failed, flagged first; the 2 good masks are still ranked on top

**Narration (50 words)**
> Finally, a review queue. Images where most candidates look wrong go to the expert first. On
> Cryo-FIB, the top 20 percent of the queue contains 65 percent of all errors. On synchrotron CT
> it flags a volume where eight of ten pipelines failed, while still picking the two good masks.

---

## Slide 7 · Honest evaluation (2:10–2:30)

**On slide**
- Visual: `figures/slide_leakage.png`
- Found: the same physical lamella is imaged in several batches, so batch-wise validation was optimistic
- Fixed: folds now hold out whole lamella groups; models retrained; numbers above are leak-free
- Limitations: 5 + 2 labelled 3D volumes · Code + run instructions: https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality

**Narration (44 words)**
> One lesson. The same physical lamella appears in several Cryo-FIB batches, so batch-wise
> validation inflated our scores. We detected the repeats, regrouped the folds by lamella and
> retrained, so every number you saw is leak-free. Code and instructions are linked. Thank you.

---

### Recording notes
- Keep each visual on screen for the whole slide; no animations needed.
- If time runs over, shorten slide 5 first (the error maps speak for themselves).
