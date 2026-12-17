# Challenge 1.8 — Segmentation Quality Assessment Without Ground Truth

Dmytro Fedorenko (McGill University), Ekaterina Sedykh (University of Bern)

## 1. Problem and design principles

Three datasets each come with several candidate segmentations per region of interest (ROI):
47 Cryo-ET tomograms × 8 binary masks (synaptic vesicles), 20 synchrotron-CT placenta volumes ×
10 binary masks (tissue), and 169 Cryo-FIB SEM images × 4 five-class masks (three ML models plus
one human-proofread mask). Ground truth (GT) is given for 5, 2 and 169 ROIs respectively; most of the
3D GT and a second Cryo-FIB set are held back for judging.

The task is to **rank the candidates of each ROI**, **show where a candidate is likely wrong**, and
**decide which ROIs an expert should review first**, without GT at inference time.

Two rules shaped the method:

1. **No consensus between candidates.** The organisers pointed out that combining candidates to
   approximate the GT (voting, STAPLE, pairwise agreement) defeats the purpose: in practice one
   gets a few predictions of unknown quality and needs to choose the best one. So every candidate
   is judged **from the image and that one mask only**.
2. **Domain-specific, not generic.** The structures are small (a synaptic vesicle is 20–30 px
   across) and each modality has its own image statistics, so we train small segmentation networks
   per dataset on the GT that *is* provided, which the organisers explicitly allowed.

**What the candidates look like.** Profiling the GT volumes showed that most 3D candidates are
damaged copies of the GT. Many are strict subsets (precision exactly 1.0: eroded masks or masks with
regions cut out), others strict supersets (recall exactly 1.0: dilated), some have thousands of
added one-voxel specks, and sCT candidates miss whole square or circular blocks of tissue
(Figure 9). The errors are mostly *missing or extra regions*, not shifted boundaries.

## 2. Method

![Method results overview](report_figures/fig1_results.png)

**Figure 1.** Out-of-fold results on the GT samples. Blue: the final scorer. Orange and aqua: its
two network components alone. Hatched grey: the consensus baseline we deliberately do *not* use,
shown only as a reference point.

### 2.1 Reference segmenter

One network per dataset predicts the segmentation from the image alone: a 3D MONAI UNet for
Cryo-ET (64×160×160 patches; flips and rotations only in XY because of the missing wedge) and sCT
(128³ patches), and a 2D UNet with an ImageNet-pretrained ResNet-34 encoder
(segmentation-models-pytorch) for Cryo-FIB. A candidate's score is its soft Dice with the
reference probability map, plus false-positive and false-negative mass.

On held-out data the reference reaches Dice 0.93/0.94 on sCT, 0.88 on Cryo-FIB (mean over the
169 images, median 0.97; lamella-grouped folds, Section 2.4) and 0.80 on Cryo-ET (0.71–0.86 per
tomogram). That is good enough to rank sCT candidates, but on Cryo-ET and Cryo-FIB the candidates
themselves are *more* accurate than the reference (Dice 0.80–0.90 and 0.93–0.97), so it cannot
tell them apart reliably.

**Is the reference's uncertainty a map of hard regions?** One reason to have a reference network is
that candidates from unknown ML models should fail where any model struggles, so the reference's
low-confidence regions could point to their errors. We tested this on every GT candidate with the
protocol of Section 3.2 (`scripts/evaluate_reference_uncertainty.py`), against a trivial baseline
that needs no network: closeness to the candidate's own class boundary, since errors sit on
boundaries.

| AUROC / AP vs true error | Cryo-ET | sCT | Cryo-FIB |
|---|---|---|---|
| candidate's own boundary (trivial) | 0.68 / 0.11 | 0.79 / 0.41 | 0.98 / 0.22 |
| reference uncertainty, 1 − \|2p − 1\| | 0.65 / 0.11 | 0.51 / 0.20 | 0.91 / 0.16 |
| reference disagreement with the candidate | 0.95 / 0.56 | 0.95 / 0.78 | 0.96 / 0.40 |
| critic error map | **0.98 / 0.87** | **0.97 / 0.87** | **0.99 / 0.45** |

The reference's uncertainty does not beat the trivial boundary map on any dataset, including
Cryo-FIB, whose candidates are real model outputs: it marks where *any* boundary is uncertain, not
where *this* candidate is wrong. Its disagreement with the candidate is informative, and the critic
is better still, most clearly in average precision. In our pipeline the reference therefore serves
as an independent opinion of what the image shows, not as an uncertainty estimate. The table also
shows why Cryo-FIB AUROC must be read with care: with 0.5% wrong pixels, the trivial map already
reaches 0.98, and the critic's advantage shows in AP (0.45 vs 0.22).

![Reference uncertainty, disagreement and critic](presentation/figures/explainers/reference_maps_cryoet.png)

**Figure 2.** One slice of an eroded Cryo-ET candidate. The reference's uncertainty marks the rims
of every vesicle, wrong or not; its disagreement with the candidate and, more sharply, the critic's
estimate mark the rims this candidate misses. AUROC: mean over all 40 labelled Cryo-ET candidates.

### 2.2 Critic

The critic is the same network with a second input: it sees the image **and one candidate mask**
and predicts the GT. It is trained on the real candidates of the GT samples (one random candidate
per training crop, plus the GT itself for 3D), so it learns what these particular kinds of damage
look like next to the image. Judging "is *this* mask wrong *here*" is much easier than segmenting
from scratch. The candidate's score is its soft Dice with the critic's corrected segmentation, and
the critic's output gives a per-voxel error probability directly (Section 3.2).

### 2.3 Final scorer

A small linear pairwise ranker combines the network scores with three groups of single-mask
features that need no training and can be read directly:

- **Classical image/mask features:** texture and intensity separation between classes, boundary
  contrast, morphological stability, speckle, fragmentation. 3D features are computed on 32 evenly
  spaced slices with each candidate's own foreground as region of interest.
- **Intensity fit:** how much the mask labels explain the image. The image and three filtered
  versions of it (local standard deviation, gradient magnitude, difference of Gaussians) are
  quantised into 64 equal-frequency bins, and we measure the (normalised) mutual information
  between label and bin, the same in a thin band around the mask boundary, a cross-fitted version
  over all channels jointly, and the Jensen–Shannon divergence between the class histograms.
  A good mask cuts the image where its intensity statistics change.
- **Shape priors:** how plausible the mask's objects are, compared with the GT masks of the
  *training* samples only. Cryo-ET: share of vesicles that are too small, too large or not
  spherical enough, and how far the in-plane diameter and Z extent distributions are from the GT
  ones. Cryo-FIB: deviation of the five class area fractions, class adjacencies, the vertical
  class profile and the number of connected components per class from the GT layout, tiny
  fragments, and cracks lying outside the lamella. The prior statistics are refit for every
  held-out fold, so a sample is never compared with its own GT or with GT from its fold.

![Intensity fit, concept](presentation/figures/explainers/mi_concept.png)
![Intensity fit, real Cryo-ET crop](presentation/figures/explainers/mi_real_cryoet.png)

**Figure 3.** Intensity fit. Top: on a synthetic vesicle, a mask that is too small or too big mixes
the dark and bright intensity populations and has lower mutual information (MI) between label and
intensity. Bottom: the same measurement on a real Cryo-ET crop; the GT has the highest MI, but on
whole tomograms the differences are much smaller, which is why this feature helps on Cryo-FIB and
not on Cryo-ET.

![Vesicle shape prior](presentation/figures/explainers/vesicle_prior_cryoet.png)
![Lamella layout prior](presentation/figures/explainers/layout_prior_cryofib.png)

**Figure 4.** Shape priors. Top: in-plane vesicle diameters of an eroded and a dilated Cryo-ET
candidate against the GT of the other four tomograms; the dilated mask is far from the prior, but
this tomogram's own GT is farther from it than the eroded mask, a reminder that a prior fit on four
tomograms is fragile. Bottom: an ML mask for a Cryo-FIB image puts vacuum at the top of the image,
where the training masks have lamella; the layout prior flags it.

| Dataset | Final scorer | Features |
|---|---|---|
| sCT | critic soft Dice (no fitting: only 2 GT volumes) | 1 |
| Cryo-ET | pairwise ranker, target = true Dice | 27: critic scores + image/shape + intensity fit + vesicle prior |
| Cryo-FIB | pairwise ranker, target = "is the proofread mask" | 38: critic + reference per-class scores + image/shape + intensity fit + layout prior |

For Cryo-ET and sCT a candidate's score depends only on its own image and mask. For Cryo-FIB the
features are standardised **within each image** before ranking: texture separation differs by
~0.001 between candidates of one image but much more between images, and without this step the
signal is lost. This uses no agreement between masks, but the score is relative to the other
candidates' own feature values.

### 2.4 Evaluation protocol

Everything reported is **out-of-fold**: every GT sample is scored by networks that never saw it
(leave-one-volume-out for Cryo-ET and sCT, 7 lamella-grouped folds for Cryo-FIB), and the final
rankers and shape priors are fit with the same held-out grouping. For the submission the rankers
are refit on all GT samples, and unlabelled ROIs are scored by the ensemble of all fold models.

**A leak we found and fixed.** A teammate pointed out that the same physical lamella can appear in
several Cryo-FIB images. We checked this with a shift-tolerant cross-correlation between all image
pairs: 145 of the 169 images have at least one repeat of the same lamella, forming 64 groups, and
36 groups span more than one milling batch. Our first protocol held out whole batches, so most
"held-out" images had a near-copy in training. The effect was large: the held-out reference Dice
was 0.96 on images whose lamella was also in training and 0.83 on the rest. We now split by
lamella group (`splits/cryofib_lamella_groups.csv`, `scripts/make_cryofib_groups.py`) and
retrained all Cryo-FIB networks. All Cryo-FIB numbers in this report are from the corrected
protocol; the Cryo-FIB ranking Spearman fell from 0.59 to 0.52, while Top-1 stayed at 0.64–0.65.
We found no duplicate volumes in the 3D datasets. All checkpoints were checked for overlap
between their training IDs (and lamella groups) and the samples they score.

## 3. Results

### 3.1 Candidate ranking

| Dataset (GT ROIs) | Score | Spearman | Top-1 | MRR | Dice of first choice (best / random) |
|---|---|---:|---:|---:|---|
| **Cryo-ET** (5) | **Final scorer** | **0.82** | **0.40** | **0.67** | 0.878 (0.887 / 0.843) |
| | Critic alone | 0.71 | 0.00 | 0.38 | 0.866 |
| | Reference alone | 0.46 | 0.00 | 0.26 | 0.865 |
| | *Consensus (reference only)* | *0.82* | *0.40* | *0.60* | *0.879* |
| **sCT** (2) | **Final scorer = critic** | **0.83** | **1.00** | **1.00** | 0.924 (0.924 / 0.870) |
| | Reference alone | 0.80 | 0.50 | 0.67 | 0.912 |
| | *Consensus (reference only)* | *0.76* | *0.00* | *0.42* | *0.891* |
| **Cryo-FIB** (169) | **Final scorer** | **0.52** | **0.64** | **0.79** | 0.989 (1.000 / 0.960) |
| | Texture separation feature alone | 0.26 | 0.62 | 0.76 | 0.968 |
| | Intensity fit (MI) alone | 0.39 | 0.54 | 0.71 | |
| | Critic alone | 0.35 | 0.19 | 0.50 | 0.980 |
| | *Consensus (reference only)* | *0.55* | *0.27* | *0.55* | *0.986* |

Spearman: rank correlation between the score and the true Dice within each ROI, averaged over
ROIs. Top-1: share of ROIs where the best candidate is ranked first (for Cryo-FIB, the proofread
mask). MRR: mean reciprocal rank of the best candidate.

- **sCT:** the critic ranks both GT volumes' best candidate first, and orders all ten candidates
  better than consensus.
- **Cryo-ET:** the critic alone already orders candidates well (Spearman 0.71) but systematically
  overrates candidates that have small errors of both kinds at once. The ranker adds
  morphological stability and speckle features, which fixes this, and matches consensus without
  using it.
- **Cryo-FIB:** any network's output looks more like the ML masks than like the human one, so the
  critic alone underrates the proofread mask. The ranker relies most on texture separation between
  classes, the intensity-fit features and the critic's per-class scores, and finds the proofread
  mask in 64% of images (consensus: 27%). In 81 images it picks the proofread mask where consensus
  picks an ML mask.

**What the intensity-fit and shape-prior features add.** We declared four feature sets in advance
(base, + intensity fit, + shape prior, + both) and compared them out-of-fold
(`submission/ablation_*.md`). On Cryo-FIB the intensity fit helps (Top-1 0.60 → 0.66, MRR
0.76 → 0.79), and the shape prior alone does not; with both, 0.64 / 0.79. On Cryo-ET all four sets
give Spearman 0.82 and Top-1 0.40, and the prior costs one rank position on one tomogram (MRR
0.70 → 0.67). Choosing among the four sets inside each training fold (nested selection, the
honest estimate of picking a variant) gives 0.50 / 0.62 / 0.78 on Cryo-FIB and 0.82 / 0.40 / 0.70
on Cryo-ET. We keep both groups in the final scorer even though the gain is small: they are
deterministic, need no training, and each one states a plain reason why a mask is suspicious
("the labels do not follow the image", "these vesicles are too small", "a crack lies outside
the lamella"). Used alone, the intensity fit (no network at all) already finds the proofread mask
in 54% of Cryo-FIB images, which reproduces our teammate's proof of concept (Spearman 0.40,
Top-1 0.54).

![Critic-estimated vs true Dice](report_figures/fig2_critic_calibration.png)

**Figure 5.** The critic's estimated Dice is also a usable absolute quality estimate (Pearson
r = 0.83, 0.92 and 0.76 for Cryo-ET, sCT and Cryo-FIB), which is what the review queue in Section 3.3 builds on.

### 3.2 Where a candidate is wrong

For a candidate mask *m* and critic output *q*, the error probability is |*m* − *q*| (binary) or
1 − *q*[label(*m*)] (multi-class); no GT is involved. Against the true errors of **every GT
candidate** (out-of-fold critics; 40 Cryo-ET, 20 sCT and 507 Cryo-FIB ML masks), the maps reach
mean **AUROC 0.98 / AP 0.87 on Cryo-ET, 0.97 / 0.87 on sCT and 0.99 / 0.45 on Cryo-FIB**. 3D is
evaluated on every 4th slice, inside a GT-free region around the candidate's and critic's
foreground. Cryo-FIB is evaluated on the whole image, where only 0.5% of pixels are wrong, so its
AUROC is flattered by easy background: a trivial map that only marks the candidate's own class
boundaries reaches 0.98 (Section 2.1). AP is the telling number there, 0.45 for the critic vs 0.22
for that baseline. In 3D the critic is far ahead of the trivial map (0.98 vs 0.68 on Cryo-ET,
0.97 vs 0.79 on sCT).

![Cryo-ET error maps](report_figures/fig3_cryoet_error_maps.png)

**Figure 6.** Two Cryo-ET candidates with the same true Dice (0.804) and opposite damage. The
eroded candidate (top) misses vesicle rims; the dilated candidate (bottom) adds a halo and false
blobs. The critic's error map (middle) matches the true error (right) in both cases, and its Dice
estimates are 0.804 and 0.792.

![Cryo-FIB case](report_figures/fig4_cryofib_case.png)

**Figure 7.** A Cryo-FIB image where consensus picks an ML mask (label D, Dice 0.855) because the
models share the same mistake, while our scorer picks the proofread mask (label B, which is the
ground truth here). Rows: masks, critic-estimated error (no GT), and true error against the
proofread mask. The critic estimates almost no error for B. For D it finds the error along the
right edge of the lamella and the stray lamella patch at the top right, but marks D's largest
error, the band where the platinum (GIS) layer meets the lamella, only faintly.

### 3.3 Which ROIs to review first

Review priority of an ROI = mean estimated error (1 − critic Dice) over its candidates. Each
estimate is made independently, so this asks "how much of the segmentation output for this ROI is
likely wrong", not "do the candidates agree". The review queue CSV also lists the estimated Dice of
the selected (top-ranked) candidate, which answers the separate question "can I trust the mask I
am given?".

![Review queues](report_figures/fig5_review_queue.png)

**Figure 8.** Left: on Cryo-FIB, reviewing the top 20% of images by priority finds **65% of all
candidate error** (perfect ordering: 72%, random: 20%); priority and true error correlate at
Spearman 0.81. Right: on sCT the two highest priorities are WL006 and WL007.

![sCT normal vs outlier](report_figures/fig6_sct_normal_vs_outlier.png)

**Figure 9.** Top: WL011, a GT volume, showing its lowest-ranked candidate. The critic's
error map (no GT) recovers the square and circular blocks missing from this candidate, as the true
error map confirms. Bottom: WL006 (no GT), the top review priority. The reference network sees tissue
almost everywhere. Two candidates agree (estimated Dice 0.94 and 0.93, ranked first and second),
while the other eight mark only about 1% of the volume and are estimated at 0.02–0.04. The ranking
is therefore confident. The volume tops the review queue because most of its segmentations failed,
which is worth an expert's attention (why did eight pipelines break on this volume?), even though
the best candidate is likely fine.

On Cryo-ET the queue cannot be validated (5 GT tomograms), and estimated errors span a narrow range
(0.13–0.17). Here the error maps are more useful than the volume-level queue: they point to
individual vesicles.

## 4. Limitations

- **Very few 3D GT volumes.** Cryo-ET results rest on 5 tomograms and sCT on 2. About six Cryo-ET
  feature sets were compared on the same 5 tomograms, so its numbers are somewhat optimistic; the
  sCT Top-1 of 2/2 is encouraging but not proof. The held-out 90% of the GT will be the real test.
- **Shape priors come from few GT samples.** The Cryo-ET vesicle prior is fit on 4 tomograms per
  fold. If the hidden tomograms have a different vesicle size distribution (another
  magnification, another organism), the prior features will penalise correct masks. The ranker
  gives them small weights, so the effect on the ranking is limited.
- **Neighbouring sCT crops were not checked for overlap.** Duplicate GT volumes were ruled out,
  but two sCT crops taken next to each other from one scan would still share tissue.
- **Critic trained on this kind of damage.** The critic learns the degradations present in the GT
  samples' candidates. The organisers say the unlabelled candidates were made the same way, but a
  very different failure mode may be underrated.
- **Cryo-FIB scores are relative within an image** (Section 2.3).
- **Augmentation consistency does not add a reliable trust signal.** Following Sayed et al.
  (Tomography 2024), we reran both networks on 6 perturbed copies of each GT sample (in-plane
  rotation of 5–30°, gamma, noise and blur outside the training range) and compared the outputs.
  On Cryo-ET, the reference network's self-agreement tracks its real accuracy (Spearman 1.0 over
  the 5 GT tomograms; agreement 0.67–0.83 vs true Dice 0.71–0.86). It is therefore a GT-free
  indicator of how good the reference is, but 5 tomograms are too few to rely on it. On the 169
  Cryo-FIB images it relates only weakly to reference accuracy (Spearman 0.29). It also does not predict
  the critic's estimation error on any dataset: the critic stays accurate (mean absolute error
  0.013–0.018 Dice) even on the tomogram where the reference is weakest. Neither the critic's
  spread over perturbations nor the perturbation-averaged critic improves ranking or the review
  queue, so neither is used. Details: `submission/stability_eval.md`.

## 5. Reproducing

Commands for training with held-out cross-validation, and for ranking new data with the trained
models, are in the [README](README.md). Submitted rankings: `submission/final/` (one CSV per
dataset, plus one per ROI; a single `file` column, best to worst). Evaluation tables:
`submission/final_eval.md`, `submission/review_eval.md`, `submission/stability_eval.md` and the
feature ablations `submission/ablation_*.md`.
