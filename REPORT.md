# Challenge 1.8 — Segmentation Quality Assessment Without Ground Truth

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
2. **Domain-specific, not generic.** A general image model (we tried DINOv2) works at 14-pixel
   patches, coarser than a 20–30 px synaptic vesicle. Instead we train small segmentation networks
   on the GT that *is* provided, which the organisers explicitly allowed.

**What the candidates look like.** Profiling the GT volumes showed that most 3D candidates are
damaged copies of the GT. Many are strict subsets (precision exactly 1.0: eroded masks or masks with
regions cut out), others strict supersets (recall exactly 1.0: dilated), some have thousands of
added one-voxel specks, and sCT candidates miss whole square or circular blocks of tissue
(Figure 6). The errors are mostly *missing or extra regions*, not shifted boundaries.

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

On held-out data the reference reaches Dice 0.93/0.94 on sCT, 0.93 on Cryo-FIB (mean over 7
batches) and 0.80 on Cryo-ET (0.71–0.86 per tomogram). That is good enough to rank sCT
candidates, but on Cryo-ET and Cryo-FIB the candidates themselves are *more* accurate than the
reference (Dice 0.80–0.90 and 0.93–0.97), so it cannot tell them apart reliably.

### 2.2 Critic

The critic is the same network with a second input: it sees the image **and one candidate mask**
and predicts the GT. It is trained on the real candidates of the GT samples (one random candidate
per training crop, plus the GT itself for 3D), so it learns what these particular kinds of damage
look like next to the image. Judging "is *this* mask wrong *here*" is much easier than segmenting
from scratch. The candidate's score is its soft Dice with the critic's corrected segmentation, and
the critic's output gives a per-voxel error probability directly (Section 3.2).

### 2.3 Final scorer

A small linear pairwise ranker combines the network scores with classical single-mask features
(texture and intensity separation between classes, boundary contrast, morphological stability,
speckle, fragmentation). 3D features are computed on 32 evenly spaced slices with each candidate's
own foreground as region of interest.

| Dataset | Final scorer | Features |
|---|---|---|
| sCT | critic soft Dice (no fitting: only 2 GT volumes) | 1 |
| Cryo-ET | pairwise ranker, target = true Dice | 16: critic scores + image/shape features |
| Cryo-FIB | pairwise ranker, target = "is the proofread mask" | 27: critic + reference per-class scores + image/shape features |

For Cryo-ET and sCT a candidate's score depends only on its own image and mask. For Cryo-FIB the
features are standardised **within each image** before ranking: texture separation differs by
~0.001 between candidates of one image but much more between images, and without this step the
signal is lost. This uses no agreement between masks, but the score is relative to the other
candidates' own feature values.

### 2.4 Evaluation protocol

Everything reported is **out-of-fold**: every GT sample is scored by networks that never saw it
(leave-one-volume-out for Cryo-ET and sCT, leave-one-batch-out over the 7 Cryo-FIB milling
batches), and the final rankers are fit with the same held-out grouping. For the submission the
rankers are refit on all GT samples, and unlabelled ROIs are scored by the ensemble of all fold
models.

## 3. Results

### 3.1 Candidate ranking

| Dataset (GT ROIs) | Score | Spearman | Top-1 | MRR | Dice of first choice (best / random) |
|---|---|---:|---:|---:|---|
| **Cryo-ET** (5) | **Final scorer** | **0.82** | **0.40** | **0.70** | 0.878 (0.887 / 0.843) |
| | Critic alone | 0.71 | 0.00 | 0.38 | 0.866 |
| | Reference alone | 0.46 | 0.00 | 0.26 | 0.865 |
| | *Consensus (reference only)* | *0.82* | *0.40* | *0.60* | *0.879* |
| **sCT** (2) | **Final scorer = critic** | **0.83** | **1.00** | **1.00** | 0.924 (0.924 / 0.870) |
| | Reference alone | 0.80 | 0.50 | 0.67 | 0.912 |
| | *Consensus (reference only)* | *0.76* | *0.00* | *0.42* | *0.891* |
| **Cryo-FIB** (169) | **Final scorer** | **0.59** | **0.65** | **0.79** | 0.990 (1.000 / 0.960) |
| | Texture separation feature alone | 0.26 | 0.62 | 0.76 | 0.968 |
| | Critic alone | 0.37 | 0.16 | 0.49 | 0.982 |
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
  classes and on the critic's per-class scores, and finds the proofread mask in 65% of images
  (consensus: 27%).

![Critic-estimated vs true Dice](report_figures/fig2_critic_calibration.png)

**Figure 2.** The critic's estimated Dice is also a usable absolute quality estimate (Pearson
r = 0.83, 0.92 and 0.61), which is what the review queue in Section 3.3 builds on.

### 3.2 Where a candidate is wrong

For a candidate mask *m* and critic output *q*, the error probability is |*m* − *q*| (binary) or
1 − *q*[label(*m*)] (multi-class); no GT is involved. Against the true errors of **every GT
candidate** (out-of-fold critics; 40 Cryo-ET, 20 sCT and 507 Cryo-FIB ML masks), the maps reach
mean **AUROC 0.98 / AP 0.87 on Cryo-ET, 0.97 / 0.87 on sCT and 0.99 / 0.51 on Cryo-FIB**. 3D is
evaluated on every 4th slice, inside a GT-free region around the candidate's and critic's
foreground. Cryo-FIB is evaluated on the whole image, where only 0.5% of pixels are wrong, so its
AUROC is flattered by easy background and AP is the more telling number.

![Cryo-ET error maps](report_figures/fig3_cryoet_error_maps.png)

**Figure 3.** Two Cryo-ET candidates with the same true Dice (0.804) and opposite damage. The
eroded candidate (top) misses vesicle rims; the dilated candidate (bottom) adds a halo and false
blobs. The critic's error map (middle) matches the true error (right) in both cases, and its Dice
estimates are 0.804 and 0.792.

![Cryo-FIB case](report_figures/fig4_cryofib_case.png)

**Figure 4.** A Cryo-FIB image where consensus picks an ML mask (label D, Dice 0.855) because the
models share the same mistake, while our scorer picks the proofread mask (label B, which is the
ground truth here). Rows: masks, critic-estimated error (no GT), and true error against the
proofread mask. The critic estimates almost no error for B and localises D's errors along the
bottom and right edge of the lamella and the stray patch at the top right, matching the true error.

### 3.3 Which ROIs to review first

Review priority of an ROI = mean estimated error (1 − critic Dice) over its candidates. Each
estimate is made independently, so this asks "how much of the segmentation output for this ROI is
likely wrong", not "do the candidates agree". The review queue CSV also lists the estimated Dice of
the selected (top-ranked) candidate, which answers the separate question "can I trust the mask I
am given?".

![Review queues](report_figures/fig5_review_queue.png)

**Figure 5.** Left: on Cryo-FIB, reviewing the top 20% of images by priority finds **61% of all
candidate error** (perfect ordering: 72%, random: 20%); priority and true error correlate at
Spearman 0.75. Right: on sCT the two highest priorities are WL006 and WL007.

![sCT normal vs outlier](report_figures/fig6_sct_normal_vs_outlier.png)

**Figure 6.** Top: WL011, a GT volume, showing its lowest-ranked candidate. The critic's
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
  Cryo-FIB images it barely relates to reference accuracy (Spearman 0.06). It also does not predict
  the critic's estimation error on any dataset: the critic stays accurate (mean absolute error
  0.013–0.018 Dice) even on the tomogram where the reference is weakest. Neither the critic's
  spread over perturbations nor the perturbation-averaged critic improves ranking or the review
  queue, so neither is used. Details: `submission/stability_eval.md`.

## 5. Reproducing

Commands for training with held-out cross-validation, and for ranking new data with the trained
models, are in the [README](README.md). Submitted rankings: `submission/final/` (one CSV per
dataset, plus one per ROI; a single `file` column, best to worst). Evaluation tables:
`submission/final_eval.md` and `submission/review_eval.md`.
