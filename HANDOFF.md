# HANDOFF — Challenge 1.8 (Segmentation Quality Without GT): moving to a new Linux GPU machine

**Written:** 2026-12-16, late evening. **Submission deadline: 2026-12-17.**
**Read this first.** It is the only context a new session has: the Claude transcripts from the
cluster were stored in the cluster home directory and are not accessible anymore. Read
[REPORT.md](REPORT.md) (method + results) and [README.md](README.md) (commands) next.

Contents:
1. Situation and what happened
2. Setting up the new machine
3. What the pipeline is (code map, data flow, artifacts)
4. Current results (the numbers to beat)
5. Hard rules and dataset facts
6. **Next work A — histogram / intensity-fit features (teammate's MI idea)**
7. **Next work B — shape priors**
8. How to evaluate without fooling ourselves
9. Regenerating the deliverables after a change
10. Deliverables checklist for submission
11. Sibling project: restora_flow_1_2 (Challenge 1.2)
12. Git history and gotchas

---

## 1. Situation and what happened

- All development so far ran on the UT HPC cluster (`/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/`),
  with Claude Code on the login node and training on an H200/B200 compute node. SSH access to the
  cluster is now **gone**; only an SMB mount from a Windows laptop remains, and that needs a VPN which
  cannot be active at the same time as the VPN used to reach the new Linux machine.
- Migration done on 2026-12-16 from the Windows laptop:
  - All commits pushed to GitHub (`https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality`,
    branch `main`). Nothing in git is left only on the cluster.
  - Git-ignored artifacts copied to the laptop under `Downloads/Rocket recovery/` and carried to the
    new machine by hand (see §2): `mic_artifacts/outputs/phase4/` (trained checkpoints, per-candidate
    score CSVs, probability/critic maps, stability outputs), `mic_artifacts/outputs/phase{2,3}/`
    (top-level CSV/JSON/MD only; needed for the consensus *reference* column), `mic_artifacts/out/`
    (training logs), `mic_artifacts/logs/`.
  - The datasets (`1.8 Datasets`) are on the laptop already (separate copy).
- The cluster's SMB copy of the repo is now **behind** GitHub (this HANDOFF + REPORT.pdf were committed
  from the laptop). Treat GitHub as the source of truth from now on.

## 2. Setting up the new machine

```bash
# layout the scripts expect by default: <parent>/mic-2026-1_8-segmentation-quality and <parent>/1.8 Datasets
mkdir -p ~/mic && cd ~/mic
git clone https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality.git
cd mic-2026-1_8-segmentation-quality && git checkout main
# NOTE: GitHub's default branch is still phase1-consensus-baseline -> always check out main.

# datasets: copy "1.8 Datasets" next to the repo (or pass --data-root everywhere)
#   ~/mic/1.8 Datasets/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle/{image,segmentations,sample_groundtruth}/
#   ~/mic/1.8 Datasets/24831145_SynchrotronCT_Placenta/Hackathon/{image,segmentations,sample_groundtruth}/
#   ~/mic/1.8 Datasets/24786597_CryoFIB_Lamella/{data.csv,key.csv,labels.csv,hackathon/batch_01..07/...}

# artifacts: unpack mic_artifacts/ so that outputs/ and out/ land in the repo root
#   outputs/phase4/models/<ds>/fold*.pt          reference segmenters (~1 GB)
#   outputs/phase4/critic_models/<ds>/fold*.pt   critics (~1 GB)
#   outputs/phase4/<ds>_candidate_scores.csv     every per-candidate score (THE key input for new features)
#   outputs/phase4/prob_maps/, critic_maps/      uint8 npz maps (~1 GB each)
#   outputs/phase3/<ds>_final_rankings.csv       holds mean_pairwise_dice (consensus, reference only)

conda create -n mic_1_8 python=3.11 -y && conda activate mic_1_8
pip install torch            # CUDA build matching the driver (pytorch.org)
pip install -r requirements.txt
python -m unittest discover -s tests -v          # sanity check
python scripts/fit_final_ranker.py               # CPU, seconds: must reproduce §4 exactly
```

If `fit_final_ranker.py` reproduces the `final_eval.md` numbers in §4, the environment, data and
artifacts are consistent. Do that before changing anything.

Machine-specific things to adjust: `scripts/run_phase4.sbatch` is cluster-only (hard-coded gpfs path,
SLURM account `revvity`); on the new machine run the README commands directly. Training batch sizes
were tuned for a 141–178 GB GPU running 14 folds at once; on a smaller GPU run folds sequentially
and/or lower `--items-per-batch` / `--crops-per-item`. **Retraining is probably not needed** for the
work in §6–§7.

## 3. What the pipeline is

**Principle:** every candidate is judged from *(image, that one mask)* only, never by comparing
candidates (organisers said consensus "defeats the purpose"). Per dataset we train, strictly
held-out (leave-one-volume-out for 3D: 5 folds Cryo-ET, 2 folds sCT; leave-one-batch-out for
Cryo-FIB: 7 folds):

- **Reference segmenter** (image → segmentation). 3D MONAI UNet (Cryo-ET patches 64×160×160, XY-only
  flips/rotations because of the missing wedge; sCT 128³), 2D smp UNet/ResNet-34 for Cryo-FIB.
- **Critic** (image + one candidate → corrected segmentation). Same nets with the mask as an extra
  channel, trained on the real candidates of the GT samples. Gives a soft Dice estimate per candidate
  and a per-voxel error map |m − q|.
- **Classical single-mask features** (`image_morph.py`) on 32 evenly spaced Z-slices (3D) or the
  image (2D): `boundary_grad_contrast`, `boundary_grad_orient`, `region_intensity_r2`,
  `region_texture_r2` (variance explained by labels for intensity / local mean / local std / grad),
  speckle, fragmentation, `morph_stability`, `z_slice_continuity`, `neg_surface_vol_ratio`
  (3D); `lamella_largest_cc_frac`, `topology_valid`, `neg_boundary_roughness` (2D).
- **Final scorer** (`final_ranker.py`, `SPECS`): sCT = `crit_soft_dice` directly (2 GT volumes, no
  fitting); Cryo-ET = linear pairwise ranker on 16 features (critic + classical), global
  standardisation, target true Dice; Cryo-FIB = pairwise ranker on 27 features, standardised
  *within each image*, target "is the proofread mask".
- **Review priority** of an ROI = mean estimated error (1 − critic Dice) over its candidates.

Code map:
```
src/segqual/data_loader.py   SampleRecord, discover_{cryoet,sct,cryofib}, load_sample, load_sampled_slices
src/segqual/reference_seg.py CONFIGS, make_folds, nets, predict_prob, score_{binary,multiclass}_candidate
src/segqual/pipeline.py      FoldModels (out-of-fold model per GT sample), single_mask_features, score_sample
src/segqual/image_morph.py   classical features (_region_r2 = the R^2 used by region_*_r2)
src/segqual/final_ranker.py  feature lists (CRIT, REF_2D, CRIT_2D, SHAPE_3D, SHAPE_2D), SPECS, fit/predict/out_of_fold
src/segqual/ranking.py       standardize_within_sample, fit_pairwise_ranker (L-BFGS logistic pairwise), evaluate_scoring_columns
src/segqual/metrics.py       dice, compute_ranking_metrics (conservative tie handling!), spatial error metrics
src/segqual/export.py        challenge CSVs: single "file" column, best -> worst per ROI
src/segqual/stability.py     augmentation-consistency experiment (negative result, kept for the report)
scripts/train_reference.py   train fold(s); --critic for the critic
scripts/score_candidates.py  GPU: writes outputs/phase4/<ds>_candidate_scores.csv (+ --ensemble-all/--apply-ranker for new data)
scripts/fit_final_ranker.py  CPU: out-of-fold eval, final fit, final_eval.md, --export-dir submission/final
scripts/evaluate_review.py   error-map AUROC/AP + review queues -> submission/review_eval.md
scripts/make_report_figures.py  report_figures/fig*.png
scripts/assess_stability.py / evaluate_stability.py   stability experiment
models/final_rankers/*.json  fitted final scorers (tracked copy of outputs/phase4/final_models)
submission/final/            submitted rankings
```

`<ds>_candidate_scores.csv` columns (one row per candidate, GT rows have `gt_dice`):
`dataset, sample_id, batch_id, candidate, gt_slot, source, ref_mode, crit_mode, gt_dice,
ref_* , crit_* , <classical features>, file`. Rows: Cryo-ET 376 (47×8), sCT 200 (20×10), Cryo-FIB
676 (169×4). `source` is `proofread`/`model_1..3` for Cryo-FIB GT rows. New features should be
**added as columns keyed on (dataset, sample_id, candidate)**; then the ranker can use them without
re-running the GPU scoring.

## 4. Current results (out-of-fold on GT subsets; `submission/final_eval.md`)

| Dataset (GT ROIs) | Score | Spearman | Top-1 | MRR |
|---|---|---:|---:|---:|
| Cryo-ET (5) | **final (16-feat ranker)** | **0.824** | **0.400** | **0.700** |
| | critic soft Dice | 0.710 | 0.000 | 0.383 |
| | reference soft Dice | 0.462 | 0.000 | 0.257 |
| | region_texture_r2 | 0.210 | 0.000 | 0.273 |
| | *consensus (reference only)* | *0.819* | *0.400* | *0.600* |
| sCT (2) | **final = critic soft Dice** | **0.829** | **1.000** | **1.000** |
| | reference | 0.799 | 0.500 | 0.667 |
| | *consensus* | *0.756* | *0.000* | *0.417* |
| Cryo-FIB (169) | **final (27-feat ranker)** | **0.589** | **0.651** | **0.793** |
| | region_texture_r2 alone | 0.262 | 0.621 | 0.763 |
| | critic | 0.374 | 0.160 | 0.489 |
| | *consensus* | *0.551* | *0.272* | *0.554* |

Error maps (critic, all GT candidates): AUROC/AP 0.98/0.87 Cryo-ET, 0.97/0.87 sCT, 0.99/0.51 Cryo-FIB.
Cryo-FIB review queue: top 20% of images captures 61% of all candidate error (oracle 72%).

Largest Cryo-ET ranker weights: critic Dice variants (+0.15..0.20), `morph_stability` +0.11,
`neg_speckle_area_frac` +0.08. Cryo-FIB: `region_texture_r2` +0.26 (dominant), critic per-class.

## 5. Hard rules and dataset facts

Rules (from organiser Q&A):
1. **No consensus / voting / STAPLE / pairwise agreement in the scorer.** Consensus may only appear
   as a hatched "reference" bar. Every new feature must be computable from (image, one mask).
2. GT may be used for training (explicitly allowed), but evaluation must stay held-out with the
   same groups: `sample_id` for 3D, `batch_id` (batch_01..07) for Cryo-FIB.
3. Cryo-FIB: never use the upstream Zenodo record 21804785 to identify proofread masks.
4. Submission CSV: single column header `file`, best → worst **per ROI**.

Dataset facts:
- **Cryo-ET** (Zenodo 24830753): 47 tomograms float32 (Z≈107, 512, 512), 15.84 Å = 1.584 nm/voxel,
  low SNR, missing wedge (Z-caps of vesicles missing). 8 binary candidates per tomogram, GT for
  CryoET008/020/024/030/042. GT was made by DL + pseudo-labelling and **post-processed with a 3D
  sphericity threshold and a minimum voxel size** (Glyn et al. 2025, Cell Rep Methods). Vesicles
  ~35–50 nm ≈ 22–32 px across. Candidates are degraded GT: strict subsets (eroded / regions cut),
  strict supersets (dilated), added one-voxel specks.
- **sCT placenta** (Zenodo 24831145): 20 volumes 512³ float32 (~537 MB each), 0.81 µm/voxel, tissue
  is ~85% foreground. 10 candidates per volume, GT for WL011/WL019. Candidates miss whole square or
  circular blocks of tissue. WL006/WL007 are OOD (8 of 10 candidates nearly empty).
  Memory: never hold several float64 512³ arrays; process per volume.
- **Cryo-FIB** (Zenodo 24786597): 169 2D SEM images 1024×1536 in batch_01..07; 4 masks per image
  (permuted A–D): model_1..3 + one human `proofread`. Classes 0 background, 1 GIS (Pt layer),
  2 lamella, 3 cracks & holes, 4 vacuum. Fixed vertical layout (GIS above lamella). ML models share
  correlated errors and outvote the proofread mask under consensus. A second 169-image set is held
  back by organisers; ranking it needs `score_candidates.py --ensemble-all --apply-ranker ...`.
  Never median-filter label maps (averages class ids).

## 6. Next work A — histogram / intensity-fit features (teammate's idea)

**Status: idea only; nothing implemented. Get the teammate's script and exact definitions first.**

### 6.1 What the teammate measured
![teammate results](docs/teammate_histfit_results.png)

"Image fit (MI)": for one candidate, the mutual information between image intensity and the
candidate's labels (joint histogram of intensity bins × labels), i.e. how well the mask splits the
image's intensity distribution. Training-free. Their numbers (per-ROI Spearman / Top-1):

| | Cryo-ET | Cryo-FIB |
|---|---|---|
| teammate "final" | 0.53 / 0.20 | 0.46 / 0.54 |
| image fit (MI) alone | 0.53 / 0.20 | 0.40 / 0.54 |
| shape rules alone | 0.35 / n/a | 0.46 / 0.32 |
| consensus | n/a | 0.55 / 0.28 |
| *our final (for comparison)* | *0.82 / 0.40* | *0.59 / 0.65* |
| *our closest existing feature* | *region_texture_r2 0.21 / 0.00* | *region_texture_r2 0.26 / 0.62* |

Reading:
- Their Cryo-FIB consensus bar (0.55 / 0.28) matches ours (0.551 / 0.272), so the Cryo-FIB protocol is
  very likely the same. Still re-evaluate their features with our `evaluate_scoring_columns` before
  quoting any comparison.
- On Cryo-ET, MI alone (0.53, no training) beats our reference network (0.46) and our R² features
  (0.21) by a wide margin. Our `region_intensity_r2` is the **Gaussian / variance special case** of
  the same idea (labels explain intensity variance). MI captures non-Gaussian, multimodal class
  distributions (vesicle = dark membrane ring + lumen; vacuum vs lamella textures), so it is
  strictly more expressive. This is the most promising thing to add.
- It does not beat our final scorer anywhere. Its value is **complementarity and robustness**: it is
  training-free, so it does not share the critic's main weakness (REPORT §4: "critic trained on this
  kind of damage" — a different failure mode on held-out data may be underrated). sCT: not run yet.

### 6.2 How to incorporate it (proposed order)

**Step 1 — port as a feature module.** `src/segqual/intensity_fit.py`, pure function
`intensity_fit_features(image, mask, num_classes, ...) -> dict`. Inputs are one image and one mask only
(rule 1). Compute on the full volume, not only 32 slices: histograms are cheap (`np.bincount` /
`torch.bincount` on the GPU). Use robust per-image normalisation (e.g. 0.5–99.5 percentile clip, as in
`reference_seg.normalize_image`), then 64–256 bins. Candidate features, all oriented higher = better:
- `mi_int`: I(intensity; label). Also normalised versions, because raw MI depends on class balance
  (H(label) changes when a sparse mask is dilated): `nmi_label = MI / H(label)` (uncertainty
  coefficient), `nmi_sym = 2·MI / (H(I)+H(L))`. Check which one is least biased towards over- or
  under-segmentation on the GT candidates (strict subsets vs supersets are labelled in the data).
- Same MI on **texture channels** (local mean, local std, gradient magnitude, LoG/DoG at 1–2 scales
  matched to the structure size, e.g. σ≈vesicle radius/2): `mi_tex_*`. This is the MI upgrade of
  `region_texture_r2`, which is already the dominant Cryo-FIB feature.
- **Boundary-band MI**: MI restricted to a band of ±r px around the candidate's own boundary. Global
  MI is dominated by the bulk background (Cryo-ET foreground is sparse), while the errors (erosion,
  dilation, specks) live at the boundary. The band is defined by the candidate itself, so the
  feature stays single-mask.
- **Class separability** between label histograms: Jensen–Shannon / Bhattacharyya / KS distance
  between foreground and background intensity distributions; for Cryo-FIB per class pair
  (GIS/lamella, lamella/cracks, lamella/vacuum, GIS/vacuum) and one-vs-rest per class.
- **Per-voxel misfit** (also gives a map, see step 4): fit class-conditional histograms p(I|ℓ) on
  the candidate itself, then score each voxel's log-likelihood ratio log p(I|ℓ_assigned) − max_other
  log p(I|ℓ). To avoid a mask "explaining itself", cross-fit (fit histograms on even slices or a
  checkerboard, evaluate on odd ones). Features: mean misfit and fraction of strongly misfitting
  voxels.

**Step 2 — add columns without re-running the GPU pipeline.** New script
`scripts/add_intensity_features.py --dataset ds` reads `outputs/phase4/<ds>_candidate_scores.csv`,
loads image + candidate per row (`data_loader.discover_dataset` + `load_sample`), computes the new
features, and writes them back keyed on (dataset, sample_id, candidate). Write to a new file
(`<ds>_candidate_scores_v2.csv`) or add a `--scores-file` option to `fit_final_ranker.py`; do not
silently overwrite the submitted inputs. Optionally also wire it into
`pipeline.single_mask_features` so `score_candidates.py` produces it for new data. **The held-out
Cryo-FIB set needs this path.**

**Step 3 — ranker integration and ablation.** Add a feature list `HIST = [...]` in
`final_ranker.py` and test out-of-fold (same groups):
- (a) each new feature alone; (b) critic + HIST; (c) current 16/27 features + HIST; (d) + shape
  priors (§7).
- Cryo-ET has only 5 GT volumes / 40 candidates: keep the feature count small, prefer adding 2–4 best
  features over all of them, try a larger `l2`, and report how many variants were tried (REPORT
  already admits ~6 feature sets were compared).
- Cryo-FIB keeps `standardize="within"`.
- sCT (2 GT volumes) has nothing to fit on. Options: keep critic-only; or a **fixed, unfitted**
  combination such as the mean of within-ROI ranks of `crit_soft_dice` and the best MI variant,
  chosen a priori and only checked on the 2 GT volumes. Within-ROI ranking is the same relative-score
  argument already used for Cryo-FIB, not mask agreement.
- Accept a change only if it does not lower Top-1/MRR on any dataset and improves Spearman or Top-1
  somewhere. Otherwise report it as an analysis ("training-free signal reaches X") and keep the
  current scorer.

**Step 4 — training-free error maps and review signal (optional, strong for the report).** The
per-voxel misfit map is a GT-free, training-free error map. Evaluate it with the existing
`metrics.compute_spatial_error_metrics` / `evaluate_review.py` protocol against true errors on GT
candidates. Compare it with the critic maps and try a simple fusion (e.g. mean of the two
probabilities). ROI-level: low intensity fit even for the top-ranked candidate means the image is
hard → raise its review priority (complements the critic-based priority).

**Step 5 (only with time) — MI as a critic input channel**, i.e. feed the misfit map to the critic.
Needs retraining all critic folds; not for this deadline.

Pitfalls to watch:
- MI favours masks that follow intensity edges. If GT includes faint parts of objects (dim vesicles),
  MI may prefer under-segmentation. Check MI against subset vs superset candidates separately.
- Cryo-ET missing wedge: Z-caps are blurred, so consider XY-only texture/gradients (same reason
  `z_slice_continuity` failed before).
- Histogram MI bias ≈ (bins−1)(classes−1)/(2N ln 2) is negligible for whole volumes but not for
  small classes (Cryo-FIB cracks): use fewer bins or Miller–Madow correction per class.
- Ties: `compute_ranking_metrics` breaks ties conservatively (all tied top candidates must be
  correct). Binary/flat features can show good Spearman but Top-1 near 0.

## 7. Next work B — shape priors (user's goal)

The current "shape" features are generic slice-based morphology; there is no explicit prior on what
correct objects look like. GT may be used to learn priors, but fit them inside the held-out folds
(leave-one-volume-out, leave-one-batch-out).

**Cryo-ET (strongest case: GT was built with a shape filter):**
- Connected components in 3D (`scipy.ndimage.label` or `cc3d`), per component: volume, equivalent
  diameter (nm, 1.584 nm/voxel), sphericity Ψ = π^{1/3}(6V)^{2/3}/A (surface A from
  `skimage.measure.marching_cubes` per component, or a corrected face count), elongation from the
  inertia tensor, solidity.
- Features: fraction of components (and of foreground voxels) that **pass the GT post-processing
  filter** (sphericity ≥ threshold, volume ≥ min size); estimate both thresholds from the GT
  volumes (minimum observed size and sphericity in GT). Also count of sub-minimum fragments,
  fraction of voxels in merged or oversized blobs (> ~35k voxels), and distance between the
  candidate's component-size/sphericity distribution and the GT prior (Wasserstein / KS, prior
  fit on the training folds only).
- Erosion/dilation signature: the per-vesicle diameter distribution shifts (eroded → smaller,
  dilated → larger, with halos). Compare the median equivalent diameter to the GT prior. Check
  whether masks are filled spheres or hollow shells first, from the GT.
- Expected effect: it targets exactly the failure the report names ("critic overrates candidates
  with small errors of both kinds") and the speck-type damage.

**sCT placenta:**
- Detect the known artefact: missing **square/circular blocks**. Holes or background regions with
  straight, axis-aligned edges or a perfect circular outline, inside an otherwise tissue-filled
  region. Possible features: area of background components whose boundary is straight (fraction of
  boundary voxels on axis-aligned planes), rectangularity/circularity of holes in 2D slices.
- Villous tissue priors: foreground fraction plausibility (~0.85 in GT), local thickness
  distribution (distance transform) vs the GT prior, Euler characteristic per slice.
- Only 2 GT volumes, so use rules with a priori thresholds rather than fitted weights.

**Cryo-FIB:**
- Layout prior learned from proofread masks of the training batches: vertical order of classes
  (GIS above lamella, vacuum around), class adjacency matrix (which classes may touch) vs the
  candidate's adjacency, per-class area fractions, lamella rectangularity/convexity, cracks only
  inside the lamella (extends the existing `topology_valid`, which is binary and tie-prone).
- Teammate's "shape rules alone" already reaches Spearman 0.46 on Cryo-FIB, higher than any of our
  single classical features. Ask for their rule set and port it as features first.

Implementation pattern: same as §6.2 step 2. A CPU script adds columns to the candidate-score CSVs;
add a `SHAPE_PRIOR_3D` / `SHAPE_PRIOR_2D` list to `final_ranker.py`; ablate out-of-fold. The shape
features need only the masks (and the GT for priors), so they can run while GPU jobs run.

## 8. How to evaluate without fooling ourselves

- Always out-of-fold with the same groups (`final_ranker.out_of_fold`). Priors and thresholds learned
  from GT must be refit per fold too, not on all GT.
- Use `ranking.evaluate_scoring_columns` (per-ROI Spearman averaged over ROIs, Top-1, MRR,
  selected-Dice vs oracle/random). For Cryo-FIB, Top-1 means "proofread ranked first".
- Cryo-ET/sCT numbers rest on 5 and 2 volumes: one tomogram flips Top-1 by 0.2. Prefer changes that
  help Spearman and MRR consistently across folds; look at per-ROI tables, not just means.
- Keep the consensus column as a hatched reference only.
- Teammate comparisons: recompute their scores on our CSV rows (same candidates, same tie
  handling) before putting both in one figure.

## 9. Regenerating the deliverables after a change

```bash
# (only if pipeline.py features changed and GPU scoring must be redone; ~minutes per dataset on a big GPU)
for ds in cryofib cryoet sct; do python -u scripts/score_candidates.py --dataset $ds > out/score_$ds.log 2>&1; done
# CPU, seconds:
python scripts/fit_final_ranker.py --export-dir submission/final   # writes final_models/*.json, final_eval.md, rankings
cp outputs/phase4/final_models/*.json models/final_rankers/          # tracked copies used by the README "ranking only" path
cp outputs/phase4/final_eval.md submission/final_eval.md
python scripts/evaluate_review.py                                     # needs data + maps; writes review_eval.md
python scripts/make_report_figures.py                                 # report_figures/
# then update REPORT.md tables/figures and rebuild REPORT.pdf
```
Check `git diff submission/final` after re-export. Changed rankings are expected only for the
datasets whose scorer changed.

## 10. Deliverables checklist for submission

- [ ] Rankings `submission/final/` (per dataset + per ROI CSVs, `file` column). Done for the current
      scorer; re-export if §6/§7 changes are adopted.
- [ ] REPORT.md / REPORT.pdf updated (REPORT.pdf in repo = state of 2026-12-16 18:11 cluster time).
- [ ] **README "TODO: link" for the trained checkpoints** (~2 GB: `outputs/phase4/models` +
      `critic_models`). Upload (GitHub Release assets must each be < 2 GB, so zip per family; or
      Hugging Face / Zenodo / Google Drive) and replace the TODO.
- [ ] **Set the GitHub default branch to `main`** (currently `phase1-consensus-baseline`, so the code
      link would open the old Phase 1 code). Settings → Branches.
- [ ] Organiser Q&A also asked for a **short video** and a **Google Drive document** plus the code
      link; confirm with the user what is already prepared.
- [ ] Held-out Cryo-FIB set: when released, run the README "A. Ranking only" command.
- [ ] Optional: answer the trust question per ROI (estimated Dice of selected candidate is in the
      review queue CSV).

## 11. Sibling project: restora_flow_1_2 (Challenge 1.2)

`https://github.com/Dimonitr/restora_flow_1_2`, working branch `feature/conditional-cfm` (fully on
GitHub; local `dev`/`main` refs on the cluster were ancestors of it). Its own `CLAUDE.md` is a 38 KB
knowledge base: read it before working there. Report: `report/report.md` (+ `report/report.pdf`,
committed 2026-12-16). Final models: `runs/cond_2d` (2D), `runs/cond_clean_c2` (2.5D clean context,
upper bound), `runs/cond_causal_c2_v3` (2.5D recursive, deployment demo); init checkpoint
`runs/restora_flow_2d_strict`. These runs (best checkpoints + eval CSVs, without latest/final.pt) were
copied to the laptop under `restora_artifacts/runs/`. GitHub's default branch `main` there still
points at the initial commit; merge `feature/conditional-cfm` or switch the default before
submitting.

## 12. Git history and gotchas

Branch history (all merged into `main`): `phase1-consensus-baseline` (consensus baselines, eval
harness) → `phase2-image-morph` (classical features, DINOv2) → `phase3-deliverables-viz` (full runs,
review queues) → `phase4-reference-critic` (reference + critic networks, consensus-free scoring) →
`phase4-final-pipeline` (Phase 1–3 consensus/DINO code removed) → `report-gt-figures` →
`stability-check` (augmentation consistency: negative result) → `handoff-linux` (this file). The old
Phase-3 knowledge base is still in history: `git show 18d9075^:CLAUDE_HANDOFF.md` (outdated in
places: it predates the critic, but has the author Q&A and dataset quirks in more detail).
Convention: develop on a feature branch, merge into `main` with `--no-ff`.

Gotchas:
- DINOv2 was tried and dropped (14 px patches are coarser than vesicles). Don't revisit.
- Augmentation-consistency / TTA spread did not help ranking (REPORT §4). Don't revisit.
- `FoldModels.enable_out_of_fold` maps GT samples to folds by resolved image path and checks fold
  keys. If data moves, it still works because keys are derived from the records, but don't rename
  files.
- Cryo-FIB `data.csv` paths start with `data/`, which the loader strips. Export paths look like
  `hackathon/batch_01/adaptive_polish/sem-B_labels/img_0001.tif`.
- Keep torch imports lazy in CPU-only helpers so the CPU scripts and tests run without a GPU.
