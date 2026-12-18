# MIC Hackathon 2026 — Challenge 1.8: Segmentation Quality Assessment Without Ground Truth

Dmytro Fedorenko (McGill University), Ekaterina Sedykh (University of Bern)

Rank candidate segmentations, map where they are likely wrong, and prioritise expert review —
without ground truth at inference time and **without comparing candidates with each other**.
Each candidate is judged from the image and that one mask.

Method and results: [REPORT.md](REPORT.md).
Submitted rankings: [submission/final/](submission/final/) — one CSV per dataset
([Cryo-ET](submission/final/cryoet_ranking.csv), [sCT](submission/final/sct_ranking.csv),
[Cryo-FIB](submission/final/cryofib_ranking.csv)) and one per ROI in `submission/final/<dataset>/`,
each with a single `file` column ordered best → worst.

## How it works (one paragraph)

Per dataset we train two small networks on the provided ground truth, strictly held-out
(leave-one-volume-out for 3D; for Cryo-FIB, 7 folds that keep every physical lamella in one fold,
because the same lamella was imaged in several batches):
a **reference segmenter** (image → segmentation) and a **critic** (image + candidate → corrected
segmentation). A candidate is scored by its agreement with both, plus training-free features
(classical image/shape features, how well the mask labels explain the image intensities, and how
plausible its shapes are compared with the training GT). A small linear ranker, fit on the same
held-out folds, turns these into one score. The critic's output also gives a per-voxel error map,
and the mean estimated error of an ROI's candidates gives its review priority.

## Repository layout

```
src/segqual/
  data_loader.py     dataset discovery / loading (Cryo-ET, sCT, Cryo-FIB; key.csv optional)
  reference_seg.py   configs, folds, MONAI / segmentation-models-pytorch networks, inference, scoring
  pipeline.py        per-candidate scoring: reference, critic, single-mask image/shape features
  image_morph.py     classical image-alignment and morphology features
  intensity_fit.py   mutual information between mask labels and image channels
  shape_prior.py     vesicle (Cryo-ET) and layout (Cryo-FIB) shape priors, refit per held-out fold
  splits.py          Cryo-FIB lamella-grouped folds (splits/cryofib_lamella_groups.csv)
  final_ranker.py    final per-dataset scorers (pairwise ranker / critic Dice)
  ranking.py         within-sample standardisation, pairwise ranker, ranking metrics
  export.py          challenge CSVs ("file" column only, best -> worst per ROI)
  metrics.py         Dice, ranking and spatial-error metrics (+ consensus reference, comparison only)
  stability.py       augmentation consistency and error-map evaluation helpers
scripts/
  train_reference.py     train one fold (or all) of the reference segmenter or, with --critic, the critic
  score_candidates.py    score all candidates of a dataset (also: ranking-only mode for new data)
  compute_prior_features.py  intensity-fit features and shape statistics (CPU)
  compute_consensus_reference.py  mean pairwise Dice between candidates (comparison only, CPU)
  fit_final_ranker.py    out-of-fold evaluation, final fit, export of the ranking CSVs
  apply_final_ranker.py  rank new data with the fitted scorers
  ablate_priors.py       feature-set ablation with nested selection
  make_cryofib_groups.py detect repeated Cryo-FIB lamellae and build the folds (output is tracked)
  evaluate_review.py     error-map evaluation and review queues
  evaluate_reference_uncertainty.py  does the reference's uncertainty point to candidate errors? (CPU)
  assess_stability.py    augmentation-consistency check + error maps on all GT candidates (GPU)
  evaluate_stability.py  analysis of the above (CPU)
  make_report_figures.py result figures in report_figures/
  make_explainer_figures.py  intensity-fit / shape-prior / reference-map figures in report_figures/
                             (optional: galleries, fly-through GIFs)
  run_pipeline.sbatch    the full pipeline as one sequential SLURM job
splits/                  Cryo-FIB lamella groups and folds
models/final_rankers/    fitted final scorers (JSON) + GT shape statistics for the priors
submission/final/        submitted rankings: <dataset>_ranking.csv and <dataset>/<ROI>.csv
submission/*.md          evaluation tables (ranking, error maps / review, stability, feature ablation)
report_figures/          figures used in REPORT.md
```

## Environment

```bash
conda create -n mic_1_8 python=3.11
conda activate mic_1_8
pip install torch   # CUDA build matching your driver, see pytorch.org
pip install -r requirements.txt
```

Data: the three Zenodo records (24830753, 24831145, 24786597; see [References](#references)) unpacked under one directory,
passed as `--data-root` (default: `../1.8 Datasets`):

```
<data-root>/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle/{image,segmentations,sample_groundtruth}/
<data-root>/24831145_SynchrotronCT_Placenta/Hackathon/{image,segmentations,sample_groundtruth}/
<data-root>/24786597_CryoFIB_Lamella/{data.csv,key.csv,hackathon/...}
```

## A. Ranking only, with our trained models

Download the trained checkpoints (reference + critic networks, all folds) from the
[v1.0 release](https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality/releases/tag/v1.0)
(one archive per dataset: Cryo-ET 0.5 GB, sCT 0.2 GB, Cryo-FIB 1.4 GB) and unpack them into
`outputs/results/`:

```bash
mkdir -p outputs/results
for ds in cryoet sct cryofib; do
  curl -L -o checkpoints_$ds.tar \
    https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality/releases/download/v1.0/checkpoints_$ds.tar
done
curl -LO https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality/releases/download/v1.0/SHA256SUMS
sha256sum -c SHA256SUMS
for ds in cryoet sct cryofib; do tar -xf checkpoints_$ds.tar -C outputs/results; done
```

This gives `outputs/results/models/<dataset>/fold*.pt` and `outputs/results/critic_models/<dataset>/fold*.pt`
(Cryo-FIB: the lamella-grouped folds). The fitted final scorers are already in `models/final_rankers/`.
A GPU is recommended (CPU works, slowly).

Held-out Cryo-FIB set (a directory with `data.csv` in the same format as the training set;
`key.csv` is not needed):

```bash
# GPU: reference + critic scores for every candidate
python -u scripts/score_candidates.py --dataset cryofib --data-root /path/to/heldout_cryofib \
    --ensemble-all --output-dir outputs/heldout
# CPU: intensity-fit features and shape statistics
python -u scripts/compute_prior_features.py --dataset cryofib --data-root /path/to/heldout_cryofib \
    --output-dir outputs/heldout/features
# CPU, seconds: final scores and ranking CSVs
python scripts/apply_final_ranker.py --dataset cryofib --scores-dir outputs/heldout \
    --export-dir submission/heldout
```

The same works for new Cryo-ET or sCT volumes (`--dataset cryoet|sct`, same directory layout as
the challenge data). Outputs: `submission/heldout/<dataset>_ranking.csv` (and one CSV per ROI) plus
`outputs/heldout/<dataset>_final_scores.csv` with every per-candidate score.
(sCT needs only the first step's critic Dice; the last step handles that too.)

## B. Full training with held-out cross-validation

1. **Train** reference and critic models, one process per fold (14 folds per family). Folds are
   independent, so they can run concurrently on one large GPU:

   ```bash
   mkdir -p out
   export OMP_NUM_THREADS=1
   for ds_folds in "cryofib 7" "cryoet 5" "sct 2"; do set -- $ds_folds
     for k in $(seq 0 $(($2 - 1))); do
       python -u scripts/train_reference.py --dataset $1 --fold $k            > out/ref_$1_f$k.log 2>&1 &
     done
   done; wait
   for ds_folds in "cryofib 7" "cryoet 5" "sct 2"; do set -- $ds_folds
     for k in $(seq 0 $(($2 - 1))); do
       python -u scripts/train_reference.py --dataset $1 --fold $k --critic   > out/crit_$1_f$k.log 2>&1 &
     done
   done; wait
   ```

   On one B200 each family takes ~1.5 h with all 14 folds running at once (~110 GB GPU memory,
   one CPU core per process). Batch/patch sizes can be overridden (`--patch-size`, `--crops-per-item`,
   `--items-per-batch`, `--steps`, `--lr`).

2. **Score** every candidate (GT samples are scored only by the fold models that never saw them):

   ```bash
   for ds in cryofib cryoet sct; do OMP_NUM_THREADS=5 python -u scripts/score_candidates.py --dataset $ds > out/score_$ds.log 2>&1 & done; wait
   ```

3. **Training-free features** (CPU, ~10–30 min per dataset with 16 cores), and the consensus
   score that the evaluation tables show as a reference point only (CPU, ~1 min per dataset):

   ```bash
   for ds in cryofib cryoet sct; do
     python -u scripts/compute_prior_features.py --dataset $ds --workers 16
     python -u scripts/compute_consensus_reference.py --dataset $ds
   done
   ```

4. **Fit, evaluate, export** (CPU, seconds to minutes):

   ```bash
   python scripts/ablate_priors.py --datasets cryofib cryoet   # optional: feature-set ablation
   python scripts/fit_final_ranker.py --export-dir submission/final
   python scripts/evaluate_review.py
   python scripts/make_report_figures.py
   python scripts/make_explainer_figures.py
   ```

`sbatch scripts/run_pipeline.sbatch all` runs steps 1–4 sequentially in a single job.

5. **Optional: augmentation-consistency check and error maps on every GT candidate** (GPU, ~5 min):

   ```bash
   for ds in cryoet sct cryofib; do python -u scripts/assess_stability.py --dataset $ds > out/stability_$ds.log 2>&1 & done; wait
   python scripts/evaluate_stability.py
   ```

## Tests

```bash
python -m unittest discover -s tests -v
```

## References

**Data**

- Glynn C., Csondor R., Smith J., Pennington A., Grange M., Case M., Katsini A., Adebo D. *Test
  segmentations of Synaptic Vesicles from Cryo-ET Images of Mouse Hippocampal Tissue.* Zenodo, 2025.
  [doi:10.5281/zenodo.24830753](https://doi.org/10.5281/zenodo.24830753)
- Glynn C., Smith J.L.R., Case M., Csöndör R., Katsini A., Sanita M.E., Glen T.S., Pennington A.,
  Grange M. *A generalizable and targeted molecular biopsy approach for in situ cryogenic electron
  tomography of vitreous brain tissue.* Cell Reports Methods 5(7):101080, 2025.
  [doi:10.1016/j.crmeth.2025.101080](https://doi.org/10.1016/j.crmeth.2025.101080) (source of the Cryo-ET tomograms)
- Adebo D., Kersley S., Pennington A., Darrow M. *Synchrotron-CT crops of Human Placental Tissue
  Segmentation Dataset.* Zenodo, 2026. [doi:10.5281/zenodo.24831145](https://doi.org/10.5281/zenodo.24831145),
  part of *Human Placenta Data, Crops and Tissue Segmentation of Synchrotron micro-CT images*,
  BioImage Archive [S-BIAD4303](https://doi.org/10.6019/S-BIAD4303)
- Berger C., Darrow M. *Machine Learning for Microscopy Hackathon 3 dataset: Evaluating performance
  of machine-learning based cryo-FIB lamella segmentation.* Zenodo, 2026.
  [doi:10.5281/zenodo.24786597](https://doi.org/10.5281/zenodo.24786597)

**Methods**

- Ronneberger O., Fischer P., Brox T. *U-Net: Convolutional networks for biomedical image
  segmentation.* MICCAI 2015, LNCS 9351, 234–241.
- Kerfoot E., Clough J., Oksuz I., Lee J., King A.P., Schnabel J.A. *Left-ventricle quantification
  using residual U-Net.* STACOM 2018, LNCS 11395, 371–380 (residual U-Net used for Cryo-ET and sCT).
- He K., Zhang X., Ren S., Sun J. *Deep residual learning for image recognition.* CVPR 2016
  (ResNet-34 encoder, Cryo-FIB).
- Deng J., Dong W., Socher R., Li L.-J., Li K., Fei-Fei L. *ImageNet: A large-scale hierarchical
  image database.* CVPR 2009 (encoder pre-training).
- Milletari F., Navab N., Ahmadi S.-A. *V-Net: Fully convolutional neural networks for volumetric
  medical image segmentation.* 3DV 2016 (Dice loss).
- Burges C., Shaked T., Renshaw E., Lazier A., Deeds M., Hamilton N., Hullender G. *Learning to rank
  using gradient descent.* ICML 2005 (pairwise logistic ranking loss).
- Lin J. *Divergence measures based on the Shannon entropy.* IEEE Trans. Inf. Theory 37(1):145–151,
  1991 (Jensen–Shannon divergence, intensity fit).

**Software**

- Paszke A. et al. *PyTorch: An imperative style, high-performance deep learning library.*
  NeurIPS 2019.
- Cardoso M.J. et al. *MONAI: An open-source framework for deep learning in healthcare.*
  [arXiv:2211.02701](https://arxiv.org/abs/2211.02701), 2022.
- Iakubovskii P. *Segmentation Models Pytorch.*
  [github.com/qubvel-org/segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch), 2019.
- Pedregosa F. et al. *Scikit-learn: Machine learning in Python.* JMLR 12:2825–2830, 2011.
- Virtanen P. et al. *SciPy 1.0: Fundamental algorithms for scientific computing in Python.*
  Nature Methods 17:261–272, 2020.
- Harris C.R. et al. *Array programming with NumPy.* Nature 585:357–362, 2020.
- van der Walt S. et al. *scikit-image: Image processing in Python.* PeerJ 2:e453, 2014.
- McKinney W. *Data structures for statistical computing in Python.* Proc. SciPy 2010, 56–61.
- Hunter J.D. *Matplotlib: A 2D graphics environment.* Computing in Science & Engineering
  9(3):90–95, 2007.
- Gohlke C. *tifffile.* [github.com/cgohlke/tifffile](https://github.com/cgohlke/tifffile).

## License

[MIT](LICENSE)
