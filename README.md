# MIC Hackathon 2026 — Challenge 1.8: Segmentation Quality Assessment Without Ground Truth

Rank candidate segmentations, map where they are likely wrong, and prioritise expert review —
without ground truth at inference time and **without comparing candidates with each other**.
Each candidate is judged from the image and that one mask.

Method and results: [REPORT.md](REPORT.md).

## How it works (one paragraph)

Per dataset we train two small networks on the provided ground truth, strictly held-out
(leave-one-volume-out for 3D, leave-one-batch-out for Cryo-FIB):
a **reference segmenter** (image → segmentation) and a **critic** (image + candidate → corrected
segmentation). A candidate is scored by its agreement with both, plus a few classical image/shape
features, and a small linear ranker (fit on the same held-out folds) turns these into one score.
The critic's output also gives a per-voxel error map, and the mean estimated error of an ROI's
candidates gives its review priority.

## Repository layout

```
src/segqual/
  data_loader.py     dataset discovery / loading (Cryo-ET, sCT, Cryo-FIB; key.csv optional)
  reference_seg.py   configs, folds, MONAI / segmentation-models-pytorch networks, inference, scoring
  pipeline.py        per-candidate scoring: reference, critic, single-mask image/shape features
  image_morph.py     classical image-alignment and morphology features
  final_ranker.py    final per-dataset scorers (pairwise ranker / critic Dice)
  ranking.py         within-sample standardisation, pairwise ranker, ranking metrics
  export.py          challenge CSVs ("file" column only, best -> worst per ROI)
  metrics.py         Dice, ranking and spatial-error metrics
scripts/
  train_reference.py     train one fold (or all) of the reference segmenter or, with --critic, the critic
  score_candidates.py    score all candidates of a dataset (also: ranking-only mode for new data)
  fit_final_ranker.py    out-of-fold evaluation, final fit, export of the ranking CSVs
  evaluate_review.py     error-map evaluation and review queues
  assess_stability.py    augmentation-consistency check + error maps on all GT candidates (GPU)
  evaluate_stability.py  analysis of the above (CPU)
  make_report_figures.py figures in report_figures/
  run_phase4.sbatch      the full pipeline as one sequential SLURM job
models/final_rankers/    fitted final scorers (JSON)
submission/final/        submitted rankings: <dataset>_ranking.csv and <dataset>/<ROI>.csv
```

## Environment

```bash
conda create -n mic_1_8 python=3.11
conda activate mic_1_8
pip install torch   # CUDA build matching your driver, see pytorch.org
pip install -r requirements.txt
```

Data: the three Zenodo records (24830753, 24831145, 24786597) unpacked under one directory,
passed as `--data-root` (default: `../1.8 Datasets`):

```
<data-root>/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle/{image,segmentations,sample_groundtruth}/
<data-root>/24831145_SynchrotronCT_Placenta/Hackathon/{image,segmentations,sample_groundtruth}/
<data-root>/24786597_CryoFIB_Lamella/{data.csv,key.csv,hackathon/...}
```

## A. Ranking only, with our trained models

Download the trained checkpoints (reference + critic, ~2 GB) from **TODO: link** and unpack them so
that `outputs/phase4/models/<dataset>/fold*.pt` and `outputs/phase4/critic_models/<dataset>/fold*.pt`
exist. A GPU is recommended (CPU works, slowly).

Held-out Cryo-FIB set (a directory with `data.csv` in the same format as the training set;
`key.csv` is not needed):

```bash
python -u scripts/score_candidates.py --dataset cryofib --data-root /path/to/heldout_cryofib \
    --ensemble-all --apply-ranker models/final_rankers/cryofib.json \
    --output-dir outputs/heldout --export-dir submission/heldout
```

The same works for new Cryo-ET or sCT volumes (`--dataset cryoet|sct`, same directory layout as
the challenge data). Outputs: `submission/heldout/<dataset>_ranking.csv` (and one CSV per ROI) plus
`outputs/heldout/<dataset>_candidate_scores.csv` with every per-candidate score.

## B. Full training with held-out cross-validation

1. **Train** reference and critic models, one process per fold (14 folds per family). Folds are
   independent, so they can run concurrently on one large GPU:

   ```bash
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

3. **Fit, evaluate, export** (CPU, seconds):

   ```bash
   python scripts/fit_final_ranker.py --export-dir submission/final
   python scripts/evaluate_review.py
   python scripts/make_report_figures.py
   ```

`sbatch scripts/run_phase4.sbatch all` runs steps 1–3 sequentially in a single job.

4. **Optional: augmentation-consistency check and error maps on every GT candidate** (GPU, ~5 min):

   ```bash
   for ds in cryoet sct cryofib; do python -u scripts/assess_stability.py --dataset $ds > out/stability_$ds.log 2>&1 & done; wait
   python scripts/evaluate_stability.py
   ```

## Tests

```bash
python -m unittest discover -s tests -v
```
