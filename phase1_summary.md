# Phase 1 Summary & Compute Cluster Handoff — Challenge 1.8

**Project:** MIC Hackathon 2026 — Challenge 1.8: *Segmentation Quality Assessment Without Ground Truth*  
**Repository:** `https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality.git`  
**Current Active Branch:** `phase1-consensus-baseline` (commit `9bb7928` before this doc)  
**Stable Branch:** `main` (commit `455c3c2`, initial scaffold only — do not develop directly on `main`)

---

## 1. Challenge Overview, Deliverables & Rules

### Goal
Given raw 2D/3D microscopy data and $K$ candidate segmentation masks per sample (with no ground truth available at test time), produce:
1. **Automated segmentation quality assessment** without ground truth.
2. **Ranking** of all $K$ candidate predictions for each tomogram/image.
3. **Spatial error / uncertainty maps** identifying likely erroneous regions.
4. **Expert review prioritization strategy** ranking which datasets/images/regions need human inspection first.

### Important Rule / Data Leakage Guard
- All unsupervised scoring and feature extraction modules (`src/segqual/consensus.py`, future `image_morph.py`, etc.) **must never inspect ground truth (`sample_groundtruth/*_gt.*`) or `key.csv`** at inference time.
- For Dataset 3 (Cryo-FIB Lamella, Zenodo `24786597`), the upstream source dataset (Zenodo `21804785`) is publicly available; **using `21804785` to identify proofread labels is explicitly forbidden**.

---

## 2. Repository State & How to Run on the Linux Cluster

### Branching Policy
- `main` (`455c3c2`): clean initial scaffold (`.gitignore`, `README.md`, `requirements.txt`). Only merge into `main` when a milestone is agreed to be stable.
- `phase1-consensus-baseline` (`9bb7928`): complete Phase 1 implementation, unit tests, and benchmark harness.
- **Next step on cluster:** create `phase2-image-morph` branched off `phase1-consensus-baseline`:
  ```bash
  git checkout phase1-consensus-baseline
  git checkout -b phase2-image-morph
  ```

### Code Map
- `src/segqual/__init__.py` — package exports (`SampleRecord`, `discover_*`, `load_sample`, `load_mid_slice`).
- `src/segqual/data_loader.py` — unified dataset discovery and lazy loading across `cryoet`, `sct`, and `cryofib`.
- `src/segqual/metrics.py` — `dice_binary`, `iou_binary`, `multiclass_dice`, `compute_gt_scores`, `compute_ranking_metrics`, and memory-safe `compute_spatial_error_metrics` (AUROC & AP with slice-wise ROI subsampling for 512³ volumes).
- `src/segqual/consensus.py` — `run_consensus_baselines` implementing:
  - `mean_pairwise_dice`
  - `loo_majority_dice`
  - `staple_soft_dice` (binary + multiclass EM via exact pattern-histogram compression)
  - Normalized spatial entropy map (`entropy_map`, `float32` in `[0, 1]`)
  - Sample-level uncertainty metrics (`mean_fg_entropy`, `disagreement_score`, `fg_volume_cv`, `fg_union_fraction`).
- `tests/test_phase1.py` — 7 unit tests covering metrics, edge cases, and binary/multiclass STAPLE recovery.
- `scripts/run_phase1.py` — end-to-end benchmark across GT samples; exports CSVs, `overall_summary.json`, and 4-panel uncertainty/review plots under `outputs/phase1/` (ignored by `.gitignore`).

### Dependencies & Commands (Linux)
Core Phase 1 packages (`requirements.txt`):
`numpy`, `scipy`, `tifffile`, `imagecodecs`, `scikit-image`, `pandas`, `matplotlib`, `pillow`, `PyYAML`  
*(Note: Phase 1 uses pure `numpy` + `scipy.stats` and does not require `scikit-learn` or `SimpleITK`; add `torch`, `timm`, `scikit-learn`, `SimpleITK` on the GPU cluster for Phase 2.)*

Run unit tests and Phase 1 baseline:
```bash
python -m unittest discover -s tests -v
python -u scripts/run_phase1.py --data-root /path/to/1.8_Datasets
```

---

## 3. Dataset Specifications, Quirks & Cluster Download

### Directory Layout Expected by `--data-root`
`data_loader.py` expects the three Zenodo folders inside `--data-root`:
1. **`24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle/`** (Zenodo `24830753`)
   - **47** 3D cryo-ET tomograms (`image/CryoET001..047.tiff`, `(Z, 512, 512)` `float32`, e.g. `(103, 512, 512)`, low SNR, sparse small vesicles).
   - **8** binary masks per tomogram (`segmentations/CryoET###_pred_###.tif`, `uint8` `[0, 1]`, 376 files total).
   - **5** ground-truth volumes (`sample_groundtruth/CryoET{008,020,024,030,042}_gt.tiff`, `uint8` `[0, 1]`).
   - **Quirk:** `pred_###` IDs are anonymized/shuffled per tomogram.

2. **`24831145_SynchrotronCT_Placenta/Hackathon/`** (Zenodo `24831145`)
   - **20** 3D synchrotron-CT volumes (`image/WL001..020.tif`, `(512, 512, 512)` `float32`, ~537 MB each, dense branching villous tissue).
   - **10** binary masks per volume (`segmentations/WL###_pred_###.tif`, `uint8` `[0, 1]`, 200 files total).
   - **2** ground-truth volumes (`sample_groundtruth/WL{011,019}_gt.tif`, `uint8` `[0, 1]`).
   - **Quirk:** `pred_###` IDs are anonymized/shuffled per volume; dense foreground makes naive per-voxel 512³ loops slow without pattern compression.

3. **`24786597_CryoFIB_Lamella/`** (Zenodo `24786597`)
   - **169** 2D Cryo-FIB SEM images across `hackathon/batch_01..batch_07` (`1536 × 1024`, 8/16-bit), indexed by `data.csv`, `labels.csv`, and `key.csv` (a separate 169-image evaluation set is held back by organizers).
   - **4** multi-class masks per image (`A, B, C, D`, randomly permuted per image): **3 ML models** (`model_1`, `model_2`, `model_3`) + **1 human `proofread`** label (identified in `key.csv`).
   - **5 classes:** `0` Background, `1` GIS (protective Pt layer), `2` Lamella, `3` Cracks and holes, `4` Vacuum.
   - **Quirks:** `data.csv` paths begin with `data/hackathon/...`; `data_loader.py` strips the leading `data/` prefix to resolve against `24786597_CryoFIB_Lamella/hackathon/...`. Extracting `data.zip` on macOS-created archives includes `__MACOSX/` and `.DS_Store` junk (safe to ignore/delete).

### Linux Cluster Download & MD5 Verification Commands
```bash
mkdir -p "1.8 Datasets/24830753_CryoET_Synaptic_Vesicle" \
         "1.8 Datasets/24831145_SynchrotronCT_Placenta" \
         "1.8 Datasets/24786597_CryoFIB_Lamella"

# Record 24786597 (~1.07 GB)
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24786597_CryoFIB_Lamella/data.csv" "https://zenodo.org/api/records/24786597/files/data.csv/content"
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24786597_CryoFIB_Lamella/key.csv" "https://zenodo.org/api/records/24786597/files/key.csv/content"
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24786597_CryoFIB_Lamella/labels.csv" "https://zenodo.org/api/records/24786597/files/labels.csv/content"
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24786597_CryoFIB_Lamella/data_preview.png" "https://zenodo.org/api/records/24786597/files/data_preview.png/content"
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24786597_CryoFIB_Lamella/data.zip" "https://zenodo.org/api/records/24786597/files/data.zip/content"

# Record 24830753 (~3.39 GB)
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle.zip" "https://zenodo.org/api/records/24830753/files/CryoET_Synaptic_Vesicle.zip/content"

# Record 24831145 (~9.36 GB)
curl -fL -C - --retry 5 --retry-delay 5 -o "1.8 Datasets/24831145_SynchrotronCT_Placenta/dataset.zip" "https://zenodo.org/api/records/24831145/files/dataset.zip/content"

# Verify MD5s
md5sum -c <<'EOF'
b5a047874d112743a28eed50e93646f0  1.8 Datasets/24786597_CryoFIB_Lamella/data.csv
4fb0e2f332576fbf2884d4e05449322f  1.8 Datasets/24786597_CryoFIB_Lamella/key.csv
936d8c8cc932521792c962c4cc4bcdf6  1.8 Datasets/24786597_CryoFIB_Lamella/labels.csv
7da072fb3d9977cee448144a6440296f  1.8 Datasets/24786597_CryoFIB_Lamella/data_preview.png
1b1dbe8318c8720e67a8a346e5349bfa  1.8 Datasets/24786597_CryoFIB_Lamella/data.zip
2ff6a8be6d3638fdb7cb2aba563d613b  1.8 Datasets/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle.zip
77b75b0c1a09e8e373da3d3d954716d4  1.8 Datasets/24831145_SynchrotronCT_Placenta/dataset.zip
EOF

# Extract
unzip -q "1.8 Datasets/24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle.zip" -d "1.8 Datasets/24830753_CryoET_Synaptic_Vesicle"
unzip -q "1.8 Datasets/24831145_SynchrotronCT_Placenta/dataset.zip" -d "1.8 Datasets/24831145_SynchrotronCT_Placenta"
unzip -q "1.8 Datasets/24786597_CryoFIB_Lamella/data.zip" -d "1.8 Datasets/24786597_CryoFIB_Lamella" -x "__MACOSX/*" "*.DS_Store"
```
*(If `data.zip` unzips into `data/hackathon/...`, move `hackathon` up to `1.8 Datasets/24786597_CryoFIB_Lamella/hackathon`.)*

---

## 4. Phase 1 Benchmark Results (Exact Baseline Numbers)

All 7 unit tests passed (`0.046s`). `scripts/run_phase1.py` ran across all ground-truth samples (`5` Cryo-ET, `2` sCT, `169` Cryo-FIB) in **~92 seconds total** (`8.78s` Cryo-ET, `21.82s` sCT, `61.76s` Cryo-FIB).

### A. Cryo-ET Synaptic Vesicles (`5` GT volumes × `8` predictions)
Oracle GT Dice: `0.8867` | Random-candidate GT Dice: `0.8427` | Majority Error AUROC / AP: **`0.9782` / `0.7761`**

| Method | Spearman $\rho$ | Kendall $\tau$ | Top-1 Acc | MRR | Selected GT Dice | Dice Gap | Selected Err AUROC / AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mean_pairwise_dice` | **0.8190** | **0.6714** | 0.4000 | **0.6000** | 0.8789 | 0.0078 | **0.8645** / **0.4411** |
| `loo_majority_dice` | 0.7857 | 0.6143 | 0.4000 | 0.5833 | **0.8816** | **0.0050** | 0.8566 / 0.4136 |
| `staple_soft_dice` | 0.5952 | 0.4857 | 0.4000 | 0.5667 | 0.8779 | 0.0087 | 0.7649 / 0.3252 |

### B. Synchrotron-CT Human Placenta (`2` GT volumes × `10` predictions)
Oracle GT Dice: `0.9239` | Random-candidate GT Dice: `0.8697` | Majority Error AUROC / AP: **`0.8726` / `0.5632`**

| Method | Spearman $\rho$ | Kendall $\tau$ | Top-1 Acc | MRR | Selected GT Dice | Dice Gap | Selected Err AUROC / AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mean_pairwise_dice` | **0.7561** | **0.5909** | 0.0000 | **0.4167** | 0.8906 | 0.0333 | **0.8562** / **0.5104** |
| `loo_majority_dice` | 0.6585 | 0.5000 | 0.0000 | 0.3333 | 0.8906 | 0.0333 | **0.8562** / **0.5104** |
| `staple_soft_dice` | 0.3537 | 0.2955 | 0.0000 | 0.2250 | **0.8919** | **0.0320** | 0.8484 / 0.4863 |

### C. Cryo-FIB Lamella Milling (`169` images × `4` masks)
Oracle (`proofread`) Dice: `1.0000` | Random-candidate GT Dice: `0.9603` | Majority Error AUROC / AP: **`0.9926` / `0.3830`**  
Mean GT Dice by source: `proofread = 1.0000`, `model_2 = 0.9672`, `model_1 = 0.9431`, `model_3 = 0.9307`.

| Method | Spearman $\rho$ | Kendall $\tau$ | Top-1 Acc | MRR | Selected GT Dice | Dice Gap | Selected Err AUROC / AP | `proofread` Ranks (`#1 / #2 / #3 / #4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mean_pairwise_dice` | **0.5515** | **0.4990** | 0.2722 | 0.5537 | **0.9857** | **0.0143** | 0.9936 / 0.5262 | `46 / 51 / 49 / 23` |
| `loo_majority_dice` | 0.5290 | 0.4734 | 0.2781 | 0.5542 | 0.9830 | 0.0170 | **0.9946** / **0.5291** | `47 / 48 / 50 / 24` |
| `staple_soft_dice` | 0.4947 | 0.4675 | **0.3373** | **0.5838** | 0.9714 | 0.0286 | 0.9903 / 0.5195 | `57 / 39 / 47 / 26` |

### D. Cryo-FIB Expert Review Prioritization (`n = 169`)
Target error per image: `mean_model_error = 1.0 - mean(gt_dice of model_1..3)`.
- **`disagreement_score` (`1 - mean_all_pairs_dice`):**
  - Spearman $\rho$ with actual mean model error: **`0.9754`**
  - Total error captured by reviewing top **20%** most-disagreed images: **`71.38%`** (vs **`71.67%` oracle upper bound** and `20.0%` random).
- **`mean_fg_entropy`:**
  - Spearman $\rho$ with actual mean model error: **`0.7213`**
  - Total error captured by reviewing top **10%**: **`32.93%`**; top **20%**: **`61.19%`**.

---

## 5. Key Findings & Engineering Lessons

1. **Consensus already solves spatial error localization and sample review prioritization:**
   - Normalized voxel/pixel vote entropy achieves **0.978** (Cryo-ET), **0.873** (sCT), and **0.993–0.995** (Cryo-FIB) error-map AUROC.
   - `disagreement_score` alone captures **71.4% / 71.7%** of total model error in the top 20% Cryo-FIB queue ($\rho = 0.975$).
2. **Correlated model failures cap consensus-only Top-1 ranking:**
   - On Cryo-FIB, the 3 ML models share systematic biases, outvoting the single `proofread` mask on **66–73%** of images (`mean_pairwise_dice` Top-1 = `27.2%`; `staple_soft_dice` Top-1 = `33.7%`, with `proofread` ranked `#3` or `#4` in 72–73/169 images).
   - On sCT (`n=2`), consensus gets decent rank correlation ($\rho = 0.756$) but `0/2` Top-1 (`0.033` Dice gap to oracle).
   - **Important insight:** `mean_pairwise_dice` outperformed EM `staple_soft_dice` on ranking correlation across all 3 datasets (likely because STAPLE's conditional-independence assumption breaks down when ML models have correlated errors, over-trusting the majority cluster).
3. **Engineering optimizations already solved:**
   - **Exact pattern-histogram compression** (`2^K` for binary, `C^K` for multiclass) reduced 512³ dense sCT volume processing from >5 minutes / heavy RAM swapping to **~10.5s per volume** with exact mathematical equivalence for STAPLE, pairwise Dice, and LOO Dice.
   - **Slice-wise ROI subsampling** in `compute_spatial_error_metrics` evaluates 512³ spatial AUROC/AP without allocating multi-hundred-MB `float64` arrays.
   - Keep `load_image=False` unless image features are actively being computed, and explicitly `del` + `gc.collect()` between 512³ volumes.

---

## 6. Actionable Phase 2 & Phase 3 Roadmap (For the Cluster)

### Phase 2 Goals (Create branch `phase2-image-morph`)
Add **raw-image-grounded** and **morphological/topological** signals so the scorer can identify when a lone candidate (`proofread` or the best model) aligns better with the microscopy image than a correlated majority cluster.

1. **Image-to-Mask Alignment (`src/segqual/image_morph.py`)**
   - **Boundary–Gradient Alignment:** Compute 2D/3D Sobel/Scharr gradient magnitude $|\nabla I|$ along predicted mask boundaries vs. eroded/dilated offset bands (separately per class boundary on Cryo-FIB: `GIS`/`lamella`, `lamella`/`vacuum`, `lamella`/`crack`).
   - **Region Intensity & Texture Contrast:** Within-class variance vs. between-class separation (Wasserstein / Bhattacharyya / Fisher score on raw intensity + local variance / Sobel / Gabor responses).
   - **GPU Foundation-Model Feature Consistency (Cluster Priority):** Extract frozen **DINOv2** (or SAM encoder) dense patch features on the 2D Cryo-FIB SEM images and on sampled 2D orthogonal slices of Cryo-ET & sCT volumes. Score each candidate mask by:
     - Within-class cosine similarity compactness vs. across-boundary cosine distance jump.
     - Lightweight **Reverse Classification / Linear Probe (RCA)** self-consistency: fit a fast ridge/logistic probe from frozen patch features to candidate $S_i$ (using 5-fold spatial blocks or random subsamples) and measure cross-validated mIoU/Dice.

2. **Morphological & Topological Sanity Priors (`src/segqual/image_morph.py`)**
   - **Cryo-FIB (`2D`, 5 classes):**
     - **Speckle penalty:** count/fraction of tiny isolated components ($\le 128$ px, matching the AM-seg UI heuristic) — `proofread` masks are typically cleaned of specks!
     - **Topology & spatial grammar:** `lamella` (`2`) should form a dominant connected region; `cracks/holes` (`3`) should be adjacent to/inside `lamella`, not floating in `vacuum` (`4`) or `background` (`0`); `GIS` (`1`) borders `lamella`/`vacuum` cleanly; perimeter-to-area smoothness.
   - **Cryo-ET & sCT (`3D`, binary):**
     - **3D Z-slice continuity:** mean Dice between adjacent Z slices $z$ and $z+1$ (penalizes 2D slice-by-slice flickering/dropouts).
     - **Fragmentation & shape:** surface-area-to-volume ratio, tiny-component speckle fraction, and (for Cryo-ET vesicles) object compactness/sphericity.

3. **Zero-Shot Fusion & Validation Discipline (`src/segqual/fusion.py`)**
   - **Zero-shot per-sample normalization:** Standardize each signal across the $K$ candidates *within* each image/volume (z-scores or fractional ranks) and combine consensus + image alignment + morphology weights. Validate zero-shot across all 3 datasets against the Phase 1 baselines above.
   - **Supervised ablation on Cryo-FIB ONLY:** Use **7-fold `GroupKFold` grouped by `batch_01..batch_07`** (never split images from the same lamella batch across train/val) to learn/check signal weights (e.g. pairwise logistic ranking / Ridge / LightGBM ranker), then test whether those learned signal weights transfer zero-shot to Cryo-ET and sCT.
   - **Do NOT tune hyperparameters aggressively on the 5 Cryo-ET + 2 sCT GT volumes** — keep them strictly as a held-out zero-shot sanity check.

### Target Improvements Over Phase 1
- **Cryo-FIB Top-1 Accuracy:** beat `33.7%` (target `>60–75%+` by combining speckle/morphology + image gradient/DINOv2 boundary alignment to separate `proofread` from correlated ML predictions).
- **Cryo-ET & sCT Spearman $\rho$ and Top-1:** beat `0.819` (Cryo-ET) and `0.756` / `0.0%` Top-1 (sCT) while maintaining or improving the `0.873–0.995` spatial error AUROC.

### Phase 3 (Final Deliverables Across Full Unlabeled Sets)
Once Phase 2 beats Phase 1 cleanly across all 3 datasets, run full inference on **all 47 Cryo-ET + 20 sCT + 169 Cryo-FIB** samples (`--no-gt-only`) to generate:
1. Per-sample quality scores and candidate rankings (CSVs).
2. Spatial error / disagreement heatmaps overlaid on images and 3D mid-slices (PNGs + compressed masks/arrays).
3. Ranked expert-review prioritization tables (ordered by `disagreement_score` + image-alignment residual) plus a concise summary report for hackathon submission.
