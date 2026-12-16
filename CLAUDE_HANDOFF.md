# Claude Knowledge Base & Handoff — MIC Hackathon 2026 Challenge 1.8

**Challenge:** *1.8 Segmentation Quality Assessment Without Ground Truth* (Michele Darrow, Mark Basham, Angus Kirkland — Rosalind Franklin Institute)  
**Repository:** `https://github.com/Dimonitr/mic-2026-1_8-segmentation-quality.git`  
**Last Updated:** 2026-12-16 (`HEAD` on branch `phase3-deliverables-viz`, commit `e871709` before this doc)

---

## 1. Quick Start: Paths, Environment, Cluster Rules & Git State

### Paths
- **Repo root:** `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/mic-2026-1_8-segmentation-quality`
- **Dataset root (already MD5-verified, unzipped, and sorted):**  
  `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/1.8 Datasets`
- **Challenge README:** `/gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/2026_ML_for_Microscopy/1. Data Analysis & Reconstruction/1.8_Segmentation Quality Assessment Without Ground Truth /1.8_README.md`

### Conda Environment & Cluster Rules
- **Conda environment:** `mic_1_8` (all dependencies in `requirements.txt` are installed there).
- **Compute vs. Login Node Policy (CRITICAL):**
  - You run on a **login node** — ONLY run lightweight commands (`ls`, `git`, `python3 -m py_compile`, small file reads). **Never** run heavy dataset computation, GPU jobs, or `unittest` on the login node.
  - The user stays logged into an interactive **live GPU compute node** (observed up to 141 GB H200 GPU; fallback SLURM V100 job template in `scripts/run_phase2.sbatch` using `#SBATCH --partition=gpu --gres=gpu:tesla:1 --mem=48G --cpus-per-task=4 -A revvity`). Forward heavy/GPU/test commands to the user to run in `mic_1_8`.
  - When writing scripts for the cluster, prefer `bfloat16` + TF32 on `sm >= 8.0` (Ampere/Hopper/H200) and `float16` on Volta V100 (`sm < 8.0`) — this is already handled automatically in `DinoV2Extractor`.

### Git Branching State
- `main` (`455c3c2`): initial scaffold only. **Keep `main` stable — do NOT develop directly on `main`.**
- `phase1-consensus-baseline` (`1bacc61`): Phase 1 consensus baselines + `phase1_summary.md`.
- `phase2-image-morph` (`6ac0e94`): Phase 2 image alignment, 2D/3D morphology, DINOv2 RCA, fusion, and `requirements.txt`.
- `phase3-deliverables-viz` (`e871709`, current `HEAD`): Phase 3 full-dataset deliverables, visual inspection, GPU/CPU acceleration, `REPORT.md`, and `generate_report_figures.py`.
- **Recommended next branch:** create `phase4-single-mask-submission` off `phase3-deliverables-viz`:
  ```bash
  git checkout phase3-deliverables-viz
  git checkout -b phase4-single-mask-submission
  ```

### Strict Data Leakage Rules
1. All unsupervised scoring/feature modules (`src/segqual/consensus.py`, `image_morph.py`, `dino_features.py`, `fusion.standardize_within_sample`, `fusion.build_review_queue`) **must never read `sample_groundtruth/*_gt.*` or `key.csv` at inference time**.
2. On Cryo-FIB (`24786597`), using the upstream public Zenodo record `21804785` to identify `proofread` masks is **explicitly forbidden**.
3. If training supervised models on Cryo-FIB `proofread` masks (explicitly permitted by the authors — see §2), **validate strictly with 7-fold `GroupKFold` grouped by `batch_id` (`batch_01..batch_07`)** so images from the same lamella milling batch never leak across train/val.

---

## 2. Author Q&A Clarifications & Strategic Impact (READ FIRST)

Late-breaking Q&A with the challenge authors (Michele Darrow, Mark Basham, Angus Kirkland) directly impacts **Phase 4 priorities**:

| Author Clarification | Impact on Current Codebase & What Must Change |
| :--- | :--- |
| **1. 3D variants & anti-voting rule:** Cryo-ET and sCT variants were created by degrading GT (mix of synthetic perturbations + retrained DL models; unlabeled volumes made the same way). Combining predictions to reconstruct GT is **"at odds with the purpose of the challenge"** — the real use case is scoring/selecting the best candidate prediction. | **CRITICAL:** Our current `final_score` (`zs_balanced_all`) gives `30%` weight to `fam_consensus`, which inflates Cryo-ET performance ($\rho = 0.857$ consensus vs $0.40$ image). We **must** create a **strictly single-mask (consensus-free)** primary ranker (`image + morph + DINOv2`), keeping consensus strictly separate as an optional uncertainty/ensemble ablation. *(Note: On sCT and Cryo-FIB, single-mask signals already beat consensus!)* |
| **2. Cryo-ET GT & physics:** Missing wedge removes top/bottom Z-caps of synaptic vesicles. GT was generated via DL + pseudolabeling and **post-processed by a 3D sphericity threshold and minimum voxel size** (Glyn et al. 2025, *Cell Rep Methods*). | Explains why our Phase 2 `z_slice_continuity` failed ($\rho = 0.033$): missing-wedge Z-caps naturally break Z-continuity! Replacing it with **per-component 3D sphericity**, **physical volume plausibility**, and **XY-only radial membrane contrast** directly matches GT construction without using consensus. |
| **3. Voxel sizes:** Cryo-ET = **`15.84 Å` (`1.584 nm`, Bin 8)**; Placenta sCT = **`0.81 µm` (no binning)**. | At `1.584 nm/voxel`, mammalian synaptic vesicles (~35–50 nm diameter) span **~22–32 px** (~5,000–17,000 voxels, hollow shell/sphere depending on mask convention). Enables exact physical size filtering and scale bars in figures. |
| **4. 3D Judging & Deliverable CSV format:** 90% of Cryo-ET and sCT GT is held out. Rankings must be higher-is-better **per ROI** (not across ROIs) in a CSV with **only `"file"` as column header**. Hackathon also asks for a **short video**, **Google Drive doc**, and **code link**. | Current `outputs/phase3/*_final_rankings.csv` has 19 columns and short `pred_326` IDs. Must add an exporter outputting exact `"file"`-column CSVs with actual TIFF filenames (`CryoET001_pred_326.tif` / `WL001_pred_039.tif`, best-to-worst per ROI). |
| **5. Cryo-FIB supervised training permitted:** *"You are welcome to use the known proofread annotations as targets during supervised training"* (evaluated on a separate held-out 169-image test set). | Unlocks major Cryo-FIB gains beyond zero-shot `42.0%` / linear 7-fold `47.9%` Top-1! We can train a **single-mask** supervised ranker (e.g., GBDT / MLP / pairwise ranker over per-class texture & boundary features) and/or a **lightweight `(image, mask) -> predicted Dice / error map` critic** using 7-fold batch `GroupKFold`. |
| **6. Modality-specific vs general:** Authors explicitly allow per-dataset or unified metrics, 2D slice-by-slice or full 3D, with **Dice/F1** as the GT reference metric. | Inside one unified pipeline, disable coarse `14px` DINOv2 on Cryo-ET vesicles (where it hurt $\rho$ and spatial AUROC) while keeping DINOv2 RCA on dense sCT tissue (`100%` Top-1, `+9.0` AP). |

---

## 3. Dataset Specifications & Observed Quirks

1. **Cryo-ET Synaptic Vesicles (`24830753_CryoET_Synaptic_Vesicle/CryoET_Synaptic_Vesicle/`)**
   - **47** 3D tomograms (`image/CryoET001..047.tiff`, `float32`, `(Z, 512, 512)`, e.g. `Z=107`), **`15.84 Å` (`1.584 nm`)/voxel**, low SNR, missing-wedge Z-cap dropout, sparse vesicles (~15–32 px rings/blobs).
   - **8** binary masks/tomogram (`segmentations/CryoET###_pred_###.tif`, `uint8` `{0, 1}`, 376 files, shuffled IDs).
   - **5** GT volumes (`sample_groundtruth/CryoET{008,020,024,030,042}_gt.tiff`).
   - **Quirk:** Volume-level ensemble disagreement spans a very narrow band (`0.2467–0.2752` across all 47 volumes), so triage works better at the **vesicle hotspot** level than whole-volume level.

2. **Synchrotron-CT Human Placenta (`24831145_SynchrotronCT_Placenta/Hackathon/`)**
   - **20** 3D volumes (`image/WL001..020.tif`, `float32`, `(512, 512, 512)`, ~537 MB each), **`0.81 µm`/voxel**, dense branching villous tissue with preparation artifacts.
   - **10** binary masks/volume (`segmentations/WL###_pred_###.tif`, `uint8` `{0, 1}`, 200 files, shuffled IDs).
   - **2** GT volumes (`sample_groundtruth/WL{011,019}_gt.tif`).
   - **Quirks:**
     - Some candidate predictions inject **geometric block/circle artifacts** (clearly visible in `WL011` entropy maps!).
     - **`WL006` and `WL007` are OOD noisy / tissue-free volumes** automatically caught at Ranks `#1` and `#2` of our Phase 3 review queue (`disagreement = 0.490 / 0.473`, `fg_volume_cv = 1.88 / 1.66` vs `0.18–0.22` for normal tissue).

3. **Cryo-FIB Lamella Milling (`24786597_CryoFIB_Lamella/`)**
   - **169** 2D SEM images across `hackathon/batch_01..batch_07` (`1024 × 1536`, 8/16-bit), indexed by `data.csv` (leading `data/` stripped by `data_loader.py`), `labels.csv`, and `key.csv` (169 additional evaluation images held back by organizers).
   - **4** multi-class masks/image (`A, B, C, D` permuted per image): 3 ML models (`model_1`, `model_2`, `model_3`) + 1 human `proofread` mask.
   - **5 classes:** `0` Background, `1` GIS (Pt layer), `2` Lamella, `3` Cracks & holes, `4` Vacuum.
   - **Quirk:** ML models (`model_2` mean Dice `0.9672`, `model_1` `0.9431`, `model_3` `0.9307`) share correlated errors and outvote `proofread` (`1.0000`) under consensus.

---

## 4. Codebase Architecture & Key Entrypoints

### Core Package (`src/segqual/`)
- `data_loader.py`: `SampleRecord`, `discover_{cryoet,sct,cryofib,dataset}`, `load_sample(..., num_workers=1)` (GIL-releasing `ThreadPoolExecutor` TIFF reader), `load_mid_slice`, `select_informative_z_indices`, `load_sampled_slices`, `load_25d_slice_triplets`.
- `metrics.py`: `dice_binary`, `iou_binary`, `multiclass_dice` (macro over present foreground classes), `compute_gt_scores`, `compute_ranking_metrics` (conservative tie handling), `compute_spatial_error_metrics` (slice-wise ROI subsampled exact Mann-Whitney U AUROC + tie-aware AP).
- `consensus.py`: `run_consensus_baselines(..., device="cpu")` — exact `2^K` / `C^K` pattern-histogram compression for `mean_pairwise_dice`, `loo_majority_dice`, `staple_soft_dice`, normalized `entropy_map`, and sample uncertainty metrics. **Lazy CUDA GPU support** via `_run_binary_consensus_gpu` and `_run_multiclass_consensus_gpu`.
- `image_morph.py`: `compute_image_morph_features(..., device="cpu", num_workers=1)` — all metrics oriented **higher = better**:
  - Classical alignment: `boundary_grad_contrast`, `boundary_grad_orient`, `region_intensity_r2`, `region_texture_r2` (`local_mean_5`, `local_std_5`, `grad_mag`).
  - 2D multiclass morph/topology: `neg_speckle_count_log` (`<=128 px`), `neg_speckle_area_frac`, `neg_frag_log`, `lamella_largest_cc_frac`, `morph_stability` (per-class binary 3×3 open-close Dice), `topology_valid` (cracks & GIS anchored to dilated lamella), `neg_boundary_roughness`.
  - 3D binary morph/topology: `z_slice_continuity`, `neg_surface_vol_ratio` (exact 6-neighbor slice-wise or vectorized on GPU via `_compute_3d_z_cont_and_sv_gpu`), `morph_stability`, `neg_speckle_*`, `neg_frag_log` (2× strided 3D CC + sampled 2D slice speckle for `512^3`).
- `dino_features.py`:
  - **Layer A (pure NumPy/SciPy + optional CUDA):** `pool_mask_to_patch_grid`, `score_candidates_from_patch_features(..., device="cpu")` $\rightarrow$ `dino_compactness`, `dino_proto_margin`, `dino_boundary_jump`, `dino_rca_dice` (4-fold spatial checkerboard Ridge CV with shared Cholesky `cho_factor` / `torch.linalg.cholesky`), and `mean_rca_residual` maps (`(S, Gh, Gw)`).
  - **Layer B (`DinoV2Extractor`):** lazy `torch` import; supports `timm` (`vit_base_patch14_reg4_dinov2.lvd142m`), `torch.hub`, `transformers`; auto `bfloat16`+TF32 (`sm >= 8.0`) / `float16` (`sm < 8.0`); `extract_2d`, `extract_2d_batch`, `extract_25d_slices`, `extract_25d_volumes` (per-volume `[1, 99]` normalization across chunked GPU batches); `save_npz_fast` (`compress_level=1` default), `save_dino_cache`, `load_dino_cache`.
- `fusion.py`: `FEATURE_FAMILIES`, `standardize_within_sample` (`zscore` or `rank`), `add_family_and_zeroshot_scores`, `fit_pairwise_ranker` (L-BFGS-B pairwise logistic loss with analytic gradient & optional `non_negative=True`), `run_groupkfold_ablation` (strict batch-grouped CV), `evaluate_scoring_columns`, `build_review_queue` (`HIGH` 20% / `MEDIUM` 30% / `LOW` 50%).

### Scripts, Batch & Tests
- `scripts/run_phase1.py`: Phase 1 consensus benchmark (`--gt-only`).
- `scripts/run_phase2.py`: Phase 2 extraction + feature/family/CV benchmark (`--device cuda`, `--dino-cache-dir`, `--num-workers`, `--dino-batch-size`).
- `scripts/run_phase3.py`: Full 236-sample runner (`--resume`, chunked GPU batching, async `.npz` writer, rankings, review queues, visual inspection, `phase3_report.md`).
- `scripts/visualize_uncertainty.py`: `render_gt_inspection_figure`, `render_unlabeled_inspection_figure`, `render_3d_z_montage`, `render_uncertainty_calibration_plot`.
- `scripts/generate_report_figures.py`: Generates the 6 clean figures in `report_figures/` embedded in `REPORT.md`.
- `scripts/run_phase2.sbatch`: SLURM GPU job template configured for `conda activate mic_1_8`.
- `tests/test_phase1.py`, `tests/test_phase2.py`, `tests/test_phase3.py`: Comprehensive unit tests (including CPU/GPU equivalence checks).

---

## 5. Precomputed Disk Artifacts & Caches (Do Not Re-Extract!)

- **`outputs/phase2/`** (all 176 GT samples):
  - `overall_summary.json`, `{cryoet,sct,cryofib}_{features,standardized}.csv`, `plots/`, `visual_inspection/`.
  - **`dino_cache/`:** `cryoet: 5`, `sct: 2`, `cryofib: 169` `.npz` files (`float16` patch features + `z_indices`).
- **`outputs/phase3/`** (all **236** samples: `47` Cryo-ET + `20` sCT + `169` Cryo-FIB):
  - `phase3_summary.json`, `phase3_report.md`, `{cryoet,sct,cryofib}_{features,standardized,final_rankings,review_queue}.csv`.
  - **`dino_cache/`:** `cryoet: 42`, `sct: 18` `.npz` files (combined with Phase 2 = **all 236 samples cached**!).
  - **`uncertainty_maps/`:** `cryoet: 47`, `sct: 20`, `cryofib: 169` compressed `*_uncertainty.npz` (`entropy_u8`, `majority_mask`, `z_indices`, `dino_rca_u8`).
  - `plots/` and `visual_inspection/`.
- **`report_figures/`** (currently untracked on disk, generated by `scripts/generate_report_figures.py`):
  - `fig1_phase1_vs_phase2_benchmark.png` through `fig6_phase3_review_prioritization.png` (embedded in `REPORT.md`).

---

## 6. Verified Benchmark Summary (Phases 1–3)

### A. Candidate Ranking (GT Subsets)
| Dataset | Method | Type | Spearman $\rho$ | Top-1 Acc | MRR | Selected Dice (Oracle / Rand) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cryo-ET (`n=5`)** | `mean_pairwise_dice` | Consensus | `0.8190` | `0.4000` | `0.6000` | `0.8789` (`0.8867` / `0.8427`) |
| **Cryo-ET (`n=5`)** | `fam_consensus` | Consensus | **`0.8571`** | `0.4000` | `0.6500` | `0.8779` |
| **Cryo-ET (`n=5`)** | `zs_balanced_all` | Mixed | `0.6619` | `0.4000` | **`0.7000`** | `0.8782` |
| **Cryo-ET (`n=5`)** | `fam_image` (`region_texture_r2`) | **Single-Mask** | `0.4000` (`0.4190`) | `0.0000` (`0.2000`) | `0.3000` (`0.4233`) | `0.8639` (`0.8717`) |
| **sCT (`n=2`)** | `mean_pairwise_dice` | Consensus | `0.7561` | `0.0000` | `0.4167` | `0.8906` (`0.9239` / `0.8697`) |
| **sCT (`n=2`)** | `zs_balanced_all` | Mixed | `0.4756` | **`1.0000`** | **`1.0000`** | **`0.9239`** |
| **sCT (`n=2`)** | `dino_rca_dice` | **Single-Mask** | **`0.8110`** | **`1.0000`** | **`1.0000`** | **`0.9239`** |
| **Cryo-FIB (`n=169`)** | `mean_pairwise_dice` / `staple` | Consensus | `0.5515` / `0.4947` | `0.2722` / `0.3373` | `0.5537` / `0.5838` | `0.9857` / `0.9714` (`1.0000` / `0.9603`) |
| **Cryo-FIB (`n=169`)** | `zs_balanced_all` / `zs_equal_all` | Mixed | `0.5917` / `0.5870` | `0.4201` / `0.4320` | `0.6430` / `0.6479` | `0.9878` / `0.9880` |
| **Cryo-FIB (`n=169`)** | `cv_pairwise_allfeat` (7-fold CV) | Mixed (Supervised) | **`0.6260`** | `0.4793` | `0.6765` | `0.9870` |
| **Cryo-FIB (`n=169`)** | `fam_image` / `region_texture_r2` | **Single-Mask** | `0.4355` / `0.2615` | `0.4970` / **`0.6213`** | `0.6869` / **`0.7633`** | `0.9861` / `0.9680` |

### B. Spatial Error Localization & Review Triage
- **Cryo-ET (`n=5`):** Consensus Entropy `slice_entropy_auroc = 0.9797 / ap = 0.7823` (DINO RCA drops to `0.5040 / 0.0550` because `14px` ViT patches blur ~15px vesicles; do NOT fuse DINO into Cryo-ET spatial maps).
- **sCT (`n=2`):** Consensus Entropy `0.8753 / 0.5636` $\rightarrow$ **Fused `0.8·Ent + 0.2·DINO RCA` = `0.9049 / 0.6536`** (`+9.0` AP points; `98%` empirical error rate in `[0.9, 1.0]` bin; `36%` correlated-consensus errors exposed in `[0.1, 0.2]` bin).
- **Cryo-FIB (`n=169`):** Consensus Entropy `0.9926 / 0.3830`; Fused `0.9926 / 0.3833`. Review queue captures **`70.77%`** of total model error in the top `20%` (`34` images) vs `71.67%` oracle (`45.10%` in top `10%`).

---

## 7. Prioritized Phase 4 Action Plan (For Claude)

Execute in this order on a new branch `phase4-single-mask-submission` off `phase3-deliverables-viz`:

1. **Make Single-Mask (Zero-Consensus) the Primary Scorer & Ablate Explicitly**
   - Separate `zs_single_mask` (strictly `image + morph + dino`, zero cross-candidate agreement) from `zs_balanced_all` (consensus-assisted) across `fusion.py`, `run_phase2.py`, and `run_phase3.py`.
   - Ensure every candidate is scored **completely independently** so scores are invariant to what other candidates exist in the directory.

2. **Upgrade Cryo-ET Single-Mask Physics Features (`15.84 Å` + Sphericity + XY Membrane)**
   - In `image_morph.py`, add Cryo-ET vesicle-specific single-mask features:
     - **Per-component 3D sphericity** $\Psi = \pi^{1/3} (6 V)^{2/3} / A$ (mean & fraction of components with $\Psi \ge 0.65$, mirroring the Glyn et al. GT post-processing!),
     - **Physical size plausibility** at `1.584 nm/voxel`: penalize tiny noise fragments (`< ~500–1000` voxels) and giant merged blobs (`> ~35,000` voxels),
     - **XY-plane-only radial gradient alignment** (since missing-wedge blurs Z-caps, evaluate `boundary_grad_contrast` / `orient` along XY contours only!).
   - Drop or zero-weight coarse `14px` DINOv2 on Cryo-ET, or test a lightweight 2D high-res feature/patch-size upsampling (`2×` input resize to `1036` before DINOv2) if needed.

3. **Train a Supervised Single-Mask Cryo-FIB Ranker / Error Critic (`169` GT + Held-Out Inference)**
   - Expand single-mask Cryo-FIB features in `image_morph.py`: compute **per-class** intensity/texture $R^2$ and **per-class-boundary** gradient contrast (`GIS/lamella`, `lamella/cracks`, `lamella/vacuum`, `GIS/vacuum`) — `region_texture_r2` alone already hits `62.1%` Top-1 (`105/169`)!
   - Train a **non-linear single-mask ranker** (e.g. `HistGradientBoostingClassifier` / pairwise MLP / LightGBM on standardized + raw single-mask features) AND optionally a **lightweight UNet/ConvNeXt pixel-error critic** `(raw_SEM, one_hot_mask) -> predicted per-pixel error & predicted Dice`, strictly evaluated via 7-fold `batch_01..batch_07` `GroupKFold`.
   - Add an inference CLI mode for an arbitrary held-out Cryo-FIB evaluation directory (`data.csv` without `key.csv`).

4. **Implement Exact Challenge Deliverable Exporter**
   - Export 3D ranking CSVs containing **only `"file"` as column header**, ranked highest-to-lowest quality per ROI (confirm with user whether organizers want 1 combined CSV per dataset or 1 CSV per ROI, and exact filename format e.g. `CryoET001_pred_326.tif`).
   - Add physical scale bars (`1.584 nm/px` Cryo-ET, `0.81 µm/px` sCT) to `generate_report_figures.py` and refresh `REPORT.md` + `outputs/phase3/`.

5. **Finalize Submission & Merge Milestone to `main`**
   - Once Phase 4 unit tests (`unittest`) and benchmarks pass, merge the clean branch into `main` (with user approval), and prepare the **short video** + **Google Drive document** requested in the Q&A.

---

## 8. Known Gotchas & Useful Compute-Node Commands

### Gotchas
- **Never apply scalar `median_filter` to Cryo-FIB categorical masks** (it averages label IDs like `(0 + 4)/2 = 2`); `morph_stability` already uses per-class binary `binary_closing(binary_opening(...))`.
- **Keep `torch` / `timm` imports strictly lazy** inside GPU helpers and `DinoV2Extractor` so CPU-only tests/environments work without PyTorch.
- **Tie-prone binary morphology metrics** (e.g. `topology_valid` in Cryo-FIB) can show high Spearman $\rho$ (`0.43`) yet low standalone Top-1 (`0.6%`) because clean masks tie at `1.0` and `compute_ranking_metrics` breaks ties conservatively. Always inspect both `top1_acc` and `spearman_rho`.
- **Memory safety on `512^3` sCT:** Never hold multiple full `float64` `512^3` arrays in RAM; keep `load_image=False`, delete + `gc.collect()` per sample/chunk, and keep `--sample-chunk-size` $\le 4$ for sCT.

### Ready-to-Run Compute-Node Commands (`mic_1_8`)
```bash
cd /gpfs/helios/projects/PerkinElmer/brightfield-to-fluorescence-translation/bf-to-fl-translation-pe/MIC_2026/mic-2026-1_8-segmentation-quality
conda activate mic_1_8

# 1. Run full unit test suite (Phase 1-3 + CPU/GPU equivalence)
python -m unittest discover -s tests -v

# 2. Re-run Phase 2 benchmark (reusing cached DINO features, <30s)
python -u scripts/run_phase2.py --device cuda --num-workers 8 --dino-batch-size 128

# 3. Re-run Phase 3 deliverables (reusing all 236 cached DINO features)
python -u scripts/run_phase3.py --device cuda --dino-cache-dir outputs/phase2/dino_cache --output-dir outputs/phase3 --num-workers 8 --dino-batch-size 128 --compress-level 1

# 4. Regenerate clean report figures into report_figures/
python -u scripts/generate_report_figures.py
```
