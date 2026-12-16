# Challenge 1.8 — Segmentation Quality Assessment Without Ground Truth

## 1. Introduction & Approach Overview

**Problem.** Automated segmentation across 2D/3D microscopy produces variable masks, yet ground-truth (GT) annotations are scarce (`5/47` Cryo-ET volumes, `2/20` synchrotron-CT volumes) or held out (`169` Cryo-FIB images with `3` ML models + `1` shuffled `proofread` mask). Our goal is to **rank candidate masks**, **localize spatial errors**, and **prioritize samples for expert review** without accessing GT at inference time.

**Core Idea.** Consensus alone fails when ML models share correlated biases and outvote a better model or human mask. We therefore fuse **four complementary, strictly unsupervised signal families** standardized per sample via within-sample z-scores:

1. **Consensus (`fam_consensus`):** `mean_pairwise_dice`, `loo_majority_dice`, `staple_soft_dice`, plus voxel/pixel vote entropy (`entropy_map`) and ensemble disagreement (`1 - mean_pairwise_dice`).
2. **Image-to-Mask Alignment (`fam_image`):** multi-scale Sobel/Gaussian boundary gradient contrast & orientation alignment, plus region intensity and local texture $R^2$ (`region_intensity_r2`, `region_texture_r2`).
3. **Morphology & Topology (`fam_morph`):** 2D per-class open-close stability, speckle penalties, Cryo-FIB spatial grammar (`topology_valid`, `lamella_largest_cc_frac`), and 3D Z-slice continuity + 6-neighbor surface-to-volume ratio.
4. **Frozen Foundation Features (`fam_dino`):** GPU-extracted `DINOv2 ViT-B/14-reg` dense patch embeddings (`2D` for Cryo-FIB; `2.5D [z-1, z, z+1]` triplets across `16` foreground slices for 3D) scored via prototype compactness/margin, boundary cosine jump, and **4-fold spatial checkerboard Reverse Classification Accuracy (RCA)** (`dino_rca_dice` + `mean_rca_residual` maps).

**Engineering & Leakage Guard.** Ground truth (`*_gt.*`, `key.csv`) is strictly excluded from all scoring modules (`consensus.py`, `image_morph.py`, `dino_features.py`, `fusion.py`). Exact pattern-histogram compression (`2^K` / `C^K`) and CUDA GPU acceleration (`consensus`, 3D morphology, Cholesky RCA, batched `bfloat16`/FP16 DINOv2) handle `512^3` volumes cleanly.

---

## 2. Phase 1: Unsupervised Consensus Baselines

**Implementation.** Unified discovery/loading ([data_loader.py](src/segqual/data_loader.py)), memory-safe exact pattern compression for binary & multiclass STAPLE / LOO / pairwise Dice ([consensus.py](src/segqual/consensus.py)), and evaluation ([metrics.py](src/segqual/metrics.py)).

| Dataset (GT Subset) | Best Consensus Method | Spearman $\rho$ | Top-1 Acc | MRR | Selected Dice (Oracle / Random) | Spatial Ent AUROC / AP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cryo-ET Vesicles** (`5 × 8`) | `mean_pairwise_dice` | `0.819` | `0.400` | `0.600` | `0.879` (`0.887` / `0.843`) | **`0.978` / `0.776`** |
| **sCT Placenta** (`2 × 10`) | `mean_pairwise_dice` | `0.756` | `0.000` | `0.417` | `0.891` (`0.924` / `0.870`) | **`0.873` / `0.563`** |
| **Cryo-FIB Lamella** (`169 × 4`) | `mean_pairwise_dice` / `staple` | `0.552` / `0.495` | `0.272` / `0.337` | `0.554` / `0.584` | `0.986` / `0.971` (`1.000` / `0.960`) | **`0.993` / `0.383`** |

**Key Finding.** Consensus already solves **spatial error localization** (`0.873–0.993` AUROC) and **Cryo-FIB review prioritization** (`71.38%` of model error captured in the top 20% queue vs `71.67%` oracle). However, correlated ML errors cap candidate ranking (`0%` Top-1 on sCT; `27–34%` Top-1 on Cryo-FIB), and `mean_pairwise_dice` consistently beats EM `staple_soft_dice` in rank correlation because STAPLE's independence assumption over-trusts the correlated majority.

---

## 3. Phase 2: Image Alignment, Morphology & GPU DINOv2

**Implementation.** Added classical image alignment & 2D/3D morphology ([image_morph.py](src/segqual/image_morph.py)), DINOv2 patch extraction & spatial checkerboard RCA ([dino_features.py](src/segqual/dino_features.py)), and within-sample standardization + zero-shot / 7-fold batch `GroupKFold` fusion ([fusion.py](src/segqual/fusion.py)).

| Dataset | Phase 1 Best | Phase 2 Zero-Shot (`zs_balanced_all`) | Phase 2 Best Single / CV | Spatial Error (`Ent` $\rightarrow$ `0.8·Ent + 0.2·RCA`) |
| :--- | :--- | :--- | :--- | :--- |
| **Cryo-ET** (`n=5`) | Top-1 `0.400`, $\rho$ `0.819`, MRR `0.600` | Top-1 `0.400`, $\rho$ `0.662`, **MRR `0.700`** | `fam_consensus`: **$\rho$ `0.857`** | AUROC `0.980` $\rightarrow$ `0.974` (AP `0.782` $\rightarrow$ `0.678`) |
| **sCT** (`n=2`) | Top-1 `0.000`, $\rho$ `0.756`, MRR `0.417` | **Top-1 `1.000`**, $\rho$ `0.476`, **MRR `1.000`**, Gap `0.000` | `dino_rca_dice`: **Top-1 `1.000`, $\rho$ `0.811`** | **AUROC `0.875` $\rightarrow$ `0.905`**, **AP `0.564` $\rightarrow$ `0.654`** |
| **Cryo-FIB** (`n=169`) | Top-1 `0.337`, $\rho$ `0.552`, MRR `0.584` | **Top-1 `0.420`**, **$\rho$ `0.592`**, **MRR `0.643`** | `cv_allfeat`: **Top-1 `0.479`, $\rho$ `0.626`**; `region_texture_r2`: **Top-1 `0.621`** | AUROC `0.993` $\rightarrow$ `0.993` (AP `0.383` $\rightarrow$ `0.383`) |

### Quantitative Results & Visual Walkthrough

![Phase 1 vs Phase 2 Cross-Dataset Benchmark](report_figures/fig1_phase1_vs_phase2_benchmark.png)

**Figure 1 (Benchmark Comparison).** Grounding candidate ranking in raw microscopy intensity/texture and DINOv2 semantics breaks correlated-consensus deadlocks: **sCT Top-1 rises from `0%` to `100%`** (`0.000` Dice gap vs `0.033` in Phase 1), **Cryo-FIB Top-1 improves from `27.2%/33.7%` to `42.0%` zero-shot / `47.9%` 7-fold GroupKFold CV** (and `62.1%` with `region_texture_r2`), and **Cryo-ET MRR rises from `0.600` to `0.700`**.

![Cryo-FIB Single-Feature Ablation](report_figures/fig2_cryofib_signal_ablation.png)

**Figure 2 (Cryo-FIB Signal Ablation).** Image-grounded texture explanation (`region_texture_r2`: `62.1%` Top-1, `0.763` MRR) and intensity $R^2$ (`42.6%` Top-1) are the strongest discriminators of the `proofread` mask over ML predictions, followed by morphological open-close stability (`39.1%`). Binary/tie-prone topology features (`topology_valid`, `lamella_largest_cc_frac`) achieve high $\rho$ (`0.43–0.48`) by penalizing broken masks (`#3/#4`) while tying among clean masks.

![Cryo-FIB Visual Case Study](report_figures/fig3_cryofib_case_study.png)

**Figure 3 (Cryo-FIB Case Study).** On a high-disagreement lamella milling image, Phase 1 consensus (`mean_pairwise_dice`) selects a flawed ML prediction, whereas Phase 2 recovers the exact `proofread` mask (`Dice = 1.000`). The zoomed hotspot confirms that consensus uncertainty concentrates tightly along the true misclassified lamella/GIS boundary (`0.98+` AUROC).

![Cryo-ET Synaptic Vesicles Zoom](report_figures/fig4_cryoet_vesicle_zoom.png)

**Figure 4 (Cryo-ET 3D Vesicles, `CryoET024`).** The `3.2×` crop shows why consensus entropy (`AUROC = 0.975, AP = 0.759`) accurately traces uncertain vesicle rims and missed vesicles (FN/FP). Conversely, `14×14`-pixel ViT-B/14 DINOv2 patches (`~27 nm` patch footprint vs `~15 px` vesicle rings) over-smooth small vesicles (`RCA AUROC = 0.449`), confirming DINOv2 should not be blended into Cryo-ET spatial error maps.

![Synchrotron-CT DINOv2 Fusion & OOD Alert](report_figures/fig5_sct_dino_fusion_breakthrough.png)

**Figure 5 (Synchrotron-CT Breakthrough, `WL011` & `WL006`).** On dense placental villi (`WL011`), candidate masks disagree along geometric/block artifacts (`Ent AUROC = 0.854, AP = 0.553`). Adding `0.2 · DINOv2 RCA` suppresses false confidence where models agree wrongly and sharpens error localization to **`AUROC = 0.890, AP = 0.651`** (`0.905 / 0.654` across sCT GT). The calibration curve shows monotonic alignment (`98%` error rate in the `[0.9, 1.0]` bin) plus correlated-error exposure at low entropy. Bottom-right: without any GT, our pipeline automatically flags **`WL006`** (`disagreement = 0.490`, `fg_volume_cv = 1.88`) as Priority `#1` due to a noisy, tissue-free OOD volume.

---

## 4. Phase 3: Full-Dataset Inference (`236` Samples) & Expert Review Prioritization

**Deliverables.** Executed across all **`47` Cryo-ET + `20` sCT + `169` Cryo-FIB** samples ([run_phase3.py](scripts/run_phase3.py), accelerated with GPU consensus, GPU 3D morphology, GPU Cholesky RCA, and batched `bfloat16`/FP16 DINOv2), generating:
- `<dataset>_final_rankings.csv`: complete `1..K` quality rankings for all `236` samples.
- `<dataset>_review_queue.csv`: unsupervised `HIGH` (top 20%) / `MEDIUM` (next 30%) / `LOW` (bottom 50%) triage queues.
- `uncertainty_maps/<dataset>/*_uncertainty.npz`: compressed `[0, 255]` consensus entropy, majority masks, and DINO RCA maps.
- `visual_inspection/<dataset>/`: colorscale overlays, 3D Z-montages, and calibration curves ([visualize_uncertainty.py](scripts/visualize_uncertainty.py)).

![Phase 3 Expert Review Prioritization](report_figures/fig6_phase3_review_prioritization.png)

**Figure 6 (Review Queues Across All `236` Samples).** On **Cryo-FIB (`n=169`)**, reviewing the top `20%` (`34` images) captures **`70.8%`** of total model error (vs `71.7%` oracle and `20.0%` random). On **sCT (`n=20`)**, the queue immediately isolates **`WL006` (`0.490`)** and **`WL007` (`0.473`)**—over `2×` the disagreement of normal tissue volumes (`0.18–0.22`)—catching catastrophic OOD segmentation failures. On **Cryo-ET (`n=47`)**, volume-level disagreement spans a tight band (`0.247–0.275`), indicating that experts should triage localized **vesicle hotspots** rather than whole tomograms.

---

## 5. Approach Quality, Shortcomings & Potential Improvements

### What Works Well
- **Strict zero-leakage unsupervised design** transfers across `2D` SEM, `3D` cryo-ET, and `3D` synchrotron-CT without retraining.
- **Complementary failure-mode coverage:** Consensus excels at spatial error maps (`0.87–0.99` AUROC) and OOD/review triage (`70.8%` @ 20%); raw texture/intensity $R^2$ rescues Cryo-FIB `proofread` selection (`62.1%` Top-1); DINOv2 semantic RCA excels on dense tissue (`sCT` `100%` Top-1, `+9.0` AP points).

### Observed Shortcomings
1. **Equal-weighted DINO hurts Cryo-FIB rank correlation & Cryo-ET spatial maps:** `fam_dino` alone has weak Cryo-FIB $\rho$ (`0.138`), pulling `zs_balanced_all` Top-1 (`42.0%`) below `fam_image` (`49.7%`) and `region_texture_r2` (`62.1%`). On Cryo-ET, `14px` DINOv2 patches are coarser than synaptic vesicles (`RCA AUROC = 0.504`).
2. **Small-object 3D morphology sensitivity:** On Cryo-ET (`n=5`), `fam_morph` gets `0%` Top-1 ($\rho = 0.324$) because simple global speckle/surface ratios do not distinguish true vesicle rings from false-positive blobs.
3. **Sampled 3D slices (`16` of `512`):** `sCT` evaluates DINOv2 and image alignment on `16` Z-slices (`3.1%` of the volume), missing inter-slice errors in unsampled Z-planes.
4. **Tiny 3D GT evaluation sample (`n=5` Cryo-ET, `n=2` sCT):** Ranking gains on sCT (`0% -> 100%` Top-1) are promising but statistically small.
5. **Cryo-ET review queue granularity:** Volume-averaged disagreement (`0.247–0.275`) compresses signal across tomograms that each contain dozens of vesicles.

### High-Leverage Next Avenues
1. **Scale- & Modality-Adaptive Signal Weighting:** Downweight `fam_dino` when mean object diameter $< 2\times$ patch stride (`14 px`, e.g., Cryo-ET), and give higher weight to `region_texture_r2` + `region_intensity_r2` on `2D` SEM (`62.1%` Top-1 standalone) while keeping DINOv2 high on dense tissue (`sCT`).
2. **Higher-Resolution Self-Supervised Features for Small Structures:** Replace single-scale `14px` ViT-B/14 on Cryo-ET/Cryo-FIB with **upsampled/multi-crop DINOv2**, **SAM / MicroSAM image encoder** (`16×` at `1024px` or multiscale FPN), or **2.5D UNet/ConvNeXt** features so small vesicles and thin cracks (`class 3`) stay resolved.
3. **Learned Per-Class Boundary & Morphology Priors:** On Cryo-FIB, score `region_texture_r2` and `boundary_grad_contrast` **per class boundary** (`GIS/lamella`, `lamella/cracks`, `lamella/vacuum`) rather than macro-averaged—especially targeting `cracks` (`class 3`), where ML models most frequently under-segment or hallucinate.
4. **Connected-Component / Hotspot Review Queue for 3D:** Rank **3D connected uncertainty components** (each disputed vesicle or tissue pocket with its `(z, y, x)` bounding box and local entropy mass) so experts jump straight to the top-50 disputed structures instead of scanning whole `512³` volumes.
5. **Lightweight Test-Time Adaptation / Pseudo-GT Refinement:** Use high-confidence low-entropy consensus pixels (`entropy < 0.15`) as pseudo-labels to train a small per-image/per-volume Ridge/MLP boundary verifier on multi-scale Gabor + local intensity + DINO features, eliminating the `4×4` checkerboard block quantization seen in `mean_rca_residual`.
