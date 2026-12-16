# Augmentation-consistency check (GT samples, out-of-fold models)

## cryoet (5 GT ROIs, 40 candidates)

**A. Reference stability vs real reference accuracy / critic error (per ROI)**

- `ref_aug_dice_mean` vs reference true Dice: Spearman +1.00, Pearson +0.95 (n=5); vs critic mean abs. error: Spearman -0.20, Pearson -0.29 (n=5)
- `ref_aug_dice_min` vs reference true Dice: Spearman +0.90, Pearson +0.88 (n=5); vs critic mean abs. error: Spearman -0.10, Pearson -0.09 (n=5)
- `ref_aug_hard_change` vs reference true Dice: Spearman -1.00, Pearson -0.97 (n=5); vs critic mean abs. error: Spearman +0.20, Pearson +0.27 (n=5)

| ROI | ref_aug_dice_mean | ref_aug_hard_change | ref true Dice | critic MAE |
|---|---:|---:|---:|---:|
| CryoET008 | 0.670 | 0.422 | 0.713 | 0.018 |
| CryoET020 | 0.828 | 0.203 | 0.858 | 0.016 |
| CryoET024 | 0.769 | 0.291 | 0.810 | 0.013 |
| CryoET030 | 0.794 | 0.261 | 0.826 | 0.017 |
| CryoET042 | 0.767 | 0.302 | 0.766 | 0.015 |

**B. Critic spread vs error of its Dice estimate (per candidate)**

- `crit_aug_std` vs |estimate − true Dice|: Spearman +0.13, Pearson +0.12 (n=40)
- median spread 0.0032, median abs. error 0.0141
- |aug-mean − base| median 0.0374

**C. Ranking (per ROI)**

| score | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| crit_base | 0.710 | 0.000 | 0.383 |
| crit_aug_mean | 0.652 | 0.000 | 0.317 |
| crit_aug_min | 0.676 | 0.000 | 0.383 |

**E. Critic error maps vs true error (all GT candidates with any error)**

- 40 candidates: AUROC mean 0.981 (median 0.981), AP mean 0.865 (median 0.852), error prevalence 0.066

## sct (2 GT ROIs, 20 candidates)

**A. Reference stability vs real reference accuracy / critic error (per ROI)**

- `ref_aug_dice_mean` vs reference true Dice: n/a; vs critic mean abs. error: n/a
- `ref_aug_dice_min` vs reference true Dice: n/a; vs critic mean abs. error: n/a
- `ref_aug_hard_change` vs reference true Dice: n/a; vs critic mean abs. error: n/a

| ROI | ref_aug_dice_mean | ref_aug_hard_change | ref true Dice | critic MAE |
|---|---:|---:|---:|---:|
| WL011 | 0.976 | 0.033 | 0.925 | 0.017 |
| WL019 | 0.969 | 0.039 | 0.943 | 0.032 |

**B. Critic spread vs error of its Dice estimate (per candidate)**

- `crit_aug_std` vs |estimate − true Dice|: Spearman -0.07, Pearson -0.32 (n=20)
- median spread 0.0034, median abs. error 0.0269
- |aug-mean − base| median 0.0042

**C. Ranking (per ROI)**

| score | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| crit_base | 0.829 | 1.000 | 1.000 |
| crit_aug_mean | 0.793 | 0.500 | 0.667 |
| crit_aug_min | 0.793 | 0.500 | 0.667 |

**E. Critic error maps vs true error (all GT candidates with any error)**

- 20 candidates: AUROC mean 0.969 (median 0.982), AP mean 0.868 (median 0.897), error prevalence 0.203

## cryofib (169 GT ROIs, 676 candidates)

**A. Reference stability vs real reference accuracy / critic error (per ROI)**

- `ref_aug_dice_mean` vs reference true Dice: Spearman +0.06, Pearson +0.24 (n=169); vs critic mean abs. error: Spearman +0.00, Pearson -0.01 (n=169)
- `ref_aug_dice_min` vs reference true Dice: Spearman +0.20, Pearson +0.28 (n=169); vs critic mean abs. error: Spearman -0.07, Pearson -0.05 (n=169)
- `ref_aug_hard_change` vs reference true Dice: Spearman -0.25, Pearson -0.33 (n=169); vs critic mean abs. error: Spearman +0.13, Pearson +0.05 (n=169)

**B. Critic spread vs error of its Dice estimate (per candidate)**

- `crit_aug_std` vs |estimate − true Dice|: Spearman +0.15, Pearson +0.24 (n=676)
- median spread 0.0096, median abs. error 0.0079
- |aug-mean − base| median 0.0169

**C. Ranking (per ROI)**

| score | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| crit_base | 0.374 | 0.160 | 0.489 |
| crit_aug_mean | 0.343 | 0.243 | 0.526 |
| crit_aug_min | 0.283 | 0.266 | 0.536 |

**D. Review priority (per ROI)**

| priority | Spearman vs true error | error in top 20% |
|---|---:|---:|
| mean est. error (current) | 0.752 | 61.2% |
| reference instability only | 0.003 | 18.6% |
| mean est. error + instability (rank-avg) | 0.529 | 42.4% |
| mean aug-averaged est. error | 0.558 | 58.8% |
| perfect ordering | 1.000 | 71.7% |

**E. Critic error maps vs true error (all GT candidates with any error)**

- 507 candidates: AUROC mean 0.994 (median 0.997), AP mean 0.512 (median 0.463), error prevalence 0.005
  - model_1: AUROC 0.995, AP 0.462 (n=169)
  - model_2: AUROC 0.993, AP 0.535 (n=169)
  - model_3: AUROC 0.995, AP 0.540 (n=169)

