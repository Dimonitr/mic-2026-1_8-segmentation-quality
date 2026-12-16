# Final scorers — out-of-fold results on the GT subsets

## cryoet — pairwise ranker, 16 features, global standardization, target `gt_dice`, held-out groups = `sample_id`

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.824 | 0.400 | 0.700 | 0.8782 (0.8867 / 0.8427) |
| `crit_soft_dice` | 0.710 | 0.000 | 0.383 | 0.8660 (0.8867 / 0.8427) |
| `ref_soft_dice` | 0.462 | 0.000 | 0.257 | 0.8648 (0.8867 / 0.8427) |
| `region_texture_r2` | 0.210 | 0.000 | 0.273 | 0.8365 (0.8867 / 0.8427) |
| `mean_pairwise_dice` *(consensus, reference only)* | 0.819 | 0.400 | 0.600 | 0.8789 (0.8867 / 0.8427) |

Largest weights (fit on all GT): `crit_soft_dice` +0.195, `crit_hard_dice` +0.193, `crit_conf_dice` +0.156, `crit_neg_err_frac` +0.146, `morph_stability` +0.109, `neg_speckle_area_frac` +0.080

## sct — `crit_soft_dice`

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.829 | 1.000 | 1.000 | 0.9239 (0.9239 / 0.8697) |
| `crit_soft_dice` | 0.829 | 1.000 | 1.000 | 0.9239 (0.9239 / 0.8697) |
| `ref_soft_dice` | 0.799 | 0.500 | 0.667 | 0.9122 (0.9239 / 0.8697) |
| `region_texture_r2` | 0.067 | 0.500 | 0.667 | 0.8314 (0.9239 / 0.8697) |
| `mean_pairwise_dice` *(consensus, reference only)* | 0.756 | 0.000 | 0.417 | 0.8906 (0.9239 / 0.8697) |

## cryofib — pairwise ranker, 27 features, within standardization, target `is_proofread`, held-out groups = `batch_id`

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.589 | 0.651 | 0.793 | 0.9895 (1.0000 / 0.9603) |
| `crit_soft_dice` | 0.374 | 0.160 | 0.489 | 0.9823 (1.0000 / 0.9603) |
| `ref_soft_dice` | 0.385 | 0.231 | 0.525 | 0.9801 (1.0000 / 0.9603) |
| `region_texture_r2` | 0.262 | 0.621 | 0.763 | 0.9680 (1.0000 / 0.9603) |
| `mean_pairwise_dice` *(consensus, reference only)* | 0.551 | 0.272 | 0.554 | 0.9857 (1.0000 / 0.9603) |

Largest weights (fit on all GT): `region_texture_r2` +0.258, `crit_dice_c1` -0.099, `neg_boundary_roughness` -0.087, `neg_frag_log` +0.083, `neg_speckle_area_frac` +0.081, `crit_dice_c2` +0.079
