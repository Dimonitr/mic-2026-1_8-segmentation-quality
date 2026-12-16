# Phase 4 final scorers (out-of-fold on GT subsets)

## cryoet — pairwise (16 features, global standardization, target gt_dice)

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.819 | 0.400 | 0.700 | 0.8782 (0.8867 / 0.8427) |
| `crit_soft_dice` | 0.710 | 0.000 | 0.383 | 0.8660 (0.8867 / 0.8427) |
| `ref_soft_dice` | 0.462 | 0.000 | 0.257 | 0.8648 (0.8867 / 0.8427) |
| `region_texture_r2` | 0.419 | 0.200 | 0.423 | 0.8717 (0.8867 / 0.8427) |
| `mean_pairwise_dice` | 0.819 | 0.400 | 0.600 | 0.8789 (0.8867 / 0.8427) |
| `zs_balanced_all` | 0.662 | 0.400 | 0.700 | 0.8782 (0.8867 / 0.8427) |

Largest weights (full-GT fit): `crit_soft_dice` +0.194, `crit_hard_dice` +0.191, `crit_conf_dice` +0.154, `crit_neg_err_frac` +0.144, `morph_stability` +0.124, `neg_speckle_area_frac` +0.077

## sct — column (crit_soft_dice)

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.829 | 1.000 | 1.000 | 0.9239 (0.9239 / 0.8697) |
| `crit_soft_dice` | 0.829 | 1.000 | 1.000 | 0.9239 (0.9239 / 0.8697) |
| `ref_soft_dice` | 0.799 | 0.500 | 0.667 | 0.9122 (0.9239 / 0.8697) |
| `region_texture_r2` | 0.177 | 0.500 | 0.750 | 0.8314 (0.9239 / 0.8697) |
| `mean_pairwise_dice` | 0.756 | 0.000 | 0.417 | 0.8906 (0.9239 / 0.8697) |
| `zs_balanced_all` | 0.476 | 1.000 | 1.000 | 0.9239 (0.9239 / 0.8697) |

## cryofib — pairwise (31 features, within standardization, target is_proofread)

| score | Spearman | Top-1 | MRR | selected Dice (oracle / random) |
|---|---:|---:|---:|---|
| `final_oof` | 0.620 | 0.669 | 0.811 | 0.9902 (1.0000 / 0.9603) |
| `crit_soft_dice` | 0.374 | 0.160 | 0.489 | 0.9823 (1.0000 / 0.9603) |
| `ref_soft_dice` | 0.385 | 0.231 | 0.525 | 0.9801 (1.0000 / 0.9603) |
| `region_texture_r2` | 0.262 | 0.621 | 0.763 | 0.9680 (1.0000 / 0.9603) |
| `mean_pairwise_dice` | 0.551 | 0.272 | 0.554 | 0.9857 (1.0000 / 0.9603) |
| `zs_balanced_all` | 0.592 | 0.420 | 0.643 | 0.9878 (1.0000 / 0.9603) |

Largest weights (full-GT fit): `region_texture_r2` +0.254, `crit_dice_c1` -0.093, `dino_compactness` +0.088, `neg_boundary_roughness` -0.086, `neg_frag_log` +0.084, `neg_speckle_area_frac` +0.081
