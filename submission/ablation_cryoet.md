# Prior-feature ablation: cryoet (5 GT ROIs, 40 candidates, 5 held-out groups)

## 1. Single features (higher score = better candidate)

| feature | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| mi_int | 0.529 | 0.200 | 0.450 |
| nmi_int | 0.057 | 0.000 | 0.290 |
| mi_std | -0.105 | 0.200 | 0.364 |
| nmi_std | -0.329 | 0.000 | 0.174 |
| mi_grad | 0.033 | 0.200 | 0.407 |
| nmi_grad | -0.133 | 0.000 | 0.198 |
| mi_dog | 0.338 | 0.000 | 0.247 |
| nmi_dog | 0.000 | 0.000 | 0.290 |
| mib_int | 0.271 | 0.200 | 0.440 |
| mib_grad | -0.019 | 0.000 | 0.262 |
| xmi_joint | 0.467 | 0.000 | 0.300 |
| js_int | 0.033 | 0.000 | 0.290 |
| sp_pass_frac_comp | -0.341 | 0.000 | 0.154 |
| sp_pass_frac_vox | 0.048 | 0.000 | 0.223 |
| sp_neg_small_log | nan | 0.000 | 0.125 |
| sp_neg_large_vox_frac | -0.033 | 0.000 | 0.187 |
| sp_neg_dxy_w1 | 0.324 | 0.000 | 0.390 |
| sp_neg_dxy_logratio | 0.204 | 0.000 | 0.290 |
| sp_psi_median | -0.422 | 0.000 | 0.149 |
| crit_soft_dice | 0.710 | 0.000 | 0.383 |
| region_texture_r2 | 0.210 | 0.000 | 0.273 |

## 2. Out-of-fold per variant (reads optimistic if you pick the max)

| variant | #feat | Spearman | Top-1 | MRR |
|---|---:|---:|---:|---:|
| base | 16 | 0.824 | 0.400 | 0.700 |
| +hist | 20 | 0.824 | 0.400 | 0.700 |
| +prior | 23 | 0.824 | 0.400 | 0.667 |
| +hist+prior | 27 | 0.824 | 0.400 | 0.667 |
| trainfree (analysis) | 21 | 0.410 | 0.400 | 0.557 |

## 3. Nested selection (honest estimate of choosing among the variants)

- nested: Spearman 0.824, Top-1 0.400, MRR 0.700  (base: 0.824 / 0.400 / 0.700)
- chosen per outer fold: {'CryoET008': '+hist', 'CryoET020': '+prior', 'CryoET024': 'base', 'CryoET030': '+prior', 'CryoET042': '+prior'}

Per held-out group Spearman:

            base  +hist  +prior  +hist+prior
cv_group                                    
CryoET008  0.881  0.881   0.905        0.905
CryoET020  0.833  0.833   0.833        0.833
CryoET024  0.643  0.643   0.619        0.619
CryoET030  0.905  0.905   0.905        0.905
CryoET042  0.857  0.857   0.857        0.857

