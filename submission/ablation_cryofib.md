# Prior-feature ablation: cryofib (169 GT ROIs, 676 candidates, 7 held-out groups)

## 1. Single features (higher score = better candidate)

| feature | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| mi_int | 0.394 | 0.544 | 0.713 |
| nmi_int | 0.198 | 0.402 | 0.657 |
| mi_std | 0.108 | 0.379 | 0.621 |
| nmi_std | 0.060 | 0.379 | 0.635 |
| mi_grad | 0.089 | 0.367 | 0.621 |
| nmi_grad | -0.027 | 0.391 | 0.625 |
| mi_dog | 0.282 | 0.503 | 0.693 |
| nmi_dog | 0.188 | 0.444 | 0.666 |
| mib_int | 0.355 | 0.497 | 0.676 |
| mib_grad | -0.129 | 0.189 | 0.467 |
| xmi_joint | 0.351 | 0.538 | 0.715 |
| js_int | 0.159 | 0.284 | 0.566 |
| lp_neg_frac_z | -0.089 | 0.213 | 0.519 |
| lp_neg_rare_adj | 0.479 | 0.000 | 0.258 |
| lp_neg_adj_l1 | 0.101 | 0.254 | 0.542 |
| lp_neg_profile_l1 | 0.112 | 0.189 | 0.508 |
| lp_neg_ncc_z | 0.464 | 0.148 | 0.452 |
| lp_neg_small_frag | 0.360 | 0.012 | 0.299 |
| lp_crack_in_lamella | 0.261 | 0.053 | 0.318 |
| crit_soft_dice | 0.348 | 0.189 | 0.496 |
| region_texture_r2 | 0.262 | 0.621 | 0.763 |

## 2. Out-of-fold per variant (reads optimistic if you pick the max)

| variant | #feat | Spearman | Top-1 | MRR |
|---|---:|---:|---:|---:|
| base | 27 | 0.515 | 0.604 | 0.764 |
| +hist | 31 | 0.522 | 0.657 | 0.793 |
| +prior | 34 | 0.508 | 0.592 | 0.758 |
| +hist+prior | 38 | 0.521 | 0.639 | 0.787 |
| trainfree (analysis) | 22 | 0.493 | 0.645 | 0.778 |

## 3. Nested selection (honest estimate of choosing among the variants)

- nested: Spearman 0.502, Top-1 0.621, MRR 0.777  (base: 0.515 / 0.604 / 0.764)
- chosen per outer fold: {'lamfold_0': '+hist', 'lamfold_1': '+hist+prior', 'lamfold_2': '+hist+prior', 'lamfold_3': '+hist+prior', 'lamfold_4': '+hist+prior', 'lamfold_5': '+hist+prior', 'lamfold_6': 'base'}

Per held-out group Spearman:

            base  +hist  +prior  +hist+prior
cv_group                                    
lamfold_0  0.600  0.592   0.616        0.640
lamfold_1  0.517  0.492   0.517        0.433
lamfold_2  0.575  0.525   0.517        0.467
lamfold_3  0.667  0.717   0.550        0.675
lamfold_4  0.417  0.500   0.525        0.525
lamfold_5  0.533  0.458   0.508        0.525
lamfold_6  0.292  0.367   0.317        0.375

