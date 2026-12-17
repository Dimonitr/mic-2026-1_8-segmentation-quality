# Prior-feature ablation: sct (2 GT ROIs, 20 candidates, 2 held-out groups)

## 1. Single features (higher score = better candidate)

| feature | Spearman | Top-1 | MRR |
|---|---:|---:|---:|
| mi_int | 0.128 | 0.500 | 0.750 |
| nmi_int | 0.201 | 0.500 | 0.750 |
| mi_std | 0.104 | 0.000 | 0.417 |
| nmi_std | 0.268 | 0.000 | 0.500 |
| mi_grad | 0.104 | 0.000 | 0.417 |
| nmi_grad | 0.268 | 0.000 | 0.500 |
| mi_dog | 0.189 | 0.500 | 0.750 |
| nmi_dog | 0.189 | 0.500 | 0.750 |
| mib_int | 0.177 | 0.500 | 0.750 |
| mib_grad | 0.457 | 1.000 | 1.000 |
| xmi_joint | 0.189 | 0.500 | 0.750 |
| js_int | 0.201 | 0.500 | 0.750 |
| crit_soft_dice | 0.829 | 1.000 | 1.000 |
| region_texture_r2 | 0.067 | 0.500 | 0.667 |

