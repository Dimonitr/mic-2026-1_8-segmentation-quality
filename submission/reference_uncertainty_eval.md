# Reference-network uncertainty vs candidate errors (out-of-fold, GT samples)

## cryoet (40 candidates, 5 GT ROIs)

| map (no GT) | AUROC mean | AP mean |
|---|---:|---:|
| reference uncertainty (hard regions) | 0.649 | 0.109 |
| reference disagreement with the candidate | 0.949 | 0.561 |
| critic error map (for comparison) | 0.981 | 0.865 |

Mean error prevalence in the evaluated region: 0.0607

Per ROI, mean reference uncertainty vs mean candidate error: Spearman +1.00 (n=5)

## sct (20 candidates, 2 GT ROIs)

| map (no GT) | AUROC mean | AP mean |
|---|---:|---:|
| reference uncertainty (hard regions) | 0.508 | 0.203 |
| reference disagreement with the candidate | 0.952 | 0.777 |
| critic error map (for comparison) | 0.969 | 0.868 |

Mean error prevalence in the evaluated region: 0.1981
