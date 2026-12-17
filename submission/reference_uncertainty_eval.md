# Reference-network uncertainty vs candidate errors (out-of-fold, GT samples)

## cryoet (40 candidates, 5 GT ROIs)

| map (no GT) | AUROC mean | AP mean |
|---|---:|---:|
| candidate's own boundary (trivial baseline, no network) | 0.678 | 0.113 |
| reference uncertainty (hard regions) | 0.649 | 0.109 |
| reference disagreement with the candidate | 0.949 | 0.561 |
| critic error map (for comparison) | 0.981 | 0.865 |

Mean error prevalence in the evaluated region: 0.0607

Per ROI, mean reference uncertainty vs mean candidate error: Spearman +1.00 (n=5)

## sct (20 candidates, 2 GT ROIs)

| map (no GT) | AUROC mean | AP mean |
|---|---:|---:|
| candidate's own boundary (trivial baseline, no network) | 0.786 | 0.407 |
| reference uncertainty (hard regions) | 0.508 | 0.203 |
| reference disagreement with the candidate | 0.952 | 0.777 |
| critic error map (for comparison) | 0.969 | 0.868 |

Mean error prevalence in the evaluated region: 0.1981

## cryofib (507 candidates, 169 GT ROIs)

| map (no GT) | AUROC mean | AP mean |
|---|---:|---:|
| candidate's own boundary (trivial baseline, no network) | 0.984 | 0.220 |
| reference uncertainty (hard regions) | 0.909 | 0.163 |
| reference disagreement with the candidate | 0.962 | 0.395 |
| critic error map (for comparison) | 0.987 | 0.445 |

Mean error prevalence in the evaluated region: 0.0055

Per ROI, mean reference uncertainty vs mean candidate error: Spearman +0.23 (n=169)
