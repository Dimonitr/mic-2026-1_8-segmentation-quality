# Expert-review outputs

## Critic error maps vs true error (every GT candidate with any error; out-of-fold critics)

| dataset | candidates | AUROC mean (median) | AP mean (median) | error prevalence |
|---|---:|---:|---:|---:|
| cryoet | 40 | 0.981 (0.981) | 0.865 (0.852) | 0.0657 |
| sct | 20 | 0.969 (0.982) | 0.868 (0.897) | 0.2029 |
| cryofib | 507 | 0.987 (0.996) | 0.445 (0.419) | 0.0055 |

## ROI triage (priority = mean estimated error of the ROI's candidates)

### cryoet

```
n_roi: 47
n_gt: 5
pearson_critic_vs_true_dice: 0.835
```

Top of the review queue:

| rank | ROI | priority | mean true Dice of candidates (if GT) |
|---:|---|---:|---:|
| 1 | CryoET041 | 0.171 |  |
| 2 | CryoET042 | 0.168 | 0.841 |
| 3 | CryoET039 | 0.164 |  |
| 4 | CryoET046 | 0.163 |  |
| 5 | CryoET010 | 0.162 |  |

### sct

```
n_roi: 20
n_gt: 2
pearson_critic_vs_true_dice: 0.917
```

Top of the review queue:

| rank | ROI | priority | mean true Dice of candidates (if GT) |
|---:|---|---:|---:|
| 1 | WL006 | 0.792 |  |
| 2 | WL007 | 0.761 |  |
| 3 | WL003 | 0.627 |  |
| 4 | WL016 | 0.549 |  |
| 5 | WL017 | 0.448 |  |

### cryofib

```
n_roi: 169
n_gt: 169
spearman_priority_vs_true_error: 0.813
error_captured_top20pct: 0.650
oracle_top20pct: 0.717
pearson_critic_vs_true_dice: 0.761
```

Top of the review queue:

| rank | ROI | priority | mean true Dice of candidates (if GT) |
|---:|---|---:|---:|
| 1 | img_0061 | 0.151 | 0.828 |
| 2 | img_0162 | 0.139 | 0.859 |
| 3 | img_0084 | 0.133 | 0.808 |
| 4 | img_0145 | 0.117 | 0.796 |
| 5 | img_0121 | 0.113 | 0.835 |
