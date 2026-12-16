# Expert-review outputs

## Critic error maps vs true error (GT samples with saved maps)

| dataset | sample | candidate | AUROC | AP | error prevalence |
|---|---|---|---:|---:|---:|
| cryoet | CryoET024 | pred_038  | 0.978 | 0.878 | 0.0829 |
| cryoet | CryoET024 | pred_039  | 0.977 | 0.910 | 0.0818 |
| cryoet | CryoET024 | pred_057  | 0.958 | 0.841 | 0.0826 |
| cryoet | CryoET024 | pred_066  | 0.997 | 0.971 | 0.0609 |
| cryoet | CryoET024 | pred_238  | 0.997 | 0.979 | 0.0996 |
| cryoet | CryoET024 | pred_271  | 0.978 | 0.894 | 0.0543 |
| cryoet | CryoET024 | pred_326  | 0.961 | 0.815 | 0.0591 |
| cryoet | CryoET024 | pred_327  | 0.972 | 0.824 | 0.0581 |
| cryoet | CryoET030 | pred_024  | 0.958 | 0.821 | 0.0767 |
| cryoet | CryoET030 | pred_030  | 0.993 | 0.967 | 0.0874 |
| cryoet | CryoET030 | pred_177  | 0.985 | 0.894 | 0.0410 |
| cryoet | CryoET030 | pred_183  | 0.954 | 0.761 | 0.0737 |
| cryoet | CryoET030 | pred_267  | 0.994 | 0.959 | 0.0597 |
| cryoet | CryoET030 | pred_292  | 0.983 | 0.897 | 0.0598 |
| cryoet | CryoET030 | pred_325  | 0.954 | 0.751 | 0.0540 |
| cryoet | CryoET030 | pred_332  | 0.956 | 0.749 | 0.0552 |
| sct | WL011 | pred_010  | 0.987 | 0.903 | 0.1835 |
| sct | WL011 | pred_035  | 0.946 | 0.815 | 0.1823 |
| sct | WL011 | pred_039  | 0.956 | 0.784 | 0.1432 |
| sct | WL011 | pred_061  | 0.977 | 0.907 | 0.2355 |
| sct | WL011 | pred_073  | 0.946 | 0.815 | 0.1823 |
| sct | WL011 | pred_128  | 0.982 | 0.930 | 0.2595 |
| sct | WL011 | pred_147  | 0.981 | 0.887 | 0.1719 |
| sct | WL011 | pred_149  | 0.983 | 0.897 | 0.1818 |
| sct | WL011 | pred_171  | 0.985 | 0.928 | 0.2429 |
| sct | WL011 | pred_190  | 0.939 | 0.860 | 0.3746 |
| cryofib | img_0024 | A model_2 | 0.869 | 0.163 | 0.0225 |
| cryofib | img_0024 | B model_3 | 0.906 | 0.743 | 0.0707 |
| cryofib | img_0024 | C proofread | nan | nan | 0.0000 |
| cryofib | img_0024 | D model_1 | 0.815 | 0.144 | 0.0241 |
| cryofib | img_0101 | A model_2 | 0.991 | 0.480 | 0.0048 |
| cryofib | img_0101 | B proofread | nan | nan | 0.0000 |
| cryofib | img_0101 | C model_3 | 0.990 | 0.950 | 0.0522 |
| cryofib | img_0101 | D model_1 | 0.993 | 0.925 | 0.0152 |

Mean per dataset: cryoet AUROC 0.975 / AP 0.869, cryofib AUROC 0.927 / AP 0.568, sct AUROC 0.968 / AP 0.873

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
spearman_priority_vs_true_error: 0.752
error_captured_top20pct: 0.612
oracle_top20pct: 0.717
pearson_critic_vs_true_dice: 0.613
```

Top of the review queue:

| rank | ROI | priority | mean true Dice of candidates (if GT) |
|---:|---|---:|---:|
| 1 | img_0144 | 0.253 | 0.996 |
| 2 | img_0134 | 0.253 | 0.996 |
| 3 | img_0024 | 0.228 | 0.839 |
| 4 | img_0068 | 0.177 | 0.873 |
| 5 | img_0036 | 0.171 | 0.930 |
