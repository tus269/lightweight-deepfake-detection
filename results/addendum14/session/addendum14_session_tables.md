# Addendum 14, part session (exploratory)

- Primary KD-N - E0-N (ood3): **inconclusive**

| contrast (AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KD-N - E0-N (ood3) | +2.00 [-0.71, 4.72] (inconclusive, n=4) |
| KD-N - E0-N (ood2) | +1.40 [-0.57, 3.38] (inconclusive, n=4) |

| arm | 2-OOD | 3-OOD |
|---|---|---|
| E0-N | 75.02 | 76.68 |
| KD-N | 76.42 | 78.68 |
| E0 | 74.35 | 75.37 |
| KD | 76.09 | 78.78 |

## Per development set

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KD-N - E0-N | +0.04 [-0.09, 0.18] (equivalent, n=4) | +3.20 [-1.37, 7.76] (inconclusive, n=4) | +0.85 [-0.42, 2.11] (inconclusive, n=4) | +1.96 [-1.09, 5.01] (inconclusive, n=4) |

## Final epoch

- KD-N - E0-N (ood3): +1.75 [-0.57, 4.07] (inconclusive, n=4)
- KD-N - E0-N (ood2): +1.51 [-0.44, 3.45] (inconclusive, n=4)

## Session drift (this session minus S1, same seeds)

- E0-N - E0 (ood2): +0.67 [-1.56, 2.89] (inconclusive, n=4)
- E0-N - E0 (ood3): +1.31 [-0.19, 2.80] (inconclusive, n=4)
- KD-N - KD (ood2): +0.34 [-0.66, 1.33] (equivalent, n=4)
- KD-N - KD (ood3): -0.10 [-1.64, 1.44] (inconclusive, n=4)

## Independent cohorts

- **DFD** (363 real, 3066 fake videos); mean AUROC {"E0": 87.99, "KD": 88.67, "E0-N": 88.79, "KD-N": 88.21}
  - AUROC KD-N - E0-N: -0.58 [-1.92, 0.75] (inconclusive, n=4)
  - tpr@0.01 KD-N - E0-N: +4.78 [-3.60, 13.16] (n=4)
  - tpr@0.05 KD-N - E0-N: -0.50 [-5.00, 4.00] (n=4)
- **WildDF** (396 real, 410 fake videos); mean AUROC {"E0": 67.25, "KD": 70.11, "E0-N": 70.51, "KD-N": 71.98}
  - AUROC KD-N - E0-N: +1.47 [-0.57, 3.51] (inconclusive, n=4)
  - tpr@0.01 KD-N - E0-N: +2.50 [-1.97, 6.97] (n=4)
  - tpr@0.05 KD-N - E0-N: +4.39 [-0.37, 9.15] (n=4)
