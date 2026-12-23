# Addendum 14, part controls (exploratory)

- Primary KDL-G-D - SHUF-D (ood2): **inconclusive**
- Primary KDL-G-D - LS-D (ood2): **inconclusive**
- Primary KD-D - E0-D (ood2): **inconclusive**

| contrast (AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KDL-G-D - SHUF-D (ood2) | +1.92 [1.37, 2.48] (inconclusive, n=4) |
| KDL-G-D - LS-D (ood2) | +1.30 [-0.20, 2.80] (inconclusive, n=4) |
| KD-D - E0-D (ood2) | +0.94 [-0.30, 2.19] (inconclusive, n=4) |
| KDL-G-D - SHUF-D (ood3) | +2.30 [1.34, 3.25] (inconclusive, n=4) |
| KDL-G-D - LS-D (ood3) | +1.35 [0.16, 2.54] (inconclusive, n=4) |
| KD-D - E0-D (ood3) | +1.31 [0.25, 2.37] (inconclusive, n=4) |
| SHUF-D - E0-D (ood2) | -0.07 [-1.17, 1.03] (equivalent, n=4) |
| SHUF-D - E0-D (ood3) | +0.10 [-1.07, 1.27] (equivalent, n=4) |
| LS-D - E0-D (ood2) | +0.55 [-0.56, 1.66] (inconclusive, n=4) |
| LS-D - E0-D (ood3) | +1.05 [-0.30, 2.40] (inconclusive, n=4) |
| KDL-G-D - E0-D (ood2) | +1.85 [1.26, 2.44] (inconclusive, n=4) |
| KDL-G-D - E0-D (ood3) | +2.40 [1.37, 3.43] (inconclusive, n=4) |

| arm | 2-OOD | 3-OOD |
|---|---|---|
| E0-DX | 74.34 | 76.99 |
| SHUF-D | 75.02 | 76.8 |
| LS-D | 75.64 | 77.75 |
| E0-D | 75.09 | 76.7 |
| KD-D | 76.03 | 78.01 |
| KDL-G-D | 76.94 | 79.09 |

## Determinism across notebooks (frame level, development sets)

- best: 188146 frames, max |Δp| = 0, identical: True
- final: 188146 frames, max |Δp| = 0, identical: True

## Per development set

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KDL-G-D - SHUF-D | +0.11 [-0.53, 0.76] (equivalent, n=4) | +3.04 [1.19, 4.90] (inconclusive, n=4) | +1.79 [0.27, 3.32] (inconclusive, n=4) | +2.05 [0.61, 3.50] (inconclusive, n=4) |
| KDL-G-D - LS-D | -0.24 [-0.70, 0.23] (equivalent, n=4) | +1.45 [-0.15, 3.04] (inconclusive, n=4) | +1.08 [0.09, 2.06] (inconclusive, n=4) | +1.52 [-1.97, 5.00] (inconclusive, n=4) |
| KD-D - E0-D | +0.00 [-0.10, 0.11] (equivalent, n=4) | +2.05 [-1.78, 5.87] (inconclusive, n=4) | +0.75 [-0.38, 1.89] (inconclusive, n=4) | +1.14 [-2.29, 4.56] (inconclusive, n=4) |
| SHUF-D - E0-D | -0.30 [-0.60, 0.01] (equivalent, n=4) | +0.45 [-3.11, 4.01] (inconclusive, n=4) | -0.46 [-1.68, 0.76] (inconclusive, n=4) | +0.31 [-0.93, 1.56] (inconclusive, n=4) |
| LS-D - E0-D | +0.05 [-0.08, 0.18] (equivalent, n=4) | +2.05 [-1.67, 5.77] (inconclusive, n=4) | +0.26 [-1.11, 1.62] (inconclusive, n=4) | +0.85 [-2.50, 4.20] (inconclusive, n=4) |
| KDL-G-D - E0-D | -0.19 [-0.53, 0.16] (equivalent, n=4) | +3.49 [-0.19, 7.17] (inconclusive, n=4) | +1.33 [0.13, 2.54] (inconclusive, n=4) | +2.37 [1.06, 3.68] (inconclusive, n=4) |

## Final epoch

- KDL-G-D - SHUF-D (ood2): +1.54 [0.82, 2.26] (inconclusive, n=4)
- KDL-G-D - LS-D (ood2): +1.37 [0.11, 2.62] (inconclusive, n=4)
- KD-D - E0-D (ood2): +0.78 [-1.43, 2.98] (inconclusive, n=4)
- KDL-G-D - SHUF-D (ood3): +1.87 [1.26, 2.47] (inconclusive, n=4)
- KDL-G-D - LS-D (ood3): +1.32 [0.25, 2.38] (inconclusive, n=4)
- KD-D - E0-D (ood3): +1.52 [0.62, 2.41] (inconclusive, n=4)
- SHUF-D - E0-D (ood2): +0.12 [-0.94, 1.19] (equivalent, n=4)
- SHUF-D - E0-D (ood3): +0.55 [-0.06, 1.16] (equivalent, n=4)
- LS-D - E0-D (ood2): +0.30 [-1.10, 1.70] (inconclusive, n=4)
- LS-D - E0-D (ood3): +1.10 [0.22, 1.98] (inconclusive, n=4)
- KDL-G-D - E0-D (ood2): +1.67 [0.94, 2.40] (inconclusive, n=4)
- KDL-G-D - E0-D (ood3): +2.42 [1.82, 3.01] (beneficial, n=4)

## Independent cohorts

- **DFD** (363 real, 3066 fake videos); mean AUROC {"E0-D": 88.56, "KD-D": 87.86, "KDL-G-D": 88.85, "E0-DX": 87.69, "LS-D": 89.29, "SHUF-D": 87.61}
  - AUROC KDL-G-D - SHUF-D: +1.24 [0.08, 2.41] (inconclusive, n=4)
  - AUROC KDL-G-D - LS-D: -0.43 [-1.48, 0.62] (equivalent, n=4)
  - AUROC KD-D - E0-D: -0.71 [-2.34, 0.93] (inconclusive, n=4)
  - AUROC SHUF-D - E0-D: -0.95 [-2.39, 0.48] (inconclusive, n=4)
  - AUROC LS-D - E0-D: +0.72 [-0.60, 2.04] (inconclusive, n=4)
  - AUROC KDL-G-D - E0-D: +0.29 [-0.40, 0.98] (equivalent, n=4)
  - tpr@0.01 KDL-G-D - SHUF-D: +10.47 [3.42, 17.52] (n=4)
  - tpr@0.01 KDL-G-D - LS-D: +1.44 [-4.60, 7.47] (n=4)
  - tpr@0.01 KD-D - E0-D: -3.11 [-9.32, 3.10] (n=4)
  - tpr@0.01 SHUF-D - E0-D: -7.48 [-14.95, -0.01] (n=4)
  - tpr@0.01 LS-D - E0-D: +1.56 [-8.43, 11.55] (n=4)
  - tpr@0.01 KDL-G-D - E0-D: +2.99 [-4.06, 10.04] (n=4)
  - tpr@0.05 KDL-G-D - SHUF-D: +4.23 [-2.76, 11.23] (n=4)
  - tpr@0.05 KDL-G-D - LS-D: +0.01 [-5.66, 5.68] (n=4)
  - tpr@0.05 KD-D - E0-D: -4.44 [-11.31, 2.44] (n=4)
  - tpr@0.05 SHUF-D - E0-D: -1.53 [-8.48, 5.41] (n=4)
  - tpr@0.05 LS-D - E0-D: +2.69 [-2.82, 8.20] (n=4)
  - tpr@0.05 KDL-G-D - E0-D: +2.70 [-2.61, 8.01] (n=4)
- **WildDF** (396 real, 410 fake videos); mean AUROC {"E0-D": 66.57, "KD-D": 71.02, "KDL-G-D": 70.76, "E0-DX": 63.83, "LS-D": 68.97, "SHUF-D": 66.76}
  - AUROC KDL-G-D - SHUF-D: +4.00 [0.42, 7.59] (inconclusive, n=4)
  - AUROC KDL-G-D - LS-D: +1.80 [-0.48, 4.07] (inconclusive, n=4)
  - AUROC KD-D - E0-D: +4.45 [1.71, 7.18] (beneficial, n=4)
  - AUROC SHUF-D - E0-D: +0.19 [-4.30, 4.67] (inconclusive, n=4)
  - AUROC LS-D - E0-D: +2.39 [0.52, 4.27] (inconclusive, n=4)
  - AUROC KDL-G-D - E0-D: +4.19 [1.56, 6.82] (beneficial, n=4)
  - tpr@0.01 KDL-G-D - SHUF-D: +8.29 [3.22, 13.37] (n=4)
  - tpr@0.01 KDL-G-D - LS-D: +6.89 [0.66, 13.12] (n=4)
  - tpr@0.01 KD-D - E0-D: -0.79 [-5.08, 3.49] (n=4)
  - tpr@0.01 SHUF-D - E0-D: -3.41 [-6.46, -0.37] (n=4)
  - tpr@0.01 LS-D - E0-D: -2.01 [-5.22, 1.20] (n=4)
  - tpr@0.01 KDL-G-D - E0-D: +4.88 [-0.40, 10.15] (n=4)
  - tpr@0.05 KDL-G-D - SHUF-D: +9.27 [6.20, 12.34] (n=4)
  - tpr@0.05 KDL-G-D - LS-D: +4.21 [-8.71, 17.12] (n=4)
  - tpr@0.05 KD-D - E0-D: +3.72 [-0.60, 8.04] (n=4)
  - tpr@0.05 SHUF-D - E0-D: -1.83 [-7.62, 3.96] (n=4)
  - tpr@0.05 LS-D - E0-D: +3.23 [-6.11, 12.58] (n=4)
  - tpr@0.05 KDL-G-D - E0-D: +7.44 [-0.11, 14.98] (n=4)
