# Addendum 16 (exploratory)

- Primary KDL-FF - E0-D (ood3): **equivalent**
- Primary KDL-FF - E0-D (ood2): **inconclusive**
- Reading: **not separable**: leakage through teacher selection and a too-weak teacher cannot be separated (FF-T 3-OOD AUROC is at or below the E0-D mean)

| contrast (AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KDL-FF - E0-D (ood3) | +0.66 [-0.08, 1.40] (equivalent, n=4) |
| KDL-FF - E0-D (ood2) | +1.05 [-0.68, 2.78] (inconclusive, n=4) |
| KDL-FF - KDL-G-D (ood3) | -1.74 [-3.19, -0.29] (inconclusive, n=4) |
| KDL-FF - KDL-G-D (ood2) | -0.80 [-2.73, 1.12] (inconclusive, n=4) |
| KDL-FF - SHUF-FF (ood3) | -0.56 [-2.66, 1.54] (inconclusive, n=4) |
| KDL-FF - SHUF-FF (ood2) | +0.49 [-2.40, 3.39] (inconclusive, n=4) |
| SHUF-FF - E0-D (ood3) | +1.22 [-0.54, 2.98] (inconclusive, n=4) |
| SHUF-FF - E0-D (ood2) | +0.56 [-1.25, 2.36] (inconclusive, n=4) |
| KDL-G-D - E0-D (ood3) | +2.40 [1.37, 3.43] (inconclusive, n=4) |
| KDL-G-D - E0-D (ood2) | +1.85 [1.26, 2.44] (inconclusive, n=4) |

| arm | 2-OOD | 3-OOD |
|---|---|---|
| E0-DY | 75.13 | 77.57 |
| KDL-FF | 76.14 | 77.35 |
| SHUF-FF | 75.65 | 77.91 |
| E0-D | 75.09 | 76.7 |
| KDL-G-D | 76.94 | 79.09 |

## Teachers (video AUROC, description only)

| teacher | FFpp_test | CelebDFv2 | DFDC | DFDCP | DFD | WildDF | 2-OOD | 3-OOD |
|---|---|---|---|---|---|---|---|---|
| FFT_teacher | 91.31 | 77.02 | 74.63 | 75.27 | 86.50 | 76.10 | 74.95 | 75.64 |
| GenD_teacher | 97.50 | 95.34 | 86.79 | 90.96 | 96.74 | 89.19 | 88.87 | 91.03 |

## Determinism across notebooks (frame level, development sets)

- best: 188146 frames, max |Δp| = 0.997, identical: False
- final: 188146 frames, max |Δp| = 0.997, identical: False

## Per development set

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KDL-FF - E0-D | -0.60 [-1.04, -0.16] (equivalent, n=4) | -0.13 [-2.26, 2.00] (inconclusive, n=4) | +1.27 [-1.15, 3.69] (inconclusive, n=4) | +0.83 [-1.59, 3.25] (inconclusive, n=4) |
| KDL-FF - KDL-G-D | -0.41 [-0.78, -0.04] (equivalent, n=4) | -3.62 [-5.38, -1.86] (harmful, n=4) | -0.06 [-1.90, 1.78] (inconclusive, n=4) | -1.54 [-4.46, 1.38] (inconclusive, n=4) |
| KDL-FF - SHUF-FF | -0.41 [-0.70, -0.13] (equivalent, n=4) | -2.67 [-4.32, -1.02] (inconclusive, n=4) | +1.68 [-0.60, 3.97] (inconclusive, n=4) | -0.70 [-5.56, 4.17] (inconclusive, n=4) |
| SHUF-FF - E0-D | -0.18 [-0.56, 0.19] (equivalent, n=4) | +2.54 [-0.69, 5.77] (inconclusive, n=4) | -0.41 [-1.73, 0.91] (inconclusive, n=4) | +1.52 [-3.02, 6.06] (inconclusive, n=4) |
| KDL-G-D - E0-D | -0.19 [-0.53, 0.16] (equivalent, n=4) | +3.49 [-0.19, 7.17] (inconclusive, n=4) | +1.33 [0.13, 2.54] (inconclusive, n=4) | +2.37 [1.06, 3.68] (inconclusive, n=4) |

## Final epoch

- KDL-FF - E0-D (ood3): +1.00 [0.40, 1.60] (inconclusive, n=4)
- KDL-FF - E0-D (ood2): +1.47 [0.15, 2.80] (inconclusive, n=4)
- KDL-FF - KDL-G-D (ood3): -1.41 [-2.41, -0.42] (inconclusive, n=4)
- KDL-FF - KDL-G-D (ood2): -0.20 [-1.64, 1.25] (inconclusive, n=4)
- KDL-FF - SHUF-FF (ood3): -0.38 [-2.31, 1.54] (inconclusive, n=4)
- KDL-FF - SHUF-FF (ood2): +0.68 [-2.07, 3.43] (inconclusive, n=4)
- SHUF-FF - E0-D (ood3): +1.39 [-0.02, 2.80] (inconclusive, n=4)
- SHUF-FF - E0-D (ood2): +0.79 [-1.08, 2.66] (inconclusive, n=4)
- KDL-G-D - E0-D (ood3): +2.42 [1.82, 3.01] (beneficial, n=4)
- KDL-G-D - E0-D (ood2): +1.67 [0.94, 2.40] (inconclusive, n=4)

## Independent cohorts

- **DFD** (363 real, 3066 fake videos); mean AUROC {"E0-D": 88.56, "KDL-G-D": 88.85, "E0-DY": 89.17, "KDL-FF": 87.92, "SHUF-FF": 88.24}; teachers {"FFT_teacher": 86.5, "GenD_teacher": 96.74}
  - AUROC KDL-FF - E0-D: -0.64 [-2.98, 1.69] (inconclusive, n=4)
  - AUROC KDL-FF - KDL-G-D: -0.93 [-3.37, 1.50] (inconclusive, n=4)
  - AUROC KDL-FF - SHUF-FF: -0.32 [-2.98, 2.35] (inconclusive, n=4)
  - AUROC SHUF-FF - E0-D: -0.33 [-2.07, 1.42] (inconclusive, n=4)
  - AUROC KDL-G-D - E0-D: +0.29 [-0.40, 0.98] (equivalent, n=4)
  - tpr@0.01 KDL-FF - E0-D: +6.38 [2.69, 10.07] (n=4)
  - tpr@0.01 KDL-FF - KDL-G-D: +3.39 [-4.67, 11.45] (n=4)
  - tpr@0.01 KDL-FF - SHUF-FF: +7.84 [2.53, 13.14] (n=4)
  - tpr@0.01 SHUF-FF - E0-D: -1.45 [-6.00, 3.10] (n=4)
  - tpr@0.01 KDL-G-D - E0-D: +2.99 [-4.06, 10.04] (n=4)
  - tpr@0.05 KDL-FF - E0-D: +2.25 [-4.77, 9.27] (n=4)
  - tpr@0.05 KDL-FF - KDL-G-D: -0.45 [-9.49, 8.60] (n=4)
  - tpr@0.05 KDL-FF - SHUF-FF: +0.70 [-4.04, 5.44] (n=4)
  - tpr@0.05 SHUF-FF - E0-D: +1.55 [-1.12, 4.22] (n=4)
  - tpr@0.05 KDL-G-D - E0-D: +2.70 [-2.61, 8.01] (n=4)
- **WildDF** (396 real, 410 fake videos); mean AUROC {"E0-D": 66.57, "KDL-G-D": 70.76, "E0-DY": 67.29, "KDL-FF": 71.31, "SHUF-FF": 69.15}; teachers {"FFT_teacher": 76.1, "GenD_teacher": 89.19}
  - AUROC KDL-FF - E0-D: +4.73 [2.52, 6.94] (beneficial, n=4)
  - AUROC KDL-FF - KDL-G-D: +0.54 [-1.66, 2.74] (inconclusive, n=4)
  - AUROC KDL-FF - SHUF-FF: +2.16 [-1.83, 6.14] (inconclusive, n=4)
  - AUROC SHUF-FF - E0-D: +2.57 [-2.53, 7.68] (inconclusive, n=4)
  - AUROC KDL-G-D - E0-D: +4.19 [1.56, 6.82] (beneficial, n=4)
  - tpr@0.01 KDL-FF - E0-D: +5.85 [2.44, 9.27] (n=4)
  - tpr@0.01 KDL-FF - KDL-G-D: +0.98 [-4.83, 6.78] (n=4)
  - tpr@0.01 KDL-FF - SHUF-FF: +6.28 [2.05, 10.51] (n=4)
  - tpr@0.01 SHUF-FF - E0-D: -0.43 [-7.49, 6.63] (n=4)
  - tpr@0.01 KDL-G-D - E0-D: +4.88 [-0.40, 10.15] (n=4)
  - tpr@0.05 KDL-FF - E0-D: +7.87 [3.78, 11.95] (n=4)
  - tpr@0.05 KDL-FF - KDL-G-D: +0.43 [-8.13, 8.98] (n=4)
  - tpr@0.05 KDL-FF - SHUF-FF: +7.07 [0.19, 13.96] (n=4)
  - tpr@0.05 SHUF-FF - E0-D: +0.79 [-9.11, 10.69] (n=4)
  - tpr@0.05 KDL-G-D - E0-D: +7.44 [-0.11, 14.98] (n=4)
