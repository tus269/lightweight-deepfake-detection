# Addendum 12 — deterministic reruns, a teacher assistant and consistent-view distillation (exploratory)

Primary reading (KD-D - E0-D, 3-OOD, ±1.5 rule): **inconclusive**
Primary reading (KDL-TA-D - KDL-G-D, 3-OOD, ±1.5 rule): **inconclusive**
Primary reading (KD-CV-D - KD-D, 3-OOD, ±1.5 rule): **inconclusive**

| contrast (3-OOD AUROC, best-val) | Δ [90 % CI] |
|---|---|
| KD-D - E0-D | +1.31 [0.25, 2.37] (inconclusive, n=4) |
| KDL-TA-D - KDL-G-D | -1.91 [-3.64, -0.19] (inconclusive, n=4) |
| KD-CV-D - KD-D | +0.73 [-0.24, 1.70] (inconclusive, n=4) |
| KDL-G-D - E0-D | +2.40 [1.37, 3.43] (inconclusive, n=4) |
| KDL-TA-D - E0-D | +0.49 [-1.19, 2.16] (inconclusive, n=4) |
| KD-CV-D - E0-D | +2.04 [0.57, 3.51] (inconclusive, n=4) |

| arm | mean 3-OOD AUROC |
|---|---|
| E0 | 75.37 |
| E0-D | 76.70 |
| E0-DR | 76.99 |
| KD | 78.78 |
| KD-CV-D | 78.74 |
| KD-D | 78.01 |
| KDL-G-D | 79.09 |
| KDL-TA-D | 77.18 |

## Determinism (E0-DR against E0-D, seed 123, all development frames)

- best: 188146 frames, max |Δp| = 0, identical: True
- final: 188146 frames, max |Δp| = 0, identical: True

## Per development set (AUROC)

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| KD-D - E0-D | +0.00 [-0.10, 0.11] (equivalent, n=4) | +2.05 [-1.78, 5.87] (inconclusive, n=4) | +0.75 [-0.38, 1.89] (inconclusive, n=4) | +1.14 [-2.29, 4.56] (inconclusive, n=4) |
| KDL-TA-D - KDL-G-D | +0.23 [-0.20, 0.66] (equivalent, n=4) | -1.74 [-3.02, -0.46] (inconclusive, n=4) | -1.67 [-2.84, -0.50] (inconclusive, n=4) | -2.33 [-6.93, 2.27] (inconclusive, n=4) |
| KD-CV-D - KD-D | +0.06 [-0.06, 0.18] (equivalent, n=4) | +2.11 [0.61, 3.62] (inconclusive, n=4) | +0.43 [-1.00, 1.86] (inconclusive, n=4) | -0.35 [-3.82, 3.12] (inconclusive, n=4) |
| KDL-G-D - E0-D | -0.19 [-0.53, 0.16] (equivalent, n=4) | +3.49 [-0.19, 7.17] (inconclusive, n=4) | +1.33 [0.13, 2.54] (inconclusive, n=4) | +2.37 [1.06, 3.68] (inconclusive, n=4) |
| KDL-TA-D - E0-D | +0.04 [-0.18, 0.27] (equivalent, n=4) | +1.75 [-2.54, 6.05] (inconclusive, n=4) | -0.33 [-1.79, 1.13] (inconclusive, n=4) | +0.04 [-3.87, 3.96] (inconclusive, n=4) |
| KD-CV-D - E0-D | +0.07 [-0.04, 0.17] (equivalent, n=4) | +4.16 [1.63, 6.68] (beneficial, n=4) | +1.18 [-0.02, 2.38] (inconclusive, n=4) | +0.78 [-2.03, 3.59] (inconclusive, n=4) |

## Session drift (3-OOD; this session minus the paper S1 runs of the same seeds)

- E0-D - E0: +1.33 [0.72, 1.93] (inconclusive, n=4)
- KD-D - KD: -0.77 [-1.28, -0.26] (equivalent, n=4)

## Final epoch (3-OOD AUROC)

- KD-D - E0-D: +1.52 [0.62, 2.41] (inconclusive, n=4)
- KDL-TA-D - KDL-G-D: -1.26 [-3.18, 0.66] (inconclusive, n=4)
- KD-CV-D - KD-D: +0.61 [-0.38, 1.60] (inconclusive, n=4)
- KDL-G-D - E0-D: +2.42 [1.82, 3.01] (beneficial, n=4)
- KDL-TA-D - E0-D: +1.16 [-0.40, 2.71] (inconclusive, n=4)
- KD-CV-D - E0-D: +2.13 [1.42, 2.84] (inconclusive, n=4)

## TPR at low FPR, development sets (oracle thresholds on the test reals)

| contrast | rule | tpr@0.01 | tpr@0.05 |
|---|---|---|---|
| KD-D - E0-D | per_set | +2.42 [-0.15, 5.00] (n=4) | +2.56 [-1.06, 6.19] (n=4) |
| KD-D - E0-D | pooled | +2.53 [1.86, 3.20] (n=4) | +2.85 [0.66, 5.03] (n=4) |
| KDL-TA-D - KDL-G-D | per_set | -1.62 [-4.27, 1.04] (n=4) | -3.18 [-10.11, 3.75] (n=4) |
| KDL-TA-D - KDL-G-D | pooled | -2.97 [-4.90, -1.05] (n=4) | -4.56 [-7.17, -1.95] (n=4) |
| KD-CV-D - KD-D | per_set | +0.93 [0.41, 1.45] (n=4) | +2.99 [-0.59, 6.57] (n=4) |
| KD-CV-D - KD-D | pooled | +0.62 [-1.91, 3.14] (n=4) | +1.42 [-2.47, 5.31] (n=4) |
| KDL-G-D - E0-D | per_set | +4.54 [1.32, 7.77] (n=4) | +8.46 [5.09, 11.83] (n=4) |
| KDL-G-D - E0-D | pooled | +2.51 [0.17, 4.84] (n=4) | +5.03 [1.80, 8.27] (n=4) |
| KDL-TA-D - E0-D | per_set | +2.93 [1.97, 3.89] (n=4) | +5.28 [0.74, 9.82] (n=4) |
| KDL-TA-D - E0-D | pooled | -0.47 [-4.13, 3.19] (n=4) | +0.48 [-4.82, 5.77] (n=4) |
| KD-CV-D - E0-D | per_set | +3.35 [0.27, 6.44] (n=4) | +5.55 [-0.40, 11.51] (n=4) |
| KD-CV-D - E0-D | pooled | +3.15 [0.23, 6.07] (n=4) | +4.27 [1.72, 6.81] (n=4) |

## Held-out cohorts (AUROC; DF40 flagged by the file-size audit)

- **DFD** means {"E0": 88.78, "KD": 88.58, "E0-D": 88.56, "E0-DR": 87.69, "KD-CV-D": 89.88, "KD-D": 87.86, "KDL-G-D": 88.85, "KDL-TA-D": 88.59}
  - KD-D - E0-D: -0.71 [-2.34, 0.93] (inconclusive, n=4)
  - KDL-TA-D - KDL-G-D: -0.27 [-1.60, 1.07] (inconclusive, n=4)
  - KD-CV-D - KD-D: +2.03 [0.75, 3.30] (inconclusive, n=4)
  - KDL-G-D - E0-D: +0.29 [-0.40, 0.98] (equivalent, n=4)
  - KDL-TA-D - E0-D: +0.02 [-0.85, 0.90] (equivalent, n=4)
  - KD-CV-D - E0-D: +1.32 [0.49, 2.15] (inconclusive, n=4)
- **WildDF** means {"E0": 68.72, "KD": 69.73, "E0-D": 66.57, "E0-DR": 63.83, "KD-CV-D": 70.83, "KD-D": 71.02, "KDL-G-D": 70.76, "KDL-TA-D": 70.2}
  - KD-D - E0-D: +4.45 [1.71, 7.18] (beneficial, n=4)
  - KDL-TA-D - KDL-G-D: -0.57 [-2.70, 1.56] (inconclusive, n=4)
  - KD-CV-D - KD-D: -0.19 [-3.69, 3.31] (inconclusive, n=4)
  - KDL-G-D - E0-D: +4.19 [1.56, 6.82] (beneficial, n=4)
  - KDL-TA-D - E0-D: +3.62 [0.94, 6.30] (inconclusive, n=4)
  - KD-CV-D - E0-D: +4.26 [-0.47, 8.98] (inconclusive, n=4)
- **DF40** means {"E0": 60.69, "KD": 67.95, "E0-D": 61.33, "E0-DR": 61.83, "KD-CV-D": 67.38, "KD-D": 66.21, "KDL-G-D": 66.49, "KDL-TA-D": 63.7}
  - KD-D - E0-D: +4.88 [0.82, 8.94] (inconclusive, n=4)
  - KDL-TA-D - KDL-G-D: -2.78 [-4.47, -1.09] (inconclusive, n=4)
  - KD-CV-D - KD-D: +1.17 [-3.56, 5.91] (inconclusive, n=4)
  - KDL-G-D - E0-D: +5.16 [1.23, 9.09] (inconclusive, n=4)
  - KDL-TA-D - E0-D: +2.38 [-0.93, 5.68] (inconclusive, n=4)
  - KD-CV-D - E0-D: +6.05 [3.30, 8.80] (beneficial, n=4)

## TPR at low FPR on the independent cohorts (threshold on each cohort's reals)

- **DFD** (363 real, 3066 fake videos)
  - tpr@0.01: KD - E0 (S1) -3.53 [-6.96, -0.10] (n=4); BAKD - E0 (S1) -2.14 [-5.72, 1.43] (n=4); KD - E0 (S6) -10.02 [-17.64, -2.41] (n=4); BAKD - E0 (S6) -7.71 [-18.58, 3.16] (n=4); KD-logit - E0 (S2 vs S1) +5.18 [-1.17, 11.53] (n=4); KD-nogate - E0 (S2 vs S1) -3.56 [-8.72, 1.59] (n=4); EffB0 - E0 (S2 vs S1) +7.97 [3.23, 12.70] (n=4); EffB0-KD - E0 (S2 vs S1) -0.11 [-6.97, 6.75] (n=4); KD-D - E0-D -3.11 [-9.32, 3.10] (n=4); KDL-TA-D - KDL-G-D +2.24 [-7.28, 11.76] (n=4); KD-CV-D - KD-D +7.96 [-2.58, 18.50] (n=4); KDL-G-D - E0-D +2.99 [-4.06, 10.04] (n=4); KDL-TA-D - E0-D +5.23 [-1.90, 12.37] (n=4); KD-CV-D - E0-D +4.85 [-1.03, 10.74] (n=4)
  - tpr@0.05: KD - E0 (S1) -0.11 [-5.16, 4.93] (n=4); BAKD - E0 (S1) -0.34 [-8.76, 8.08] (n=4); KD - E0 (S6) -7.54 [-16.23, 1.14] (n=4); BAKD - E0 (S6) -9.13 [-20.15, 1.88] (n=4); KD-logit - E0 (S2 vs S1) +1.89 [-4.56, 8.35] (n=4); KD-nogate - E0 (S2 vs S1) +1.52 [-6.60, 9.65] (n=4); EffB0 - E0 (S2 vs S1) +1.83 [-2.24, 5.91] (n=4); EffB0-KD - E0 (S2 vs S1) +6.62 [-2.12, 15.36] (n=4); KD-D - E0-D -4.44 [-11.31, 2.44] (n=4); KDL-TA-D - KDL-G-D -0.96 [-8.45, 6.53] (n=4); KD-CV-D - KD-D +6.50 [2.76, 10.24] (n=4); KDL-G-D - E0-D +2.70 [-2.61, 8.01] (n=4); KDL-TA-D - E0-D +1.74 [-5.55, 9.02] (n=4); KD-CV-D - E0-D +2.06 [-1.33, 5.46] (n=4)
- **WildDF** (396 real, 410 fake videos)
  - tpr@0.01: KD - E0 (S1) +4.45 [-1.82, 10.72] (n=4); BAKD - E0 (S1) +2.56 [-2.60, 7.72] (n=4); KD - E0 (S6) +0.49 [-0.59, 1.56] (n=4); BAKD - E0 (S6) +2.99 [-3.22, 9.20] (n=4); KD-logit - E0 (S2 vs S1) +6.28 [-1.03, 13.59] (n=4); KD-nogate - E0 (S2 vs S1) +7.93 [3.25, 12.60] (n=4); EffB0 - E0 (S2 vs S1) +6.46 [4.21, 8.72] (n=4); EffB0-KD - E0 (S2 vs S1) +14.02 [10.61, 17.44] (n=4); KD-D - E0-D -0.79 [-5.08, 3.49] (n=4); KDL-TA-D - KDL-G-D -3.72 [-7.59, 0.15] (n=4); KD-CV-D - KD-D +6.71 [1.83, 11.58] (n=4); KDL-G-D - E0-D +4.88 [-0.40, 10.15] (n=4); KDL-TA-D - E0-D +1.16 [-2.41, 4.73] (n=4); KD-CV-D - E0-D +5.91 [-0.54, 12.37] (n=4)
  - tpr@0.05: KD - E0 (S1) +4.21 [-2.25, 10.67] (n=4); BAKD - E0 (S1) +6.46 [1.84, 11.09] (n=4); KD - E0 (S6) -3.41 [-7.82, 0.99] (n=4); BAKD - E0 (S6) +0.43 [-5.61, 6.46] (n=4); KD-logit - E0 (S2 vs S1) +7.26 [2.56, 11.95] (n=4); KD-nogate - E0 (S2 vs S1) +10.30 [3.13, 17.48] (n=4); EffB0 - E0 (S2 vs S1) +13.48 [8.03, 18.92] (n=4); EffB0-KD - E0 (S2 vs S1) +18.23 [15.69, 20.77] (n=4); KD-D - E0-D +3.72 [-0.60, 8.04] (n=4); KDL-TA-D - KDL-G-D -3.54 [-9.40, 2.33] (n=4); KD-CV-D - KD-D +5.06 [-1.75, 11.87] (n=4); KDL-G-D - E0-D +7.44 [-0.11, 14.98] (n=4); KDL-TA-D - E0-D +3.90 [-1.47, 9.27] (n=4); KD-CV-D - E0-D +8.78 [-1.76, 19.33] (n=4)
