# Addendum 17, part A: training order (exploratory)

- Primary E0-O - E0-N (ood3): **includes zero**

| contrast (AUROC, best-val) | Δ [90 % CI] |
|---|---|
| E0-O - E0-N (ood3) | +0.08 [-1.24, 1.39] (excl. 0: False, n=4) |
| E0-O - E0-N (ood2) | +0.34 [-0.22, 0.89] (excl. 0: False, n=4) |
| KD-O - E0-O (ood3) | +1.93 [0.76, 3.09] (inconclusive, excl. 0: True, n=4) |
| KD-O - E0-O (ood2) | +1.38 [-0.34, 3.10] (inconclusive, excl. 0: False, n=4) |
| KD-O - KD-N (ood3) | +0.00 [-1.47, 1.47] (excl. 0: False, n=4) |
| E0-O - E0 (ood3) | +1.39 [0.78, 1.99] (excl. 0: True, n=4) |
| KD-O - KD (ood3) | -0.10 [-1.57, 1.37] (excl. 0: False, n=4) |

| arm | 2-OOD | 3-OOD |
|---|---|---|
| E0-O | 75.36 | 76.75 |
| KD-O | 76.74 | 78.68 |
| E0-N | 75.02 | 76.68 |
| KD-N | 76.42 | 78.68 |
| E0 | 74.35 | 75.37 |
| KD | 76.09 | 78.78 |

## Per development set

| contrast | FFpp_test | CelebDFv2 | DFDC | DFDCP |
|---|---|---|---|---|
| E0-O - E0-N | +0.03 [-0.33, 0.39] (excl. 0: False, n=4) | -0.45 [-3.91, 3.02] (excl. 0: False, n=4) | -0.21 [-1.12, 0.70] (excl. 0: False, n=4) | +0.88 [-0.28, 2.05] (excl. 0: False, n=4) |
| KD-O - E0-O | -0.18 [-0.37, 0.01] (equivalent, excl. 0: False, n=4) | +3.02 [1.41, 4.63] (inconclusive, excl. 0: True, n=4) | +1.37 [0.29, 2.45] (inconclusive, excl. 0: True, n=4) | +1.38 [-1.59, 4.36] (inconclusive, excl. 0: False, n=4) |
| KD-O - KD-N | -0.20 [-0.66, 0.27] (excl. 0: False, n=4) | -0.62 [-2.82, 1.57] (excl. 0: False, n=4) | +0.32 [-0.58, 1.22] (excl. 0: False, n=4) | +0.31 [-2.26, 2.88] (excl. 0: False, n=4) |
| E0-O - E0 | +0.09 [-0.22, 0.40] (excl. 0: False, n=4) | +2.15 [-1.15, 5.45] (excl. 0: False, n=4) | +1.04 [-0.32, 2.41] (excl. 0: False, n=4) | +0.97 [-3.44, 5.37] (excl. 0: False, n=4) |
| KD-O - KD | -0.19 [-0.44, 0.06] (excl. 0: False, n=4) | -1.60 [-4.27, 1.08] (excl. 0: False, n=4) | -0.00 [-1.61, 1.61] (excl. 0: False, n=4) | +1.30 [-0.15, 2.76] (excl. 0: False, n=4) |

## Final epoch

- E0-O - E0-N (ood3): +0.04 [-1.18, 1.26] (excl. 0: False, n=4)
- E0-O - E0-N (ood2): +0.48 [-0.56, 1.52] (excl. 0: False, n=4)
- KD-O - E0-O (ood3): +1.85 [0.91, 2.79] (inconclusive, excl. 0: True, n=4)
- KD-O - E0-O (ood2): +1.50 [-0.24, 3.25] (inconclusive, excl. 0: False, n=4)
- KD-O - KD-N (ood3): +0.14 [-1.17, 1.46] (excl. 0: False, n=4)
- E0-O - E0 (ood3): —
- KD-O - KD (ood3): —

## Independent cohorts

- **DFD** (363 real, 3066 fake videos); AUROC: E0-O 88.39 (87.16–89.12, n=4); KD-O 88.20 (87.16–88.86, n=4); E0-N 88.79 (87.39–90.41, n=4); KD-N 88.21 (87.57–88.70, n=4); E0 87.99 (86.90–88.67, n=4); KD 88.67 (88.23–89.04, n=4)
  - AUROC E0-O - E0-N: -0.40 [-2.16, 1.36] (excl. 0: False, n=4)
  - AUROC KD-O - E0-O: -0.18 [-1.71, 1.34] (inconclusive, excl. 0: False, n=4)
  - AUROC KD-O - KD-N: -0.00 [-0.34, 0.34] (excl. 0: False, n=4)
  - AUROC E0-O - E0: +0.40 [-1.13, 1.93] (excl. 0: False, n=4)
  - AUROC KD-O - KD: -0.47 [-1.72, 0.78] (excl. 0: False, n=4)
  - tpr@0.01: E0-O 32.71 (24.23–38.94, n=4); KD-O 30.85 (25.67–36.76, n=4); E0-N 33.65 (24.36–43.28, n=4); KD-N 38.43 (34.18–41.75, n=4); E0 33.19 (29.62–36.76, n=4); KD 29.66 (27.92–31.64, n=4)
  - tpr@0.01 E0-O - E0-N: -0.94 [-4.08, 2.20] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - E0-O: -1.86 [-6.42, 2.70] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - KD-N: -7.58 [-14.32, -0.83] (excl. 0: True, n=4)
  - tpr@0.01 E0-O - E0: -0.48 [-8.88, 7.92] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - KD: +1.19 [-6.21, 8.60] (excl. 0: False, n=4)
  - tpr@0.05: E0-O 52.51 (50.49–54.50, n=4); KD-O 47.57 (41.62–51.50, n=4); E0-N 53.75 (48.17–59.43, n=4); KD-N 53.25 (50.20–56.13, n=4); E0 52.11 (44.13–57.66, n=4); KD 52.00 (49.35–58.38, n=4)
  - tpr@0.05 E0-O - E0-N: -1.24 [-5.52, 3.04] (excl. 0: False, n=4)
  - tpr@0.05 KD-O - E0-O: -4.94 [-8.52, -1.37] (excl. 0: True, n=4)
  - tpr@0.05 KD-O - KD-N: -5.68 [-9.01, -2.35] (excl. 0: True, n=4)
  - tpr@0.05 E0-O - E0: +0.40 [-6.85, 7.65] (excl. 0: False, n=4)
  - tpr@0.05 KD-O - KD: -4.43 [-11.96, 3.10] (excl. 0: False, n=4)
- **WildDF** (396 real, 410 fake videos); AUROC: E0-O 69.82 (67.87–71.63, n=4); KD-O 70.53 (67.60–72.94, n=4); E0-N 70.51 (69.36–71.80, n=4); KD-N 71.98 (70.42–75.08, n=4); E0 67.25 (63.72–69.27, n=4); KD 70.11 (68.55–72.02, n=4)
  - AUROC E0-O - E0-N: -0.69 [-2.97, 1.59] (excl. 0: False, n=4)
  - AUROC KD-O - E0-O: +0.72 [-2.21, 3.64] (inconclusive, excl. 0: False, n=4)
  - AUROC KD-O - KD-N: -1.45 [-3.89, 0.99] (excl. 0: False, n=4)
  - AUROC E0-O - E0: +2.56 [0.21, 4.92] (excl. 0: True, n=4)
  - AUROC KD-O - KD: +0.43 [-3.53, 4.38] (excl. 0: False, n=4)
  - tpr@0.01: E0-O 7.01 (4.63–9.27, n=4); KD-O 7.62 (5.12–10.24, n=4); E0-N 6.10 (2.44–10.98, n=4); KD-N 8.60 (4.63–14.15, n=4); E0 4.76 (1.71–7.32, n=4); KD 9.21 (4.88–13.66, n=4)
  - tpr@0.01 E0-O - E0-N: +0.91 [-4.86, 6.69] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - E0-O: +0.61 [-2.85, 4.07] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - KD-N: -0.98 [-3.41, 1.46] (excl. 0: False, n=4)
  - tpr@0.01 E0-O - E0: +2.26 [-1.99, 6.50] (excl. 0: False, n=4)
  - tpr@0.01 KD-O - KD: -1.59 [-7.10, 3.93] (excl. 0: False, n=4)
  - tpr@0.05: E0-O 16.77 (12.68–21.71, n=4); KD-O 16.89 (11.46–22.20, n=4); E0-N 15.55 (10.73–21.46, n=4); KD-N 19.94 (14.15–27.56, n=4); E0 13.17 (10.49–14.88, n=4); KD 17.38 (10.24–23.90, n=4)
  - tpr@0.05 E0-O - E0-N: +1.22 [-6.97, 9.41] (excl. 0: False, n=4)
  - tpr@0.05 KD-O - E0-O: +0.12 [-6.52, 6.77] (excl. 0: False, n=4)
  - tpr@0.05 KD-O - KD-N: -3.05 [-7.53, 1.43] (excl. 0: False, n=4)
  - tpr@0.05 E0-O - E0: +3.60 [-2.94, 10.13] (excl. 0: False, n=4)
  - tpr@0.05 KD-O - KD: -0.49 [-9.88, 8.90] (excl. 0: False, n=4)
