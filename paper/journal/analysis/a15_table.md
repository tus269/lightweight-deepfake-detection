# Addendum 15 (post hoc, exploratory): supplementary table

Intervals are 90% and not adjusted for multiplicity. DF26 rows are not transfer claims (every subset fails the confound audit).

## Q1. DF26 backbone contrasts under the nine bit-rate specifications

| Contrast | raw | resid_reals_prob | resid_reals_logit | resid_pool_prob | resid_pool_logit | caliper_025 | caliper_050 | stratified_q5 | ipw | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| EffB0 - E0 | +7.01 [+1.71, +12.30] | -4.34 [-12.28, +3.61] | +3.00 [-0.98, +6.98] | -0.25 [-1.64, +1.14] | +0.90 [-0.71, +2.51] | +6.86 [+0.12, +13.59] | +6.23 [-0.51, +12.97] | +5.08 [-1.99, +12.15] | +4.00 [-0.29, +8.29] | sign-unstable |
| MNV3 - E0 | +10.58 [+4.84, +16.31] | -7.32 [-14.24, -0.40] | +3.26 [-0.80, +7.33] | -0.84 [-2.36, +0.68] | +1.56 [-0.11, +3.22] | +7.46 [+1.36, +13.56] | +7.54 [+1.23, +13.85] | +6.99 [-0.12, +14.09] | +7.65 [+3.92, +11.37] | sign-unstable |
| EffB0-KD - EffB0 | -1.21 [-3.19, +0.78] | -1.27 [-5.25, +2.71] | +0.37 [-3.22, +3.95] | -0.30 [-1.68, +1.09] | +1.32 [+0.06, +2.58] | -1.02 [-5.54, +3.50] | -1.23 [-5.43, +2.98] | -1.55 [-4.98, +1.88] | -1.15 [-4.31, +2.01] | sign-unstable |
| MNV3-KD - MNV3 | -1.68 [-3.93, +0.57] | -0.21 [-4.45, +4.03] | -1.45 [-3.69, +0.78] | -0.64 [-1.84, +0.56] | +0.44 [-0.91, +1.79] | -1.80 [-3.44, -0.16] | -2.13 [-4.24, -0.01] | -1.48 [-3.80, +0.85] | -2.06 [-3.43, -0.69] | sign-unstable |

## Q3. Seed-only and two-level (seeds and test videos) intervals

| Cohort | Contrast | Seed-only t | Two-level bootstrap | Reading |
|---|---|---|---|---|
| 3-OOD | KD - E0 (S1) | +3.41 [+2.46, +4.37] | [+2.44, +4.46] | unchanged |
| 3-OOD | KD - E0 (S6) | +0.79 [-0.94, +2.53] | [-0.62, +2.05] | unchanged |
| DFD | KD - E0 (S1) | +0.68 [-0.28, +1.65] | [-0.17, +1.57] | unchanged |
| DFD | KD - E0 (S6) | -1.09 [-2.74, +0.56] | [-2.19, +0.10] | unchanged |
| DFD | EffB0 - E0 | +0.81 [-1.18, +2.81] | [-0.74, +2.16] | unchanged |
| DFD | MNV3 - E0 | +0.49 [-0.98, +1.95] | [-0.66, +1.78] | unchanged |
| WildDF | KD - E0 (S1) | +2.85 [-0.60, +6.31] | [+0.56, +5.36] | changed |
| WildDF | KD - E0 (S6) | -0.85 [-4.74, +3.05] | [-3.43, +1.87] | unchanged |
| WildDF | EffB0 - E0 | +7.21 [+5.07, +9.35] | [+5.04, +9.49] | unchanged |
| WildDF | MNV3 - E0 | +6.57 [+2.68, +10.47] | [+3.61, +9.83] | unchanged |
| UADFV | KD - E0 (S1) | +0.39 [-3.22, +3.99] | [-2.82, +3.58] | unchanged |
| UADFV | EffB0 - E0 | -2.49 [-6.73, +1.75] | [-7.33, +1.86] | unchanged |
| DF26 | KD - E0 (S1) | -7.53 [-11.45, -3.61] | [-10.62, -4.95] | unchanged |
| DF26 | KD - E0 (S6) | -3.81 [-5.13, -2.50] | [-5.29, -2.34] | unchanged |
| DF26 | EffB0 - E0 | +7.01 [+1.71, +12.30] | [+3.44, +10.80] | unchanged |
| DF26 | MNV3 - E0 | +10.58 [+4.84, +16.31] | [+6.66, +14.68] | unchanged |

## Q5. Minimum detectable effect (k sessions of 4 seeds per arm)

| σ arm×session | k=3 | k=5 | k=8 | k=10 | k for 1.74 |
|---|---|---|---|---|---|
| 0.00 | 1.24 | 0.74 | 0.53 | 0.46 | 3 |
| 0.25 | 1.48 | 0.88 | 0.63 | 0.55 | 3 |
| 0.50 | 2.04 | 1.22 | 0.88 | 0.76 | 4 |
| 0.73 | 2.67 | 1.60 | 1.15 | 1.00 | 5 |
| 1.00 | 3.48 | 2.08 | 1.49 | 1.30 | 7 |
| 1.12 | 3.84 | 2.30 | 1.65 | 1.44 | 8 |
