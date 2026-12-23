---
title: "Addendum 15 — scoring-only re-analyses for the external review of 2026-12-14: DF26 backbone adjustment, per-generator teacher agreement, test-video sampling, baseline offset, and detectable effect (exploratory)"
type: plan-addendum
created: 2026-12-18
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 15: five scoring-only re-analyses

**Why.** The external review of 2026-12-14 and the two internal review passes of the same day raised five questions that stored predictions can answer without training:

- **Q1.** On DF26, registered KD and BAKD were tested under eight bit-rate adjustments, but the backbone contrasts (EfficientNet-B0, MobileNetV3-Large) were reported raw only. Do they survive the same adjustments?
- **Q2.** On DF26, does KD move the student towards the teacher, generator by generator, and does it do so where the teacher beats the baseline?
- **Q3.** All reported intervals resample seeds (and sessions) only. How wide are they once the sampling of test videos is included, above all on the 98-video UADFV set and on DF26, whose generator subsets share their real videos?
- **Q4.** The S1 baseline sits below the later baselines. Every cross-session contrast against the S1 baseline, including the backbone contrasts, carries that offset. What remains of the backbone contrasts on DFD and WildDeepfake once the offset is removed?
- **Q5.** The minimum detectable effect of Addendum 13 used the point estimate of the arm-by-session SD (0.73). How does it change across that SD's interval (0 to 1.12)?

**Status of the evidence.** Exploratory and post hoc. The scores, the paper's results and Addenda 1–14 are known. H1–H5 and their verdicts are final and are not touched. No model is trained or rescored. This file is committed and hashed before any of the five analyses reads a score file; later changes are logged as deviations.

## Data (read only)

| Use | Files |
|---|---|
| 3-OOD, S1 and S6 | `a7_eval/{CelebDFv2,DFDC,DFDCP}.csv.gz` (frame scores; as in Addendum 13) |
| DFD, WildDeepfake: S1 and S2 | `work/BAKD_addendum/heldout/{DFD,WildDF}.csv.gz` (paper and Addendum 1 columns) |
| DFD, WildDeepfake: S5 | `work/BAKD_addendum6/heldout/{DFD,WildDF}.csv.gz` (MobileNetV3-Large ± KD) |
| DFD, WildDeepfake: S6, S7 | `work/BAKD_addendum7/heldout/`, `work/BAKD_addendum8/heldout/` |
| UADFV | `work/BAKD_addendum3/UADFV.csv.gz` |
| DF26 | `work/BAKD_addendum11/df26_scores/g*.csv.gz` and `work/BAKD_addendum11/results/df26_lock.json` |

- Video score: mean frame probability over the stored frames, as registered. Best-validation checkpoints only.
- Pre-flight: every file must exist, and the video AUROC of every checkpoint recomputed from it must match the value already reported (paper tables, `addendum11_results.json`, `fresh_results.json`, the addendum result files) within 0.01 points. Otherwise the analysis that needs the file stops and is reported as not run.
- The DF26 licence holds: scores stay on the project Drive; only statistics are released.
- Code: `output/paper/journal/analysis/a15_rescoring.py`, CPU only, written after this file is committed. It reuses the loaders and the bit-rate adjustment code of `q1_reanalysis.py` and `df26_strat_ipw.py` unchanged. Outputs: `output/paper/journal/analysis/a15_results.json` and a supplementary table.

## Q1. DF26 bit-rate adjustment of the backbone contrasts

- Contrasts (seed-paired, 90% t-intervals, four seeds): EffB0 − E0, MNV3 − E0, EffB0-KD − EffB0, MNV3-KD − MNV3. The first two pair an S2 or S5 run with the S1 baseline of the same seed, as in the paper; they are cross-session.
- Specifications: raw macro AUROC and the same eight adjustments used for KD and BAKD (real-fit and pooled-fit OLS residualization on the probability and logit scales; caliper matching at 0.25 and 0.50 SD; bit-rate quintile stratification; inverse-propensity weighting), each within the ten generator subsets and then averaged.
- Reading: a contrast is called robust to bit rate if all nine estimates have the same sign and every 90% interval excludes zero on that side; sign-unstable if the sign changes across specifications; otherwise mixed. Because every DF26 subset fails the confound audit, no reading is a transfer claim.

## Q2. Per-generator teacher–student agreement on DF26

- Per generator g (ten subsets): the teacher gain T_g = AUROC(GenD) − mean AUROC(E0, eight seeds), and the KD change K_g = mean over eight seeds of AUROC(KD) − AUROC(E0), with seeds paired.
- Agreement: for each checkpoint, the Spearman correlation between its video logits and GenD's video logits within subset g. Report the change A_g = mean agreement of KD − mean agreement of E0 (eight seeds, paired).
- Statistics: Spearman correlation of K_g with T_g and of A_g with T_g over the ten generators, with a bootstrap over generators (2,000 draws, seed 1515). Ten subsets share their real videos, so these correlations are descriptive.
- Reading: if A_g > 0 in most subsets, KD moved the student towards the teacher on DF26; if K_g is negative where T_g is positive, distilling a teacher that beats the baseline still cost AUROC there. No margin rule.
- The same for Forensics Adapter, with KDL-FA − E0-S over the four S9 seeds.

## Q3. Intervals that include test-video sampling

- Two-level bootstrap (2,000 draws, seed 1515): in each draw, resample the seed pairs with replacement, then resample videos within class (real and fake separately), recompute every video AUROC, and form the seed-paired contrast. On DF26, real videos are resampled once per draw and shared by all ten subsets, and fakes are resampled within each generator. 90% percentile intervals.
- Contrasts: KD − E0 in S1 on 3-OOD, DFD, WildDeepfake, UADFV and DF26 (macro); KD − E0 in S6 on 3-OOD, DFD, WildDeepfake and DF26 (S6 was not scored on UADFV); EffB0 − E0 on DFD, WildDeepfake, UADFV and DF26; MNV3 − E0 on DFD, WildDeepfake and DF26 (MobileNetV3-Large was not scored on UADFV).
- Report each interval beside the seed-only t-interval already published.
- Reading: descriptive. A published reading (beneficial, harmful, inconclusive under the ±1.5 rule, or excludes zero) is reported as unchanged if the two-level interval leads to the same reading, and as changed otherwise. The published reading itself is not replaced.

## Q4. Backbone contrasts corrected for the S1 baseline offset

- Offset per cohort c in {DFD, WildDeepfake}: o_c = mean over seeds of E0-W(S7) − E0(S1), paired by seed (the S7 baseline of Addendum 8, same code and seeds as S1).
- Corrected contrast: (B − E0(S1)) − o_c for B in {EffB0, MNV3}, per seed, with a 90% t-interval over four seeds. A second version uses the mean E0(S6) − E0(S1) (unpaired, different seeds) as the offset.
- UADFV and DF26 have no S7 scores; for DF26 only the S6 version is reported, and for UADFV none.
- Reading: the paper's sentence that the backbone may matter more than KD on WildDeepfake stays if the corrected contrast is still at least twice the KD − E0 estimate on that cohort; it is weakened to "comparable" otherwise. The sentence keeps its "cross-session" label in either case.

## Q5. Detectable effect across the uncertainty of the arm-by-session SD

- The across-session formula of Addendum 13 Q4, with σ_ε = 0.76 and σ_arm×session in {0, 0.25, 0.50, 0.73, 1.00, 1.12}, for k = 3, 5, 8, 10 sessions of n = 4 seeds per arm, 80% power for a two-sided 90% interval excluding zero.
- Also report, for each σ_arm×session, the smallest k at which the minimum detectable effect falls to 1.74 points.
- Reading: descriptive.

## Multiplicity

Q1–Q5 add no contrast to the paper's eight-contrast Holm family. Their intervals are not multiplicity-adjusted, and the text says so.

## What will be reported

One supplementary section labelled post hoc, with the results whatever their direction, and at most two sentences in the main text of each version (Access, TMLR, IJCNN). The paper's sentences on DF26 backbones, on test-video sampling in Limitations, on the WildDeepfake backbone comparison, and on the minimum detectable effect are revised to match.

## What this addendum does not test

- Any new training, checkpoint or teacher (shuffled teacher and new sessions are Addenda 12 and 14).
- A DF26 bit-rate adjustment beyond the eight already used.
- Offsets for sessions S2, S4, S5 or S8 measured directly (none has a same-code baseline rerun).
- Per-generator analyses of DF40 (its subsets reuse the 178 Celeb-DF real videos and fail the size audit).
