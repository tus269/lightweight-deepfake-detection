---
title: "Addendum 13 — scoring-only analyses of existing S1 and S6 scores: target calibration, seed ensembles, video aggregation, and detectable effect size (exploratory)"
type: plan-addendum
created: 2026-12-13
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
---

# Addendum 13: four scoring-only analyses

**Why.** Four questions remain after Addenda 1–12 that existing scores can answer without training:

- **Q1.** At thresholds set on FF++ validation, 19–42% of real 3-OOD videos are labelled fake, and deferring uncertain videos does not fix this. How many real videos from the target set are needed to set a usable threshold?
- **Q2.** Is the KD gain larger than what averaging the scores of several baseline seeds gives? This bears on the label-smoothing account in the Discussion.
- **Q3.** Does the KD gain depend on how frame scores are combined into a video score?
- **Q4.** Which effect sizes can the current design detect, within one session and across sessions?

**Status of the evidence.** Exploratory and post hoc. The scores, the paper's results and Addenda 1–12 are known. H1–H5 and their verdicts are final. No model is trained or rescored; the analyses read the frozen frame-level score files `a7_eval/{CelebDFv2,DFDC,DFDCP}.csv.gz` (checked to reproduce the paper's 3-OOD AUROCs within 0.001 points). This file is hashed before any of the four analyses is run.

## Data

- Sets: CelebDFv2, DFDC, DFDCP (the three development sets, "3-OOD").
- Video score: mean frame probability over the stored frames of each video, as registered, unless Q3 says otherwise.
- Sessions and seeds: S1 seeds 123, 456, 789, 2026 (`<arm>#s<seed>@best`); S6 seeds 101, 202, 303, 404 for E0 and KD.

## Q1. Target calibration with k real videos

- Arms: E0, KD, EffB0, EffB0-KD (S1 seeds).
- For each set, seed and k in {10, 20, 50, 100}: draw k real videos at random (R = 500 draws, seed 13), set the threshold at the empirical 95th percentile of their scores (target FPR 5%), and measure FPR on the remaining real videos and TPR on all fake videos.
- Comparators: threshold 0.5, and the oracle threshold at FPR 5% computed on all real videos of the set.
- Report: mean over draws, seeds and sets of FPR and TPR, and the 5th–95th percentile of FPR across draws.
- Reading: no hypothesis test. A k is called sufficient if the mean FPR is within 2 points of 5% and its 95th percentile is at most 10%.

## Q2. Seed ensembles

- Arms: E0 and KD in S1 and in S6; also EffB0 and LS in S1 (context).
- Ensemble score: mean of the video scores of the four seeds of one arm in one session.
- Report: 3-OOD AUROC of each ensemble, the mean single-seed 3-OOD AUROC, and the gain from ensembling.
- Primary contrast: KD single-seed mean minus E0 four-seed ensemble, per session. Secondary: KD ensemble minus E0 ensemble.
- Reading: descriptive only (one ensemble per arm and session, so no interval). If the E0 ensemble reaches the KD single-seed mean in both sessions, the KD gain is no larger than seed averaging gives; if it stays more than 1.5 points below in both, it is larger; otherwise mixed.

## Q3. Video aggregation rule

- Rules: mean probability (registered), median probability, mean logit, mean of the top quarter of frame probabilities, maximum probability.
- Contrast: KD − E0 on 3-OOD, seed-paired, S1 and S6 separately, 90% t-interval over four seeds, as in the registered analysis.
- Reading: the registered contrast is called robust to aggregation if every rule keeps the same sign and its point estimate within 1.5 points of the mean-probability estimate.

## Q4. Minimum detectable effect

- Within one session: SD of the seed-paired KD − E0 difference on 3-OOD, pooled over S1, S6 and S7 (12 pairs, variance pooled within session). MDE for n = 4 and 8 seeds at 80% power for a two-sided 90% t-interval excluding zero: (t_{0.95,n−1} + t_{0.80,n−1}) × SD / √n.
- Across sessions: with the crossed-model components (σ_arm×session = 0.73, σ_ε = 0.76; Supplementary Table S15), SE(β) ≈ √(2σ²_arm×session / k + 2σ²_ε / (k n)) for k sessions of n seeds per arm; MDE = (t_{0.95,k−1} + t_{0.80,k−1}) × SE for k = 3, 5, 8, 10 and n = 4.
- Also report the number of sessions needed for the MDE to fall to 1.74 points (the current crossed estimate).
- Reading: descriptive.

## What will be reported

All four analyses go to one supplementary section labelled post hoc, with at most one short paragraph in the main text. A result is reported whatever its direction.
