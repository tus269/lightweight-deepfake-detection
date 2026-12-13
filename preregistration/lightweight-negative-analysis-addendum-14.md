---
title: "Addendum 14 — teacher-specific controls, one more training session, and a perturbation stress test (exploratory)"
type: plan-addendum
created: 2026-12-14
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
depends_on: input/ideas/lightweight-negative-analysis-addendum-12.md
---

# Addendum 14: controls, a fifth session, and robustness

**Why.** The positioning review of 2026-12-13 (two passes) raised four questions that Addendum 12 does not answer:

- **Q1.** Does logit distillation help because the teacher gives sample-specific information, or because any soft target
  of the right shape regularises the student? The paper's only evidence is a cross-arm comparison in session S2 with an
  interval that includes zero.
- **Q2.** Does the gain survive without Celeb-DF v2, the development set closest to the teacher's own validation data
  (Celeb-DF++)?
- **Q3.** With three sessions the design detects only effects of about 2.7 points (Addendum 13). How does the
  cross-session estimate change with more sessions?
- **Q4.** How do the students and the other backbones degrade under common image perturbations?

**Status of the evidence.** Exploratory and post hoc. The paper's results and Addenda 1–13 are known; Addendum 12 is
pre-specified but has not been run. H1–H5 and their verdicts are final. This file is hashed before any notebook of
this addendum is run, and committed before the results are read; later changes are logged as deviations.

**Order.** Addendum 12 runs first and in full. Part A below needs its outputs; parts B and C do not.

## Part A — controls in the deterministic session (notebook `MobileNetV4_addendum14_controls.ipynb`)

Same deterministic setting as Addendum 12 (deterministic cuDNN/cuBLAS kernels, mean pooling, fp16 autocast, Tesla T4
only, same code path). Seeds 123, 456, 789 and 2026; paper recipe unchanged unless stated.

| Arm | Recipe | Seeds |
|---|---|---|
| SHUF-D | logit-only KD (as KDL-G-D in Addendum 12), with the cached GenD logits permuted among training frames of the same label and kind | all four |
| LS-D | label smoothing 0.1, no teacher (as arm LS of Addendum 1) | all four |
| E0-DX | E0 (no teacher), repeats E0-D of Addendum 12 on seed 123 | 123 |

**Shuffled teacher.** For each seed, a fixed permutation (generator seeded by the run seed) reassigns the cached GenD
logits among training frames that share label (real or fake) and kind (real, FF++ fake, SBI). The multiset of teacher
logits within each group is unchanged, so the gate passes exactly the same number of frames and the soft targets keep
their class-conditional distribution; only the link between a frame and its own teacher logit is removed. The
notebook checks both properties (same gate coverage; within-group multisets equal) and records the correlation
between shuffled and original logits.

**Determinism across notebooks.** E0-DX must give `best.pt` and `final.pt` with the same SHA-256 as Addendum 12's E0-D
on seed 123, and identical frame predictions. If it does, Part A is read as the same session as Addendum 12 and its
arms are paired by seed with E0-D, KD-D and KDL-G-D. If it does not, the pairing is reported as cross-notebook and the
contrasts below are read as descriptive only.

**Contrasts** (paired by seed over four seeds, 90% t-intervals, ±1.5 rule as in the paper; "excludes zero" reported
beside it):

1. **Primary Q1:** KDL-G-D − SHUF-D (does the teacher's sample-specific information help?).
2. **Primary Q1:** KDL-G-D − LS-D (does teacher distillation beat generic label smoothing in one session?).
3. **Primary Q2:** KD-D − E0-D on **2-OOD** (mean video AUROC on DFDC and DFDC Preview; Celeb-DF v2 excluded).
4. Secondary: contrasts 1–2 on 2-OOD and on 3-OOD; SHUF-D − E0-D and LS-D − E0-D on 2-OOD and 3-OOD; KDL-G-D − E0-D
   on 2-OOD; every contrast per development set and at the final checkpoint; AUROC contrasts on DFD and WildDeepfake;
   TPR at 1% and 5% FPR on DFD and WildDeepfake (threshold on each cohort's reals).

The primary metric of contrasts 1 and 2 is 2-OOD, for the reason given under Q2; the 3-OOD values are reported beside
them.

**Reading of Q1.** If contrast 1 is beneficial or excludes zero upward, the paper states that sample-specific teacher
information contributed. If it is equivalent or its interval includes zero while SHUF-D − E0-D has about the size of
KDL-G-D − E0-D, the paper states that the gain is explained by soft targets of the right shape, not by what the teacher
knows about each frame. Anything else is reported as inconclusive.

## Part B — one more standard session (notebook `MobileNetV4_addendum14_session.ipynb`)

The registered E0 and KD recipes, seeds 123, 456, 789 and 2026, with the paper's default (non-deterministic) kernels,
as in sessions S1, S6 and S7. Arms are named E0-N and KD-N. Runs are ordered seed first (E0-N then KD-N for each seed),
so that a session cut short leaves complete pairs.

**Contrasts.** KD-N − E0-N on 3-OOD (primary for this part) and on 2-OOD, per set, at the final checkpoint, and on DFD
and WildDeepfake (AUROC and TPR at 1% and 5% FPR).

**Crossed model.** The crossed REML model of the paper (Supplementary Table S15: arm, seed, session, arm × session) is
refit on full-KD runs with identical code over S1, S6, S7, the Addendum 12 session (E0-D, KD-D) and this session (five
sessions), with a 90% t-interval on two-sided df = sessions − 1. Reported beside the three-session estimate, with the
minimum detectable effect recomputed as in Addendum 13. No other change to the model.

## Part C — perturbation stress test (notebook `MobileNetV4_addendum14_stress.ipynb`, scoring only)

**Checkpoints** (best-validation, read only, four seeds each): E0 and KD (session S1, `work/BAKD_eval`), EfficientNet-B0
and EfficientNet-B0 + KD (S2, `work/BAKD_addendum`), MobileNetV3-Large and MobileNetV3-Large + KD (S5,
`work/BAKD_addendum6`). No training, no new weights.

**Frames.** Celeb-DF v2, DFDC and DFDC Preview; for each video, 8 of its 32 frozen frames at evenly spaced positions
(indices `round(linspace(0, n − 1, 8))` of the frames sorted by name). Each frame is decoded at 224 px as in the paper
(PIL bilinear), then perturbed, then normalised as in the paper.

**Perturbations** (applied to the 224 px crop; 12 conditions plus clean):

- JPEG re-compression, quality 90, 70, 50 (PIL);
- Gaussian blur, σ = 1, 2, 3 px (PIL);
- additive Gaussian noise, σ = 5, 10, 20 on the 0–255 scale, clipped; generator seeded per frame from its name;
- down- then up-sampling (bilinear), factor 1/2, 1/3, 1/4.

Video re-encoding (H.264) is not tested: the crops are stored as images, and encoding crop sequences would not
reproduce the encoding of full frames.

**Sanity check.** The clean predictions must match the stored 32-frame predictions of the same checkpoints on the same
frames (maximum absolute probability difference below 0.01); otherwise the notebook stops.

**Outputs and contrasts** (video score = mean probability of the 8 frames; descriptive, no margin rule unless stated):

- per checkpoint, condition and set: video AUROC; per arm: mean over seeds of 3-OOD and 2-OOD AUROC and of the drop
  from clean;
- paired by seed: KD − E0, EfficientNet-B0 + KD − EfficientNet-B0, MobileNetV3-L + KD − MobileNetV3-L under each
  condition (3-OOD), with 90% t-intervals and the ±1.5 reading for KD − E0 only;
- across backbones (cross-session, descriptive): the drop from clean of each arm.

## Common rules

- Notebooks are generated by `work/BAKD_addendum14/build_addendum14.py`; each has a dry-run twin that writes only to a
  `_dryrun` folder.
- They read `work/BAKD_eval`, `work/BAKD_addendum`, `work/BAKD_addendum6` and `work/BAKD_addendum12` read only, require
  the paper-run code signature (`68cc3de2c292`) and held-out lock (`5809dd74…`), and write only to
  `work/BAKD_addendum14{,_session,_stress}`.
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last
  checkpoint.
- No multiplicity correction. Every number is labelled post hoc in the paper; no arm enters a registered ranking.

## What this addendum does not test

- A teacher selected on FF++ only (no such GenD checkpoint exists, and training one is out of scope).
- Temperature, gate or loss-weight sweeps.
- Video re-encoding, adversarial perturbations, or perturbations of the training data.
- Latency on ARM devices.
