---
title: "Addendum 16 — a teacher selected on FF++ only (exploratory)"
type: plan-addendum
created: 2026-12-18
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
depends_on: input/ideas/lightweight-negative-analysis-addendum-12.md, input/ideas/lightweight-negative-analysis-addendum-14.md
---

# Addendum 16: does the distillation gain need a teacher selected on benchmark-adjacent data?

**Why.** GenD was selected on a validation mix that includes Celeb-DF++ and FFIW, and Celeb-DF v2 supplies a third to
two-thirds of the 3-OOD gain under both teachers. The review of 2026-12-14 asks whether the gain survives a teacher
that saw nothing but FF++ during training and selection. Addendum 14 (part A, Q2) removes Celeb-DF v2 from the
summary; it does not change the teacher. No GenD checkpoint selected on FF++ alone exists, so this addendum builds one.

**Status of the evidence.** Exploratory and post hoc. The paper's results, Addenda 1–15 and the Addendum 12 results
are known; the Addendum 14 part A results are not known when this file is frozen. H1–H5 and their verdicts are final.
This file is hashed before any notebook of this addendum is run and committed before the results are read; later
changes are logged as deviations.

## Teacher FF-T

**Backbone.** The CLIP ViT-L/14 vision encoder with the original OpenAI weights (`openai/clip-vit-large-patch14`,
revision `32bd64288804d66eefd0ccbe215aa642df71cc41`, the same base and revision as the paper's GenD loader), frozen,
never fine-tuned on deepfake data.

**Features.** The pooled class-token output of the vision encoder (after its final layer norm, 1024 dimensions), L2
normalised, computed once in fp16 at the preprocessing of the paper's GenD cache (`CLIPImageProcessor` at the pinned
revision, un-augmented frames). Cached for the training and validation frames of the paper's frozen lists (8 frames
per video).

**Head.** A linear logistic head on the cached features, fitted on the FF++ c23 training frames (real and the four FF++
manipulations, the same frames the student trains on):

- full-batch L-BFGS (scikit-learn `LogisticRegression`, `lbfgs`, at most 5000 iterations), class weights balanced
  between real and fake;
- inverse regularisation strength C ∈ {0.01, 0.1, 1, 10, 100};
- C chosen by FF++ validation video AUROC (mean frame probability over 8 frames), the same criterion the student uses;
  ties go to the smaller C. No other data enters the choice.

**Teacher logit.** z_t = the head's decision value on each un-augmented training frame, cached like the GenD logit.
The head is fitted on these frames, so its training-set logits are more confident than on unseen frames. As with the
teacher assistant of Addendum 12, this is reported, not corrected: logit quantiles and gate coverage beside those of
GenD. T, α, τ are not retuned.

**Description only (not used for any choice).** Video AUROC of FF-T (32 frames per video, as in the paper) on FF++
test, Celeb-DF v2, DFDC, DFDC Preview, DFD and WildDeepfake, beside GenD's. Its 3-OOD AUROC is compared with the mean
3-OOD AUROC of E0-D; this comparison is the evidence for or against "the teacher is too weak" in the reading below.

## Students (deterministic session)

Same deterministic setting and code path as Addenda 12 and 14 part A (deterministic cuDNN/cuBLAS kernels, mean
pooling, fp16 autocast, Tesla T4 only). Seeds 123, 456, 789 and 2026; paper recipe unchanged unless stated.

| Arm | Recipe | Seeds |
|---|---|---|
| E0-DY | E0 (no teacher), repeats E0-D of Addendum 12 on seed 123 | 123 |
| KDL-FF | logit-only KD (as KDL-G-D in Addendum 12: T = 2, α = 1, β = 0, gate τ = 0.7) with the FF-T logit in place of the GenD logit | all four |
| SHUF-FF | KDL-FF with the FF-T logits permuted among training frames of the same label and kind, by the rule of SHUF-D in Addendum 14 | all four |

**Order.** E0-DY; then KDL-FF seed by seed; then SHUF-FF seed by seed. SHUF-FF is the lowest priority: if the session
budget runs out, it is reported as not run.

**Determinism across notebooks.** E0-DY must give `best.pt` and `final.pt` with the same SHA-256 as Addendum 12's E0-D
on seed 123, and identical frame predictions. If it does, the arms are paired by seed with E0-D and KDL-G-D of
Addendum 12 as one session. If it does not, those pairings are reported as cross-notebook and read as descriptive
only.

## Pre-flight (the notebook stops on any failure)

1. **Hardware and files.** A Tesla T4 in full mode; the paper-run signature (`68cc3de2c292`) and held-out lock
   (`5809dd74…`); the Addendum 12 E0-D and KDL-G-D predictions and checkpoint hashes.
2. **Teacher.** The CLIP weights load at the pinned revision; cached features are finite and match the frame lists in
   number and order; the chosen head's FF++ validation video AUROC is at least 0.75. This floor only catches a broken
   pipeline; it is not a quality target and is not tuned.
3. **Recipe.** On one fixed batch, KDL-FF given the GenD cache reproduces the KDL-G-D loss exactly, so the teacher
   cache is the only difference between the two arms. SHUF-FF passes the two checks of SHUF-D (same gate coverage as
   KDL-FF; within-group multisets of logits equal).
4. **Determinism and mechanics.** Three optimisation steps run twice per arm and give bitwise-identical weights; two
   real steps and a save/load round trip per arm.

## Evaluation and contrasts

Development sets, held-out cohorts, scores and units as in Addendum 12 (FF++ test, Celeb-DF v2, DFDC and DFDC Preview
with `best.pt` and `final.pt`; DFD and WildDeepfake with `best.pt`; no TPR on DF40). Paired by seed over four seeds,
90% t-intervals, the paper's ±1.5 rule, with "excludes zero" reported beside it.

1. **Primary:** KDL-FF − E0-D on 3-OOD.
2. **Primary:** KDL-FF − E0-D on 2-OOD (DFDC and DFDC Preview; Celeb-DF v2 excluded).
3. Secondary: KDL-FF − KDL-G-D (FF-only teacher against GenD) and KDL-FF − SHUF-FF on 3-OOD and 2-OOD; SHUF-FF − E0-D;
   every contrast per development set and at the final checkpoint; AUROC and TPR at 1% and 5% FPR on DFD and
   WildDeepfake (threshold on each cohort's reals).
4. Descriptive: gate coverage and logit quantiles of FF-T and GenD; the teacher table above.

## Reading

- **Contrast 1 or 2 beneficial, or excluding zero upward:** the paper states that a gain appears without a teacher
  selected on benchmark-adjacent data, which weakens the teacher-selection explanation of the gain.
- **Both equivalent or inconclusive while KDL-G-D − E0-D is positive:** if FF-T's 3-OOD AUROC is at or below the E0-D
  mean, the paper states that leakage through teacher selection and a too-weak teacher cannot be separated. If FF-T's
  3-OOD AUROC is above the E0-D mean, the paper states that the result is consistent with a contribution from teacher
  selection.
- **KDL-FF − SHUF-FF** is read as in Addendum 14 part A: whether FF-T's sample-specific information adds to soft
  targets of the right shape.
- The paper states in every case that FF-T is a weaker teacher than GenD, with both teacher tables.

## Common rules

- The notebook `work/BAKD_addendum16/MobileNetV4_addendum16.ipynb` and its dry-run twin are generated by
  `work/BAKD_addendum16/build_addendum16.py` from the Addendum 14 builder.
- It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_addendum12` read only and writes only to
  `work/BAKD_addendum16` (feature and logit caches under `teacher_cache`, predictions under `eval` and `heldout`,
  results under `results_addendum16`, with the CLIP and head hashes, the chosen C and the determinism evidence in
  `provenance.json`).
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last
  checkpoint.
- No multiplicity correction. Every number is labelled post hoc in the paper; no arm enters a registered ranking.

**Cost.** Feature caches for training and validation frames, and teacher scoring of the test sets at 32 frames:
about 1–2 T4 hours. Head fitting: minutes on CPU. Nine student runs of about 25–30 T4 minutes each, plus scoring:
about 5 hours. In total about 6–7 T4 hours.

## What this addendum does not test

- A teacher fine-tuned end to end on FF++, or any architecture other than frozen CLIP ViT-L/14 with a linear head.
- Whether CLIP's web-scale pretraining data contain images related to the test sets; this cannot be checked.
- How the released Forensics Adapter checkpoint was selected (asked of its authors separately).
- Feature distillation from FF-T (its features have no trained meaning for the task), and sweeps of T, τ or the loss
  weights.
