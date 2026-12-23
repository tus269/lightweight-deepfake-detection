---
title: "Addendum 17 — training order, FP32 and a small frozen CLIP probe (exploratory)"
type: plan-addendum
created: 2026-12-19
status: frozen before any run
parent: input/ideas/lightweight-negative-analysis-plan.md
depends_on: input/ideas/lightweight-negative-analysis-addendum-12.md, input/ideas/lightweight-negative-analysis-addendum-14.md, input/ideas/lightweight-negative-analysis-addendum-16.md
---

# Addendum 17: training order, FP32 training, and a MobileCLIP-S0 linear probe

**Why.** The review of 2026-12-14 asks (i) whether the session drift of the baseline (S1 is 1.49 points below S7 and
S9 on 3-OOD with the same code) comes from the order in which runs are trained or from the precision, and (ii) whether
a small frozen CLIP encoder with a linear head already reaches what distillation reaches, without a teacher. Items E1
and E4 of `review-2026-12-14-experiment-plan.md` answer these. This addendum runs a reduced E1 (one Colab session) and
E4.

**Status of the evidence.** Exploratory and post hoc. The paper's results, Addenda 1–15, Addendum 12 and Addendum 14
parts A and B are known; Addendum 14 part C and Addendum 16 results are not known when this file is frozen. H1–H5 and
their verdicts are final. This file is hashed before any notebook of this addendum is run and committed before the
results are read; later changes are logged as deviations.

## Part A — training order (E1-a)

Arms E0-O and KD-O are the registered E0 and KD recipes, unchanged, in a standard session: default
(non-deterministic) cuDNN/cuBLAS kernels, fp16 autocast, Tesla T4, seeds 123, 456, 789 and 2026, the same code path
as Addendum 14 part B (arms E0-N and KD-N).

**Order.** Arm first: E0-O on the four seeds, then KD-O on the four seeds. Addendum 14 part B trained seed first
(E0-N and KD-N of seed 123, then seed 456, and so on). Nothing else differs.

**Machine.** The notebook runs on the Colab VM that has already run Addendum 14 part C and Addendum 16 (the kernel is
restarted; the VM is not new). The review plan asked for a new VM; this is not met, so the order contrast below is
the effect of order together with any VM history. It is read as such.

**Contrasts** (paired by seed; video AUROC, best-validation checkpoint; 90% t-intervals over four seeds):

1. **Primary:** E0-O − E0-N on 3-OOD. Read by whether the interval excludes zero (an order or VM effect on the
   baseline); no margin.
2. Secondary: E0-O − E0-N on 2-OOD; KD-O − E0-O on 3-OOD and 2-OOD with the paper's ±1.5 rule; KD-O − KD-N on 3-OOD;
   E0-O − E0 and KD-O − KD (against S1, the paper session) on 3-OOD; every contrast per development set and at the
   final checkpoint; AUROC and TPR at 1% and 5% FPR on DFD and WildDeepfake.

## Part B — FP32 training in the deterministic setting (reduced E1-b)

Arms E0-F and KD-F are the registered E0 and KD recipes, seed 123 only, in the deterministic setting of Addendum 12
(deterministic kernels, Tesla T4), with the forward and backward passes of training in FP32: no autocast and no grad
scaler. Validation (checkpoint selection) and test scoring stay in fp16, as for every other column, so that the
comparison isolates training precision.

The review plan's E1-b and E1-c (four FP32 seeds, two orders, two VMs) do not fit one session and are not run.
Bitwise determinism across VMs in fp16 is tested by Addendum 16 (E0-DY against Addendum 12's E0-D).

**Description only (one seed, no interval, no reading):** E0-F − E0-D and KD-F − KD-D (Addendum 12, seed 123), and
KD-F − E0-F, per development set, on 3-OOD and 2-OOD, at both checkpoints; frame-level maximum |Δp| between E0-F and
E0-D; training time per run.

## Part C — MobileCLIP-S0 linear probe (E4)

**Encoder.** The MobileCLIP-S0 image encoder (timm `fastvit_mci0.apple_mclip`, weights `apple/mobileclip_s0_timm` at
revision `7628ba98854d84a318027e036c582df9841c556b`, licence `apple-amlr`, research use only), frozen. The weight file
is hashed.

**Features.** The 512-dimensional image embedding (the encoder's output after its projection), L2 normalised, in fp16,
from the stored face crop resized to 256 px (bicubic, antialiased; the encoder's native input; values in [0, 1], as in
its timm configuration). Cached for the training and validation frames of the paper's frozen lists.

**Head.** Exactly the head of Addendum 16's FF-T: logistic regression (`lbfgs`, at most 5000 iterations, balanced class
weights) on the FF++ c23 training frames (real and the four manipulations; no SBI), C ∈ {0.01, 0.1, 1, 10, 100}
chosen by FF++ validation video AUROC, ties to the smaller C. The review plan's "four seeds for the head" is dropped:
this fit is convex and deterministic, so seeds would give the same head.

**Scoring.** The probe (column `MCLIP_probe`) is scored like the students: every frozen frame of FF++ test, Celeb-DF
v2, DFDC and DFDC Preview, mean frame probability per video; DFD and WildDeepfake from the held-out lists.

**Cost.** Parameters, GMACs (FlopCounterMode) and batch-1 latency on one CPU thread (PyTorch, fp32) of the probe at
256 px, beside MNV4-S and EfficientNet-B0 at 224 px, measured in the same cell in ten interleaved rounds (random
weights; architecture only), on the Colab CPU.

**Description only (different architectures, no reading):** probe AUROC per set, on 3-OOD and 2-OOD, and on DFD and
WildDeepfake (with TPR at 1% and 5% FPR), beside the mean and the range over seeds of E0-D and KD-D (Addendum 12) and
of E0 and KD (S1). The paper may say whether the probe falls inside, below or above those ranges; it does not test.

Parts B and C share one notebook; Part A has its own.

## Pre-flight (each notebook stops on any failure)

1. **Hardware and files.** A Tesla T4 in full mode; the paper-run signature and held-out lock; Part A: Addendum 14
   part B finished, its prediction files hold the E0-N and KD-N columns; Parts B and C: Addendum 12 finished, its
   prediction files hold E0-D and KD-D for the four seeds.
2. **Recipes.** E0-O, E0-F equal the E0 recipe and KD-O, KD-F the KD recipe, apart from the FP32 flag of Part B.
3. **Probe.** The weights load at the pinned revision with a strict key match; cached features are finite and match
   the frame lists; the chosen head's FF++ validation video AUROC is at least 0.75 (catches a broken pipeline only; not
   tuned); the evaluation path reproduces the cached validation logits.
4. **Mechanics.** As in Addenda 12 and 14 (Part B also: three optimisation steps run twice give identical weights).

## Common rules

- Notebooks `work/BAKD_addendum17/MobileNetV4_addendum17_order.ipynb` (Part A) and
  `MobileNetV4_addendum17_fp32_mclip.ipynb` (Parts B and C), with dry-run twins, are generated by
  `work/BAKD_addendum17/build_addendum17.py` from the Addendum 14 and 16 builders.
- They read earlier work folders read only and write only to `work/BAKD_addendum17_order` and `work/BAKD_addendum17`.
- No run is repeated or excluded because of its results. A run that fails for technical reasons resumes from its last
  checkpoint. If the session ends before Part B, Part B is reported as not run.
- No multiplicity correction. Every number is labelled post hoc in the paper; no arm enters a registered ranking.

**Cost (T4).** Part A: eight runs of about 20–30 minutes plus scoring, about 5 hours. Part B: two FP32 runs, about
1–1.5 hours each (to be measured). Part C: features and scoring with a small encoder, under an hour.

## What this addendum does not test

- Order on a new VM, FP32 on more than one seed, FP32 determinism across VMs.
- Fine-tuning MobileCLIP-S0, other probe heads, or distillation into MobileCLIP-S0.
- End-to-end latency with decoding and face detection, or latency on ARM (E6).
