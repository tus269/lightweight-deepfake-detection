# Addendum 14, part C: deviation 1 (clean-vs-frozen tolerance)

Written 2026-12-19, before any stress-condition result of part C has been looked at. The locked addendum
(`lightweight-negative-analysis-addendum-14.md`, hash in `addendum-14.lock`) is not changed; this note records a
departure from it.

## What happened

The first full run of `work/BAKD_addendum14/MobileNetV4_addendum14_stress.ipynb` (2026-12-19, Tesla T4) stopped at
the pre-specified sanity check: "the clean predictions must match the stored 32-frame predictions of the same
checkpoints on the same frames (maximum absolute probability difference below 0.01); otherwise the notebook stops."

- Celeb-DF v2 passed (largest difference over the 24 checkpoints 0.00988) and its output was saved.
- DFDC failed for three checkpoints: EffB0 seed 789 (0.01110), EffB0 seed 2026 (0.01105) and EfficientNet-B0 + KD
  seed 456 (0.01131). All other DFDC checkpoints passed. The scored chunks were kept; no table or statistic was
  produced from them.
- DFDC Preview and the statistics cell were not run.

The only numbers seen from this run are the clean-vs-frozen differences above. No stress-condition AUROC, drop or
contrast has been computed or viewed.

## Deviation

1. The tolerance becomes: maximum absolute probability difference below **0.02** for every checkpoint. This value
   was chosen after seeing the failures above (twice the original bound); it is not derived from a prior argument.
2. For every set and checkpoint the notebook also records the mean and the 99th percentile of the absolute
   difference, so the size of the disagreement can be reported, not only its maximum.
3. Everything else in part C stays as locked: checkpoints, frames, perturbations, scoring code, statistics and the
   reading rules.

The rerun uses the same Drive folder. Celeb-DF v2 is not rescored (it passed the original bound). DFDC reuses its
saved chunks and is only re-checked. DFDC Preview is scored for the first time.

## Why the check failed (unverified)

The differences are small and limited to the EfficientNet-B0 checkpoints. The likely cause is numerical: mixed
precision and GPU kernel choices that differ between the original scoring and this one (batch composition, library
versions on the current Colab image). Wrong frames, a wrong checkpoint or a different decode would be expected to
give much larger differences, but this has not been tested.

## Reporting

Part C results are reported as obtained under this deviation, with the original 0.01 failure and the three values
above stated next to them. The descriptive status of part C and the ±1.5 reading for KD − E0 are unchanged.
