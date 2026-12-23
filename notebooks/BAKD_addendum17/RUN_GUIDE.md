# Addendum 17: how to run

| Notebook | What it does | T4 time | Writes to |
|---|---|---|---|
| `MobileNetV4_addendum17_order.ipynb` (A) | E0-O and KD-O, 4 seeds each, standard session, arm first | about 4–5 h | `work/BAKD_addendum17_order` |
| `MobileNetV4_addendum17_fp32_mclip.ipynb` (B, C) | E0-F and KD-F (seed 123, FP32 training, deterministic) and the MobileCLIP-S0 probe with its cost | about 3–4 h | `work/BAKD_addendum17` |

Plan: `input/ideas/lightweight-negative-analysis-addendum-17.md` (hash in `input/ideas/addendum-17.lock`).

Order: part A needs Addendum 14 part B finished; parts B and C need Addendum 12 finished. Both need a **Tesla T4**.

1. Open the notebook in Colab (or run it with colab-cli) on a T4 runtime with Drive mounted at `/content/drive`.
2. Run all. Part C downloads the MobileCLIP-S0 weights (`apple/mobileclip_s0_timm`, pinned revision, licence
   `apple-amlr`, research use only) from Hugging Face.
3. The last cell prints `ADDENDUM 17 (order) COMPLETE` or `ADDENDUM 17 (fp32, probe) COMPLETE`.
4. After a lost session, run all again. Feature caches, finished runs and scored chunks are skipped.

Each notebook has a `_dryrun` twin (tiny data, 2 seeds, 2 epochs) that writes only to a `_dryrun` folder; its numbers
are not results.

Builder and tests:

```
python work/BAKD_addendum17/build_addendum17.py
python work/BAKD_addendum17/test_addendum17.py
```

## Fixes before any result (2026-12-19)

- **Probe input size at scoring.** The plan defines the probe on the face crop resized to 256 px. The first build scored
  it on the students' 224 px view, upsampled again to 256 px, so the pre-flight check of the evaluation path against the
  cached validation logits failed (correlation 0.981 < 0.99) and nothing was trained or scored. The probe is now scored
  on its own 256 px view (`MODEL_SIZE['MCLIP_probe'] = 256`) in the development sets and the held-out cohorts, and the
  check uses the same view. A check on 256 validation frames gave correlation 0.99998 between the two paths.
- **Inference mode.** As in Addendum 16, the check moves the probe to the GPU outside `torch.inference_mode()` and
  drops it afterwards, so scoring loads a fresh copy.
- **Part A interruption.** The first order run lost its connection after E0-O seed 123 had finished and while E0-O seed
  456 was training. The rerun resumes from the saved state; the order of the remaining runs is unchanged, and the
  sessions of each run are recorded in `sessions.jsonl`. Addendum 16's scoring ran on the same VM in between.
