# Addendum 16: how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-16.md` (hash in `input/ideas/addendum-16.lock`).
It is exploratory: the paper's H1–H5 verdicts are final and are not touched.

| Notebook | What it does | T4 time | Writes to |
|---|---|---|---|
| `MobileNetV4_addendum16.ipynb` | builds teacher FF-T (CLIP ViT-L/14 features + linear head), trains E0-DY (seed 123), KDL-FF and SHUF-FF (4 seeds each), 9 runs, deterministic; scores FF-T on the development sets, DFD and WildDeepfake | about 1–2 h teacher + 4 h training + 1–2 h scoring | `work/BAKD_addendum16` |

Addendum 12 must be finished first (it printed `ADDENDUM 12 COMPLETE`); the pre-flight stops at once otherwise. The
notebook needs a **Tesla T4** in every session, the same GPU model as Addendum 12.

## Steps
1. Open the notebook in Colab (or run it with colab-cli) on a T4 runtime with Drive mounted at `/content/drive`.
2. Run all. The teacher cell downloads the OpenAI CLIP weights at the pinned revision, caches the features and the
   head under `work/BAKD_addendum16/teacher_cache`, and prints `teacher_fft_diag.json`.
3. The pre-flight must print `PRE-FLIGHT OK`. If it prints `PRE-FLIGHT FAILED`, stop: nothing has been trained.
4. After a lost session, run all again. The caches, finished runs and scored chunks are skipped; a run in progress
   resumes from its last epoch.
5. The last cell prints `ADDENDUM 16 COMPLETE`. Results: `results_addendum16/addendum16_results.json` and
   `addendum16_tables.md`.

SHUF-FF is the lowest-priority arm. If the budget runs out before it finishes, the addendum reports it as not run.

## Dry run
`MobileNetV4_addendum16_dryrun.ipynb` runs the same code on tiny data (2 seeds, 2 epochs) and writes only to
`work/BAKD_addendum16_dryrun`. Its numbers are not results.

## Rebuild and test
```
python work/BAKD_addendum16/build_addendum16.py
python work/BAKD_addendum16/test_addendum16.py
```

## Fix before any result (2026-12-19)

The first full run trained all nine runs and then stopped at the first scoring batch of FF++ test with
`RuntimeError: Inference tensors do not track version counter` in the CLIP encoder of FF-T. The evaluation-path check
had moved FF-T to the GPU inside `torch.inference_mode()`, and scoring then reused that copy. The check now moves the
model outside inference mode, runs under `torch.no_grad()`, and drops it, so scoring loads a fresh copy. No prediction
had been written; the plan, the training code and the finished runs are unchanged (the TRAIN_CODE_SHA changes because
the teacher cell is hashed with the training cells).
