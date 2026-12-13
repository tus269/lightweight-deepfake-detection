# Addendum 14: how to run

Pre-specification: `input/ideas/lightweight-negative-analysis-addendum-14.md` (hash in `input/ideas/addendum-14.lock`).
It is exploratory: the paper's H1–H5 verdicts are final and are not touched.

There are three notebooks. Parts B and C can run at any time, in any order, even in parallel on two Colab accounts.
Part A runs only after Addendum 12 has finished.

| Notebook | What it does | T4 time | Writes to |
|---|---|---|---|
| `MobileNetV4_addendum14_session.ipynb` (B) | trains E0-N and KD-N, seeds 123/456/789/2026 (8 runs) | about 3 h training + 1 h scoring | `work/BAKD_addendum14_session` |
| `MobileNetV4_addendum14_stress.ipynb` (C) | scores 24 existing checkpoints under 12 perturbations, no training | about 3–4 h | `work/BAKD_addendum14_stress` |
| `MobileNetV4_addendum14_controls.ipynb` (A) | trains E0-DX (seed 123), SHUF-D and LS-D (4 seeds each), 9 runs, deterministic | about 4 h training + 1 h scoring | `work/BAKD_addendum14` |

Order with Addendum 12: run `work/BAKD_addendum12/MobileNetV4_addendum12.ipynb` to the end (it prints
`ADDENDUM 12 COMPLETE`), then part A. Part A's pre-flight stops at once if Addendum 12 is not finished.

## Access the runner needs
These are the same as for Addendum 12:

- editor access to the `newResearch` Drive folder, added to *My Drive* as a shortcut named `newResearch`;
- viewer access to the data folder behind `newResearch/rgb`;
- a Colab account with a T4 GPU (Colab Pro is recommended).

## Steps (each notebook)
1. Copy the notebook to Drive `newResearch/work/` and open it in Colab. Choose Runtime → Change runtime type → **T4 GPU**.
2. Choose **Run all**, then approve the Drive prompt with the account that has the shortcut.
3. The pre-flight must print `PRE-FLIGHT OK` within a few minutes. If it prints `PRE-FLIGHT FAILED`, stop and send the
   full message back. Nothing has been trained or scored yet.
4. After a lost session, reconnect and choose **Run all** again. Finished runs and scored chunks are skipped, and a run
   in progress resumes from its last epoch.
5. The last cell prints one of the following:
   - `ADDENDUM 14 (session) COMPLETE`;
   - `ADDENDUM 14 (stress test) COMPLETE`;
   - `ADDENDUM 14 (controls) COMPLETE`.

Part A needs a **Tesla T4** in every session, the same GPU model as Addendum 12. Its pre-flight refuses any other GPU.
Part C also expects a T4, because the frozen predictions it checks against were scored on one.

## Optional dry runs
Each notebook has a `_dryrun` twin. It uses tiny data, 2 seeds and 2 epochs; the stress-test twin uses a few videos
and seed 123 only. A twin writes only to a `_dryrun` folder, and its numbers are not results. Run a twin first if the
main notebook has never been run on this Colab image.

## What to send back
The result folders stay on the shared Drive:

- `results_addendum14_session/`;
- `results_addendum14_stress/`;
- `results_addendum14/`.

For the record, also download each executed notebook (File → Download → .ipynb).

## Do not
- Edit any cell, change `MODE`, or rerun with other seeds.
- Write to, move or delete anything under the following folders. The notebooks only read them.
  - `work/BAKD_eval`
  - `work/BAKD_addendum`
  - `work/BAKD_addendum6`
  - `work/BAKD_addendum12`
- Start part A before Addendum 12 has finished.

You can ignore the `HF_TOKEN` warning printed by Hugging Face libraries. This addendum downloads nothing.
