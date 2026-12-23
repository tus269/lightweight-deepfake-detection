# Foundation-Model Distillation for a Lightweight Deepfake Detector

**Smaller gains on replication and uncertain transfer: a preregistered, multi-session study on MobileNetV4-Conv-Small (2.49 M parameters)**

<p align="center"><img src="paper/journal/figures/fig_qualitative.png" width="90%" alt="Grad-CAM maps of the baseline and the distilled student on FF++, Celeb-DF v2 and WildDeepfake"></p>

<p align="center"><sub>Grad-CAM maps and p(fake) of the baseline (E0) and the distilled student (KD) on face crops from FF++, Celeb-DF v2 and WildDeepfake (Supplementary Fig. S4). Qualitative examples only: the maps do not locate the gain.</sub></p>

This repository holds the paper (IEEE Access submission and supplement), the preregistration with all seventeen addenda, the Colab notebooks that produced every number, the result files, and the statistics and figure code.

We trained MobileNetV4-Conv-Small on FaceForensics++ c23 with hard labels alone or with cached targets from a frozen GenD CLIP ViT-L/14 detector, and compared distillation (KD) with four other training changes:

| Lever | What changes |
|---|---|
| **SBI** | self-blended images as extra fakes (re-implementation of Shiohara & Yamasaki, CVPR 2022) |
| **KD** | gated distillation of the GenD teacher's logit and CLS feature |
| **BAKD** | SBI + KD with a blending-aware gate |
| **DEG** | strong degradation augmentation (downscale, blur, JPEG) |
| **RES320** | 320 px input upsampled from the 256 px crops |

The registered comparison (session S1) was repeated in later sessions (S2–S14), each specified in an addendum committed before it ran.

## Main results

3-OOD = mean video AUROC (%) over Celeb-DF v2, DFDC and DFDC Preview. Δ = seed-paired difference to the baseline with a 90 % t-interval; the margin is ±1.5 points.

| KD − baseline on 3-OOD | Δ | 90 % interval |
|---|---|---|
| S1, registered (4 seeds) | **+3.41** | [2.46, 4.37] |
| S6, new seeds (101–404) | +0.79 | [−0.94, 2.53] |
| S7, matched-recipe rerun | +1.01 | [−0.69, 2.72] |
| S10, deterministic kernels | +1.31 | [0.25, 2.37] |
| S11, rerun, seed-first order | +2.00 | [−0.71, 4.72] |
| S13, rerun, arm-first order | +1.93 | [0.76, 3.09] |
| **Four replications (S6, S7, S10, S11), without S1** | **+1.28** | [0.66, 1.90] |
| Crossed mixed model, S1 and the four replications | +1.71 | [0.89, 2.52] |
| Same model with S13 added (sensitivity) | +1.74 | [1.10, 2.38] |

| Logit-only KD − same-session baseline | Δ | 90 % interval |
|---|---|---|
| S9, from GenD | +2.35 | [1.62, 3.08] |
| S9, from Forensics Adapter | +3.21 | [1.84, 4.58] |
| S10, from GenD | +2.40 | [1.37, 3.43] |

In short:
- In S1, KD was the only lever whose interval cleared the margin; two-thirds of its gain came from Celeb-DF v2.
- Every later baseline on the registered seeds scored higher than the S1 baseline. The pooled gain excludes zero but does not clear the margin; for one new session with four seeds the 90 % prediction interval is −0.29 to 3.70 (post hoc).
- Giving each frame another frame's teacher logits removed the logit-only gain. A teacher selected on FF++ alone was too weak to test leakage through teacher selection.
- On independent cohorts, registered KD gained in none of six sessions on DeepFakeDetection (S7 showed a loss) and in one of six (S10) on WildDeepfake. On DF26 (2026 generated video, every subset flagged by the confound audit), where teachers and baseline scored near chance, it scored lower than the baseline.
- With KD, the student matches a teacher-free EfficientNet-B0 from the same pipeline (another session) on 3-OOD at video level, and runs 2.5 (PyTorch) to 3.2–4.0 (ONNX Runtime) times faster on one Xeon CPU thread; the PyTorch ratio was 1.6 on a second machine.

All verdicts, intervals and deviations are in [`paper/journal/access/main.pdf`](paper/journal/access/main.pdf) and [`paper/journal/supplement_short.pdf`](paper/journal/supplement_short.pdf). The earlier preprint version is [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```
paper/
  journal/access/       IEEE Access manuscript (LaTeX source, PDF, figures, bibliography)
  journal/              supplement, tables, figures, and analysis/ (post-hoc analyses and figure scripts)
  main.qmd, main.pdf    earlier preprint version (Quarto) and figures/ with their scripts
preregistration/        plan (H1–H5), addenda 1–17 with their lock files, archive/ (frozen sources + SHA256SUMS)
notebooks/              one folder per Colab notebook; names match the Google Drive work folders
  BAKD_eval/            S1: registered run (21 runs, evaluation, held-out sets, H1–H5)
  BAKD_addendum/        addendum 1 (S2): loss ablations, label smoothing, EfficientNet-B0, fourth seeds
  BAKD_rerun42/         addendum 2 (S3): pilot seed retrained with the final code
  BAKD_addendum3/       addendum 3: latency and UADFV
  BAKD_reanalysis/      addendum 4: final-epoch checkpoints, threshold and calibration metrics
  BAKD_addendum5..11/   addenda 5–11 (S4–S9, DF26 scoring)
  BAKD_addendum12/      addendum 12 (S10): deterministic reruns, teacher assistant, consistent-view KD
  BAKD_addendum14/      addendum 14 (S11, S10 controls): rerun, shuffled logits, label smoothing, perturbation test
  BAKD_addendum16/      addendum 16 (S12): teacher selected on FF++ alone
  BAKD_addendum17/      addendum 17 (S13, S14): arm-first order, FP32 training, MobileCLIP-S0 probe
  BAKD_diag/, BAKD_pilot/, BAKD_figures/, FFHQ_copy/   diagnostics, pilot and shared core, figure notebook, FFHQ copy helper
analysis/               registered statistics scripts and their tests, check_paper_numbers.py
results/                result files behind the tables and figures (see results/README.md)
```

Every notebook is **generated** by the `build_*.py` script next to it from plain-Python cell sources; edit those, never the `.ipynb`.

## Where the code is

| What | Where |
|---|---|
| SBI generation, KD loss and gate, LR schedule | [`notebooks/BAKD_pilot/bakd_core.py`](notebooks/BAKD_pilot/bakd_core.py) |
| data selection, teacher caching, training loop, evaluation, held-out lock | [`notebooks/BAKD_eval/notebook_cells.py`](notebooks/BAKD_eval/notebook_cells.py) |
| H1–H5 statistics | [`analysis/seed_stats.py`](analysis/seed_stats.py), [`analysis/h4h5_stats.py`](analysis/h4h5_stats.py) |
| arms of each addendum | `notebooks/BAKD_addendum*/build_*.py` and their `*_stats.py` |
| post-hoc analyses (pooling, mixed model, low-FPR, DF26 adjustment) and the scoring-only addenda 13 and 15 | [`paper/journal/analysis/`](paper/journal/analysis/) |

The scripts in `paper/journal/analysis/` read result files at their working-repository paths: `work/<folder>/results/` corresponds to `results/` here (see `results/README.md` for the mapping) and `output/data-analysis/` to `analysis/`. `q1_reanalysis.py`, `dev_confound_audit.py`, `a15_rescoring.py`, `cohort_review.py` and `review_round3.py` also need per-video score files from Google Drive; set `DRIVE_CACHE` to a local copy (`cohort_review.py` expects it in `drive_cache/` next to the script).

## Reproducing

**Compute.** One run takes about 20–55 minutes on a T4. The 21 registered runs took about 10 GPU-hours.

**Check the paper's numbers without training:**

```bash
python analysis/check_paper_numbers.py
```

**Environment.** Google Colab, one NVIDIA T4, Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), torchvision 0.29.1, timm 1.0.31 and transformers 4.56.2, FP16 autocast. `requirements.txt` lists the packages.

**Data.** Datasets are not redistributed. You need FaceForensics++ c23, Celeb-DF v2, DFDC, DFDC Preview, DFD, WildDeepfake, DF40, UADFV and DF26 under their own licences, prepared as 256 px face crops in the Drive layout described in [`notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md`](notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md). Teacher and backbone weights are downloaded at pinned revisions and checked by SHA-256.

**Steps.**
1. Open `notebooks/BAKD_eval/MobileNetV4_paper_final.ipynb` in Colab (GPU runtime) and choose **Run all**; finished work is skipped after a disconnect. `*_dryrun.ipynb` variants run the same code on tiny data.
2. Run each addendum notebook the same way; its `RUN_GUIDE.md` or guide file lists prerequisites.
3. Test the statistics code locally: `python analysis/test_seed_stats.py` (several minutes) and the `test_*.py` files next to each addendum; `paper/journal/analysis/test_a15_rescoring.py` needs the working-repository layout.
4. Build the manuscript: `cd paper/journal/access && latexmk -pdf main.tex` (needs the IEEE Access LaTeX template files, which are not included here).

## Preregistration

The plan in [`preregistration/`](preregistration/) fixed H1–H5, the ±1.5-point margin, the seeds and the decision rules before any registered run, and the held-out frame lists were hash-locked on 2026-11-23 (lock SHA-256 `5809dd74…`). Each addendum was committed before its run, and Addenda 13–17 also have a lock file with their SHA-256; later material is labelled post hoc in the paper. `preregistration/archive/` is a byte-identical copy of the frozen sources:

```bash
cd preregistration/archive && sha256sum -c SHA256SUMS.txt
```

Paths inside the frozen sources refer to the working layout: `input/ideas/` is `preregistration/`, `output/data-analysis/` is `analysis/`, and `work/` is `notebooks/`.

## Acknowledgements

The experiments build on [GenD](https://github.com/yermandy/GenD) (teacher), [Forensics Adapter](https://github.com/OUC-VAS/ForensicsAdapter) (second teacher), the self-blended-images method of [Shiohara & Yamasaki](https://github.com/mapooon/SelfBlendedImages) (re-implemented here), [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) data conventions, [timm](https://github.com/huggingface/pytorch-image-models), and the datasets listed above. Please cite them when you use this work.

## License

Code is released under the [MIT License](LICENSE). The paper text, figures and preregistration documents are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Datasets, teachers and pretrained backbones keep their own licences.
