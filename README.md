# Foundation-Model Distillation for a Lightweight Deepfake Detector

[![checks](https://github.com/tus269/lightweight-deepfake-detection/actions/workflows/checks.yml/badge.svg)](https://github.com/tus269/lightweight-deepfake-detection/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/figures%20%26%20docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-CC-BY-4.0.md)

Code, preregistration and results of a multi-session study of knowledge distillation (KD) for MobileNetV4-Conv-Small, a deepfake detector with 2.49 M parameters. The teacher is the frozen [GenD](https://github.com/yermandy/GenD) detector (CLIP ViT-L/14, 303 M parameters).

**Main finding.** KD gained 3.41 AUROC points in the registered training session but 1.28 on average in four replications (90 % interval 0.66 to 1.90). The first estimate was high mainly because its baseline was low. Transfer to independent data is uncertain.

**Paper:** manuscript in preparation; a link will be added here once it is public.

<p align="center"><img src="paper/journal/figures/fig_qualitative.png" width="90%" alt="Grad-CAM maps of the baseline and the distilled student on FF++, Celeb-DF v2 and WildDeepfake"></p>

<p align="center"><sub>Grad-CAM maps and p(fake) of the baseline (E0) and the distilled student (KD). Qualitative examples only: the maps do not locate the gain.</sub></p>

## Contents

- [Results](#results)
- [Quick check](#quick-check)
- [Repository layout](#repository-layout)
- [Reproducing the training runs](#reproducing-the-training-runs)
- [Preregistration](#preregistration)
- [Citation](#citation)
- [Acknowledgements and licence](#acknowledgements-and-licence)

## Results

All models are trained on FaceForensics++ c23. **3-OOD** is the mean video AUROC (%) over Celeb-DF v2, DFDC and DFDC Preview. Differences are paired by seed against a baseline trained in the same session, in AUROC points with 90 % intervals. The registered margin is ±1.5 points.

| KD − baseline, 3-OOD | Seeds | Difference | 90 % interval |
|---|---|---|---|
| S1, registered session | 4 | **+3.41** | [2.46, 4.37] |
| S6, new seeds | 4 new | +0.79 | [−0.94, 2.53] |
| S7, rerun | same as S1 | +1.01 | [−0.69, 2.72] |
| S10, rerun, deterministic kernels | same as S1 | +1.31 | [0.25, 2.37] |
| S11, rerun, seed-first order | same as S1 | +2.00 | [−0.71, 4.72] |
| S13, rerun, arm-first order | same as S1 | +1.93 | [0.76, 3.09] |
| **Mean of the four replications S6, S7, S10, S11** | | **+1.28** | [0.66, 1.90] |
| Mixed model fixed before S10 and S11, including S1 | | +1.71 | [0.89, 2.52] |

| Logit-only KD, 3-OOD | Difference | 90 % interval |
|---|---|---|
| GenD teacher, S9 | +2.35 | [1.62, 3.08] |
| GenD teacher, S10 | +2.40 | [1.37, 3.43] |
| Forensics Adapter teacher, S9 | +3.21 | [1.84, 4.58] |
| Control: GenD logits shuffled among frames of the same kind, S10 | +0.10 | [−1.07, 1.27] |

- **Size of the gain.** The replicated gain excludes zero but does not clear the margin. Only S6 uses new seeds, and its interval includes zero.
- **Label smoothing.** On DFDC and DFDC Preview, a lead of logit-only KD over plain label smoothing was not shown (+1.30, [−0.20, 2.80]).
- **Transfer.** Over six sessions KD averaged −0.74 points on DeepFakeDetection and +1.83 on WildDeepfake. On DF26 (generated video from 2026, every subset flagged by our confound audit) it scored below the baseline.
- **Other training changes.** In S1, self-blended images, blending-aware KD, degradation augmentation and 320 px input did not clear the margin.

Every result after S1 is post hoc. The files behind these numbers are described in [`results/README.md`](results/README.md).

## Quick check

The headline numbers can be recomputed from the stored result files without a GPU or any dataset:

```bash
git clone https://github.com/tus269/lightweight-deepfake-detection.git
cd lightweight-deepfake-detection
pip install numpy pandas scipy
python analysis/check_paper_numbers.py
```

The script also checks the hashes of the registered result bundle and of the locked addenda. The same check runs on every push.

## Repository layout

| Path | Contents |
|---|---|
| [`preregistration/`](preregistration/) | Plan with hypotheses H1–H5, addenda 1–17, lock files, and `archive/` with the frozen sources |
| [`notebooks/`](notebooks/) | One folder per Colab notebook, with its builder, tests and run guide |
| [`analysis/`](analysis/) | Registered statistics, their tests, and `check_paper_numbers.py` |
| [`results/`](results/) | Result files behind the tables and figures |
| [`paper/journal/analysis/`](paper/journal/analysis/) | Post-hoc analyses, and the scripts that write the tables and figures |
| [`paper/`](paper/) | The figures and LaTeX tables those scripts write |

<details>
<summary>Which notebook trained which session</summary>

| Folder in `notebooks/` | Session | Contents |
|---|---|---|
| `BAKD_eval` | S1 | registered comparison: 21 runs, evaluation, held-out sets |
| `BAKD_addendum` | S2 | loss ablations, label smoothing, EfficientNet-B0, fourth seeds |
| `BAKD_rerun42` | S3 | pilot seed retrained with the final code |
| `BAKD_addendum3` | – | latency and UADFV |
| `BAKD_reanalysis` | – | addendum 4: last-epoch checkpoints, threshold and calibration metrics |
| `BAKD_addendum5` | S4 | ungated logit-only KD |
| `BAKD_addendum6` | S5 | MobileNetV3-Large |
| `BAKD_addendum7` | S6 | four new seeds |
| `BAKD_addendum8` | S7 | rerun, weight averaging, extra unlabelled faces |
| `BAKD_addendum9` | S8 | noise-residual (SRM) input |
| `BAKD_addendum10` | S9 | Forensics Adapter as second teacher |
| `BAKD_addendum11` | – | scoring on DF26 |
| `BAKD_addendum12` | S10 | deterministic rerun, teacher assistant, consistent-view KD |
| `BAKD_addendum14` | S11, S10 controls | rerun, shuffled logits, label smoothing, perturbed video |
| `BAKD_addendum16` | S12 | teacher selected on FF++ alone |
| `BAKD_addendum17` | S13, S14 | arm-first rerun, FP32 training, MobileCLIP-S0 probe |
| `BAKD_pilot`, `BAKD_diag` | – | pilot with the shared training core, and diagnostics |
| `BAKD_figures`, `FFHQ_copy` | – | helpers |

Addenda 13 and 15 trained nothing; their scripts and results are in `paper/journal/analysis/`.

</details>

Main entry points in the code:

| What | Where |
|---|---|
| KD loss and gate, self-blended images, learning-rate schedule | [`notebooks/BAKD_pilot/bakd_core.py`](notebooks/BAKD_pilot/bakd_core.py) |
| Data selection, teacher cache, training loop, evaluation | [`notebooks/BAKD_eval/notebook_cells.py`](notebooks/BAKD_eval/notebook_cells.py) |
| Statistics for H1–H5 | [`analysis/seed_stats.py`](analysis/seed_stats.py), [`analysis/h4h5_stats.py`](analysis/h4h5_stats.py) |

Notebooks are generated by the `build_*.py` script beside them; edit the cell sources, not the `.ipynb` files.

## Reproducing the training runs

**Environment.** Google Colab with one NVIDIA T4, Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), torchvision 0.29.1, timm 1.0.31 and transformers 4.56.2; see [`requirements.txt`](requirements.txt). One run takes about 20–55 minutes, and the 21 registered runs took about 10 GPU-hours.

**Data.** Datasets are not redistributed. Obtain FaceForensics++ c23, Celeb-DF v2, DFDC, DFDC Preview, DFD, WildDeepfake, DF40, UADFV and DF26 under their own licences and prepare 256 px face crops in the layout given in [`PAPER_NOTEBOOK_GUIDE.md`](notebooks/BAKD_eval/PAPER_NOTEBOOK_GUIDE.md). Teacher and backbone weights are downloaded at pinned revisions and checked by SHA-256.

**Steps.**

1. Open `notebooks/BAKD_eval/MobileNetV4_paper_final.ipynb` in Colab with a GPU runtime and choose **Run all**. Finished work is skipped after a disconnect. The `*_dryrun.ipynb` variants run the same code on tiny data.
2. Run each addendum notebook in the same way; the guide in its folder lists the prerequisites.
3. Test the statistics code with `python analysis/test_seed_stats.py` (several minutes) and the `test_*.py` files beside each addendum.

<details>
<summary>Path conventions of the post-hoc scripts</summary>

The scripts in `paper/journal/analysis/` read result files at the paths of the working repository: `work/<folder>/results/` corresponds to `results/` here (mapping in `results/README.md`) and `output/data-analysis/` to `analysis/`. Some of them, among them `q1_reanalysis.py`, `dev_confound_audit.py`, `a15_rescoring.py`, `cohort_review.py`, `review_round3.py` and `review_round5.py`, also need per-video score files that are not included; they are read from the folder named in `DRIVE_CACHE`. `test_a15_rescoring.py` needs the working-repository layout.

</details>

## Preregistration

The plan fixed H1–H5, the ±1.5-point margin, the seeds and the decision rules before any registered run, and the held-out frame lists were hash-locked on 2026-11-23 (SHA-256 `5809dd74…`). The addendum of every later training session was committed before that session ran. Addendum 13, which trained nothing, was hash-locked before its analyses but committed with their results. Addenda 13–17 have lock files with their SHA-256.

`preregistration/archive/` is a byte-identical copy of the frozen sources:

```bash
cd preregistration/archive && sha256sum -c SHA256SUMS.txt
```

Paths inside the frozen sources refer to the working layout: `input/ideas/` is `preregistration/`, `output/data-analysis/` is `analysis/`, and `work/` is `notebooks/`.

## Citation

Until the paper is public, please cite this repository; GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).

## Acknowledgements and licence

The experiments build on [GenD](https://github.com/yermandy/GenD) (teacher), [Forensics Adapter](https://github.com/OUC-VAS/ForensicsAdapter) (second teacher), the self-blended-images method of [Shiohara and Yamasaki](https://github.com/mapooon/SelfBlendedImages) (re-implemented here), [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench) data conventions, [timm](https://github.com/huggingface/pytorch-image-models), and the datasets listed above. Please cite them when you use this work.

Code is released under the [MIT License](LICENSE); figures, tables and preregistration documents under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Datasets, teachers and pretrained backbones keep their own licences.
