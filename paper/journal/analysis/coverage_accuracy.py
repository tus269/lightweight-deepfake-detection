"""Coverage-accuracy of S1 baseline and KD students when uncertain videos are deferred (post hoc).

A video is decided only when its mean p(fake) lies outside [0.5 - b, 0.5 + b]; the rest are
deferred to a human. For each band half-width b we report, per arm and averaged over the four
S1 seeds and the three development sets (CelebDFv2, DFDC, DFDCP):
  coverage  = share of videos decided,
  accuracy  = accuracy on decided videos,
  fpr       = share of decided real videos labelled fake.
Scoring only: reads the frozen frame-level score files, retrains nothing.

Usage: set DRIVE_CACHE to the folder that holds a7_eval/ (as for q1_reanalysis.py), then
    python coverage_accuracy.py
Writes coverage_accuracy.json and figures/fig_coverage.{pdf,png} next to this script's parent.
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
CACHE = pathlib.Path(os.environ.get("DRIVE_CACHE", "drive_cache"))
SETS = ("CelebDFv2", "DFDC", "DFDCP")
ARMS = ("E0", "KD")
SEEDS = (123, 456, 789, 2026)
BANDS = np.round(np.arange(0.0, 0.401, 0.05), 2)  # wider bands leave too few real videos


def video_scores(ds: str) -> pd.DataFrame:
    cols = [f"{a}#s{s}@best" for a in ARMS for s in SEEDS]
    df = pd.read_csv(CACHE / "a7_eval" / f"{ds}.csv.gz", usecols=["video", "label"] + cols)
    return df.groupby(["video", "label"], as_index=False)[cols].mean()


def curve(y: np.ndarray, p: np.ndarray) -> list[dict]:
    out = []
    for b in BANDS:
        keep = np.abs(p - 0.5) > b if b > 0 else np.ones_like(p, dtype=bool)
        yk, pk = y[keep], p[keep] >= 0.5
        real = yk == 0
        out.append({
            "band": float(b),
            "coverage": float(keep.mean()),
            "accuracy": float((pk == (yk == 1)).mean()) if keep.any() else float("nan"),
            "fpr": float(pk[real].mean()) if real.any() else float("nan"),
        })
    return out


def main() -> None:
    per = {a: [] for a in ARMS}
    for ds in SETS:
        vt = video_scores(ds)
        y = vt["label"].to_numpy()
        for a in ARMS:
            for s in SEEDS:
                per[a].append(curve(y, vt[f"{a}#s{s}@best"].to_numpy()))
    res = {}
    for a in ARMS:
        rows = []
        for i, b in enumerate(BANDS):
            vals = {k: float(np.nanmean([c[i][k] for c in per[a]])) for k in ("coverage", "accuracy", "fpr")}
            rows.append({"band": float(b), **vals})
        res[a] = rows
    (HERE / "coverage_accuracy.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    import matplotlib.pyplot as plt
    import figstyle  # noqa: F401  shared paper style
    from figstyle import OURS, BASE

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.75), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.88, bottom=0.25, wspace=0.38)
    for a, c, mk, lab in (("E0", BASE, "s", "Baseline"), ("KD", OURS, "o", "KD (gated)")):
        cov = [r["coverage"] * 100 for r in res[a]]
        for ax, key in zip(axes, ("accuracy", "fpr")):
            ax.plot(cov, [r[key] * 100 for r in res[a]], color=c, marker=mk, ms=2.5, lw=1.1, label=lab)
    for ax, t in zip(axes, ("(a) accuracy on decided", "(b) real videos called fake")):
        ax.set_title(t, fontsize=6.8, loc="left", pad=2)
        ax.set_ylabel("%", fontsize=6.5, labelpad=1)
        ax.tick_params(length=2, pad=1.5, labelsize=6)
    axes[1].set_ylim(0, 60)
    fig.supxlabel("videos decided (%); the rest deferred", fontsize=6.6, y=0.03)
    axes[1].legend(frameon=False, fontsize=6, loc="lower right", handlelength=1.4)
    out = HERE.parent / "figures" / "fig_coverage"
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}.png", dpi=300)
    for a in ARMS:
        print(a, [(r["band"], round(r["coverage"] * 100, 1), round(r["accuracy"] * 100, 1), round(r["fpr"] * 100, 1))
                  for r in res[a]])


if __name__ == "__main__":
    main()
