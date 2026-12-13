#!/usr/bin/env python3
"""Fig. 3 of the ICIP manuscript: backbone parameters vs. mean frame-level AUROC on CDF, DFDC, DFDCP.

Other detectors: DeepfakeBench (Yan et al., NeurIPS 2023 D&B, arXiv 2307.01426v2, Table 3),
trained on FF++ c23, frame-level AUC; read cell by cell from the arXiv HTML table on 2026-12-01.
Parameters: backbone with a binary head, counted in timm (legacy_xception 20.81M, efficientnet_b4 17.55M,
efficientnet_b0 4.01M, mobilenetv4_conv_small 2.49M).
Ours and the same-pipeline EfficientNet-B0: mean over four seeds (work/BAKD_eval/paper_results/tables.md,
work/BAKD_addendum/results/addendum_results.json).
Run: python gen_fig_icip_pareto.py   (writes fig_icip_pareto.pdf / .png next to this file)"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
INK, SLATE, MUTED, GRID = "#1E293B", "#475569", "#64748B", "#E2E8F0"
OTHER, OURS, BASE, EFF = "#94A3B8", "#0F766E", "#64748B", "#A23B72"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.7, "pdf.fonttype": 42, "savefig.dpi": 300,
})

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'journal' / 'analysis'))
from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)


def avg(*v):
    return sum(v) / len(v)


# (label, params M, CDF, DFDC, DFDCP)
bench = [
    ("Xception / CORE", 20.81, avg(73.65, 70.77, 73.74)),
    ("F3Net", 20.81, avg(73.52, 70.21, 73.54)),
    ("FFD", 20.81, avg(74.35, 70.29, 74.26)),
    ("SRM", 20.81, avg(75.52, 69.95, 74.08)),
    ("SPSL", 20.81, avg(76.50, 70.40, 74.08)),
    ("UCF", 20.81, avg(75.27, 71.91, 75.94)),
    ("EffNet-B4", 17.55, avg(74.87, 69.55, 72.83)),
]
core = avg(74.28, 70.49, 73.41)  # plotted under the shared Xception / CORE label

fig, ax = plt.subplots(figsize=(3.45, 2.45))
fig.subplots_adjust(left=0.14, right=0.77, top=0.96, bottom=0.16)
ax.set_xscale("log")
YLO, YHI = 71.2, 77.0

# DeepfakeBench detectors: points at their own position, names in an evenly spaced column to the right
for lab, p, a in bench:
    ax.scatter(p, a, s=16, color=OTHER, edgecolor="white", lw=0.5, zorder=3)
ax.scatter(20.81, core, s=16, color=OTHER, edgecolor="white", lw=0.5, zorder=3)
col = sorted(bench, key=lambda t: t[2])
ys = [72.05 + i * 0.52 for i in range(len(col))]
for (lab, p, a), yl in zip(col, ys):
    ax.annotate(lab, (p, a), xytext=(1.04, (yl - YLO) / (YHI - YLO)), textcoords="axes fraction",
                fontsize=6.0, color=SLATE, ha="left", va="center", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", lw=0.35, color="#B8C2CE", shrinkA=0, shrinkB=2.5,
                                ))
ax.text(1.04, (ys[-1] + 0.62 - YLO) / (YHI - YLO), "DeepfakeBench", transform=ax.transAxes,
        fontsize=6.0, color=INK, ha="left", va="center", fontweight="bold")

# same-pipeline EfficientNet-B0 (four seeds)
ax.scatter(4.01, 75.80, s=22, marker="D", facecolor="white", edgecolor=EFF, lw=0.9, zorder=4)
ax.scatter(4.01, 76.18, s=22, marker="D", color=EFF, edgecolor="white", lw=0.5, zorder=4)
ax.annotate("EffNet-B0 + KD", (4.01, 76.18), xytext=(6, 2), textcoords="offset points",
            fontsize=6.2, color=EFF, va="center", ha="left")
ax.annotate("EffNet-B0", (4.01, 75.80), xytext=(6, -2), textcoords="offset points",
            fontsize=6.2, color=EFF, va="center", ha="left")

# SFMFNet, quoted from its paper (own protocol, 6.64M parameters; mean 80.07 lies above the axis)
ax.scatter(6.64, YHI - 0.06, s=20, marker="^", color=SLATE, edgecolor="white", lw=0.4, zorder=4,
           clip_on=False)
ax.annotate("SFMFNet, own protocol: 80.1", (6.64, YHI - 0.06), xytext=(5, -0.5),
            textcoords="offset points", fontsize=6.0, color=SLATE, va="center", ha="left")

# MobileNetV4-S baseline -> ours
ax.scatter(2.49, 71.69, s=26, color=BASE, edgecolor="white", lw=0.5, zorder=4)
ax.scatter(2.49, 74.54, s=60, marker="*", color=OURS, edgecolor="white", lw=0.4, zorder=5)
ax.annotate("", xy=(2.49, 74.30), xytext=(2.49, 71.95),
            arrowprops=dict(arrowstyle="-|>", color=OURS, lw=1.0, mutation_scale=7), zorder=4)
ax.annotate("MNV4-S baseline", (2.49, 71.69), xytext=(6, -1), textcoords="offset points",
            fontsize=6.2, color=SLATE, va="center")
ax.annotate("MNV4-S + KD", (2.49, 74.54), xytext=(6, 1), textcoords="offset points",
            fontsize=6.4, color=OURS, va="center")

ax.set_xlim(1.6, 30)
ax.set_ylim(YLO, YHI)
ax.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Backbone parameters (M, log scale)", color=INK, labelpad=2)
ax.set_ylabel("Mean frame AUROC (%)", color=INK, labelpad=2)
ax.tick_params(length=2.2, pad=2, colors=SLATE)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_icip_pareto.{ext}", pad_inches=0.02)
plt.close(fig)
print("wrote fig_icip_pareto.pdf / .png")
