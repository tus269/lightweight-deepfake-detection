#!/usr/bin/env python3
"""Backbone-size figure: ranked mean frame-level AUROC on CDF, DFDC, DFDCP, with backbone parameters as a column.

Other detectors: DeepfakeBench (Yan et al., NeurIPS 2023 D&B, arXiv 2307.01426v2, Table 3),
trained on FF++ c23, frame-level AUC; read cell by cell from the arXiv HTML table on 2026-12-01.
Parameters: backbone with a binary head, counted in timm (legacy_xception 20.81M, efficientnet_b4 17.55M,
efficientnet_b0 4.01M, mobilenetv4_conv_small 2.49M).
Ours and the same-pipeline EfficientNet-B0: mean over four seeds (work/BAKD_eval/paper_results/tables.md,
work/BAKD_addendum/results/addendum_results.json).
Run: python gen_fig_pareto.py   (writes fig_pareto.pdf / .png next to this file)"""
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

# One row per detector, ranked by AUROC; the parameter count is a column at the right.
# (label, params M, AUROC, group). Groups: ours, same pipeline, DeepfakeBench (published, single runs).
rows = [("MNV4-S + KD (ours)", 2.49, 74.54, "ours"), ("MNV4-S baseline", 2.49, 71.69, "base"),
        ("EfficientNet-B0 + KD", 4.01, 76.18, "eff"), ("EfficientNet-B0", 4.01, 75.80, "eff_open"),
        ("CORE", 20.81, core, "bench")] + [(lab.replace("Xception / CORE", "Xception").replace("EffNet-B4", "EfficientNet-B4"),
                                             p, a, "bench") for lab, p, a in bench]
rows.sort(key=lambda r: -r[2])
other = ("SFMFNet (its own protocol)", 6.64, 80.07)

STYLE = {"ours": dict(marker="*", s=58, color=OURS, edgecolor="white", lw=0.4),
         "base": dict(marker="o", s=20, color=BASE, edgecolor="white", lw=0.4),
         "eff": dict(marker="D", s=16, color=EFF, edgecolor="white", lw=0.4),
         "eff_open": dict(marker="D", s=16, facecolor="white", edgecolor=EFF, lw=0.8),
         "bench": dict(marker="o", s=16, color=OTHER, edgecolor="white", lw=0.4)}
TXT = {"ours": OURS, "base": INK, "eff": EFF, "eff_open": EFF, "bench": SLATE}

n = len(rows)
ypos = list(range(n + 1, 1, -1))                 # top row first; row 0 is the other-protocol row, after a gap
fig, ax = plt.subplots(figsize=(3.45, 2.75))
fig.subplots_adjust(left=0.34, right=0.86, top=0.91, bottom=0.13)
XLO, XHI = 71.0, 81.0
for y in ypos:
    ax.axhline(y, color=GRID, lw=0.5, zorder=0)
ax.axhline(0, color=GRID, lw=0.5, zorder=0)
for (lab, p, a, g), y in zip(rows, ypos):
    ax.scatter(a, y, zorder=3, **STYLE[g])
    ax.text(a + 0.25, y, f"{a:.1f}" + (" (+2.9 over baseline)" if g == "ours" else ""), fontsize=6.3, color=TXT[g],
            va="center", ha="left")
    ax.text(XHI + 0.4, y, f"{p:.1f}", fontsize=6.6, color=TXT[g], va="center", ha="right", clip_on=False)
# distillation gain of MNV4-S, drawn inside its own row: open circle = the baseline, line = the gain
yk = ypos[[r[0] for r in rows].index("MNV4-S + KD (ours)")]
ax.plot([71.69, 74.54], [yk, yk], color=OURS, lw=0.9, zorder=2, solid_capstyle="butt")
ax.scatter(71.69, yk, marker="o", s=14, facecolor="white", edgecolor=OURS, lw=0.8, zorder=3)
# a different evaluation protocol, set apart below a dashed rule
ax.axhline(1.0, color=MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
ax.scatter(other[2], 0, marker="^", s=20, color=SLATE, edgecolor="white", lw=0.4, zorder=3)
ax.text(other[2] - 0.25, 0, f"{other[2]:.1f}", fontsize=6.3, color=SLATE, va="center", ha="right")
ax.text(XHI + 0.4, 0, f"{other[1]:.1f}", fontsize=6.6, color=SLATE, va="center", ha="right", clip_on=False)

labels = [r[0] for r in rows] + [other[0]]
ax.set_yticks(ypos + [0], labels)
for t, g in zip(ax.get_yticklabels(), [r[3] for r in rows] + ["bench"]):
    t.set_color(TXT[g])
    if g == "ours":
        t.set_fontweight("bold")
ax.tick_params(axis="y", length=0, pad=3)
ax.spines["left"].set_visible(False)
ax.set_xlim(XLO, XHI)
ax.set_ylim(-0.7, n + 1.7)
ax.set_xticks(range(72, 82, 2))
ax.set_xlabel("Mean frame-level AUROC, 3 OOD sets (%)", color=INK, labelpad=2)
ax.text(XHI + 0.4, n + 2.0, "Params (M)", fontsize=6.6, color=INK, ha="right", va="bottom", clip_on=False)

for ext in ("pdf", "png"):
    fig.savefig(HERE / f"fig_pareto.{ext}", pad_inches=0.02)
plt.close(fig)
print("wrote fig_pareto.pdf / .png")
