#!/usr/bin/env python3
"""Forest plot of every estimate of the distillation gain on MNV4-S (3-OOD) and of the baseline shifts
between seeds and sessions. Reads the frozen result files of Addenda 7 to 10 and the session drifts of
Addenda 12, 14 and 17 (a14_reml.py). Writes ../figures/fig_replication.

Run:  python gen_fig_replication.py
      python gen_fig_replication.py --kd-shifts DIR   (panel b with the KD shift of every session, written to DIR)
      python gen_fig_replication.py --compact DIR     (single-column version: baseline and KD shift share a row in panel b)
      python gen_fig_replication.py --compact DIR --focus   (the same without S8 and the three-session REML)
      python gen_fig_replication.py --compact DIR --means5  (adds the five-session mean and S10 logit-only KD, drops the
                                                             three-session REML)"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from matplotlib.transforms import blended_transform_factory as blend

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE.parent / "figures"
W = ROOT / "work"


def load(n):
    return json.load(open(W / f"BAKD_addendum{n}" / "results" / f"addendum{n}_results.json"))


A7, A8, A9, A10 = load(7), load(8), load(9), load(10)

INK, SLATE, MUTED, GRID = "#1E293B", "#475569", "#94A3B8", "#E2E8F0"
OURS, BASE, BAND = "#0F766E", "#64748B", "#EEF2F6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.7, "xtick.color": SLATE, "ytick.color": INK,
    "axes.labelcolor": INK, "pdf.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": True,
})

from figstyle import *  # noqa: E402,F401,F403  shared journal style (overrides the local palette)


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


Q1R = json.load(open(HERE / "q1_reanalysis.json"))
A14 = json.load(open(W / "BAKD_addendum14" / "results" / "controls" / "addendum14_controls_results.json"))
REML_M = Q1R["crossed_reml"]["matched_S1_S6_S7"]

c7 = A7["contrasts_3ood"]["KD - E0"]
s1_d = list(c7["confirmatory"]["per_seed"])
s6_d = list(c7["new"]["per_seed"])
s7_d = list(A8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"])
from a14_reml import DRIFT  # noqa: E402  per-seed session-drift deltas of S10, S11, S13 (Addenda 12, 14, 17)

REML5 = json.load(open(HERE / "a14_reml.json"))["five_sessions_registered"]


def later(sess):
    """KD - E0 per seed in a later session: S1 difference plus the KD and E0 drift deltas."""
    return [d + k - e for d, k, e in zip(s1_d, DRIFT[sess]["KD"], DRIFT[sess]["E0"])]


s10_d, s11_d, s13_d = later("A12"), later("A14B"), later("A17A")
gains = [  # label, per-seed differences or tuple(m, lo, hi), marker style
    ("S1, registered", s1_d, "o"),
    ("S1, final epoch", A9["final_epoch_3ood"]["KD - E0"]["per_seed"], "o"),
    ("S6, new seeds (101–404)", s6_d, "o"),
    ("S7, rerun", s7_d, "o"),
    ("S10, deterministic kernels", s10_d, "o"),
    ("S11, rerun, seed-first", s11_d, "o"),
    ("S13, rerun, arm-first", s13_d, "o"),
    ("Crossed REML, S1, S6, S7", (REML_M["beta_kd"], REML_M["t_ci90_df_sess"][0], REML_M["t_ci90_df_sess"][1]), "D"),
    ("Crossed REML, + S10, S11", (REML5["beta_kd"], REML5["t_ci90_df_sess"][0], REML5["t_ci90_df_sess"][1]), "D"),
    ("Replications only (4 sessions)", [float(np.mean(x)) for x in (s6_d, s7_d, s10_d, s11_d)], "D"),
    ("All replications (5 sessions)", [float(np.mean(x)) for x in (s6_d, s7_d, s10_d, s11_d, s13_d)], "D"),
    ("S10, logit-only, GenD", A14["secondary"]["KDL-G-D - E0-D (ood3)"]["per_seed"], "o"),
    ("S8, SRM stem: KD − SRM", A9["contrasts_3ood"]["SRM-KD - SRM"]["per_seed"], "o"),
    ("S9, logit-only, GenD", A10["contrasts_3ood"]["KDL-G - E0-S"]["per_seed"], "o"),
    ("S9, logit-only, FA", A10["contrasts_3ood"]["KDL-FA - E0-S"]["per_seed"], "o"),
]
shifts = [
    ("Baseline, S6 − S1 (unpaired)", None, "D"),
    ("Baseline, S7 − S1", A8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"], "o"),
    ("Baseline, S9 − S1", A10["session_drift_3ood"]["E0-S - E0"]["per_seed"], "o"),
    ("Baseline, S10 − S1", DRIFT["A12"]["E0"], "o"),
    ("Baseline, S11 − S1", DRIFT["A14B"]["E0"], "o"),
    ("Baseline, S13 − S1", DRIFT["A17A"]["E0"], "o"),
    ("KD, S7 − S1", A8["reproducibility_3ood"]["KD-W - KD @best"]["per_seed"], "o"),
]
m7 = A7["mean_3ood_auroc"]
ALL_KD = "--kd-shifts" in sys.argv
if ALL_KD:
    OUT = Path(sys.argv[sys.argv.index("--kd-shifts") + 1]).resolve()
    shifts = shifts[:-1] + [("KD, S6 − S1 (unpaired)", None, "D"), shifts[-1]] + [
        (f"KD, {s} − S1", DRIFT[k]["KD"], "o") for s, k in (("S10", "A12"), ("S11", "A14B"), ("S13", "A17A"))]

def compact(out, focus=False, means5=False):
    """Single-column version drawn at print size (3.5 in), so that no text falls below 6.5 pt."""
    g = dict((lab, d) for lab, d, _ in gains)
    rows = [("S1, registered", "S1, registered"), ("S1, final epoch", "S1, final epoch"), None,
            ("S6, four new seeds", "S6, new seeds (101–404)"), ("S7, rerun", "S7, rerun"),
            ("S10, deterministic", "S10, deterministic kernels"), ("S11, rerun, seed-first", "S11, rerun, seed-first"),
            ("S13, rerun, arm-first", "S13, rerun, arm-first"), None,
            ("Mean of S6, S7, S10, S11", "Replications only (4 sessions)"),
            ("REML, adding S1", "Crossed REML, + S10, S11"), ("REML, S1, S6, S7", "Crossed REML, S1, S6, S7"), None,
            ("S9, logit-only, GenD", "S9, logit-only, GenD"), ("S9, logit-only, FA", "S9, logit-only, FA"),
            ("S8, SRM stem", "S8, SRM stem: KD − SRM")]
    if focus:
        rows = [r for r in rows if r is None or r[0] not in ("REML, S1, S6, S7", "S8, SRM stem")]
    if means5:
        rows = [r for r in rows if r is None or r[0] != "REML, S1, S6, S7"]
        i = [r[0] if r else None for r in rows].index("Mean of S6, S7, S10, S11")
        rows.insert(i + 1, ("Mean of all five", "All replications (5 sessions)"))
        i = [r[0] if r else None for r in rows].index("S9, logit-only, FA")
        rows.insert(i, ("S10, logit-only, GenD", "S10, logit-only, GenD"))
    head = "Mean of S6, S7, S10, S11"
    kd, e0 = OURS, "#C2570C"
    ys, y = [], 0.0
    for r in rows:
        ys.append(y)
        y += 0.45 if r is None else 1.0
    e0_s = {"S7": A8["reproducibility_3ood"]["E0-W - E0 @best"]["per_seed"],
            "S9": A10["session_drift_3ood"]["E0-S - E0"]["per_seed"],
            "S10": DRIFT["A12"]["E0"], "S11": DRIFT["A14B"]["E0"], "S13": DRIFT["A17A"]["E0"]}
    kd_s = {"S7": A8["reproducibility_3ood"]["KD-W - KD @best"]["per_seed"],
            "S10": DRIFT["A12"]["KD"], "S11": DRIFT["A14B"]["KD"], "S13": DRIFT["A17A"]["KD"]}
    f = plt.figure(figsize=(3.5, 2.85 if focus else 3.1))
    left, width = 0.335, 0.365
    a = f.add_axes([left, 0.415, width, 0.535])
    b = f.add_axes([left, 0.095, width, 0.255])
    for ax in (a, b):
        ax.axvspan(-1.5, 1.5, color="#E9EDF2", zorder=0, lw=0)
        ax.axvline(0, color="#64748B", lw=0.7, zorder=1)
        ax.set_xlim(-2.4, 5.2)
        ax.set_xticks([-2, 0, 2, 4])
        ax.tick_params(axis="y", length=0, pad=3)
        ax.tick_params(axis="x", length=2, pad=1.5, labelsize=6.8)
        ax.grid(False)
    fmt = lambda v: f"{v:+.2f}".replace("-", "−")  # noqa: E731
    for r, y in zip(rows, ys):
        if r is None:
            continue
        lab, key = r
        d = g[key]
        m, lo, hi = d if isinstance(d, tuple) else t90(d)
        pooled = lab.startswith(("Mean", "REML"))
        bold = "bold" if lab in (head, "S1, registered") else "normal"
        a.plot([lo, hi], [y, y], color=kd, lw=2.0 if lab == head else 1.3, solid_capstyle="round", zorder=3)
        a.plot(m, y, marker="D" if pooled else "o", ms=4.6, color=kd if lo > 1.5 else "white", mec=kd, mew=1.0, zorder=4)
        a.text(-0.03, y, lab, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=6.8, color=INK,
               fontweight=bold)
        a.text(1.03, y, f"{fmt(m)} [{lo:.2f}, {hi:.2f}]".replace("-", "−"), transform=a.get_yaxis_transform(),
               ha="left", va="center", fontsize=6.6, color=INK, fontweight=bold)
    a.set_yticks([])
    a.set_xticklabels([])
    a.set_ylim(ys[-1] + 0.65, -0.65)
    sess = ["S6", "S7", "S9", "S10", "S11", "S13"]
    for i, s in enumerate(sess):
        vals = []
        for src, col, dy, arm in ((e0_s, e0, -0.17, "E0"), (kd_s, kd, 0.17, "KD")):
            if s == "S6":  # other seeds than S1: difference of means, no paired interval
                m = m7[arm]["new"] - m7[arm]["confirmatory"]
            elif s in src:
                m, lo, hi = t90(src[s])
                b.plot([lo, hi], [i + dy] * 2, color=col, lw=1.3, solid_capstyle="round", zorder=3)
            else:
                vals.append("n/a")
                continue
            b.plot(m, i + dy, marker="s" if arm == "E0" else "o", ms=4.0, color=col, mec="white", mew=0.5, zorder=4)
            vals.append(fmt(m))
        b.text(-0.03, i, f"{s} − S1", transform=b.get_yaxis_transform(), ha="right", va="center", fontsize=6.8, color=INK)
        for v, x, col in ((vals[0], 1.20, e0), (vals[1], 1.50, kd)):
            b.text(x, i, v, transform=b.get_yaxis_transform(), ha="center", va="center", fontsize=6.6, color=col)
    b.set_yticks([])
    b.set_ylim(len(sess) - 0.45, -0.55)
    b.set_xlabel("Difference in 3-OOD video AUROC (points)", fontsize=7.0, labelpad=2)
    for ax, t in ((a, "(a) KD gain over the baseline"), (b, "(b) Shift from S1")):
        top = ax.get_position().y1 + 0.012
        f.text(0.005, top, t, fontsize=7.2, fontweight="bold", color=INK, ha="left", va="bottom")
    f.text(left + width * 1.03, a.get_position().y1 + 0.012, "Mean [90% CI]", fontsize=6.6, color=SLATE, va="bottom")
    for x, t, col in ((1.20, "Baseline", e0), (1.50, "KD", kd)):
        f.text(left + width * x, b.get_position().y1 + 0.012, t, fontsize=6.6, fontweight="bold", color=col, ha="center",
               va="bottom")
    f.savefig(Path(out) / "fig_replication.pdf", bbox_inches=None)


if "--compact" in sys.argv:
    compact(sys.argv[sys.argv.index("--compact") + 1], "--focus" in sys.argv, "--means5" in sys.argv)
    sys.exit()

gains = [g for g in gains if g[0] not in ("All replications (5 sessions)", "S10, logit-only, GenD")]
fig = plt.figure(figsize=(3.55, 3.95 if ALL_KD else 4.35))
gs = fig.add_gridspec(2, 1, height_ratios=[len(gains) + 1.0, len(shifts) + 0.9], hspace=0.25 if ALL_KD else 0.33)
rng = np.random.default_rng(3)
XL = (-2.6, 6.2)


def panel(ax, rows, title, colour, divs=()):
    n = len(rows)
    ax.axvspan(-1.5, 1.5, color=BAND, zorder=0, lw=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    ax.axvline(1.5, color=MUTED, lw=0.45, ls=(0, (2, 2)), zorder=1)
    for i, (lab, d, mk) in enumerate(rows):
        y = n - 1 - i
        if d is None:
            arm = "KD" if lab.startswith("KD") else "E0"
            v = m7[arm]["new"] - m7[arm]["confirmatory"]
            ax.plot(v, y, marker=mk, ms=3.8, mfc="white", mec=colour, mew=0.95, zorder=4)
            txt = f"{v:+.2f} (means)"
        elif isinstance(d, tuple):
            m, lo, hi = d
            strong = lo > 1.5
            ax.plot([lo, hi], [y, y], color=colour, lw=1.35, solid_capstyle="round", zorder=3)
            ax.plot(m, y, marker=mk, ms=4.1, color=colour if strong else "white", mec=colour, mew=0.95, zorder=4)
            txt = f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"
        else:
            m, lo, hi = t90(d)
            ax.scatter(np.asarray(d), y + rng.uniform(-0.14, 0.14, len(d)), s=5.2, color=colour, alpha=0.35,
                       lw=0, zorder=2)
            strong = lo > 1.5
            ax.plot([lo, hi], [y, y], color=colour, lw=1.35 if mk != "o" else 1.2, solid_capstyle="round", zorder=3)
            ax.plot(m, y, marker=mk, ms=4.2 if mk == "o" else 4.0, color=colour if strong else "white",
                    mec=colour, mew=0.95, zorder=4)
            txt = f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"
        if ALL_KD:
            ax.text(1.02, y, txt.replace("-", "−"), transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=6.0, color=INK)
        if i in divs:
            ax.axhline(y - 0.5, color=GRID, lw=0.75, ls="--", zorder=1)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.15)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", length=2, pad=1.5, labelsize=6.2)
    ax.set_ylim(-0.6, n - 0.3)
    ax.set_xlim(*XL)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    # Place title cleanly ABOVE the axes box so it never touches the gray +-1.5 band
    ax.text(0.012, n - 0.05, title, transform=blend(fig.transFigure, ax.transData),
            fontsize=6.8, color=INK, ha="left", va="bottom", zorder=6)
    ax.set_xticks([-2, 0, 2, 4, 6])


ax1 = fig.add_subplot(gs[0])
panel(ax1, gains, "(a) Distillation gain on MNV4-S", OURS, divs=(1, 6, 9))
ax1.text(1.5, len(gains) - 0.05, "+1.5", fontsize=5.8, color=SLATE, ha="center", va="bottom", zorder=6)
ax2 = fig.add_subplot(gs[1])
panel(ax2, shifts, "(b) Cross-session baseline and KD shifts", BASE)
ax2.set_xlabel("Δ 3-OOD video AUROC (points)", fontsize=6.6)
fig.subplots_adjust(left=0.39 if ALL_KD else 0.42, right=0.735 if ALL_KD else 0.97, top=0.945, bottom=0.085)
if ALL_KD:
    for a, k in ((ax1, len(gains)), (ax2, len(shifts))):
        a.text(1.02, k - 0.05, "mean [90% CI]", transform=a.get_yaxis_transform(), fontsize=5.8, color=SLATE, va="bottom")
for ext in (("pdf",) if ALL_KD else ("pdf", "png")):
    fig.savefig(OUT / f"fig_replication.{ext}", pad_inches=0.02)
for lab, d, _ in gains + shifts:
    if isinstance(d, tuple):
        print(f"{lab:42s} {d[0]:+.2f} [{d[1]:.2f}, {d[2]:.2f}]")
    elif d is not None:
        print(f"{lab:42s} {t90(d)[0]:+.2f} [{t90(d)[1]:.2f}, {t90(d)[2]:.2f}]")
