"""Shared figure style for the IEEE Access version (imported by every figure script).

One sans-serif typeface (Arial/Helvetica), black axes and black labels, no fills except the ±1.5 margin band, and a
small muted palette that keeps distinct lightness steps, so it also reads in greyscale print:
  OURS (steel blue)     distillation into MobileNetV4-S
  BASE (grey)           MobileNetV4-S without a teacher, baselines
  EFF (ochre)           EfficientNet-B0 rows
  MNV3_C (sage green)   MobileNetV3-Large rows
  WARM (brick)          warnings only: confound flags, missed fakes
Colour marks data only; tick labels and annotations stay black or grey.
Importing the module applies the rcParams; the colour names override the scripts' local definitions.
"""
import matplotlib.pyplot as plt

INK = "#000000"        # text, axes
SLATE = "#404040"      # secondary text
MUTED = "#808080"      # reference lines, minor labels
GRID = "#E5E5E5"
HAIR = "#BFBFBF"
BAND = "#EDEDED"       # ±1.5 margin band
OURS = "#2B5C8A"
BASE = "#7A7A7A"
EFF = "#B5722F"
MNV3_C = "#5E8C5B"
WARM = "#A63D2E"
BLUE = OURS
OTHER = "#B3B3B3"      # literature methods (Pareto plot)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7,
    "axes.titlesize": 7, "axes.titleweight": "normal", "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": False, "lines.linewidth": 1.0, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "axes.unicode_minus": True,
})
