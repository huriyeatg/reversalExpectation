"""
figstyle.py
===========
Shared style and output helpers for every paper figure.

All paper figures are written as SVG into reversalExpectation_py/paper_figures/
(gitignored: the files are uploaded to the shared Drive folder by hand).

Conventions
-----------
- Text stays as text in the SVG (svg.fonttype = 'none'), so labels can be
  edited in Illustrator / Inkscape. Font: Arial (falls back to Helvetica /
  DejaVu Sans if Arial is not installed; the SVG still asks for Arial).
- One base font size (7 pt) and thin lines, to match journal figure specs.
- Figures are sized in millimetres (single column 89 mm, double 183 mm).
- Palette follows the project house style: ink, muted grey, primary green,
  coral and gold accents.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Repository paths ------------------------------------------------------------
PY_ROOT = Path(__file__).resolve().parents[1]          # reversalExpectation_py/
OUT_DIR = PY_ROOT / "paper_figures"                    # gitignored output folder

# Palette ---------------------------------------------------------------------
INK = "#1A2E2A"
MUTED = "#6B6F6A"
LIGHT = "#C9C9C3"
GREEN = "#2C5F2D"      # primary / chosen model
CORAL = "#C9472B"      # NE
GOLD = "#E8A33D"       # ACh
GREY = "#8A8F88"       # competing models

# Figure widths (mm) ----------------------------------------------------------
SINGLE_COL_MM = 89
DOUBLE_COL_MM = 183

BASE_FONT_PT = 7


def mm(x: float) -> float:
    """Convert millimetres to inches (matplotlib figure units)."""
    return x / 25.4


def apply_style() -> None:
    """Set the rcParams shared by all paper figures. Call before plotting."""
    plt.rcParams.update({
        # Keep text as text in the SVG so it stays editable
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": BASE_FONT_PT,
        "axes.titlesize": BASE_FONT_PT + 1,
        "axes.labelsize": BASE_FONT_PT,
        "xtick.labelsize": BASE_FONT_PT - 0.5,
        "ytick.labelsize": BASE_FONT_PT - 0.5,
        "legend.fontsize": BASE_FONT_PT - 0.5,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        # Thin lines and ticks
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        # Colours and spines
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        # Output
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.transparent": True,
    })


def save(fig, name: str, out_dir: Path = OUT_DIR) -> Path:
    """Save a figure as SVG in the paper folder and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.svg"
    fig.savefig(path, format="svg")
    plt.close(fig)
    print(f"  wrote {path.relative_to(PY_ROOT)}")
    return path
