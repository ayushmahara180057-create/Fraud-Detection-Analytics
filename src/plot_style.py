"""
One chart style for the whole project, so every figure looks like it belongs together.

Colours come from a categorical palette that was checked for colour-blind safety
(the first slots are validated against each other on a white background):

    blue   #257de0  -> legitimate transactions
    orange #f47230  -> fraud (the ACTUAL historical label)

The light orange has low contrast on white, so charts always add direct text labels
instead of relying on colour alone. Text is never drawn in a data colour.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from src import config

# Categorical palette, fixed order (never cycled or reordered).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = {"legitimate": SERIES[0], "fraud": SERIES[1]}

# Chart chrome: dark text, grey secondary text, hairline grid, light axis line.
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def apply_style() -> None:
    """Set matplotlib defaults: quiet axes and grid, readable text, fixed colour order."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 110,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "font.size": 10,
        "text.color": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelcolor": INK_SECONDARY,
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })


def save_figure(fig: plt.Figure, name: str, folder: Path = config.FIGURES_DIR) -> Path:
    """Save a figure as PNG in reports/figures/ and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path
