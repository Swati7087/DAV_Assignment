"""
Shared plot style so that every figure uses the same colours for the same scaler.
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

from .config import FIGURES_DIR

# One fixed colour + marker per scaler (colour-blind-checked palette; markers give a
# second cue so the lines can be told apart without colour).
SCALER_COLORS = {
    "none": "#8c8c8c",     # grey = baseline
    "minmax": "#257de0",   # blue
    "zscore": "#f47230",   # orange
    "robust": "#00b894",   # aqua
    "decimal": "#f2a600",  # yellow
}
SCALER_MARKERS = {"none": "x", "minmax": "o", "zscore": "s", "robust": "^", "decimal": "D"}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 2,
    "legend.frameon": False,
})


def save_figure(fig, filename):
    path = FIGURES_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  saved figure:", path.name)
