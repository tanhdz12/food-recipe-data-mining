"""Save tables and figures in one place and print tables to the log."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FIGURES, RESULTS

sys.stdout.reconfigure(encoding="utf-8")
INK, MUTED, GRID = "#1f2933", "#66727f", "#e3e7eb"
COLORS = ["#2a6fbb", "#d9822b", "#2e8b6f", "#b2476b", "#7a68b3", "#8a8f98"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 180, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=COLORS)})


def save_table(df, name, digits=4):
    df.to_csv(RESULTS / f"{name}.csv", index=False, float_format=f"%.{digits}f")
    print(f"\n[{name}]\n{df.to_string(index=False, max_rows=40, float_format=lambda v: f'{v:.{digits}f}')}")


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print("figure:", name)
