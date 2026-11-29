"""Dark 'data-journalism' chart theme used by every figure in this repo."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, PANEL, TEXT, MUTED = "#0B1020", "#121A33", "#E6E9F2", "#8A93B2"
CORAL, MINT, GOLD = "#FF6B6B", "#4FD1C5", "#F6C453"


def apply() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#232C4D", "grid.linewidth": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "font.size": 10.5, "savefig.dpi": 200, "legend.frameon": False,
    })


def headline(fig, title: str, subtitle: str) -> None:
    fig.text(0.015, 0.965, title, fontsize=14, fontweight="bold", color=TEXT, va="top")
    fig.text(0.015, 0.905, subtitle, fontsize=10, color=MUTED, va="top")


def source(fig, text: str = "Source: University of Michigan, BLS, BEA, Freddie Mac via FRED · Analysis: S. Z. Fatima") -> None:
    fig.text(0.015, 0.015, text, fontsize=8, color=MUTED)
