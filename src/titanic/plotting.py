"""Shared plotting style so every figure in the project looks consistent."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

# Palette (validated categorical order; first two slots are CVD-safe as a pair)
BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e5e5e5"
REFERENCE = "#9c9c9c"

# Outcome colours: identity follows the entity in every chart.
SURVIVED = BLUE
DIED = ORANGE

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"


def set_style() -> None:
    """Apply the project-wide matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10.5,
            "text.color": TEXT,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.edgecolor": GRID,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "lines.linewidth": 2,
        }
    )


def rate_bars(
    df: pd.DataFrame,
    by: str,
    ax: plt.Axes,
    target: str = "Survived",
    order: list | None = None,
    title: str | None = None,
    color: str = BLUE,
    min_count: int = 0,
) -> plt.Axes:
    """Bar chart of the survival rate per category, labelled with rate and n.

    A dashed line marks the average rate over the plotted rows as a reference.
    """
    stats = df.groupby(by, observed=True)[target].agg(["mean", "size"])
    stats = stats[stats["size"] >= min_count]
    if order is not None:
        stats = stats.reindex([o for o in order if o in stats.index])
    labels = [f"{i}\n(n={n})" for i, n in zip(stats.index, stats["size"], strict=True)]

    bars = ax.bar(labels, stats["mean"], color=color, width=0.62, edgecolor="white", linewidth=2)
    for bar, rate in zip(bars, stats["mean"], strict=True):
        x = bar.get_x() + bar.get_width() / 2
        ax.text(
            x,
            rate + 0.02,
            f"{rate:.0%}",
            ha="center",
            va="bottom",
            fontsize=10,
            color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )

    overall = df[target].mean()
    ax.axhline(overall, color=REFERENCE, linestyle=(0, (4, 3)), linewidth=1.2, zorder=0.5)
    ax.text(
        1.0,
        overall,
        f" average {overall:.0%}",
        transform=ax.get_yaxis_transform(),
        va="center",
        ha="left",
        fontsize=8.5,
        color=TEXT_MUTED,
    )

    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="x", pad=6, labelsize=9.5)
    ax.set_xlabel("")
    ax.set_ylabel("Survival rate")
    if title:
        ax.set_title(title)
    return ax


def save(fig: plt.Figure, name: str) -> Path:
    """Save a figure into reports/figures and return its path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path
