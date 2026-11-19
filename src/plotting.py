"""Shared chart style for every figure in results/ (PNG, light background, slide-ready).

Colours come from a colour-blind-validated categorical palette used in a FIXED
order (series 1 is always blue, series 2 orange, ...). Magnitudes use a single
blue ramp. Every chart is also saved as a CSV/Markdown table next to it, so no
number is communicated by colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SURFACE, INK, INK_2, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

BLUES = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 11, "text.color": INK,
        "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "legend.frameon": False, "legend.fontsize": 10, "lines.linewidth": 2, "lines.markersize": 7,
    })


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def _title(ax, title: str, subtitle: str | None) -> None:
    """Bold title with an optional grey subtitle line underneath (never overlapping)."""
    ax.set_title(title, pad=24 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.012, subtitle, transform=ax.transAxes, color=INK_2, fontsize=10, va="bottom")


def grouped_bars(categories: list[str], series: dict[str, list[float]], title: str, ylabel: str,
                 path: Path, ylim: tuple[float, float] | None = (0, 1.0), subtitle: str | None = None) -> Path:
    """Categories on x, one bar per series (metric) in fixed palette order."""
    apply_style()
    n = len(series)
    width = 0.8 / max(n, 1)
    x = np.arange(len(categories))
    fig, ax = plt.subplots(figsize=(max(6.5, 1.25 * len(categories) + 2), 4.2))
    for i, (name, values) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * width, values, width * 0.92, label=name, color=SERIES[i],
               edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_xticks(x, categories)
    if len(categories) > 5 or max(len(c) for c in categories) > 14:
        ax.tick_params(axis="x", labelrotation=20)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    _title(ax, title, subtitle)
    if n > 1:
        ax.legend(ncol=min(n, 4), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return save(fig, path)


def heatmap(matrix: np.ndarray, row_labels: list[str], col_labels: list[str], title: str, path: Path | None,
            xlabel: str = "", ylabel: str = "", fmt: str = "{:.2f}", vmin: float = 0.0, vmax: float = 1.0,
            ax=None):
    """Sequential single-hue heatmap with the value printed in each (few) cells."""
    apply_style()
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(1.0 * len(col_labels) + 2.5, 0.6 * len(row_labels) + 1.8))
    ax.imshow(matrix, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    mid = vmin + 0.55 * (vmax - vmin)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            v = matrix[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=9,
                    color="#ffffff" if v > mid else INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if own:
        return save(ax.figure, path)
    return ax


def lines(series: dict[str, tuple[list[float], list[float]]], title: str, xlabel: str, ylabel: str,
          path: Path, logx: bool = False, ylim: tuple[float, float] | None = None,
          subtitle: str | None = None) -> Path:
    """One line per series with a direct label at its last point (plus a legend)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (name, (xs, ys)) in enumerate(series.items()):
        color = SERIES[i % len(SERIES)]
        ax.plot(xs, ys, marker="o", color=color, label=name, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        if len(series) <= 4 and xs:
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_2)
    if logx:
        ax.set_xscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _title(ax, title, subtitle)
    ax.legend(loc="lower right")
    return save(fig, path)


def labeled_scatter(xs: list[float], ys: list[float], labels: list[str], title: str, xlabel: str,
                    ylabel: str, path: Path, logx: bool = False) -> Path:
    """Single-series scatter where every point is a named item (direct labels, no legend)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(xs, ys, s=70, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), xytext=(7, 4), textcoords="offset points", fontsize=10, color=INK)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return save(fig, path)


def category_scatter(points: np.ndarray, groups: list[str], title: str, path: Path,
                     order: list[str] | None = None) -> Path:
    """2-D scatter coloured by group (keep to <= 3 groups for colour-blind safety)."""
    apply_style()
    order = order or sorted(set(groups))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    groups_arr = np.array(groups)
    for i, g in enumerate(order):
        mask = groups_arr == g
        ax.scatter(points[mask, 0], points[mask, 1], s=14, alpha=0.75, color=SERIES[i], label=g,
                   edgecolor="none")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    ax.legend(markerscale=2, loc="best")
    return save(fig, path)
