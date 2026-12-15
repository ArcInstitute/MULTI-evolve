"""Shared plotting helpers for manuscript-oriented notebook figures."""

from __future__ import annotations

from matplotlib.axes import Axes

LINEWIDTH = 0.28
TICK_LABEL_SIZE = 6
AXIS_LABEL_SIZE = 6
TITLE_SIZE = 7
ANNOTATION_SIZE = 6

MODEL_COMPARISON_PALETTE = {
    "Ridge": "#0092d7",
    "FCNN": "#fdcb9c",
}

# Three-way palette for activity comparisons that show the measured ground
# truth alongside ridge and FCNN predictions for the same mutants.
MODEL_COMPARISON_PALETTE_WITH_GROUND_TRUTH = {
    "Ground truth": "#333333",
    "Ridge": "#0092d7",
    "FCNN": "#fdcb9c",
}

# Display label for a (model, encoding) tuple from the benchmark index.
# Keys match labels used in MODEL_COMPARISON_PALETTE so the same palette
# can be reused for legends/hue mappings.
MODEL_ENCODING_DISPLAY_NAMES = {
    ("RidgeCV", "onehot"): "Ridge",
    ("fcn", "onehot"): "FCNN",
}

MULTI_DATASET_PALETTE = [
    "#332288",
    "#117733",
    "#CC6677",
    "#88CCEE",
    "#999933",
    "#882255",
    "#44AA99",
    "#DDCC77",
    "#AA4499",
    "#661100",
    "#6699CC",
    "#888888",
]


def style_spines_and_ticks(
    ax: Axes,
    *,
    tick_labelsize: int = TICK_LABEL_SIZE,
    tick_width: float = LINEWIDTH,
    spine_width: float = LINEWIDTH,
) -> None:
    """Apply the repo's standard spine and tick styling."""
    ax.tick_params(width=tick_width, labelsize=tick_labelsize)
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)


def style_grid(
    ax: Axes,
    *,
    axis: str = "y",
    linewidth: float = LINEWIDTH,
    alpha: float = 0.7,
) -> None:
    """Draw solid grid lines behind artists."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, linestyle="-", linewidth=linewidth, alpha=alpha)


def set_standard_metric_ticks(
    ax: Axes,
    *,
    lower: float = 0.0,
    upper: float = 1.0,
    step: float = 0.2,
) -> None:
    """Use manuscript metric ticks at a fixed step (default 0.0–1.0 by 0.2).

    Pass ``lower=-0.2`` for plots that show negative correlations.
    """
    n_steps = round((upper - lower) / step) + 1
    ax.set_yticks([round(lower + i * step, 10) for i in range(n_steps)])


def style_colorbar(colorbar, *, label: str | None = None) -> None:
    """Apply the shared colorbar text and tick formatting."""
    colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE, pad=3, size=2, width=LINEWIDTH)
    if label is not None:
        colorbar.set_label(label, size=AXIS_LABEL_SIZE)


def annotate_column_counts(
    ax: Axes,
    counts: list[int],
    *,
    x_offset: float = -0.1,
    y: float = -0.2,
    fontsize: int = ANNOTATION_SIZE,
) -> None:
    """Add the 'n =' row above heatmap columns."""
    ax.text(x_offset, y, "n =", ha="center", va="center", color="black", fontsize=fontsize)
    for i, count in enumerate(counts):
        ax.text(i + 0.5, y, str(count), ha="center", va="center", color="black", fontsize=fontsize)


def set_heatmap_axis_labels(ax: Axes) -> None:
    """Apply the standard mutational-load heatmap axis labels."""
    ax.set_xlabel("Mutational load per variant in test set", fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Max mutational load\nof train set", fontsize=AXIS_LABEL_SIZE)
