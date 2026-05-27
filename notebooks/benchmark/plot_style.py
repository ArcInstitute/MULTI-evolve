"""Reusable plotting defaults for notebook figures."""

from __future__ import annotations

from pathlib import Path

from matplotlib import pyplot as plt

MM_PER_INCH = 25.4
DEFAULT_SAVE_DPI = 1200
DEFAULT_FRAME_COLOR = "black"

COLOR_PALETTE = ["#0092d7", "#9acaed", "#fdcb9c"]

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

PEARSON_SPEARMAN_PALETTE = {
    "Spearman": COLOR_PALETTE[0],
    "Pearson": COLOR_PALETTE[1],
}

MANUSCRIPT_LINEWIDTHS = {
    "ticks": 0.28,
    "spines": 0.28,
    "grid": 0.28,
    "histogram_boxplot_outlines": 0.3,
    "bar_boxplot_outlines": 0.3,
    "ci": 0.3,
    "error_bars": 0.4,
    "marker_lines": 0.5,
    "main_lines": 0.6,
}

MANUSCRIPT_FONT_SIZES = {
    "annotation": 6,
    "legend": 6,
    "tick_labels": 6,
    "axis_labels": 7,
    "base": 7,
}

MANUSCRIPT_FONT_FAMILY = "Arial"


def mm_to_inches(mm: float) -> float:
    """Convert millimeters to inches."""
    return mm / MM_PER_INCH


def figure_size_inches(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Return a matplotlib figsize tuple from dimensions in millimeters."""
    return (mm_to_inches(width_mm), mm_to_inches(height_mm))


def apply_manuscript_plot_style(
    *,
    font_family: str = MANUSCRIPT_FONT_FAMILY,
    base_font_size: int = MANUSCRIPT_FONT_SIZES["base"],
    spine_width: float = MANUSCRIPT_LINEWIDTHS["spines"],
    tick_width: float = MANUSCRIPT_LINEWIDTHS["ticks"],
) -> None:
    """Apply shared notebook plotting defaults, with optional overrides."""
    plt.rcParams.update(
        {
            "font.family": font_family,
            "font.size": base_font_size,
            "figure.dpi": DEFAULT_SAVE_DPI,
            "savefig.dpi": DEFAULT_SAVE_DPI,
            "savefig.bbox": "tight",
            "axes.edgecolor": DEFAULT_FRAME_COLOR,
            "axes.labelsize": MANUSCRIPT_FONT_SIZES["axis_labels"],
            "xtick.labelsize": MANUSCRIPT_FONT_SIZES["tick_labels"],
            "ytick.labelsize": MANUSCRIPT_FONT_SIZES["tick_labels"],
            "xtick.color": DEFAULT_FRAME_COLOR,
            "ytick.color": DEFAULT_FRAME_COLOR,
            "legend.fontsize": MANUSCRIPT_FONT_SIZES["legend"],
            "legend.edgecolor": DEFAULT_FRAME_COLOR,
            "legend.facecolor": "white",
            "legend.framealpha": 1.0,
            "axes.linewidth": spine_width,
            "grid.linewidth": MANUSCRIPT_LINEWIDTHS["grid"],
            "patch.edgecolor": DEFAULT_FRAME_COLOR,
            "patch.linewidth": MANUSCRIPT_LINEWIDTHS["bar_boxplot_outlines"],
            "xtick.major.width": tick_width,
            "ytick.major.width": tick_width,
            "xtick.minor.width": tick_width,
            "ytick.minor.width": tick_width,
        }
    )


def apply_seaborn_theme(
    *,
    style: str = "ticks",
    context: str = "paper",
    palette: list[str] | None = None,
) -> None:
    """Apply the shared seaborn theme without hard-coding it in each notebook."""
    import seaborn as sns

    sns.set_theme(
        style=style,
        context=context,
        palette=palette or COLOR_PALETTE,
    )


def setup_plotting_defaults(
    *,
    style: str = "ticks",
    context: str = "paper",
    spine_width: float = MANUSCRIPT_LINEWIDTHS["spines"],
    tick_width: float = MANUSCRIPT_LINEWIDTHS["ticks"],
    palette: list[str] | None = None,
) -> None:
    """Set seaborn theme first, then re-apply manuscript rcParams."""
    apply_seaborn_theme(style=style, context=context, palette=palette)
    apply_manuscript_plot_style(spine_width=spine_width, tick_width=tick_width)


def create_figure(width_mm: float, height_mm: float, **kwargs):
    """Create a figure using millimeters for sizing."""
    return plt.figure(figsize=figure_size_inches(width_mm, height_mm), **kwargs)


def save_figure(
    fig,
    path: str | Path,
    *,
    dpi: int = DEFAULT_SAVE_DPI,
    transparent: bool = False,
) -> None:
    """Save a figure with the shared defaults."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", transparent=transparent)


def style_axes(
    ax,
    *,
    spine_width: float = MANUSCRIPT_LINEWIDTHS["spines"],
    tick_width: float = MANUSCRIPT_LINEWIDTHS["ticks"],
    tick_labelsize: int = MANUSCRIPT_FONT_SIZES["tick_labels"],
    major_tick_length: float = 2,
    minor_tick_length: float = 1,
) -> None:
    """Apply consistent spine and tick formatting to an axis."""
    for spine in ax.spines.values():
        spine.set_linewidth(spine_width)
        spine.set_color(DEFAULT_FRAME_COLOR)
    ax.tick_params(
        axis="both",
        which="major",
        width=tick_width,
        length=major_tick_length,
        labelsize=tick_labelsize,
        colors=DEFAULT_FRAME_COLOR,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        width=tick_width,
        length=minor_tick_length,
        labelsize=tick_labelsize,
        colors=DEFAULT_FRAME_COLOR,
    )

    legend = ax.get_legend()
    if legend is not None:
        frame = legend.get_frame()
        frame.set_edgecolor(DEFAULT_FRAME_COLOR)
        frame.set_linewidth(spine_width)
