# Plot Style Guide

This file captures the plotting conventions used for manuscript-facing figures in this repo.

## Core Principles

- Prefer explicit sizing in millimeters, then convert to inches in code.
- Use a small set of repeated font sizes and line widths.
- Make manuscript styling deterministic: avoid matplotlib defaults when layout matters.
- Keep display labels separate from raw experiment names.
- Reuse helper functions for repeated formatting, but keep plot-specific layout decisions in the notebook when needed.

## Global Defaults

- Font family: `Arial`
- Base font size: `7`
- Tick label font size: `6`
- Annotation font size: `6`
- Colorbar label font size: `6`
- Axis label font size: `6` for heatmaps, `7` for the main training-load scatter/box plot unless intentionally changed
- Title font size: `7`
- Standard line width: `0.28`

## Colors

### Model comparison palette

- `One-hot Ridge`: `#0092d7`
- `One-hot FCNN`: `#fdcb9c`

### Model comparison palette with ground truth

For per-mutant activity plots that show measured values alongside both model
predictions, use `plot_helpers.MODEL_COMPARISON_PALETTE_WITH_GROUND_TRUTH`:

- `Ground truth`: `#333333`
- `Ridge`: `#0092d7`
- `FCNN`: `#fdcb9c`

### Mapping benchmark `(model, encoding)` rows to display labels

Use `plot_helpers.MODEL_ENCODING_DISPLAY_NAMES` to convert raw `(model, encoding)`
tuples in the benchmark index into the display labels above. The keys of
`MODEL_COMPARISON_PALETTE` match these labels, so the same palette can be passed
straight to seaborn `palette=`/`hue_order=` arguments.

| `(model, encoding)`         | display label       |
| --------------------------- | ------------------- |
| `("RidgeCV", "onehot")`     | `One-hot Ridge`     |
| `("fcn", "onehot")`         | `One-hot FCNN`      |

## Figure Sizing

- Convert millimeters to inches with `mm / 25.4`
- Keep size declarations near the plotting code
- Example sizes currently in use:
  - Training-load scatter/box figure: `60 x 42 mm`
  - Comparison bar figure: `180 x 120 mm`
  - Mutational-load heatmap figure: `180 x (32 * 2) mm`

## Axis Styling

- Set spine widths explicitly to `0.28`
- Set tick widths explicitly to `0.28`
- Set grid line widths explicitly to `0.28`
- For bar figures with grid lines, draw grids behind bars with `set_axisbelow(True)`

## Heatmap Styling

- Use `sns.heatmap(..., annot=True, fmt='.2f', square=True)`
- Heatmap annotation font size: `6`
- Keep colorbar tick labels at `6`
- Set colorbar label size explicitly to `6`
- Add the `n =` row above columns when reporting the count of datasets contributing to each mutational-load column

## Naming Conventions

- Raw run names should stay in the data
- Display labels should be mapped in plotting code

## Recommended Workflow

1. Put reusable constants and formatting helpers in `notebooks/plot_helpers.py` or `notebooks/plot_style.py`
2. Put notebook-specific transforms and layout logic in the notebook
3. When a formatting decision is repeated twice, move it into helper code
4. When a formatting decision is aesthetic or editorial, document it here

## Pre-Save Checklist

- Are all line widths explicitly `0.28` where applicable?
- Are tick label sizes `6`?
- Are colorbar label and tick sizes explicit?
- Are display labels mapped correctly?
- Are figure dimensions explicit?
- Are output filenames stable and descriptive?
