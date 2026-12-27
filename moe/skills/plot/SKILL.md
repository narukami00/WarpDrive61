---
name: plot
description: >-
  Run reproducible data analysis and statistical tests (pandas/scipy), build
  publication-grade 300-DPI matplotlib figures, live-formula Excel (.xlsx)
  workbooks via office_helpers.warp_xlsx, and LaTeX booktabs tables.
tags: [plot, matplotlib, chart, statistics, scipy, pandas, xlsx, excel, booktabs]
triggers: ["matplotlib", "chart", "plot", "statistical test", "xlsx", "excel", "formula", "booktabs"]
domains: [plot]
---

# Data Analysis, Publication Plots & Live Workbooks (`plot`)

Turn raw experiment CSV/JSON data into statistically grounded, publication-grade figures, live-formula `.xlsx` workbooks, and LaTeX `booktabs` tables.

## Publication Plot Standards (IEEE / ACM Ready)

- **Exact physical sizing:** Single-column figure `figsize=(3.5, 2.5)` in; double-column `figsize=(7.0, 2.8)` in. Avoid shrinking large fonts down until they become illegible.
- **Typography:** Match paper fonts (`8–9 pt` ticks/legends, `9–10 pt` axis labels) with units clearly labeled in parentheses (e.g., `Latency (ms)`).
- **Colorblind-safe palette:** Prefer Okabe-Ito or muted scientific hues (`#0072B2`, `#D55E00`, `#009E73`, `#CC79A7`, `#E69F00`, `#56B4E9`) plus distinct markers/linestyles so figures stay readable in grayscale print.
- **Clean styling:** Remove top and right spines, use light dashed y-gridlines (`alpha=0.35`), and export **vector PDF** for LaTeX plus **300-DPI PNG** for Word/slides with `bbox_inches="tight"`.
- **Error bars & stats:** Always state what error bars represent (SD, SEM, or 95% CI) and sample size `n`. Use appropriate `scipy.stats` tests (Shapiro-Wilk normality check, Welch's t-test / Mann-Whitney U, paired tests, Holm-Bonferroni correction) and report exact p-values and effect sizes.

## Live-Formula Excel Workbooks

Use `office_helpers.warp_xlsx` so summary cells contain real Excel formulas (`=AVERAGE(...)`, `=STDEV.S(...)`, `=SUM(...)`) rather than hardcoded floats:

```python
from office_helpers.warp_xlsx import build_workbook

build_workbook("results.xlsx", sheets={...})
```

## LaTeX `booktabs` Tables

- Align numbers cleanly, bold only the best result per metric, report `mean ± SD` to consistent significant digits, and never use vertical rules (`|`).

## Verification

1. Print summary stats and p-values to stdout to verify reproducibility.
2. Visually inspect exported PNGs via Native Vision (check overlapping labels, clipped legends, legible font sizes, and accurate error bars).
