---
name: latex
description: >-
  Write, structure, compile, and visually audit academic LaTeX papers and
  Beamer presentations using clean preambles, booktabs, amsmath, graphicx,
  references.bib, and render_document MiKTeX verification.
tags: [latex, tex, beamer, paper, ieee, acm, pdf]
triggers: ["latex", "beamer", "pdflatex", "xelatex", "overleaf", "ieee paper"]
domains: [latex]
---

# Academic LaTeX & Beamer (`latex`)

Produce clean, warning-free LaTeX papers and Beamer decks compiled through MiKTeX and inspected via `render_document` Native Vision.

## Preamble & Formatting Standards

- Keep the preamble minimal and deterministic: `amsmath`, `amssymb`, `graphicx`, `booktabs`, `microtype`, `hyperref`, and `cite` (or `natbib`/`biblatex` to match the venue).
- Never use `\usepackage{times}` or vertical rules (`|`) in tables—use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`) with aligned numeric columns (`r` or `siunitx`).
- Store figures in `figures/` as vector PDF (preferred for plots/diagrams) or 300-DPI PNG. Always include with `\includegraphics[width=0.95\columnwidth]{figures/name}`.
- Cite exclusively verified keys present in `references.bib` (use the `/cite` skill when discovering or validating DOIs/BibTeX).
- Label every figure, table, and equation (`\label{fig:...}`, `\label{tab:...}`, `\label{eq:...}`) and reference with `Fig.~\ref{...}`, `Table~\ref{...}`, `Eq.~\eqref{...}`.

## Beamer Notes

- Use a light canvas, dark ink, generous whitespace, and zero clutter.
- Keep slides concise (≤ 6 short bullets per frame); use `\pause` or `\onslide<+->` sparingly where step-by-step revelation aids clarity.

## Compile & Audit Workflow

1. Compile via `render_document` on `main.tex` (uses local MiKTeX `pdflatex` / `xelatex` + `bibtex`).
2. Inspect the compile log summary:
   - Resolve **all** undefined citations (`Citation '...' undefined`) and undefined references (`??`).
   - Fix **overfull `\hbox`** (> 2 pt) by adjusting line breaks, `\resizebox` only as a last resort, or tightening table column spacing (`\tabcolsep`).
   - Eliminate duplicate labels and missing graphic warnings.
3. Inspect the rendered PDF page images via Native Vision: verify page balance, figure crispness, table alignment, equation spacing, and zero orphaned headings.
