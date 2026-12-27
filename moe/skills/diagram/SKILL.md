---
name: diagram
description: >-
  Create crisp publication-grade architecture, pipeline, sequence, and ER
  diagrams via standalone LaTeX TikZ/PGFPlots (compiled via render_document),
  Mermaid, Graphviz DOT, and .drawio XML.
tags: [diagram, tikz, pgfplots, mermaid, graphviz, dot, drawio, architecture, flowchart]
triggers: ["tikz", "pgfplots", "mermaid", "graphviz", "drawio", "architecture diagram", "flowchart", "sequence diagram"]
domains: [diagram]
---

# Publication Diagrams (`diagram`)

Choose the cleanest diagram format for the target deliverable, keep visual density disciplined, and verify rendered output visually.

## Format Selection

| Need | Best Format | Output |
| --- | --- | --- |
| IEEE/ACM paper vector diagram or math plot | Standalone LaTeX **TikZ / PGFPlots** | Vector `.pdf` + preview `.png` via `render_document` |
| Editable architecture / system diagram | **`.drawio` XML** | Editable `.drawio` (exportable in draw.io Desktop) |
| Fast docs / Markdown / README flow & sequence | **Mermaid** | Fenced ````mermaid```` block or `.mmd` |
| Large directed graphs / dependency trees | **Graphviz DOT** | `.dot` rendered via `dot -Tsvg` / `dot -Tpdf` |

## Layout & Aesthetic Rules

1. **Consistent visual hierarchy:** Left-to-right (`LR`) for data/ML pipelines and request flows; top-to-bottom (`TD`) for layered architectures and hierarchies.
2. **Restrained semantic palette:** Use muted pastel fills (`#DAE8FC`, `#D5E8D4`, `#E1D5E7`, `#F8CECC`, `#FFF2CC`) with darker matching strokes (`1–1.2 pt`) and dark ink (`#1F2328`). Never use neon or saturated rainbow boxes.
3. **No crossing arrows:** Group related nodes cleanly, align centers/edges on an implicit grid, and label edges concisely (2–4 words max).
4. **Legible labels:** Keep node text short (title + optional 1-line subtitle). Ensure arrow arrowheads never collide with text.

## TikZ Standalone Workflow

```latex
\documentclass[tikz,border=4pt]{standalone}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,fit}
\begin{document}
\begin{tikzpicture}[
  node distance=12mm and 14mm,
  box/.style={draw=#1!60!black, fill=#1!20, rounded corners=2pt, minimum width=24mm, minimum height=9mm, align=center, font=\small}
]
  \node[box=blue] (in) {Input};
  \node[box=green, right=of in] (proc) {Model};
  \node[box=orange, right=of proc] (out) {Output};
  \draw[-{Stealth[length=2.2mm]}] (in) -- (proc);
  \draw[-{Stealth[length=2.2mm]}] (proc) -- (out);
\end{tikzpicture}
\end{document}
```

Compile the standalone `.tex` via `render_document` and inspect the rendered diagram with Native Vision to verify alignment, spacing, and label legibility.
