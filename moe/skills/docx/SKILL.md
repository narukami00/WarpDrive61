---
name: docx
description: >-
  Create clean academic or technical Word (.docx) documents and edit existing
  templates with python-docx, structured heading hierarchy, crisp tables,
  300-DPI figures, and render_document visual inspection.
tags: [docx, word, report, python-docx, document]
triggers: ["docx", "word document", "lab report", "python-docx"]
domains: [docx]
---

# Clean Word Documents (`docx`)

Build polished, template-preserving `.docx` reports, proposals, and technical write-ups using `python-docx`, then inspect every rendered page with `render_document`.

## Structure & Typography Rules

- Use real Word heading styles (`Heading 1`, `Heading 2`, `Heading 3`) so the Navigation Pane and Table of Contents work automatically—never fake headings with bold body paragraphs.
- Keep body text at `10.5–11 pt` with comfortable line spacing (`1.15–1.25×`) and `4–6 pt` space after paragraphs. Avoid walls of text.
- Preserve existing styles, margins, headers, and footers when editing a user-supplied template `.docx`—mutate runs carefully rather than wiping paragraphs.
- Set explicit table column widths, subtle horizontal borders (`#D0D7DE`), header row shading, cell padding, and `cantSplit` / `tblHeader` XML flags so multi-page tables repeat headers cleanly.
- Use a monospace font (`Consolas` or `Courier New`, `9 pt`) with light neutral shading for code blocks and CLI outputs.

## Figures & Captions

- Embed charts and diagrams at **300 DPI** with exact physical width matching the content column (typically `6.0–6.5 in` on Letter/A4 with `1 in` margins).
- Add a numbered caption directly below each figure (`Figure 1: ...`) and above each table (`Table 1: ...`) using `keep_with_next = True` so captions never detach across page breaks.

## Verification Workflow

1. Save the generated file cleanly (do not overwrite an original template unless explicitly asked; prefer `report.docx` or `*_v2.docx`).
2. Render the `.docx` via `render_document` and inspect pages with Native Vision.
3. Check for orphaned headings, split figures/captions, clipped tables, inconsistent margins, or awkward trailing single-line pages.
