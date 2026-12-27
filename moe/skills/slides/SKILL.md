---
name: slides
description: >-
  Build, animate, audit, and visually verify clean editorial PowerPoint (.pptx)
  presentations using python-pptx, office_helpers.warp_pptx_anim, and
  render_document Native Vision review.
tags: [slides, pptx, presentation, deck, animation]
triggers: ["slide deck", "powerpoint", "pptx", "presentation", "defense deck"]
domains: [slides]
---

# Editorial Animated Slides (`slides`)

Build defense-ready, zero-AI-slop PowerPoint decks (`.pptx`) with `python-pptx`, animate click beats cleanly with `office_helpers.warp_pptx_anim`, and verify rendered slides visually with `render_document`.

## Design Ground Rules

1. **Light canvas, dark ink, restrained palette:** Use a crisp light background (e.g., `#FAF9F5` or `#FEFCE8`), dark primary ink (`#1F2328` or `#4A3728`), muted secondary ink (`#6E7781`), one primary accent, one deep accent, and subtle `0.75–1 pt` hairline dividers.
2. **Zero box-slop:** Do not wrap headings, bullets, or KPI numbers in gratuitous rounded cards, drop-shadowed boxes, or decorative pill badges above headings. Let typography breathe on the canvas.
3. **Typography & austerity:** Pair a serif heading font (e.g., Georgia) with a clean sans-serif body font (e.g., Calibri). Keep titles `26–29 pt`, bullets `14–16 pt`, and one crisp phrase per bullet—never paste paragraphs.
4. **Sequential figure numbering:** Label every content chart, diagram, and screenshot sequentially (`Figure 1:`, `Figure 2:`, ...) with a bold accent prefix and italic title.
5. **No raw ASCII math:** Use true PowerPoint subscripts/superscripts or Unicode symbols (`×`, `−`, `≈`, `α`, `β`) instead of `x_A` or `10^-3`.

## Click-Reveal Animation Workflow

Name shapes that should appear on click using the `c<N>_` prefix (same `N` groups elements into one spoken beat):

- `c1_kpi_latency` — revealed on click 1
- `c1_kpi_accuracy` — also revealed on click 1 (same beat)
- `c2_diagram_stage` — revealed on click 2
- `c2_x1_old_shot` / `c3_x1_new_shot` — optional swap group if replacing visuals

Leave static titles, headers, footers, and reference slides unprefixed.

```python
from office_helpers.warp_pptx_anim import animate_deck, audit_pptx

animate_deck("deck.pptx", out_path="deck_animated.pptx")
report = audit_pptx("deck_animated.pptx")
print(report)
```

## Verification Checklist (Mandatory)

1. Run `audit_pptx("deck_animated.pptx")` to catch overflow, tiny fonts, overlapping shapes, or missing click sequences.
2. Render pages via `render_document` and inspect with Native Vision: check margins, text clipping, alignment, figure legibility, and color contrast.
3. Fix any visual defects in the builder script, re-run `animate_deck`, and re-verify before delivering.
