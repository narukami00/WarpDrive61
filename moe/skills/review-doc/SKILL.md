---
name: review-doc
description: >-
  Perform advisor-style review of Word (.docx) documents using real OOXML
  tracked changes and margin comments via office_helpers.warp_docx_review.
  Never silently overwrites user prose.
tags: [review-doc, docx, redline, tracked-changes, comments, advisor]
triggers: ["track changes", "tracked changes", "redline", "margin comments", "review this doc", "advisor review"]
domains: [review-doc]
---

# Advisor-Style Document Review (`review-doc`)

Review drafts, lab reports, and papers in `.docx` format using genuine OOXML **tracked changes** (`<w:ins>` / `<w:del>`) and **margin comments**—never silently overwriting the author's prose.

## Core Rules

1. **Preserve authorship:** Always write reviewed output to a new file (e.g., `draft_reviewed.docx`) unless the user explicitly asks to update in place.
2. **Tracked changes for concrete edits:** Use `apply_tracked_changes` for grammar, clarity, tightening, consistency, and factual phrasing edits so the author can accept or reject each change individually.
3. **Margin comments for judgment calls:** Use `add_margin_comment` for structural advice, missing evidence, citation gaps, methodological questions, or alternative framings—do not rewrite a paragraph just to pose a question.
4. **Be specific and grounded:** Anchor every comment to the exact phrase it addresses, explain *why* it matters, and suggest a concrete fix. Avoid vague praise or filler notes.

## Helper API

```python
from office_helpers.warp_docx_review import apply_tracked_changes, add_margin_comment

apply_tracked_changes(
    src_path="draft.docx",
    out_path="draft_reviewed.docx",
    edits=[
        {"find": "very significant improvement", "replace": "14.2% reduction in latency", "author": "WarpDrive Review"},
    ],
)
add_margin_comment(
    src_path="draft_reviewed.docx",
    out_path="draft_reviewed.docx",
    anchor_text="our baseline method",
    comment="Specify the exact baseline model, hyperparameter budget, and seed count for reproducibility.",
    author="WarpDrive Review",
)
```

## Verification Workflow

1. Confirm edits landed cleanly without corrupting XML or dropping formatting.
2. Render `draft_reviewed.docx` via `render_document` and inspect with Native Vision to verify layout, readability, and comment anchor placement.
3. Summarize the review in categories: **High-impact structural notes**, **Evidence/citation gaps**, and **Line-edit count**.
