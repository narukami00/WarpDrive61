---
name: cite
description: >-
  Verify academic citations, resolve DOIs, search OpenAlex, format clean
  BibTeX, and audit LaTeX/document bibliographies using research_search and
  office_helpers.warp_cite with zero hallucinated metadata.
tags: [cite, bibtex, doi, references, citations, openalex, academic]
triggers: ["bibtex", "citation", "doi", "references.bib", "audit citations", "openalex"]
domains: [cite]
---

# Academic Citation & BibTeX Integrity (`cite`)

Ensure every citation, author list, venue, year, and DOI in a paper or report is **verified from primary sources**—zero hallucinated DOIs, titles, or authors.

## Iron Rule

Never invent a DOI, publication year, page range, or author name from memory. Every BibTeX entry must be retrieved via `research_search` or `office_helpers.warp_cite` (CrossRef / OpenAlex) or marked clearly as `% TODO: VERIFY`.

## Helper API

```python
from office_helpers.warp_cite import (
    lookup_doi,
    search_openalex,
    format_bibtex,
    audit_citations,
)

# 1. Search candidate papers via OpenAlex
hits = search_openalex("flash attention exact memory efficient", limit=5)

# 2. Verify a specific DOI via CrossRef
meta = lookup_doi("10.1145/3600006.3613165")

# 3. Format a clean, consistent BibTeX entry
bib_entry = format_bibtex(meta, key="dao2022flashattention")

# 4. Audit a LaTeX project for missing/unused/malformed citations
report = audit_citations(tex_path="main.tex", bib_path="references.bib")
print(report)
```

## BibTeX Hygiene

- Use predictable citation keys: `<firstauthor><year><keyword>` (lowercase ASCII, no spaces).
- Protect proper nouns and acronyms in titles with braces (e.g., `{Transformer}`, `{CUDA}`, `{GPU}`, `{IEEE}`).
- Include `doi` or `url` whenever verified so reviewers can click straight to the source.
- Check for duplicate keys, missing required fields (`author`, `title`, `year`, `journal`/`booktitle`), and unescaped `&` or `%` characters.
- When running `audit_citations`, report: (a) cited keys missing from `.bib`, (b) unused `.bib` entries, and (c) entries missing DOI/venue metadata.
