"""Reusable OOXML, Excel, and academic citation helpers for WarpDrive61."""

from .warp_cite import (
    ISO4_ABBREVIATIONS,
    abbreviate_journal,
    audit_citations,
    format_bibtex,
    lookup_doi,
    parse_bibtex,
    search_openalex,
)
from .warp_docx_review import (
    add_margin_comment,
    apply_tracked_changes,
    inspect_docx,
)
from .warp_pptx_anim import (
    add_slide_animations,
    animate_deck,
    audit_pptx,
)
from .warp_xlsx import (
    inspect_xlsx,
    write_table_sheet,
)

__all__ = [
    "ISO4_ABBREVIATIONS",
    "abbreviate_journal",
    "add_margin_comment",
    "add_slide_animations",
    "animate_deck",
    "apply_tracked_changes",
    "audit_citations",
    "audit_pptx",
    "format_bibtex",
    "inspect_docx",
    "inspect_xlsx",
    "lookup_doi",
    "parse_bibtex",
    "search_openalex",
    "write_table_sheet",
]
