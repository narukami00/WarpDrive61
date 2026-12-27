"""Unit tests for moe/studio_docs.py (read-only Studio Document Preview)."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest
import urllib.parse
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import docx
import openpyxl
import pptx
from pptx.util import Inches

import projects
import studio_docs


def _patch_project_types():
    """Temporarily register office/drawio extensions if projects.py hasn't wired them yet."""
    patches = []
    if not all(projects.is_binary(f"a.{ext}") for ext in ("docx", "pptx", "xlsx")):
        patches.append(mock.patch.object(projects, "BINARY_TYPES", projects.BINARY_TYPES | {"docx", "pptx", "xlsx"}))
    if not projects.textfile("a.drawio"):
        patches.append(mock.patch.object(projects, "TYPES", projects.TYPES | {"drawio"}))
    return patches


def _make_pptx_with_animation(dest: Path) -> None:
    """Create a 2-slide .pptx where slide 1 contains an OOXML <p:timing> animation block."""
    prs = pptx.Presentation()
    layout = prs.slide_layouts[6]  # Blank
    slide1 = prs.slides.add_slide(layout)
    tb1 = slide1.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1.5))
    tb1.text_frame.text = "WarpDrive61 Animated Slide"

    slide2 = prs.slides.add_slide(layout)
    tb2 = slide2.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(1.5))
    tb2.text_frame.text = "Static Second Slide"

    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)

    # Inject a minimal valid <p:timing> element into ppt/slides/slide1.xml
    timing_xml = (
        '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"/>'
        "</p:par></p:tnLst></p:timing>"
    )
    with zipfile.ZipFile(buf, "r") as zin, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            raw = zin.read(item.filename)
            if item.filename == "ppt/slides/slide1.xml":
                text = raw.decode("utf-8")
                text = text.replace("</p:sld>", timing_xml + "</p:sld>")
                raw = text.encode("utf-8")
            zout.writestr(item, raw)


def _make_docx(dest: Path) -> None:
    document = docx.Document()
    document.add_heading("WarpDrive61 Test Document", level=1)
    document.add_paragraph("Verified read-only Word COM to PDF preview rendering.")
    document.save(dest)


def _make_tex(dest: Path) -> None:
    dest.write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\section{WarpDrive61 LaTeX Preview}\n"
        "Hello from pdflatex.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )


def _make_xlsx(dest: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Budget"
    ws.append(["Item", "Cost"])
    ws.append(["Compute", 100])
    ws.append(["Storage", 50])
    ws.append(["Network", 25])
    ws.append(["Total", "=SUM(B2:B4)"])

    ws2 = wb.create_sheet("Notes")
    ws2.append(["Key", "Value"])
    ws2.append(["Project", "WarpDrive61"])
    wb.save(dest)


def _compress_drawio(model_xml: str) -> str:
    quoted = urllib.parse.quote(model_xml, safe="")
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    raw = compressor.compress(quoted.encode("utf-8")) + compressor.flush()
    return base64.b64encode(raw).decode("ascii")


def _make_drawio_files(plain_path: Path, compressed_path: Path) -> None:
    model_xml = (
        '<mxGraphModel dx="800" dy="600" grid="1" gridSize="10" guides="1">'
        "<root>"
        '<mxCell id="0"/>'
        '<mxCell id="1" parent="0"/>'
        '<mxCell id="n1" value="Input &lt;script&gt;alert(1)&lt;/script&gt;" '
        'style="rounded=1;fillColor=#e2e8f0;strokeColor=#334155;" vertex="1" parent="1">'
        '<mxGeometry x="40" y="60" width="160" height="60" as="geometry"/></mxCell>'
        '<mxCell id="n2" value="Processor" '
        'style="ellipse;fillColor=javascript:alert(1);strokeColor=#0f172a;" vertex="1" parent="1">'
        '<mxGeometry x="280" y="60" width="140" height="60" as="geometry"/></mxCell>'
        '<mxCell id="e1" value="flows" style="strokeColor=#475569;" edge="1" parent="1" source="n1" target="n2">'
        '<mxGeometry relative="1" as="geometry"/></mxCell>'
        "</root></mxGraphModel>"
    )
    plain_xml = f'<mxfile><diagram name="Architecture">{model_xml}</diagram></mxfile>'
    plain_path.write_text(plain_xml, encoding="utf-8")

    compressed_payload = _compress_drawio(model_xml)
    compressed_xml = f'<mxfile><diagram name="Compressed">{compressed_payload}</diagram></mxfile>'
    compressed_path.write_text(compressed_xml, encoding="utf-8")


class StudioDocsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name).resolve() / "proj"
        self.draft = self.home / "draft"
        self.draft.mkdir(parents=True)
        self.project = SimpleNamespace(home=self.home, draft=self.draft)
        self._patches = _patch_project_types()
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _assert_valid_png_data_url(self, url: str) -> None:
        self.assertTrue(url.startswith("data:image/png;base64,"))
        raw = base64.b64decode(url.split(",", 1)[1])
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_pptx_render_animation_count_and_cache_hit(self):
        _make_pptx_with_animation(self.draft / "deck.pptx")

        res1 = studio_docs.office_page(self.project, {"path": "deck.pptx", "page": 1, "size": 900})
        self.assertEqual(res1["page"], 1)
        self.assertEqual(res1["total"], 2)
        self._assert_valid_png_data_url(res1["image"])
        self.assertEqual(res1["meta"]["kind"], "pptx")
        self.assertEqual(res1["meta"]["slideCount"], 2)
        self.assertEqual(res1["meta"]["animatedSlides"], 1)

        # Second call MUST hit preview-cache without invoking PowerPoint COM again.
        with mock.patch.object(
            studio_docs, "_convert_pptx_to_pdf", side_effect=AssertionError("Expected cache hit")
        ):
            res2 = studio_docs.office_page(self.project, {"path": "deck.pptx", "page": 2, "size": 900})
        self.assertEqual(res2["page"], 2)
        self.assertEqual(res2["total"], 2)
        self._assert_valid_png_data_url(res2["image"])

    def test_docx_render_via_word_com(self):
        _make_docx(self.draft / "report.docx")

        res = studio_docs.office_page(self.project, {"path": "report.docx", "page": 1, "size": 900})
        self.assertEqual(res["page"], 1)
        self.assertGreaterEqual(res["total"], 1)
        self._assert_valid_png_data_url(res["image"])
        self.assertEqual(res["meta"]["kind"], "docx")
        self.assertEqual(res["meta"]["pageCount"], res["total"])

    def test_tex_render_via_pdflatex(self):
        _make_tex(self.draft / "paper.tex")

        res = studio_docs.office_page(self.project, {"path": "paper.tex", "page": 1, "size": 900})
        self.assertEqual(res["page"], 1)
        self.assertGreaterEqual(res["total"], 1)
        self._assert_valid_png_data_url(res["image"])
        self.assertEqual(res["meta"]["kind"], "latex")
        self.assertEqual(res["meta"]["pageCount"], res["total"])
        self.assertIsInstance(res["meta"]["warnings"], list)

    def test_tex_cache_invalidated_on_sibling_change(self):
        tex_path = self.draft / "main.tex"
        bib_path = self.draft / "refs.bib"
        _make_tex(tex_path)
        bib_path.write_text("@article{a, title={One}}\n", encoding="utf-8")

        data = tex_path.read_bytes()
        h1 = studio_docs._tex_cache_hash(data, self.draft, "main.tex")
        bib_path.write_text("@article{a, title={Two Updated}}\n", encoding="utf-8")
        # Ensure mtime advances on fast filesystems
        st = bib_path.stat()
        os.utime(bib_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        h2 = studio_docs._tex_cache_hash(data, self.draft, "main.tex")
        self.assertNotEqual(h1, h2)

    def test_xlsx_spreadsheet_formulas_and_sheets(self):
        _make_xlsx(self.draft / "budget.xlsx")

        res = studio_docs.spreadsheet(self.project, {"path": "budget.xlsx"})
        self.assertEqual(res["sheets"], ["Budget", "Notes"])
        self.assertEqual(res["sheet"], "Budget")
        self.assertEqual(res["columns"], ["A", "B"])
        self.assertEqual(res["totalRows"], 5)
        self.assertEqual(res["offset"], 0)
        self.assertFalse(res["more"])
        self.assertEqual(res["rows"][0], ["Item", "Cost"])
        self.assertEqual(res["formulas"].get("B5"), "=SUM(B2:B4)")

        # Secondary sheet selection
        notes = studio_docs.spreadsheet(self.project, {"path": "budget.xlsx", "sheet": "Notes"})
        self.assertEqual(notes["sheet"], "Notes")
        self.assertEqual(notes["rows"][1], ["Project", "WarpDrive61"])

    def test_drawio_plain_and_compressed_xss_safe(self):
        _make_drawio_files(self.draft / "plain.drawio", self.draft / "compressed.drawio")

        for name, expected_page in (("plain.drawio", "Architecture"), ("compressed.drawio", "Compressed")):
            res = studio_docs.drawio_preview(self.project, {"path": name, "page": 0})
            self.assertEqual(res["pages"], [expected_page])
            self.assertEqual(res["page"], 0)
            self.assertEqual(res["total"], 1)
            self.assertEqual(res["nodeCount"], 2)
            self.assertEqual(res["edgeCount"], 1)
            svg = res["svg"]
            self.assertTrue(svg.startswith("<svg"))
            self.assertTrue(svg.endswith("</svg>"))
            # Verify XSS sanitization stripped script tags and unsafe javascript: color
            self.assertNotIn("<script", svg.lower())
            self.assertNotIn("javascript:", svg.lower())
            self.assertIn("Processor", svg)
            self.assertIn("flows", svg)

    def test_rejects_unsupported_and_missing(self):
        with self.assertRaises(ValueError):
            studio_docs.office_page(self.project, {"path": "notes.txt"})
        with self.assertRaises(ValueError):
            studio_docs.office_page(self.project, {"path": "missing.docx"})
        with self.assertRaises(ValueError):
            studio_docs.spreadsheet(self.project, {"path": "missing.xlsx"})
        with self.assertRaises(ValueError):
            studio_docs.drawio_preview(self.project, {"path": "missing.drawio"})


if __name__ == "__main__":
    unittest.main()
