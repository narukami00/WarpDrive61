"""Comprehensive test suite for WarpDrive61 Academic & Office Document Engine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import doc_tools
from office_helpers import (
    abbreviate_journal,
    add_margin_comment,
    add_slide_animations,
    animate_deck,
    apply_tracked_changes,
    audit_citations,
    audit_pptx,
    format_bibtex,
    inspect_docx,
    inspect_xlsx,
    lookup_doi,
    parse_bibtex,
    search_openalex,
    write_table_sheet,
)

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def _make_sample_pptx(path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1: Naming-convention animations + swap + paragraph build + notes
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    tb_title = s1.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12), Inches(0.8))
    tb_title.name = "title_main"
    tb_title.text_frame.text = "WarpDrive61 Deck Title"
    tb_title.text_frame.paragraphs[0].runs[0].font.size = Pt(28)

    # Swap pair occupying the same region (must NOT trigger overlap warning!)
    swap1 = s1.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(5.5), Inches(1.0))
    swap1.name = "c1_x2_caption_a"
    swap1.text_frame.text = "Phase A caption"
    swap1.text_frame.paragraphs[0].runs[0].font.size = Pt(16)

    swap2 = s1.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(5.5), Inches(1.0))
    swap2.name = "c2_caption_b"
    swap2.text_frame.text = "Phase B caption"
    swap2.text_frame.paragraphs[0].runs[0].font.size = Pt(16)

    # Initially visible, exits on click 2
    intro = s1.shapes.add_textbox(Inches(0.6), Inches(2.8), Inches(5.5), Inches(0.9))
    intro.name = "c0_x2_intro"
    intro.text_frame.text = "Temporary banner"
    intro.text_frame.paragraphs[0].runs[0].font.size = Pt(14)

    # Paragraph build starting at click 3 (2 paragraphs -> clicks 3 & 4)
    bullets = s1.shapes.add_textbox(Inches(0.6), Inches(4.0), Inches(6.0), Inches(2.2))
    bullets.name = "c3_p_points"
    tf = bullets.text_frame
    tf.paragraphs[0].text = "First key point"
    tf.paragraphs[0].runs[0].font.size = Pt(16)
    p2 = tf.add_paragraph()
    p2.text = "Second key point"
    p2.runs[0].font.size = Pt(16)

    s1.notes_slide.notes_text_frame.text = "Explain Phase A then swap to Phase B."

    # Slide 2: Explicit add_slide_animations with all 5 effects + morph transition
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    shapes = []
    for i, label in enumerate(("Fade", "Appear", "Wipe", "Fly", "Zoom")):
        box = s2.shapes.add_textbox(
            Inches(0.6 + i * 2.4), Inches(1.6), Inches(2.1), Inches(1.2)
        )
        box.name = f"card_{i}"
        box.text_frame.text = label
        box.text_frame.paragraphs[0].runs[0].font.size = Pt(16)
        shapes.append(box)
    add_slide_animations(
        s2,
        [
            {"shapes": [shapes[0]], "effect": "fade", "duration_ms": 300},
            {"shapes": [shapes[1]], "effect": "appear"},
            {"shapes": [shapes[2]], "effect": "wipe", "duration_ms": 320},
            {"shapes": [shapes[3]], "effect": "fly_in", "duration_ms": 400},
            {"shapes": [shapes[4]], "effect": "zoom", "duration_ms": 350},
        ],
        transition="morph",
    )

    prs.save(str(path))
    return path


def _make_sample_docx(path: Path) -> Path:
    from docx import Document

    doc = Document()
    section = doc.sections[0]
    section.header.paragraphs[0].text = "Confidential Research Draft"
    section.footer.paragraphs[0].text = "WarpDrive61 Lab Report"

    doc.add_heading("Introduction", level=1)
    p = doc.add_paragraph()
    r1 = p.add_run("The baseline model achieves ")
    r2 = p.add_run("82.4 percent accuracy")
    r2.bold = True
    p.add_run(" on the benchmark (Smith et al., 2023) [1, 2].")

    doc.add_heading("Results", level=2)
    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Model"
    tbl.cell(0, 1).text = "Metric"
    tbl.cell(1, 0).text = "OldBaseline"
    tbl.cell(1, 1).text = "0.824"

    doc.save(str(path))
    return path


class TestWarpPptxAnim(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wd_pptx_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_animate_deck_naming_conventions_and_audit(self) -> None:
        deck = _make_sample_pptx(self.tmp / "deck.pptx")
        # Run animate_deck (also test idempotent replacement of stale timing)
        res = animate_deck(deck, default_effect="fade", duration_ms=350, transition="fade")
        self.assertEqual(res["slides_processed"], 2)
        self.assertEqual(res["animated_slides"], 1)  # slide 2 has no c<N>_ names
        self.assertEqual(res["total_clicks"], 4)  # clicks 1, 2, 3, 4

        with zipfile.ZipFile(deck, "r") as zf:
            s1_xml = zf.read("ppt/slides/slide1.xml")
        root = etree.fromstring(s1_xml)
        timing = root.find(f"{{{P_NS}}}timing")
        self.assertIsNotNone(timing)
        # Ensure paragraph build targets paragraphs 0 and 1 (each fade has set + animEffect targets)
        p_rgs = timing.findall(f".//{{{P_NS}}}pRg")
        self.assertEqual(
            {(r.get("st"), r.get("end")) for r in p_rgs},
            {("0", "0"), ("1", "1")},
        )
        # Ensure exiting shapes do NOT appear in bldP
        bld_p_ids = {b.get("spid") for b in timing.findall(f".//{{{P_NS}}}bldP")}
        # c1_x2_caption_a and c0_x2_intro must NOT have bldP
        from pptx import Presentation

        prs = Presentation(str(deck))
        exit_ids = {
            str(sh.shape_id)
            for sh in prs.slides[0].shapes
            if sh.name in ("c1_x2_caption_a", "c0_x2_intro")
        }
        self.assertTrue(bld_p_ids.isdisjoint(exit_ids))

        audit = audit_pptx(deck)
        self.assertEqual(audit["slides"], 2)
        # Swap pair must NOT produce overlapping_text warning
        overlaps = [i for i in audit["issues"] if i["kind"] == "overlapping_text"]
        self.assertEqual(overlaps, [])

    def test_add_slide_animations_all_effects_and_morph(self) -> None:
        deck = _make_sample_pptx(self.tmp / "effects.pptx")
        with zipfile.ZipFile(deck, "r") as zf:
            s2_xml = zf.read("ppt/slides/slide2.xml")
        root = etree.fromstring(s2_xml)
        ac = root.find(f"{{{MC_NS}}}AlternateContent")
        self.assertIsNotNone(ac)
        self.assertIn(b"morph", etree.tostring(ac))

        audit = audit_pptx(deck)
        s2_audit = audit["per_slide"][1]
        self.assertEqual(s2_audit["clicks"], 5)
        self.assertTrue(s2_audit["has_transition"])

    def test_audit_catches_all_defect_types(self) -> None:
        from pptx import Presentation
        from pptx.util import Inches, Pt

        deck = self.tmp / "bad.pptx"
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])  # Title and Content (empty placeholders)

        tiny = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(3), Inches(0.6))
        tiny.name = "tiny_box"
        tiny.text_frame.text = "Too small"
        tiny.text_frame.paragraphs[0].runs[0].font.size = Pt(8)

        ov_a = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(3), Inches(1))
        ov_a.name = "ov_a"
        ov_a.text_frame.text = "Overlap A"
        ov_a.text_frame.paragraphs[0].runs[0].font.size = Pt(14)

        ov_b = slide.shapes.add_textbox(Inches(1.2), Inches(2.1), Inches(3), Inches(1))
        ov_b.name = "ov_b"
        ov_b.text_frame.text = "Overlap B"
        ov_b.text_frame.paragraphs[0].runs[0].font.size = Pt(14)

        over = slide.shapes.add_textbox(Inches(5), Inches(1), Inches(2), Inches(0.5))
        over.name = "overflow_box"
        over.text_frame.text = " ".join(["overflow"] * 45)
        over.text_frame.paragraphs[0].runs[0].font.size = Pt(18)

        prs.save(str(deck))

        # Inject broken timing spid=9999
        tmp_zip = self.tmp / "bad_broken.pptx"
        with zipfile.ZipFile(deck, "r") as zin, zipfile.ZipFile(tmp_zip, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info)
                if info.filename == "ppt/slides/slide1.xml":
                    root = etree.fromstring(data)
                    timing = etree.fromstring(
                        f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par>'
                        '<p:cTn id="1" nodeType="tmRoot"><p:childTnLst><p:seq>'
                        '<p:cTn id="2" nodeType="mainSeq"><p:childTnLst>'
                        '<p:par><p:cTn id="3"><p:childTnLst><p:set><p:cBhvr>'
                        '<p:cTn id="4"/><p:tgtEl><p:spTgt spid="9999"/></p:tgtEl>'
                        '</p:cBhvr></p:set></p:childTnLst></p:cTn></p:par>'
                        '</p:childTnLst></p:cTn></p:seq></p:childTnLst></p:cTn>'
                        '</p:par></p:tnLst></p:timing>'
                    )
                    root.append(timing)
                    data = etree.tostring(root, xml_declaration=True, encoding="UTF-8")
                zout.writestr(info, data)

        audit = audit_pptx(tmp_zip)
        kinds = {i["kind"] for i in audit["issues"]}
        self.assertIn("empty_placeholder", kinds)
        self.assertIn("tiny_font", kinds)
        self.assertIn("overlapping_text", kinds)
        self.assertIn("text_overflow", kinds)
        self.assertIn("broken_animation_ref", kinds)


class TestWarpDocxReview(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wd_docx_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_tracked_changes_and_margin_comments(self) -> None:
        src = _make_sample_docx(self.tmp / "paper.docx")
        out = self.tmp / "paper_reviewed.docx"

        # Multi-run edit + table edit + inline comment
        res = apply_tracked_changes(
            src,
            [
                {
                    "find": "achieves 82.4 percent accuracy",
                    "replace": "reaches 91.2% accuracy",
                    "comment": "Updated after fixing preprocessing.",
                },
                {"find": "OldBaseline", "replace": "WarpNet-v2"},
                {"find": "NonExistentPhrase", "replace": "X"},
            ],
            out_path=out,
            author="ReviewerA",
        )
        self.assertEqual(res["applied"], 2)
        self.assertEqual(res["comments_added"], 1)
        self.assertEqual(res["not_found"], ["NonExistentPhrase"])

        # Add standalone margin comment
        cres = add_margin_comment(
            out, "benchmark", "Specify dataset split version.", author="ReviewerB"
        )
        self.assertTrue(cres["added"])

        # Verify OOXML integrity (Content_Types, rels, comments.xml)
        with zipfile.ZipFile(out, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("word/comments.xml", names)
            ct = etree.fromstring(zf.read("[Content_Types].xml"))
            self.assertTrue(
                any(
                    ov.get("PartName") == "/word/comments.xml"
                    for ov in ct.findall(f"{{{CT_NS}}}Override")
                )
            )
            rels = etree.fromstring(zf.read("word/_rels/document.xml.rels"))
            self.assertTrue(
                any(
                    r.get("Target") == "comments.xml"
                    for r in rels.findall(f"{{{REL_NS}}}Relationship")
                )
            )
            doc_xml = etree.fromstring(zf.read("word/document.xml"))
            self.assertEqual(len(doc_xml.findall(f".//{{{W_NS}}}del")), 2)
            self.assertEqual(len(doc_xml.findall(f".//{{{W_NS}}}ins")), 2)
            self.assertEqual(len(doc_xml.findall(f".//{{{W_NS}}}commentRangeStart")), 2)
            self.assertEqual(len(doc_xml.findall(f".//{{{W_NS}}}commentRangeEnd")), 2)
            self.assertEqual(len(doc_xml.findall(f".//{{{W_NS}}}commentReference")), 2)

        info = inspect_docx(out)
        self.assertEqual(len(info["headings"]), 2)
        self.assertEqual(len(info["tables"]), 1)
        self.assertEqual(len(info["headers"]), 1)
        self.assertEqual(len(info["footers"]), 1)
        self.assertEqual(len(info["comments"]), 2)
        self.assertEqual(info["tracked_changes"]["insertion_count"], 2)
        self.assertEqual(info["tracked_changes"]["deletion_count"], 2)

    def test_add_margin_comment_from_document_object(self) -> None:
        from docx import Document

        doc = Document()
        doc.add_paragraph("Sample finding in abstract.")
        out = self.tmp / "from_obj.docx"
        res = add_margin_comment(doc, "Sample finding", "Needs CI.", out_path=out)
        self.assertTrue(res["added"])
        self.assertTrue(out.is_file())


class TestWarpXlsx(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wd_xlsx_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_write_and_inspect_with_formulas_chart_and_errors(self) -> None:
        import openpyxl

        wb_path = self.tmp / "results.xlsx"
        res = write_table_sheet(
            wb_path,
            "Benchmarks",
            headers=["Model", "Latency_ms", "Throughput", "Score", "Accuracy %"],
            rows=[
                ["Base", 12.5, 80, None, 0.84],
                ["WarpV1", 8.2, 122, None, 0.89],
                ["WarpV2", 6.1, 164, None, 0.93],
            ],
            formulas={"Score": "=ROUND(C{r}/B{r},2)"},
            summary_row=True,
            chart={"type": "bar", "title": "Throughput Comparison", "x_col": 1, "y_cols": [3]},
        )
        self.assertTrue(res["has_chart"])
        self.assertGreaterEqual(res["formula_count"], 7)

        # Add second sheet with line chart + deliberate error cells
        write_table_sheet(
            wb_path,
            "Trend",
            headers=["Epoch", "Loss"],
            rows=[[1, 1.4], [2, 0.9], [3, 0.6]],
            summary_row=False,
            chart={"type": "line", "title": "Loss Curve", "x_col": 1, "y_cols": [2]},
        )

        wb = openpyxl.load_workbook(str(wb_path))
        ws = wb["Trend"]
        ws["C2"] = "#DIV/0!"
        ws["C3"] = "#REF!"
        ws["C4"] = "#VALUE!"
        ws["C5"] = "#NAME?"
        wb.save(str(wb_path))

        info = inspect_xlsx(wb_path)
        self.assertEqual(info["sheet_names"], ["Benchmarks", "Trend"])
        self.assertEqual(info["error_count"], 4)
        err_tokens = {e["error"] for e in info["errors"]}
        self.assertEqual(err_tokens, {"#DIV/0!", "#REF!", "#VALUE!", "#NAME?"})
        b_sheet = info["sheets"][0]
        self.assertEqual(b_sheet["headers"][0], "Model")
        self.assertGreaterEqual(b_sheet["formula_count"], 7)


class TestWarpCite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wd_cite_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_lookup_doi_openalex_and_format_bibtex(self) -> None:
        def fake_crossref(url: str, timeout: int) -> dict:
            self.assertIn("api.crossref.org/works/10.1000%2Fxyz123", url)
            return {
                "message": {
                    "title": ["Attention Is All You Need"],
                    "author": [{"given": "Ashish", "family": "Vaswani"}],
                    "container-title": ["Journal of Machine Learning Research"],
                    "issued": {"date-parts": [[2017, 6]]},
                    "volume": "18",
                    "page": "1-15",
                    "type": "journal-article",
                }
            }

        meta = lookup_doi("https://doi.org/10.1000/xyz123", fetcher=fake_crossref)
        self.assertEqual(meta["year"], 2017)
        self.assertEqual(meta["authors"], ["Ashish Vaswani"])

        bib = format_bibtex(meta, abbrev_journal=True)
        self.assertIn("J. Mach. Learn. Res.", bib)
        self.assertIn("@article{vaswani2017attention,", bib)
        self.assertEqual(
            abbreviate_journal("Communications of the ACM"), "Commun. ACM"
        )

        def fake_oa(url: str, timeout: int) -> dict:
            return {
                "results": [
                    {
                        "title": "FlashAttention",
                        "publication_year": 2022,
                        "doi": "https://doi.org/10.48550/arXiv.2205.14135",
                        "authorships": [{"author": {"display_name": "Tri Dao"}}],
                        "primary_location": {
                            "source": {"display_name": "Advances in Neural Information Processing Systems"}
                        },
                        "biblio": {"first_page": "1", "last_page": "12"},
                        "type": "article",
                    }
                ]
            }

        oa_res = search_openalex("flash attention", max_results=3, fetcher=fake_oa)
        self.assertEqual(len(oa_res), 1)
        self.assertEqual(oa_res[0]["authors"], ["Tri Dao"])
        self.assertIn("Adv. Neural Inf. Process. Syst.", format_bibtex(oa_res[0]))

    def test_audit_citations_tex_and_docx(self) -> None:
        bib_text = """
@article{smith2020,
  author = {Alice Smith},
  title = {Fast Kernels},
  year = {2020},
  journal = {Nature}
}
@article{smith2020,
  author = {Alice Smith},
  title = {Duplicate Entry},
  year = {2020}
}
@article{unused2021,
  author = {Bob Lee},
  title = {Unused Work},
  year = {2021}
}
@article{broken2022,
  title = {Missing Author And Year}
}
"""
        (self.tmp / "refs.bib").write_text(bib_text, encoding="utf-8")
        tex = r"""
\documentclass{article}
\begin{document}
See \cite{smith2020} and \citep[p.~4]{missing2024}.
% \cite{ignoredcomment}
\bibliography{refs}
\end{document}
"""
        (self.tmp / "main.tex").write_text(tex, encoding="utf-8")

        parsed = parse_bibtex(bib_text)
        self.assertEqual(parsed["duplicate_keys"], ["smith2020"])
        self.assertTrue(any(m.get("key") == "broken2022" for m in parsed["malformed_entries"]))

        aud = audit_citations(self.tmp, "main.tex")
        self.assertFalse(aud["ok"])
        self.assertEqual(aud["missing_bib_keys"], ["missing2024"])
        self.assertIn("unused2021", aud["uncited_bib_keys"])
        self.assertNotIn("ignoredcomment", aud["cited_keys"])
        self.assertEqual(aud["duplicate_keys"], ["smith2020"])

        docx_p = _make_sample_docx(self.tmp / "note.docx")
        d_aud = audit_citations(self.tmp, "note.docx")
        self.assertIn("[1, 2]", d_aud["numeric_citations"])
        self.assertIn("Smith et al., 2023", d_aud["author_year_citations"])


class TestDocToolsEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.draft = Path(tempfile.mkdtemp(prefix="wd_draft_"))
        self.shots = Path(tempfile.mkdtemp(prefix="wd_shots_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.draft, ignore_errors=True)
        shutil.rmtree(self.shots, ignore_errors=True)

    def test_security_rejects_traversal_abs_and_symlink(self) -> None:
        with self.assertRaises(ValueError):
            doc_tools.read_office_document(self.draft, "../secret.docx")
        with self.assertRaises(ValueError):
            doc_tools.read_office_document(self.draft, "C:\\Windows\\win.ini")
        with self.assertRaises(ValueError):
            doc_tools.read_office_document(self.draft, "/etc/passwd")
        with self.assertRaises(ValueError):
            doc_tools.read_office_document(self.draft, "a\x00b.pdf")

        # Try creating a symlink if OS privilege permits
        outside = self.shots / "outside.pdf"
        outside.write_bytes(b"%PDF-1.4")
        link_p = self.draft / "evil.pdf"
        try:
            os.symlink(outside, link_p)
        except OSError:
            return
        with self.assertRaises(ValueError):
            doc_tools.read_office_document(self.draft, "evil.pdf")

    def test_read_office_documents(self) -> None:
        pptx_p = _make_sample_pptx(self.draft / "talk.pptx")
        animate_deck(pptx_p)
        r_pptx = doc_tools.read_office_document(self.draft, "talk.pptx")
        self.assertTrue(r_pptx["ok"])
        self.assertEqual(r_pptx["slide_count"], 2)
        self.assertIn("accent1", r_pptx["theme_colors"])
        self.assertEqual(r_pptx["slides"][0]["notes"], "Explain Phase A then swap to Phase B.")

        _make_sample_docx(self.draft / "draft.docx")
        r_docx = doc_tools.read_office_document(self.draft, "draft.docx")
        self.assertTrue(r_docx["ok"])
        self.assertIn("Introduction", r_docx["preview"])

        write_table_sheet(
            self.draft / "data.xlsx",
            "S1",
            ["Name", "Val"],
            [["A", 10], ["B", 20]],
        )
        r_xlsx = doc_tools.read_office_document(self.draft, "data.xlsx")
        self.assertTrue(r_xlsx["ok"])
        self.assertEqual(r_xlsx["sheet_names"], ["S1"])

    def test_real_latex_compile_and_pdf_vision_render(self) -> None:
        bib = (
            "@article{vaswani2017,\n"
            "  author = {Ashish Vaswani},\n"
            "  title = {Attention Is All You Need},\n"
            "  journal = {Adv. Neural Inf. Process. Syst.},\n"
            "  year = {2017}\n"
            "}\n"
        )
        (self.draft / "refs.bib").write_text(bib, encoding="utf-8")
        tex = (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\section{Hello WarpDrive61}\n"
            "See \\cite{vaswani2017} and Section~\\ref{sec:missing}.\n"
            "\\noindent\\rule{20cm}{1pt}\n"
            "\\bibliographystyle{plain}\n"
            "\\bibliography{refs}\n"
            "\\end{document}\n"
        )
        (self.draft / "paper.tex").write_text(tex, encoding="utf-8")

        res = doc_tools.render_document(
            self.draft, "paper.tex", shot_dir=self.shots, dpi=120
        )
        self.assertTrue(res["ok"], f"LaTeX render failed: {res}")
        self.assertEqual(res["kind"], "latex")
        self.assertGreaterEqual(res["page_count"], 1)
        self.assertTrue(Path(res["pdf_path"]).is_file())
        self.assertGreaterEqual(len(res["shots"]), 1)
        self.assertTrue(Path(res["shots"][0]["file"]).is_file())
        self.assertIn("sec:missing", res["undefined_refs"])
        self.assertTrue(any("Overfull \\hbox" in w for w in res["warnings"]))

        # Verify ZERO LaTeX aux/log/bbl junk polluted draft_dir
        draft_files = {p.name for p in self.draft.iterdir()}
        self.assertEqual(draft_files, {"paper.tex", "paper.pdf", "refs.bib"})

        # Verify read_office_document renders PDF pages for Native Vision
        r_pdf = doc_tools.read_office_document(
            self.draft, "paper.pdf", pages="1", render_dir=self.shots / "vis"
        )
        self.assertTrue(r_pdf["ok"])
        self.assertIn("Hello WarpDrive61", r_pdf["text"])
        self.assertEqual(len(r_pdf["shots"]), 1)
        self.assertTrue(Path(r_pdf["shots"][0]["file"]).is_file())

    def test_real_pptx_and_docx_com_render(self) -> None:
        pptx_p = _make_sample_pptx(self.draft / "slides.pptx")
        animate_deck(pptx_p)
        rp = doc_tools.render_document(
            self.draft, "slides.pptx", shot_dir=self.shots / "pptx", dpi=110
        )
        self.assertTrue(rp["ok"], f"PPTX render failed: {rp}")
        self.assertEqual(rp["slide_count"], 2)
        self.assertEqual(len(rp["shots"]), 2)
        self.assertTrue(Path(rp["shots"][0]["file"]).is_file())

        docx_p = _make_sample_docx(self.draft / "report.docx")
        apply_tracked_changes(
            docx_p,
            [{"find": "82.4 percent", "replace": "91.2%", "comment": "Checked."}],
        )
        add_margin_comment(docx_p, "benchmark", "Add dataset link.")
        rd = doc_tools.render_document(
            self.draft, "report.docx", shot_dir=self.shots / "docx", dpi=110
        )
        self.assertTrue(rd["ok"], f"DOCX render failed: {rd}")
        self.assertGreaterEqual(rd["page_count"], 1)
        self.assertTrue(Path(rd["shots"][0]["file"]).is_file())

    def test_cli_read_and_render(self) -> None:
        _make_sample_docx(self.draft / "cli.docx")
        cli_in = json.dumps({"draft_dir": str(self.draft), "rel_path": "cli.docx"})
        proc = subprocess.run(
            [sys.executable, "-P", str(HERE / "doc_tools.py"), "--read"],
            input=cli_in,
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        out = json.loads(proc.stdout)
        self.assertTrue(out["ok"])
        self.assertEqual(out["kind"], "docx")

        # Also test CLI --render on a real PDF generated via PyMuPDF
        import fitz

        pdf_p = self.draft / "cli.pdf"
        with fitz.open() as d:
            pg = d.new_page()
            pg.insert_text((72, 72), "CLI render test page")
            d.save(str(pdf_p))
        r_in = json.dumps(
            {
                "draft_dir": str(self.draft),
                "rel_path": "cli.pdf",
                "shot_dir": str(self.shots / "cli_pdf"),
                "dpi": 100,
            }
        )
        r_proc = subprocess.run(
            [sys.executable, "-P", str(HERE / "doc_tools.py"), "--render"],
            input=r_in,
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(r_proc.returncode, 0, r_proc.stderr + r_proc.stdout)
        r_out = json.loads(r_proc.stdout)
        self.assertTrue(r_out["ok"])
        self.assertEqual(r_out["kind"], "pdf")
        self.assertEqual(r_out["page_count"], 1)
        self.assertTrue(Path(r_out["shots"][0]["file"]).is_file())
        self.assertRegex(
            Path(r_out["shots"][0]["file"]).name,
            r"^shot-\d+-[a-f0-9]{6}\.png$",
        )

        # Verify --render CLI also accepts warp-pi.mjs style {"path": ...} with cwd fallback
        r_proc2 = subprocess.run(
            [sys.executable, "-P", str(HERE / "doc_tools.py"), "--render"],
            cwd=str(self.draft),
            input=json.dumps({"path": "cli.pdf", "shot_dir": str(self.shots / "cli_pdf2"), "dpi": 100}),
            text=True,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )
        self.assertEqual(r_proc2.returncode, 0, r_proc2.stderr + r_proc2.stdout)
        r_out2 = json.loads(r_proc2.stdout)
        self.assertTrue(r_out2["ok"])
        self.assertEqual(r_out2["page_count"], 1)

    def test_projects_scan_tolerates_latex_and_office_scratch_files(self) -> None:
        import projects

        (self.draft / "main.tex").write_text("\\documentclass{article}\n\\begin{document}Hi\\end{document}\n", encoding="utf-8")
        (self.draft / "references.bib").write_text("@article{k,title={T}}\n", encoding="utf-8")
        (self.draft / "bibtex.log").write_text("Database file #1: references.bib\n", encoding="utf-8")
        # Ephemeral LaTeX & Office scratch files must be skipped cleanly in strict draft scan
        for scratch in (
            "main.aux",
            "main.bbl",
            "main.blg",
            "main.fls",
            "main.fdb_latexmk",
            "main.out",
            "main.toc",
            "main.synctex.gz",
            "~$report.docx",
        ):
            (self.draft / scratch).write_bytes(b"scratch\x00bytes")

        root = self.draft.resolve(strict=True)
        names, omitted = projects.scan(root, strict=True)
        self.assertEqual(names, ["bibtex.log", "main.tex", "references.bib"])
        self.assertEqual(omitted, 9)

        # True unsupported binaries (e.g. .exe) must still fail strict draft scan
        (root / "bad.exe").write_bytes(b"MZ")
        with self.assertRaises(ValueError):
            projects.scan(root, strict=True)


if __name__ == "__main__":
    unittest.main()
