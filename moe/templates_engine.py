"""Starter project template scaffolder for WarpDrive61.

Provides 4 clean, ready-to-run academic & office workspace templates:
  1. `ieee-paper`     — IEEE-style LaTeX paper (`main.tex`, `references.bib`, `figures/.keep`, `WARP.md`)
  2. `animated-deck`  — Editorial animated PowerPoint generator (`build_deck.py`, `WARP.md`)
  3. `lab-report`     — Structured CS Lab Report `.docx` generator (`build_report.py`, `WARP.md`)
  4. `data-analysis`  — Experiment-to-Paper workspace (`data.csv`, `analyze.py`, `WARP.md`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------

_IEEE_MAIN_TEX = r"""\documentclass[conference]{IEEEtran}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\usepackage{cite}

\begin{document}

\title{Your Research Paper Title Here}

\author{\IEEEauthorblockN{First Author, Second Author}
\IEEEauthorblockA{Department of Computer Science and Engineering\\
Your University\\
Email: \{first, second\}@example.edu}}

\maketitle

\begin{abstract}
State the problem, your core methodological insight, the experimental setup,
and the headline quantitative result in 120--180 concise words.
\end{abstract}

\begin{IEEEkeywords}
keyword one, keyword two, keyword three
\end{IEEEkeywords}

\section{Introduction}
Motivate the problem clearly and summarize your main contributions as crisp bullets:
\begin{itemize}
  \item We identify \dots
  \item We propose \dots
  \item Empirical evaluation demonstrates \dots
\end{itemize}

\section{Related Work}
Discuss prior methods concisely and cite verified keys from \texttt{references.bib},
for example~\cite{vaswani2017attention}.

\section{Method}
Describe the architecture, algorithm, or mathematical formulation clearly.
\begin{equation}
  \mathcal{L}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell\bigl(f_\theta(x_i), y_i\bigr).
  \label{eq:loss}
\end{equation}

\section{Experiments}
Report baseline comparisons in Table~\ref{tab:results} using \texttt{booktabs}.

\begin{table}[t]
  \centering
  \caption{Summary Comparison on the Target Benchmark (Mean $\pm$ SD).}
  \label{tab:results}
  \begin{tabular}{lrr}
    \toprule
    Method & Latency (ms) & Score (\%) \\
    \midrule
    Baseline & 14.8 $\pm$ 0.6 & 82.1 $\pm$ 0.4 \\
    \textbf{Proposed} & \textbf{9.3 $\pm$ 0.4} & \textbf{85.4 $\pm$ 0.3} \\
    \bottomrule
  \end{tabular}
\end{table}

\section{Conclusion}
Recap the key finding, note concrete limitations, and outline the next step.

\bibliographystyle{IEEEtran}
\bibliography{references}

\end{document}
"""

_IEEE_REFS_BIB = """@inproceedings{vaswani2017attention,
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\\L}ukasz and Polosukhin, Illia},
  title     = {Attention is All You Need},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.03762}
}
"""

_IEEE_WARP_MD = """# Project Instructions

- **Template:** IEEE Conference Paper (`ieee-paper`)
- **Pinned Skills:** `latex`, `cite`
- **Conventions:**
  - Keep figures as vector PDF or 300-DPI PNG inside `figures/`.
  - Never invent BibTeX entries or DOIs; verify via `/cite` before adding to `references.bib`.
  - Compile `main.tex` with `render_document` and fix all undefined citations and overfull `\\hbox` warnings.
"""

_DECK_BUILD_PY = '''"""Starter editorial animated PowerPoint generator using python-pptx.

Uses `c<N>_` shape naming for click-reveal beats processed by
`office_helpers.warp_pptx_anim.animate_deck`.
"""

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

# Editorial light-canvas palette (strictly restrained)
CANVAS = RGBColor(0xFA, 0xF9, 0xF5)   # Warm off-white
INK = RGBColor(0x1F, 0x23, 0x28)      # Primary dark ink
MUTED = RGBColor(0x6E, 0x77, 0x81)    # Secondary ink
ACCENT = RGBColor(0xB4, 0x53, 0x09)   # Deep amber accent
LINE = RGBColor(0xDC, 0xD5, 0xC8)     # Subtle hairline divider

FONT_SERIF = "Georgia"
FONT_SANS = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_textbox(slide, left, top, width, height, text, *, font=FONT_SANS, size=15, bold=False, italic=False, color=INK, name=None):
    box = slide.shapes.add_textbox(left, top, width, height)
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return box


def add_hairline(slide, left, top, width):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Pt(1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = LINE
    bar.line.fill.background()
    return bar


def build(out_raw: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, CANVAS)
    add_textbox(s1, Inches(1.0), Inches(2.2), Inches(11.3), Inches(1.4),
                "Project Title Goes Here", font=FONT_SERIF, size=44, bold=True)
    add_hairline(s1, Inches(1.0), Inches(3.85), Inches(3.2))
    add_textbox(s1, Inches(1.0), Inches(4.1), Inches(9.5), Inches(0.8),
                "One-line subtitle describing the problem, approach, and key result",
                size=20, color=MUTED)
    add_textbox(s1, Inches(1.0), Inches(6.4), Inches(9.5), Inches(0.5),
                "Author Name  |  Department / Venue  |  Date", size=13, color=MUTED)

    # Slide 2: Click-reveal problem & KPIs
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, CANVAS)
    add_textbox(s2, Inches(0.9), Inches(0.6), Inches(11.5), Inches(0.7),
                "Problem & Key Findings", font=FONT_SERIF, size=28, bold=True)
    add_hairline(s2, Inches(0.9), Inches(1.35), Inches(11.5))

    bullets = [
        ("c1_b1", 1.9, "Existing baselines degrade under memory pressure."),
        ("c2_b2", 2.6, "Our approach removes redundant transfers with exact equivalence."),
        ("c3_b3", 3.3, "Verified end-to-end across three benchmark suites."),
    ]
    for shape_name, y_in, copy in bullets:
        add_textbox(s2, Inches(1.0), Inches(y_in), Inches(6.8), Inches(0.6),
                    f"•  {copy}", size=16, name=shape_name)

    # Grouped click-4 KPI callout directly on canvas (no gratuitous card box)
    add_textbox(s2, Inches(8.6), Inches(2.1), Inches(3.6), Inches(1.0),
                "37%", font=FONT_SERIF, size=52, bold=True, color=ACCENT, name="c4_kpi_val")
    add_textbox(s2, Inches(8.6), Inches(3.1), Inches(3.6), Inches(0.6),
                "lower median latency vs. baseline", size=15, color=MUTED, name="c4_kpi_lbl")

    prs.save(str(out_raw))


def main() -> None:
    raw_path = Path("deck_raw.pptx")
    anim_path = Path("deck.pptx")
    build(raw_path)

    try:
        from office_helpers.warp_pptx_anim import animate_deck, audit_pptx
        animate_deck(str(raw_path), out_path=str(anim_path))
        print("Audit:", audit_pptx(str(anim_path)))
    except ImportError:
        raw_path.replace(anim_path)
        print("Saved deck.pptx (install/enable office_helpers.warp_pptx_anim to apply click animations).")


if __name__ == "__main__":
    main()
'''

_DECK_WARP_MD = """# Project Instructions

- **Template:** Editorial Animated Deck (`animated-deck`)
- **Pinned Skills:** `slides`
- **Conventions:**
  - Light canvas, dark ink, zero gratuitous card boxes or pill badges.
  - Prefix animated shapes with `c<N>_` and run `office_helpers.warp_pptx_anim.animate_deck`.
  - Render and visually inspect slides via `render_document` before delivery.
"""

_LAB_BUILD_PY = r'''"""Structured CS Lab Report Word (.docx) generator using python-docx."""

from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


def set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def add_code_block(doc: Document, code: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(code.strip("\n"))
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x1F, 0x23, 0x28)


def build_report(out_path: Path) -> None:
    doc = Document()

    # Clean document margins
    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)

    # Normal body style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    # Title
    doc.add_heading("CSE XXX — Lab Report N: Experiment Title", level=0)
    meta = doc.add_paragraph("Student Name  |  ID: 0000000  |  Section: A  |  Date: YYYY-MM-DD")
    meta.runs[0].font.color.rgb = RGBColor(0x57, 0x60, 0x6A)

    # 1. Objectives
    doc.add_heading("1. Objectives", level=1)
    for item in [
        "Implement and analyze the core algorithm described in the lab manual.",
        "Measure runtime and memory behavior across increasing input sizes.",
        "Verify correctness against edge cases and document complexity bounds.",
    ]:
        doc.add_paragraph(item, style="List Bullet")

    # 2. Theory & Intuition
    doc.add_heading("2. Introduction & Theory", level=1)
    doc.add_paragraph(
        "Explain the intuition first: what problem this concept solves, why naive "
        "approaches fall short, and the formal definition with time/space complexity."
    )

    # 3. Implementation
    doc.add_heading("3. Implementation", level=1)
    doc.add_paragraph("Key excerpt of the implementation:")
    add_code_block(
        doc,
        """
def solve(items):
    # Replace with your core implementation
    return sorted(items)
        """,
    )

    # 4. Experimental Results
    doc.add_heading("4. Results & Analysis", level=1)
    cap = doc.add_paragraph("Table 1: Measured runtime across input sizes.")
    cap.runs[0].bold = True
    cap.paragraph_format.keep_with_next = True

    table = doc.add_table(rows=4, cols=3)
    headers = ["Input Size (n)", "Time (ms)", "Observations"]
    rows = [
        ("100", "0.12", "Warm-up negligible"),
        ("1,000", "1.45", "Matches expected growth"),
        ("10,000", "18.90", "Memory bandwidth visible"),
    ]
    for c_idx, text in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        cell.text = text
        cell.paragraphs[0].runs[0].bold = True
        set_cell_shading(cell, "EAECEF")
    for r_idx, row_vals in enumerate(rows, start=1):
        for c_idx, val in enumerate(row_vals):
            table.rows[r_idx].cells[c_idx].text = val

    # 5. Conclusion
    doc.add_heading("5. Conclusion", level=1)
    doc.add_paragraph(
        "Summarize the verified outcomes, key pitfalls discovered during testing, "
        "and how the measured behavior aligns with theoretical complexity."
    )

    doc.save(str(out_path))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    build_report(Path("report.docx"))
'''

_LAB_WARP_MD = """# Project Instructions

- **Template:** CS Lab Report (`lab-report`)
- **Pinned Skills:** `docx`
- **Conventions:**
  - Use real Word heading styles (`Heading 1`, `Heading 2`), crisp tables, and monospace code blocks.
  - Keep captions attached (`keep_with_next`) and verify rendered pages via `render_document`.
"""

_DATA_CSV = """method,run,latency_ms,accuracy
baseline,1,15.2,81.8
baseline,2,14.6,82.4
baseline,3,14.9,82.1
baseline,4,14.4,81.9
baseline,5,15.0,82.3
proposed,1,9.5,85.2
proposed,2,9.1,85.6
proposed,3,9.3,85.4
proposed,4,9.6,85.1
proposed,5,9.0,85.7
"""

_DATA_ANALYZE_PY = r'''"""Experiment-to-Paper pipeline: stats + 300-DPI figure + live-formula XLSX + LaTeX table."""

import csv
from collections import defaultdict
from pathlib import Path
import statistics


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = []
        for r in csv.DictReader(fh):
            rows.append({
                "method": r["method"].strip(),
                "run": int(r["run"]),
                "latency_ms": float(r["latency_ms"]),
                "accuracy": float(r["accuracy"]),
            })
    return rows


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)

    stats = {}
    for method, items in grouped.items():
        lat = [x["latency_ms"] for x in items]
        acc = [x["accuracy"] for x in items]
        stats[method] = {
            "n": len(items),
            "lat_mean": statistics.mean(lat),
            "lat_sd": statistics.stdev(lat) if len(lat) > 1 else 0.0,
            "acc_mean": statistics.mean(acc),
            "acc_sd": statistics.stdev(acc) if len(acc) > 1 else 0.0,
        }
    return stats


def write_booktabs(stats: dict[str, dict[str, float]], out_path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Benchmark Summary (Mean $\pm$ SD).}",
        r"  \label{tab:summary}",
        r"  \begin{tabular}{lrr}",
        r"    \toprule",
        r"    Method & Latency (ms) & Accuracy (\%) \\",
        r"    \midrule",
    ]
    for method, s in stats.items():
        lines.append(
            f"    {method.title()} & {s['lat_mean']:.2f} $\\pm$ {s['lat_sd']:.2f} & "
            f"{s['acc_mean']:.2f} $\\pm$ {s['acc_sd']:.2f} \\\\"
        )
    lines.extend([
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_plot(stats: dict[str, dict[str, float]], out_png: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")
        return

    methods = list(stats.keys())
    means = [stats[m]["lat_mean"] for m in methods]
    sds = [stats[m]["lat_sd"] for m in methods]

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"][: len(methods)]
    ax.bar(methods, means, yerr=sds, capsize=4, color=colors, width=0.55, edgecolor="#1F2328", linewidth=0.6)
    ax.set_ylabel("Latency (ms)", fontsize=9)
    ax.set_title("Latency Comparison (Mean ± SD)", fontsize=9.5, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8.5)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_xlsx(rows: list[dict], out_xlsx: Path) -> None:
    try:
        from openpyxl import Workbook
    except ImportError:
        print("openpyxl not installed; skipping results.xlsx generation.")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "Raw Data"
    ws.append(["Method", "Run", "Latency (ms)", "Accuracy (%)"])
    for r in rows:
        ws.append([r["method"], r["run"], r["latency_ms"], r["accuracy"]])

    ws_sum = wb.create_sheet("Summary")
    ws_sum.append(["Method", "Mean Latency (ms)", "SD Latency (ms)", "Mean Accuracy (%)"])
    last_row = len(rows) + 1
    for method in sorted({r["method"] for r in rows}):
        ws_sum.append([
            method,
            f"=AVERAGEIF('Raw Data'!$A$2:$A${last_row},A{ws_sum.max_row + 1},'Raw Data'!$C$2:$C${last_row})",
            f"=IFERROR(_xlfn.STDEV.S('Raw Data'!$C$2:$C${last_row}),0)",
            f"=AVERAGEIF('Raw Data'!$A$2:$A${last_row},A{ws_sum.max_row + 1},'Raw Data'!$D$2:$D${last_row})",
        ])

    wb.save(str(out_xlsx))


def main() -> None:
    rows = load_rows(Path("data.csv"))
    stats = summarize(rows)
    write_booktabs(stats, Path("table_summary.tex"))
    write_plot(stats, Path("fig_latency.png"))
    write_xlsx(rows, Path("results.xlsx"))
    print("Generated: table_summary.tex, fig_latency.png, results.xlsx")


if __name__ == "__main__":
    main()
'''

_DATA_WARP_MD = """# Project Instructions

- **Template:** Experiment-to-Paper Data Analysis (`data-analysis`)
- **Pinned Skills:** `plot`
- **Conventions:**
  - Keep raw measurements untouched in `data.csv`.
  - Generate live-formula Excel workbooks (`results.xlsx`), 300-DPI colorblind-safe figures, and `booktabs` LaTeX tables.
  - Report exact statistical tests and `n` alongside every error bar.
"""


TEMPLATES: dict[str, dict[str, Any]] = {
    "ieee-paper": {
        "id": "ieee-paper",
        "title": "IEEE Paper",
        "description": "IEEE-style LaTeX manuscript with booktabs table, verified BibTeX stub, and figures folder.",
        "defaultSkills": ["latex", "cite"],
        "files": {
            "main.tex": _IEEE_MAIN_TEX,
            "references.bib": _IEEE_REFS_BIB,
            "figures/.keep": "",
            "WARP.md": _IEEE_WARP_MD,
        },
    },
    "animated-deck": {
        "id": "animated-deck",
        "title": "Animated Deck",
        "description": "Editorial light-canvas PowerPoint generator using python-pptx and c<N>_ click-reveal animations.",
        "defaultSkills": ["slides"],
        "files": {
            "build_deck.py": _DECK_BUILD_PY,
            "WARP.md": _DECK_WARP_MD,
        },
    },
    "lab-report": {
        "id": "lab-report",
        "title": "CS Lab Report",
        "description": "Structured Word (.docx) lab report generator with clean headings, code blocks, and formatted tables.",
        "defaultSkills": ["docx"],
        "files": {
            "build_report.py": _LAB_BUILD_PY,
            "WARP.md": _LAB_WARP_MD,
        },
    },
    "data-analysis": {
        "id": "data-analysis",
        "title": "Data Analysis",
        "description": "Experiment-to-Paper workspace turning data.csv into results.xlsx (live formulas), 300-DPI plot, and booktabs table.",
        "defaultSkills": ["plot"],
        "files": {
            "data.csv": _DATA_CSV,
            "analyze.py": _DATA_ANALYZE_PY,
            "WARP.md": _DATA_WARP_MD,
        },
    },
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_templates() -> list[dict[str, Any]]:
    """Return metadata summaries for all built-in starter project templates."""
    return [
        {
            "id": tpl["id"],
            "title": tpl["title"],
            "description": tpl["description"],
            "defaultSkills": list(tpl["defaultSkills"]),
            "files": sorted(tpl["files"].keys()),
        }
        for tpl in TEMPLATES.values()
    ]


def scaffold_template(
    template_id: str,
    target_dir: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Write starter template files into `target_dir`.

    Returns `{template_id, title, files, defaultSkills}`.
    """
    tid = (template_id or "").strip().lower()
    tpl = TEMPLATES.get(tid)
    if tpl is None:
        raise ValueError(f"Unknown template_id: {template_id!r}. Available: {sorted(TEMPLATES.keys())}")

    root = Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)
    resolved_root = root.resolve()

    written: list[str] = []
    for rel_path, content in tpl["files"].items():
        norm_rel = rel_path.replace("\\", "/")
        dest = (root / norm_rel).resolve()
        try:
            dest.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"Template path escapes target directory: {rel_path!r}") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and not overwrite:
            written.append(norm_rel)
            continue
        dest.write_text(content, encoding="utf-8", newline="\n")
        written.append(norm_rel)

    return {
        "template_id": tpl["id"],
        "title": tpl["title"],
        "files": sorted(written),
        "defaultSkills": list(tpl["defaultSkills"]),
    }
