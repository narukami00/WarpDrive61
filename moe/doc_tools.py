"""Academic & Office Document Engine for WarpDrive61.

Provides safe, bounded inspection (``read_office_document``) and visual/PDF
compilation & rendering (``render_document``) for ``.tex``, ``.pdf``, ``.pptx``,
``.docx``, and ``.xlsx`` files inside a project's ``draft_dir``.

Standalone CLI:
    python -P doc_tools.py --read   < input.json
    python -P doc_tools.py --render < input.json
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

from lxml import etree

# Support running both as imported module inside `moe/` and as standalone `python -P doc_tools.py`.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from office_helpers.warp_docx_review import inspect_docx
from office_helpers.warp_pptx_anim import EMU_PER_INCH, audit_pptx
from office_helpers.warp_xlsx import inspect_xlsx

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:")
_OVERFULL_RE = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*?(?:at lines? (\d+(?:--\d+)?))?", re.I)
_UNDEF_REF_RE = re.compile(r"LaTeX Warning: Reference `([^']+)' on page \d+ undefined")
_UNDEF_CITE_RE = re.compile(r"LaTeX Warning: Citation `([^']+)' on page \d+ undefined")
_TEX_ERROR_RE = re.compile(r"^(?:! (.+)|.+?:(\d+): (.+))$")
_TEX_COPY_EXTS = {
    ".tex",
    ".bib",
    ".bst",
    ".cls",
    ".sty",
    ".def",
    ".cfg",
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".eps",
    ".svg",
    ".csv",
    ".tsv",
    ".dat",
    ".txt",
}
_TEX_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".warp_shots", ".venv"}


def _resolve_safe_path(draft_dir: str | Path, rel_path: str | Path) -> Path:
    """Strictly validate ``rel_path`` stays inside ``draft_dir`` with no traversal or symlinks."""
    if not isinstance(rel_path, (str, Path)):
        raise ValueError("Document path must be a string.")
    raw = str(rel_path).replace("\x00", "").strip()
    if not raw or "\x00" in str(rel_path):
        raise ValueError("Invalid document path.")
    if raw.startswith(("/", "\\")) or _DRIVE_ABS_RE.match(raw):
        raise ValueError(f"Absolute paths are not allowed: {rel_path}")
    # Check normalized POSIX-style parts for parent traversal
    parts = [p for p in re.split(r"[\\/]+", raw) if p]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal is not allowed: {rel_path}")

    root = Path(draft_dir).resolve(strict=True)
    cur = root
    for part in parts:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            if os.path.islink(cur):
                raise ValueError(f"Symlinks are not allowed: {rel_path}")
            # Also detect Windows junctions via reparse-point check if available
            try:
                if hasattr(cur, "is_junction") and cur.is_junction():
                    raise ValueError(f"Junctions are not allowed: {rel_path}")
            except OSError:
                pass
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes draft directory: {rel_path}")
    return resolved


def _parse_pages(pages: Any, total: int, max_pages: int) -> list[int]:
    """Normalize ``pages`` (None, int, list[int], or '1-3,5') to 1-based page numbers."""
    cap = max(1, int(max_pages))
    if total <= 0:
        return []
    if pages is None or pages == "":
        return list(range(1, min(total, cap) + 1))

    selected: list[int] = []
    if isinstance(pages, int):
        candidates = [pages]
    elif isinstance(pages, (list, tuple)):
        candidates = []
        for item in pages:
            try:
                candidates.append(int(item))
            except (TypeError, ValueError):
                continue
    else:
        candidates = []
        for tok in str(pages).split(","):
            t = tok.strip()
            if not t:
                continue
            m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", t)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if a <= b:
                    candidates.extend(range(a, b + 1))
                else:
                    candidates.extend(range(a, b - 1, -1))
            elif t.isdigit():
                candidates.append(int(t))

    for p in candidates:
        if 1 <= p <= total and p not in selected:
            selected.append(p)
            if len(selected) >= cap:
                break
    return selected


def _render_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    pages: Any = None,
    max_pages: int = 6,
    dpi: int = 150,
    label_prefix: str = "page",
) -> tuple[int, list[dict[str, Any]]]:
    """Render selected PDF pages to PNGs via PyMuPDF (``fitz``)."""
    import fitz

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_dpi = max(72, min(300, int(dpi)))
    zoom = safe_dpi / 72.0
    shots: list[dict[str, Any]] = []

    with fitz.open(str(pdf_path)) as doc:
        total = doc.page_count
        chosen = _parse_pages(pages, total, max_pages)
        for pno in chosen:
            page = doc[pno - 1]
            # Bound max pixels safely to avoid giant memory spikes
            rect = page.rect
            scale = zoom
            est_px = (rect.width * scale) * (rect.height * scale)
            if est_px > 4_000_000:
                scale = (4_000_000 / max(1.0, rect.width * rect.height)) ** 0.5
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            fname = f"shot-{int(time.time() * 1000)}-{secrets.token_hex(3)}.png"
            fpath = out_dir / fname
            pix.save(str(fpath))
            shots.append(
                {
                    "file": str(fpath),
                    "label": f"{label_prefix.capitalize()} {pno}/{total}",
                    "page": pno,
                    "width": pix.width,
                    "height": pix.height,
                }
            )
    return total, shots


def _extract_pptx_theme_colors(pptx_path: Path) -> dict[str, str]:
    colors: dict[str, str] = {}
    try:
        with zipfile.ZipFile(pptx_path, "r") as zf:
            theme_files = sorted(
                n for n in zf.namelist() if re.fullmatch(r"ppt/theme/theme\d+\.xml", n)
            )
            if not theme_files:
                return colors
            root = etree.fromstring(zf.read(theme_files[0]))
            clr_scheme = root.find(f".//{{{A_NS}}}clrScheme")
            if clr_scheme is None:
                return colors
            for child in clr_scheme:
                tag = etree.QName(child).localname
                srgb = child.find(f"{{{A_NS}}}srgbClr")
                sysc = child.find(f"{{{A_NS}}}sysClr")
                if srgb is not None and srgb.get("val"):
                    colors[tag] = "#" + srgb.get("val").upper()
                elif sysc is not None and sysc.get("lastClr"):
                    colors[tag] = "#" + sysc.get("lastClr").upper()
    except Exception:
        pass
    return colors


def _read_pptx(path: Path, max_chars: int) -> dict[str, Any]:
    from pptx import Presentation

    prs = Presentation(str(path))
    audit = audit_pptx(path)
    theme_colors = _extract_pptx_theme_colors(path)
    master_names = [
        (m.name or f"Master {i + 1}") for i, m in enumerate(prs.slide_masters)
    ]

    slides_out: list[dict[str, Any]] = []
    used_chars = 0
    truncated = False

    for idx, slide in enumerate(prs.slides, start=1):
        audit_s = audit["per_slide"][idx - 1] if idx - 1 < len(audit["per_slide"]) else {}
        shapes_info: list[dict[str, Any]] = []
        for shp in slide.shapes:
            if truncated:
                break
            bbox = {
                "left_in": round((shp.left or 0) / EMU_PER_INCH, 2),
                "top_in": round((shp.top or 0) / EMU_PER_INCH, 2),
                "width_in": round((shp.width or 0) / EMU_PER_INCH, 2),
                "height_in": round((shp.height or 0) / EMU_PER_INCH, 2),
            }
            txt = ""
            if getattr(shp, "has_text_frame", False):
                txt = (shp.text_frame.text or "").strip()
            elif getattr(shp, "has_table", False):
                rows = [
                    " | ".join((c.text or "").strip() for c in r.cells)
                    for r in shp.table.rows[:5]
                ]
                txt = "[Table] " + " / ".join(rows)
            if len(txt) > 500:
                txt = txt[:500] + "…"
            if used_chars + len(txt) > max_chars:
                remain = max(0, max_chars - used_chars)
                txt = txt[:remain]
                truncated = True
            used_chars += len(txt)
            shapes_info.append(
                {
                    "id": shp.shape_id,
                    "name": shp.name or "",
                    "type": str(shp.shape_type).split(".")[-1] if shp.shape_type else "",
                    "bbox": bbox,
                    "text": txt,
                }
            )

        notes = ""
        try:
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = (slide.notes_slide.notes_text_frame.text or "").strip()[:400]
        except Exception:
            notes = ""

        slides_out.append(
            {
                "slide": idx,
                "title": audit_s.get("title", ""),
                "layout": audit_s.get("layout", ""),
                "clicks": audit_s.get("clicks", 0),
                "has_transition": audit_s.get("has_transition", False),
                "notes": notes,
                "shapes": shapes_info,
            }
        )

    return {
        "ok": True,
        "kind": "pptx",
        "path": str(path),
        "slide_count": len(prs.slides),
        "size_in": {
            "width": round((prs.slide_width or 0) / EMU_PER_INCH, 2),
            "height": round((prs.slide_height or 0) / EMU_PER_INCH, 2),
        },
        "masters": master_names,
        "theme_colors": theme_colors,
        "animated_slides": audit["animated_slides"],
        "total_clicks": audit["total_clicks"],
        "issues": audit["issues"],
        "slides": slides_out,
        "truncated": truncated,
    }


def _read_docx(path: Path, max_chars: int) -> dict[str, Any]:
    from docx import Document

    info = inspect_docx(path)
    doc = Document(str(path))
    preview_lines: list[str] = []
    used = 0
    truncated = False
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue
        style = p.style.name if p.style else "Normal"
        line = f"[{style}] {txt}"
        if used + len(line) > max_chars:
            preview_lines.append(line[: max(0, max_chars - used)])
            truncated = True
            break
        preview_lines.append(line)
        used += len(line) + 1

    return {
        "ok": True,
        "kind": "docx",
        **info,
        "preview": "\n".join(preview_lines),
        "truncated": truncated,
    }


def _read_pdf(
    path: Path,
    *,
    pages: Any,
    max_chars: int,
    render_dir: str | Path | None,
) -> dict[str, Any]:
    import fitz

    with fitz.open(str(path)) as doc:
        if doc.needs_pass:
            raise ValueError("PDF is encrypted.")
        total = doc.page_count
        chosen_text_pages = (
            _parse_pages(pages, total, max_pages=min(total, 20))
            if pages is not None
            else list(range(1, total + 1))
        )
        chunks: list[str] = []
        used = 0
        truncated = False
        for pno in chosen_text_pages:
            txt = (doc[pno - 1].get_text("text") or "").strip()
            block = f"--- Page {pno}/{total} ---\n{txt}"
            if used + len(block) > max_chars:
                chunks.append(block[: max(0, max_chars - used)])
                truncated = True
                break
            chunks.append(block)
            used += len(block) + 2

    shots: list[dict[str, Any]] = []
    if pages is not None and render_dir is not None:
        _, shots = _render_pdf_pages(
            path,
            Path(render_dir),
            pages=pages,
            max_pages=4,
            dpi=150,
            label_prefix="page",
        )

    return {
        "ok": True,
        "kind": "pdf",
        "path": str(path),
        "page_count": total,
        "text": "\n\n".join(chunks),
        "truncated": truncated,
        "shots": shots,
    }


def read_office_document(
    draft_dir: str | Path,
    rel_path: str | Path,
    *,
    pages: Any = None,
    max_chars: int = 9000,
    render_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read structured content from ``.docx``, ``.pptx``, ``.xlsx``, or ``.pdf`` inside ``draft_dir``."""
    path = _resolve_safe_path(draft_dir, rel_path)
    if not path.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")
    ext = path.suffix.lower()
    cap = max(200, int(max_chars))

    if ext == ".docx":
        return _read_docx(path, cap)
    if ext == ".pptx":
        return _read_pptx(path, cap)
    if ext == ".xlsx":
        return {"ok": True, "kind": "xlsx", **inspect_xlsx(path)}
    if ext == ".pdf":
        return _read_pdf(path, pages=pages, max_chars=cap, render_dir=render_dir)
    raise ValueError(f"Unsupported office document type: {ext}")


def _copy_tex_workspace(src_tex: Path, draft_root: Path, build_dir: Path) -> Path:
    """Copy the source ``.tex`` and supporting assets into an isolated temp build dir."""
    src_parent = src_tex.parent
    for dirpath, dirnames, filenames in os.walk(src_parent):
        dirnames[:] = [d for d in dirnames if d not in _TEX_SKIP_DIRS]
        dp = Path(dirpath)
        rel_dir = dp.relative_to(src_parent)
        target_dir = build_dir / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            src_file = dp / fn
            if os.path.islink(src_file):
                continue
            if not src_file.resolve(strict=False).is_relative_to(draft_root):
                continue
            if src_file.suffix.lower() in _TEX_COPY_EXTS:
                shutil.copy2(src_file, target_dir / fn)
    return build_dir / src_tex.name


def _detect_tex_engine(tex_text: str, engine: str) -> str:
    req = (engine or "auto").strip().lower()
    if req in ("pdflatex", "xelatex", "lualatex"):
        return req
    if re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*(?:fontspec|xeCJK|unicode-math)[^}]*\}", tex_text):
        return "xelatex"
    return "pdflatex"


def _parse_latex_log(log_text: str) -> tuple[list[str], list[str], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    undef_refs: list[str] = []
    undef_cites: list[str] = []

    for line in log_text.splitlines():
        s = line.strip()
        em = _TEX_ERROR_RE.match(s)
        if em:
            msg = em.group(1) or f"line {em.group(2)}: {em.group(3)}"
            if msg and msg not in errors:
                errors.append(msg)

        for rm in _UNDEF_REF_RE.finditer(s):
            ref = rm.group(1)
            if ref not in undef_refs:
                undef_refs.append(ref)

        for cm in _UNDEF_CITE_RE.finditer(s):
            cite = cm.group(1)
            if cite not in undef_cites:
                undef_cites.append(cite)

        om = _OVERFULL_RE.search(s)
        if om:
            pts = float(om.group(1))
            if pts > 4.0:
                loc = f" (line {om.group(2)})" if om.group(2) else ""
                w_msg = f"Overfull \\hbox ({pts:.1f}pt too wide){loc}"
                if w_msg not in warnings:
                    warnings.append(w_msg)

    for ref in undef_refs:
        warnings.append(f"Undefined reference: {ref} (??)")
    for cite in undef_cites:
        warnings.append(f"Undefined citation: {cite} ([?])")
    return errors[:25], warnings[:40], undef_refs[:30], undef_cites[:30]


def _render_latex(
    src_tex: Path,
    draft_root: Path,
    shot_dir: Path,
    *,
    pages: Any,
    engine: str,
    max_pages: int,
    dpi: int,
) -> dict[str, Any]:
    tex_text = src_tex.read_text(encoding="utf-8", errors="replace")
    chosen_engine = _detect_tex_engine(tex_text, engine)
    exe = shutil.which(chosen_engine)
    if not exe:
        return {
            "ok": False,
            "kind": "latex",
            "engine": chosen_engine,
            "pdf_path": None,
            "page_count": 0,
            "errors": [f"LaTeX engine '{chosen_engine}' not found on PATH."],
            "warnings": [],
            "undefined_refs": [],
            "undefined_citations": [],
            "shots": [],
            "summary": f"Missing {chosen_engine}",
        }

    needs_bibtex = bool(
        re.search(r"\\bibliography\{", tex_text)
        and any(src_tex.parent.glob("*.bib"))
    )
    stem = src_tex.stem
    flags = ["-interaction=nonstopmode", "-halt-on-error", "-file-line-error"]
    run_errors: list[str] = []
    log_text = ""

    with tempfile.TemporaryDirectory(prefix="warp_tex_") as tmp_dir:
        build_dir = Path(tmp_dir)
        build_tex = _copy_tex_workspace(src_tex, draft_root, build_dir)
        cmd = [exe, *flags, build_tex.name]

        def _run_step(step_cmd: list[str], timeout_s: int = 90) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                step_cmd,
                cwd=str(build_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )

        try:
            res1 = _run_step(cmd)
            if res1.returncode != 0:
                run_errors.append(f"{chosen_engine} pass 1 exited with code {res1.returncode}")
            else:
                if needs_bibtex:
                    bib_exe = shutil.which("bibtex")
                    if bib_exe:
                        bres = _run_step([bib_exe, stem], timeout_s=45)
                        if bres.returncode != 0:
                            run_errors.append(f"bibtex exited with code {bres.returncode}")
                res2 = _run_step(cmd)
                if res2.returncode != 0:
                    run_errors.append(f"{chosen_engine} pass 2 exited with code {res2.returncode}")
                else:
                    log_p = build_dir / f"{stem}.log"
                    partial_log = log_p.read_text(encoding="utf-8", errors="replace") if log_p.is_file() else ""
                    if (
                        needs_bibtex
                        or "Rerun to get" in partial_log
                        or "Label(s) may have changed" in partial_log
                    ):
                        res3 = _run_step(cmd)
                        if res3.returncode != 0:
                            run_errors.append(f"{chosen_engine} pass 3 exited with code {res3.returncode}")
        except subprocess.TimeoutExpired:
            run_errors.append("LaTeX compilation timed out.")

        log_path = build_dir / f"{stem}.log"
        if log_path.is_file():
            log_text = log_path.read_text(encoding="utf-8", errors="replace")

        log_errors, warnings, undef_refs, undef_cites = _parse_latex_log(log_text)
        all_errors = log_errors if log_errors else run_errors

        built_pdf = build_dir / f"{stem}.pdf"
        out_pdf = src_tex.with_suffix(".pdf")
        shots: list[dict[str, Any]] = []
        page_count = 0

        if built_pdf.is_file():
            shutil.copy2(built_pdf, out_pdf)
            page_count, shots = _render_pdf_pages(
                out_pdf,
                shot_dir,
                pages=pages,
                max_pages=max_pages,
                dpi=dpi,
                label_prefix="page",
            )

    ok = out_pdf.is_file() and not run_errors and not log_errors and page_count > 0
    summary = (
        f"LaTeX ({chosen_engine}): {page_count} page(s), "
        f"{len(all_errors)} error(s), {len(warnings)} warning(s)"
    )
    return {
        "ok": ok,
        "kind": "latex",
        "engine": chosen_engine,
        "pdf_path": str(out_pdf) if ok or out_pdf.is_file() else None,
        "page_count": page_count,
        "errors": all_errors,
        "warnings": warnings,
        "undefined_refs": undef_refs,
        "undefined_citations": undef_cites,
        "shots": shots,
        "summary": summary,
    }


def _export_pptx_to_pdf_com(pptx_path: Path, pdf_path: Path) -> None:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    app = None
    pres = None
    try:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        # PowerPoint 16 disallows app.Visible = False; WithWindow=False opens silently.
        pres = app.Presentations.Open(
            str(pptx_path.resolve()),
            True,   # ReadOnly
            False,  # Untitled
            False,  # WithWindow
        )
        pres.SaveAs(str(pdf_path.resolve()), 32)  # 32 = ppSaveAsPDF
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception:
                pass
        if app is not None:
            try:
                if app.Presentations.Count == 0:
                    app.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def _export_docx_to_pdf_com(docx_path: Path, pdf_path: Path) -> None:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    app = None
    doc = None
    try:
        app = win32com.client.DispatchEx("Word.Application")
        app.Visible = False
        app.DisplayAlerts = 0
        doc = app.Documents.Open(
            str(docx_path.resolve()),
            ConfirmConversions=False,
            ReadOnly=True,
            AddToRecentFiles=False,
            Visible=False,
        )
        doc.ExportAsFixedFormat(
            OutputFileName=str(pdf_path.resolve()),
            ExportFormat=17,  # wdExportFormatPDF
            OpenAfterExport=False,
            OptimizeFor=0,
        )
    finally:
        if doc is not None:
            try:
                doc.Close(SaveChanges=0)
            except Exception:
                pass
        if app is not None:
            try:
                if app.Documents.Count == 0:
                    app.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def _render_pptx(
    src_pptx: Path,
    shot_dir: Path,
    *,
    pages: Any,
    max_pages: int,
    dpi: int,
) -> dict[str, Any]:
    audit = audit_pptx(src_pptx)
    errors = [iss for iss in audit["issues"] if iss.get("severity") == "error"]
    warnings = [iss for iss in audit["issues"] if iss.get("severity") != "error"]

    shots: list[dict[str, Any]] = []
    slide_count = audit["slides"]
    com_error = None
    with tempfile.TemporaryDirectory(prefix="warp_pptx_") as tmp_dir:
        tmp_pdf = Path(tmp_dir) / f"{src_pptx.stem}.pdf"
        try:
            _export_pptx_to_pdf_com(src_pptx, tmp_pdf)
            slide_count, shots = _render_pdf_pages(
                tmp_pdf,
                shot_dir,
                pages=pages,
                max_pages=max_pages,
                dpi=dpi,
                label_prefix="slide",
            )
        except Exception as exc:
            com_error = f"PowerPoint COM export failed: {exc}"
            errors.append({"kind": "com_export_error", "severity": "error", "message": com_error})

    ok = com_error is None and not any(e.get("kind") == "broken_animation_ref" for e in errors)
    summary = (
        f"PPTX: {slide_count} slide(s), {audit['animated_slides']} animated, "
        f"{audit['total_clicks']} click(s), {len(audit['issues'])} issue(s)"
    )
    return {
        "ok": ok,
        "kind": "pptx",
        "slide_count": slide_count,
        "animated_slides": audit["animated_slides"],
        "total_clicks": audit["total_clicks"],
        "issues": audit["issues"],
        "warnings": warnings,
        "errors": errors,
        "shots": shots,
        "summary": summary,
    }


def _render_docx(
    src_docx: Path,
    shot_dir: Path,
    *,
    pages: Any,
    max_pages: int,
    dpi: int,
) -> dict[str, Any]:
    info = inspect_docx(src_docx)
    issues: list[dict[str, Any]] = []
    shots: list[dict[str, Any]] = []
    page_count = 0

    with tempfile.TemporaryDirectory(prefix="warp_docx_") as tmp_dir:
        tmp_pdf = Path(tmp_dir) / f"{src_docx.stem}.pdf"
        try:
            _export_docx_to_pdf_com(src_docx, tmp_pdf)
            page_count, shots = _render_pdf_pages(
                tmp_pdf,
                shot_dir,
                pages=pages,
                max_pages=max_pages,
                dpi=dpi,
                label_prefix="page",
            )
        except Exception as exc:
            issues.append(
                {
                    "kind": "com_export_error",
                    "severity": "error",
                    "message": f"Word COM export failed: {exc}",
                }
            )

    ok = page_count > 0 and not issues
    summary = (
        f"DOCX: {page_count} page(s), {len(info['headings'])} heading(s), "
        f"{len(info['comments'])} comment(s), "
        f"{info['tracked_changes']['insertion_count'] + info['tracked_changes']['deletion_count']} revision(s)"
    )
    return {
        "ok": ok,
        "kind": "docx",
        "page_count": page_count,
        "issues": issues,
        "shots": shots,
        "summary": summary,
    }


def render_document(
    draft_dir: str | Path,
    rel_path: str | Path,
    *,
    shot_dir: str | Path | None = None,
    pages: Any = None,
    engine: str = "auto",
    max_pages: int = 6,
    dpi: int = 150,
) -> dict[str, Any]:
    """Compile/export and rasterize a ``.tex``, ``.pptx``, ``.docx``, or ``.pdf`` document."""
    draft_root = Path(draft_dir).resolve(strict=True)
    src = _resolve_safe_path(draft_root, rel_path)
    if not src.is_file():
        raise FileNotFoundError(f"Document not found: {rel_path}")

    out_dir = (
        Path(shot_dir)
        if shot_dir is not None
        else Path(tempfile.mkdtemp(prefix="warp_doc_shots_"))
    )
    ext = src.suffix.lower()

    if ext == ".tex":
        return _render_latex(
            src,
            draft_root,
            out_dir,
            pages=pages,
            engine=engine,
            max_pages=max_pages,
            dpi=dpi,
        )
    if ext == ".pptx":
        return _render_pptx(src, out_dir, pages=pages, max_pages=max_pages, dpi=dpi)
    if ext == ".docx":
        return _render_docx(src, out_dir, pages=pages, max_pages=max_pages, dpi=dpi)
    if ext == ".pdf":
        page_count, shots = _render_pdf_pages(
            src,
            out_dir,
            pages=pages,
            max_pages=max_pages,
            dpi=dpi,
            label_prefix="page",
        )
        return {
            "ok": True,
            "kind": "pdf",
            "page_count": page_count,
            "shots": shots,
            "summary": f"PDF: {page_count} page(s), rendered {len(shots)}",
        }
    raise ValueError(f"Unsupported document type for rendering: {ext}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    mode = args[0] if args else ""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        draft_dir = payload.get("draft_dir") or str(Path.cwd())
        rel_path = payload.get("rel_path") or payload.get("path") or ""
        if mode == "--render":
            result = render_document(
                draft_dir,
                rel_path,
                shot_dir=payload.get("shot_dir"),
                pages=payload.get("pages"),
                engine=payload.get("engine", "auto"),
                max_pages=int(payload.get("max_pages", 6)),
                dpi=int(payload.get("dpi", 150)),
            )
        elif mode == "--read":
            result = read_office_document(
                draft_dir,
                rel_path,
                pages=payload.get("pages"),
                max_chars=int(payload.get("max_chars", 9000)),
                render_dir=payload.get("render_dir"),
            )
        else:
            raise ValueError("Usage: python -P doc_tools.py --read | --render")
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
