"""Read-only Studio Document Preview renderers for .docx, .pptx, .tex, .xlsx, and .drawio."""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.parse
import zipfile
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import projects

OFFICE_EXTENSIONS = {"docx", "pptx", "tex"}
SPREADSHEET_EXTENSIONS = {"xlsx"}
DRAWIO_EXTENSIONS = {"drawio"}

CACHE_MAX_ENTRIES = 12
MAX_PIXELS = 4_000_000
MAX_ROWS_PER_PAGE = 200
MAX_COLUMNS = 50
LATEX_TIMEOUT_SECONDS = 30
MAX_WARNINGS = 25

_COM_LOCK = threading.Lock()
_SAFE_COLOR_RE = re.compile(r"^(?:#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20})$")
_HTML_BREAK_RE = re.compile(r"(?i)<(?:br\s*/?|/div|/p|/li)>")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LATEX_WARNING_RE = re.compile(
    r"(?:LaTeX Warning:|Package\s+\S+\s+Warning:|Overfull\s+\\hbox|Underfull\s+\\hbox|"
    r"Citation\s+.*undefined|Reference\s+.*undefined|LaTeX Error:)"
)
_SLIDE_XML_RE = re.compile(r"^ppt/slides/slide\d+\.xml$", re.IGNORECASE)
_TEX_DEP_EXTS = {".bib", ".sty", ".cls", ".bst", ".tex"}
_TEX_COPY_EXTS = {".bib", ".sty", ".cls", ".bst", ".tex", ".png", ".jpg", ".jpeg", ".pdf", ".eps", ".svg"}


def _read_asset(project, path: object, extensions: set[str]) -> bytes:
    """Safely read a draft asset via projects.read after validating its extension."""
    if not isinstance(path, str) or Path(path).suffix.lower().lstrip(".") not in extensions:
        raise ValueError("Unsupported document.")
    data = projects.read(project.draft, path)
    if data is None:
        raise ValueError("This file is no longer in the draft.")
    return data


def _cache_dir(project) -> Path:
    path = Path(project.home) / "preview-cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prune_cache(cache_dir: Path, keep: int = CACHE_MAX_ENTRIES) -> None:
    """Keep at most `keep` most-recently-used cached PDF files (and sidecars)."""
    try:
        pdfs = sorted(
            (p for p in cache_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return
    for old in pdfs[keep:]:
        old.unlink(missing_ok=True)
        old.with_suffix(".json").unlink(missing_ok=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)


def _touch_cache(pdf_path: Path) -> None:
    try:
        os.utime(pdf_path, None)
    except OSError:
        pass


def _render_pdf_page(source: Path | bytes, page: int, size: int) -> tuple[int, int, str]:
    """Render a 1-indexed PDF page to a bounded base64 PNG data URL."""
    try:
        import pymupdf
    except ImportError as exc:
        raise ValueError("Install PyMuPDF to view documents.") from exc

    page = int(page)
    size = max(400, min(1800, int(size)))
    opener = (
        pymupdf.open(stream=source, filetype="pdf")
        if isinstance(source, (bytes, bytearray))
        else pymupdf.open(str(source))
    )
    try:
        with opener as doc:
            if doc.needs_pass:
                raise ValueError("Open an unencrypted PDF.")
            if not 1 <= page <= doc.page_count:
                raise ValueError("Page out of range.")
            sheet = doc[page - 1]
            scale = min(4.0, size / max(sheet.rect.width, sheet.rect.height, 1.0))
            pix = sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            if pix.width * pix.height > MAX_PIXELS:
                raise ValueError("Page dimensions are too large.")
            img = "data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode("ascii")
            return page, doc.page_count, img
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not render this document page.") from exc


def _inspect_pptx(data: bytes) -> tuple[int, int]:
    """Return (slide_count, animated_slide_count) by scanning OOXML <p:timing> tags."""
    slide_count = 0
    animated = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for name in zf.namelist():
                if not _SLIDE_XML_RE.match(name):
                    continue
                slide_count += 1
                xml_bytes = zf.read(name)
                try:
                    root = ET.fromstring(xml_bytes)
                except ET.ParseError:
                    continue
                if any(el.tag.endswith("}timing") or el.tag == "timing" for el in root.iter()):
                    animated += 1
    except (zipfile.BadZipFile, OSError, KeyError):
        return 0, 0
    return slide_count, animated


def _convert_pptx_to_pdf(pptx_bytes: bytes, out_pdf: Path) -> None:
    """Convert a .pptx file to PDF via headless PowerPoint COM automation."""
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise ValueError("Install pywin32 with Microsoft PowerPoint to preview .pptx files.") from exc

    with _COM_LOCK, tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "deck.pptx"
        dst = Path(tmp) / "deck.pdf"
        src.write_bytes(pptx_bytes)
        pythoncom.CoInitialize()
        app = None
        pres = None
        try:
            app = win32com.client.DispatchEx("PowerPoint.Application")
            pres = app.Presentations.Open(
                str(src.resolve()),
                ReadOnly=True,
                Untitled=False,
                WithWindow=False,
            )
            pres.SaveAs(str(dst.resolve()), 32)  # ppSaveAsPDF
        except Exception as exc:
            raise ValueError(f"PowerPoint could not convert this presentation: {exc}") from exc
        finally:
            if pres is not None:
                try:
                    pres.Close()
                except Exception:
                    pass
            if app is not None:
                try:
                    app.Quit()
                except Exception:
                    pass
            pythoncom.CoUninitialize()
        if not dst.is_file() or dst.stat().st_size == 0:
            raise ValueError("PowerPoint did not produce a PDF preview.")
        _atomic_copy(dst, out_pdf)


def _convert_docx_to_pdf(docx_bytes: bytes, out_pdf: Path) -> None:
    """Convert a .docx file to PDF via headless Word COM automation."""
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise ValueError("Install pywin32 with Microsoft Word to preview .docx files.") from exc

    with _COM_LOCK, tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "document.docx"
        dst = Path(tmp) / "document.pdf"
        src.write_bytes(docx_bytes)
        pythoncom.CoInitialize()
        word = None
        doc = None
        try:
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            doc = word.Documents.Open(
                str(src.resolve()),
                ReadOnly=True,
                AddToRecentFiles=False,
                ConfirmConversions=False,
            )
            doc.ExportAsFixedFormat(str(dst.resolve()), 17)  # wdExportFormatPDF
        except Exception as exc:
            raise ValueError(f"Word could not convert this document: {exc}") from exc
        finally:
            if doc is not None:
                try:
                    doc.Close(False)
                except Exception:
                    pass
            if word is not None:
                try:
                    word.Quit()
                except Exception:
                    pass
            pythoncom.CoUninitialize()
        if not dst.is_file() or dst.stat().st_size == 0:
            raise ValueError("Word did not produce a PDF preview.")
        _atomic_copy(dst, out_pdf)


def _tex_cache_hash(data: bytes, draft_root: Path, rel_path: str) -> str:
    """SHA-256 hex16 incorporating sibling .bib/.sty/.cls/.bst/.tex mtime+size."""
    digest = hashlib.sha256(data)
    rel_parent = Path(rel_path).parent
    parent_dir = (draft_root / rel_parent).resolve()
    draft_resolved = draft_root.resolve()
    if parent_dir.is_dir() and parent_dir.is_relative_to(draft_resolved):
        self_name = Path(rel_path).name
        try:
            entries = sorted(parent_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            entries = []
        for entry in entries:
            if entry.name == self_name or entry.suffix.lower() not in _TEX_DEP_EXTS:
                continue
            try:
                st = entry.lstat()
            except OSError:
                continue
            if not entry.is_file() or entry.is_symlink():
                continue
            digest.update(f"\0{entry.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
    return digest.hexdigest()[:16]


def _extract_latex_warnings(log_text: str) -> list[str]:
    warnings: list[str] = []
    for line in log_text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if _LATEX_WARNING_RE.search(clean):
            warnings.append(clean[:240])
            if len(warnings) >= MAX_WARNINGS:
                break
    return warnings


def _compile_tex_to_pdf(project, rel_path: str, tex_bytes: bytes, out_pdf: Path) -> list[str]:
    """Compile a .tex file in an isolated temp dir with pdflatex (30s timeout)."""
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise ValueError("Install MiKTeX or TeX Live (pdflatex) to preview .tex files.")

    rel_obj = Path(rel_path)
    src_dir = (Path(project.draft) / rel_obj.parent).resolve()
    draft_resolved = Path(project.draft).resolve()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        tex_name = rel_obj.name
        # Copy sibling assets (non-recursive, unlinked regular files only).
        if src_dir.is_dir() and src_dir.is_relative_to(draft_resolved):
            try:
                for entry in src_dir.iterdir():
                    if entry.name == tex_name or entry.suffix.lower() not in _TEX_COPY_EXTS:
                        continue
                    if entry.is_file() and not entry.is_symlink():
                        shutil.copyfile(entry, work / entry.name)
            except OSError:
                pass
        (work / tex_name).write_bytes(tex_bytes)

        cmd = [pdflatex, "-interaction=nonstopmode", "-no-shell-escape", tex_name]
        try:
            proc = subprocess.run(
                cmd,
                cwd=work,
                capture_output=True,
                timeout=LATEX_TIMEOUT_SECONDS,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"pdflatex timed out after {LATEX_TIMEOUT_SECONDS}s.") from exc

        pdf_out = work / (rel_obj.stem + ".pdf")
        log_file = work / (rel_obj.stem + ".log")
        log_text = ""
        if log_file.is_file():
            log_text = log_file.read_text(encoding="utf-8", errors="replace")
        else:
            log_text = proc.stdout.decode("utf-8", errors="replace")
        warnings = _extract_latex_warnings(log_text)

        if not pdf_out.is_file() or pdf_out.stat().st_size == 0:
            tail = "\n".join(warnings[:5]) if warnings else proc.stdout.decode("utf-8", errors="replace")[-400:]
            raise ValueError(f"pdflatex failed to produce a PDF preview. {tail}".strip())

        _atomic_copy(pdf_out, out_pdf)
        return warnings


def _read_cached_warnings(meta_path: Path) -> list[str]:
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        warnings = payload.get("warnings", [])
        return warnings if isinstance(warnings, list) else []
    except (OSError, ValueError):
        return []


def office_page(project, body: dict) -> dict:
    """Hash-cached page renderer for .docx, .pptx, and .tex files.

    Returns `{page, total, image, meta}` matching `studio_files.pdf_page`.
    """
    path = body.get("path")
    data = _read_asset(project, path, OFFICE_EXTENSIONS)
    ext = Path(path).suffix.lower().lstrip(".")
    page = int(body.get("page", 1))
    size = max(400, min(1800, int(body.get("size", 1200))))

    cache_dir = _cache_dir(project)
    if ext == "tex":
        tex_file = Path(project.draft) / path
        sibling_pdf = tex_file.with_suffix(".pdf")
        if (
            sibling_pdf.is_file()
            and not sibling_pdf.is_symlink()
            and tex_file.is_file()
            and sibling_pdf.stat().st_mtime >= tex_file.stat().st_mtime
        ):
            pdf_bytes = sibling_pdf.read_bytes()
            page_num, total, image = _render_pdf_page(pdf_bytes, page, size)
            return {
                "page": page_num,
                "total": total,
                "image": image,
                "meta": {"kind": "latex", "pageCount": total, "warnings": []},
            }
        sha16 = _tex_cache_hash(data, Path(project.draft), path)
    else:
        sha16 = hashlib.sha256(data).hexdigest()[:16]

    cached_pdf = cache_dir / f"{sha16}.pdf"
    cached_meta = cache_dir / f"{sha16}.json"

    if ext == "pptx":
        slide_count, animated_slides = _inspect_pptx(data)
        if cached_pdf.is_file() and cached_pdf.stat().st_size > 0:
            _touch_cache(cached_pdf)
        else:
            _convert_pptx_to_pdf(data, cached_pdf)
            _prune_cache(cache_dir)
        page_num, total, image = _render_pdf_page(cached_pdf, page, size)
        return {
            "page": page_num,
            "total": total,
            "image": image,
            "meta": {
                "kind": "pptx",
                "slideCount": slide_count or total,
                "animatedSlides": animated_slides,
            },
        }

    if ext == "docx":
        if cached_pdf.is_file() and cached_pdf.stat().st_size > 0:
            _touch_cache(cached_pdf)
        else:
            _convert_docx_to_pdf(data, cached_pdf)
            _prune_cache(cache_dir)
        page_num, total, image = _render_pdf_page(cached_pdf, page, size)
        return {
            "page": page_num,
            "total": total,
            "image": image,
            "meta": {"kind": "docx", "pageCount": total},
        }

    # .tex (no newer sibling PDF)
    if cached_pdf.is_file() and cached_pdf.stat().st_size > 0:
        _touch_cache(cached_pdf)
        warnings = _read_cached_warnings(cached_meta)
    else:
        warnings = _compile_tex_to_pdf(project, path, data, cached_pdf)
        try:
            cached_meta.write_text(json.dumps({"warnings": warnings}), encoding="utf-8")
        except OSError:
            pass
        _prune_cache(cache_dir)
    page_num, total, image = _render_pdf_page(cached_pdf, page, size)
    return {
        "page": page_num,
        "total": total,
        "image": image,
        "meta": {"kind": "latex", "pageCount": total, "warnings": warnings},
    }


def _json_cell(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


def spreadsheet(project, body: dict) -> dict:
    """Read-only bounded Excel table preview for .xlsx files."""
    data = _read_asset(project, body.get("path"), SPREADSHEET_EXTENSIONS)
    try:
        import openpyxl
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise ValueError("Install openpyxl to preview .xlsx files.") from exc

    offset = max(0, int(body.get("offset", 0)))
    limit = max(1, min(MAX_ROWS_PER_PAGE, int(body.get("limit", MAX_ROWS_PER_PAGE))))

    with tempfile.TemporaryDirectory() as tmp:
        xlsx_path = Path(tmp) / "workbook.xlsx"
        xlsx_path.write_bytes(data)
        wb_formulas = None
        wb_values = None
        try:
            wb_formulas = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=False)
            wb_values = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
            sheets = list(wb_formulas.sheetnames)
            if not sheets:
                return {
                    "sheets": [],
                    "sheet": "",
                    "columns": [],
                    "rows": [],
                    "formulas": {},
                    "totalRows": 0,
                    "offset": offset,
                    "more": False,
                }
            active = body.get("sheet") or sheets[0]
            if active not in sheets:
                raise ValueError("Select a sheet present in this workbook.")

            ws_f = wb_formulas[active]
            ws_v = wb_values[active]
            rows: list[list] = []
            formulas: dict[str, str] = {}
            max_cols = 0
            total_rows = 0

            iter_f = ws_f.iter_rows(values_only=True)
            iter_v = ws_v.iter_rows(values_only=True)
            try:
                for row_idx, raw_row in enumerate(iter_f, start=1):
                    val_row = next(iter_v, ())
                    total_rows = row_idx
                    if row_idx <= offset:
                        continue
                    if len(rows) >= limit:
                        # Keep counting total rows cheaply up to a reasonable ceiling.
                        if row_idx > offset + limit + 10000:
                            break
                        continue
                    bounded_f = raw_row[:MAX_COLUMNS]
                    bounded_v = val_row[:MAX_COLUMNS]
                    max_cols = max(max_cols, len(bounded_f))
                    out_row = []
                    for col_idx, raw_cell in enumerate(bounded_f, start=1):
                        val_cell = bounded_v[col_idx - 1] if col_idx - 1 < len(bounded_v) else None
                        if isinstance(raw_cell, str) and raw_cell.startswith("="):
                            coord = f"{get_column_letter(col_idx)}{row_idx}"
                            formulas[coord] = raw_cell
                            display = val_cell if val_cell is not None else raw_cell
                        else:
                            display = val_cell if val_cell is not None else raw_cell
                        out_row.append(_json_cell(display))
                    rows.append(out_row)
            finally:
                iter_f.close()
                iter_v.close()

            # Pad rows to uniform column width for clean table rendering.
            for r in rows:
                if len(r) < max_cols:
                    r.extend([None] * (max_cols - len(r)))

            columns = [get_column_letter(i) for i in range(1, max_cols + 1)]
            return {
                "sheets": sheets,
                "sheet": active,
                "columns": columns,
                "rows": rows,
                "formulas": formulas,
                "totalRows": total_rows,
                "offset": offset,
                "more": (offset + len(rows)) < total_rows,
            }
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not read this spreadsheet: {exc}") from exc
        finally:
            if wb_formulas is not None:
                wb_formulas.close()
            if wb_values is not None:
                wb_values.close()


def _parse_drawio_style(style_str: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for token in (style_str or "").split(";"):
        if "=" in token:
            k, v = token.split("=", 1)
            result[k.strip()] = v.strip()
        elif token.strip():
            result[token.strip()] = "1"
    return result


def _safe_color(value: str | None, default: str) -> str:
    if not value or value in ("default", "auto"):
        return default
    if value == "none":
        return "none"
    if _SAFE_COLOR_RE.match(value):
        return value
    return default


def _clean_drawio_label(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _HTML_BREAK_RE.sub("\n", text)
    text = _HTML_TAG_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


def _decompress_diagram_text(encoded: str) -> str:
    raw_b64 = "".join(encoded.split())
    if not raw_b64:
        raise ValueError("Empty diagram payload.")
    compressed = base64.b64decode(raw_b64)
    inflated = zlib.decompress(compressed, -zlib.MAX_WBITS).decode("utf-8", errors="replace")
    return urllib.parse.unquote(inflated)


def _extract_drawio_pages(xml_bytes: bytes) -> list[tuple[str, ET.Element]]:
    try:
        root = ET.fromstring(xml_bytes.decode("utf-8", errors="replace"))
    except ET.ParseError as exc:
        raise ValueError(f"Invalid .drawio XML: {exc}") from exc

    if root.tag == "mxGraphModel":
        return [("Page-1", root)]

    pages: list[tuple[str, ET.Element]] = []
    if root.tag == "mxfile":
        for idx, diag in enumerate(root.findall("diagram"), start=1):
            name = diag.get("name") or f"Page-{idx}"
            model = diag.find("mxGraphModel")
            if model is not None:
                pages.append((name, model))
                continue
            text = (diag.text or "").strip()
            if text:
                try:
                    inflated = _decompress_diagram_text(text)
                    model = ET.fromstring(inflated)
                    if model.tag == "mxGraphModel":
                        pages.append((name, model))
                except Exception as exc:
                    raise ValueError(f"Could not decode compressed diagram '{name}': {exc}") from exc
    if not pages:
        raise ValueError("No diagram pages found in this .drawio file.")
    return pages


def _num(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _rect_anchor(cx: float, cy: float, w: float, h: float, tx: float, ty: float) -> tuple[float, float]:
    """Clip a ray from box center (cx, cy) toward (tx, ty) to the rectangle edge."""
    dx = tx - cx
    dy = ty - cy
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return cx, cy
    hw = max(w / 2.0, 1.0)
    hh = max(h / 2.0, 1.0)
    scale = min(hw / abs(dx) if abs(dx) > 1e-6 else float("inf"), hh / abs(dy) if abs(dy) > 1e-6 else float("inf"))
    return cx + dx * scale, cy + dy * scale


def _render_drawio_svg(model: ET.Element) -> tuple[str, int, int]:
    root_el = model.find("root")
    if root_el is None:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">'
            '<rect width="640" height="360" fill="#ffffff"/></svg>'
        ), 0, 0

    cells: dict[str, dict] = {}
    order: list[str] = []
    for cell in root_el.findall("mxCell"):
        cid = cell.get("id")
        if not cid:
            continue
        geom = cell.find("mxGeometry")
        points: list[tuple[float, float]] = []
        x = y = w = h = 0.0
        if geom is not None:
            x = _num(geom.get("x"))
            y = _num(geom.get("y"))
            w = _num(geom.get("width"))
            h = _num(geom.get("height"))
            arr = geom.find("Array")
            if arr is not None:
                for pt in arr.findall("mxPoint"):
                    points.append((_num(pt.get("x")), _num(pt.get("y"))))
        cells[cid] = {
            "id": cid,
            "parent": cell.get("parent"),
            "value": _clean_drawio_label(cell.get("value")),
            "style": _parse_drawio_style(cell.get("style") or ""),
            "vertex": cell.get("vertex") == "1",
            "edge": cell.get("edge") == "1",
            "source": cell.get("source"),
            "target": cell.get("target"),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "points": points,
        }
        order.append(cid)

    def abs_pos(cid: str, seen: set[str] | None = None) -> tuple[float, float]:
        if seen is None:
            seen = set()
        if cid in seen or cid not in cells:
            return 0.0, 0.0
        seen.add(cid)
        c = cells[cid]
        px, py = (0.0, 0.0)
        parent = c["parent"]
        if parent and parent in cells and cells[parent]["vertex"]:
            px, py = abs_pos(parent, seen)
        return px + c["x"], py + c["y"]

    vertices: list[dict] = []
    edges: list[dict] = []
    vertex_boxes: dict[str, tuple[float, float, float, float]] = {}

    for cid in order:
        c = cells[cid]
        if c["vertex"]:
            ax, ay = abs_pos(cid)
            w = c["w"] if c["w"] > 0 else 100.0
            h = c["h"] if c["h"] > 0 else 50.0
            vertex_boxes[cid] = (ax, ay, w, h)
            vertices.append({**c, "ax": ax, "ay": ay, "w": w, "h": h})
        elif c["edge"]:
            edges.append(c)

    # Bounding box computation
    xs: list[float] = []
    ys: list[float] = []
    for v in vertices:
        xs.extend([v["ax"], v["ax"] + v["w"]])
        ys.extend([v["ay"], v["ay"] + v["h"]])
    for e in edges:
        for px, py in e["points"]:
            xs.append(px)
            ys.append(py)

    pad = 40.0
    if xs and ys:
        min_x = min(xs) - pad
        min_y = min(ys) - pad
        vb_w = max(240.0, (max(xs) + pad) - min_x)
        vb_h = max(160.0, (max(ys) + pad) - min_y)
    else:
        min_x, min_y, vb_w, vb_h = 0.0, 0.0, 640.0, 360.0

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{min_x:.1f} {min_y:.1f} {vb_w:.1f} {vb_h:.1f}" '
        f'width="{vb_w:.1f}" height="{vb_h:.1f}" font-family="system-ui, -apple-system, sans-serif">',
        "<defs>",
        '<marker id="wd-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>',
        "</marker>",
        "</defs>",
        f'<rect x="{min_x:.1f}" y="{min_y:.1f}" width="{vb_w:.1f}" height="{vb_h:.1f}" fill="#ffffff"/>',
    ]

    # Render edges first so nodes sit cleanly on top.
    for e in edges:
        style = e["style"]
        stroke = _safe_color(style.get("strokeColor"), "#475569")
        sw = max(0.8, min(6.0, _num(style.get("strokeWidth"), 1.5)))
        dash = ' stroke-dasharray="6,4"' if style.get("dashed") == "1" else ""
        src_box = vertex_boxes.get(e["source"] or "")
        dst_box = vertex_boxes.get(e["target"] or "")
        if not src_box and not dst_box and not e["points"]:
            continue

        pts: list[tuple[float, float]] = list(e["points"])
        if src_box:
            scx, scy = src_box[0] + src_box[2] / 2.0, src_box[1] + src_box[3] / 2.0
            if pts:
                tx, ty = pts[0]
            elif dst_box:
                tx, ty = dst_box[0] + dst_box[2] / 2.0, dst_box[1] + dst_box[3] / 2.0
            else:
                tx, ty = scx, scy
            start = _rect_anchor(scx, scy, src_box[2], src_box[3], tx, ty)
        else:
            start = pts[0]

        if dst_box:
            dcx, dcy = dst_box[0] + dst_box[2] / 2.0, dst_box[1] + dst_box[3] / 2.0
            if pts:
                fx, fy = pts[-1]
            elif src_box:
                fx, fy = src_box[0] + src_box[2] / 2.0, src_box[1] + src_box[3] / 2.0
            else:
                fx, fy = dcx, dcy
            end = _rect_anchor(dcx, dcy, dst_box[2], dst_box[3], fx, fy)
        else:
            end = pts[-1]

        polyline = [start, *pts, end]
        d_attr = " ".join(
            f"{'M' if i == 0 else 'L'} {px:.1f} {py:.1f}" for i, (px, py) in enumerate(polyline)
        )
        end_arrow = style.get("endArrow", "classic")
        marker = ' marker-end="url(#wd-arrow)"' if end_arrow != "none" else ""
        parts.append(
            f'<path d="{d_attr}" fill="none" stroke="{stroke}" stroke-width="{sw:.1f}"{dash}{marker}/>'
        )

        if e["value"]:
            mid_idx = len(polyline) // 2
            if len(polyline) % 2 == 0 and mid_idx > 0:
                lx = (polyline[mid_idx - 1][0] + polyline[mid_idx][0]) / 2.0
                ly = (polyline[mid_idx - 1][1] + polyline[mid_idx][1]) / 2.0
            else:
                lx, ly = polyline[mid_idx]
            label_text = html.escape(e["value"].splitlines()[0][:60], quote=True)
            approx_w = max(24.0, len(label_text) * 6.2 + 10.0)
            parts.append(
                f'<rect x="{lx - approx_w / 2:.1f}" y="{ly - 10:.1f}" width="{approx_w:.1f}" height="18" rx="3" fill="#ffffff" fill-opacity="0.92"/>'
            )
            parts.append(
                f'<text x="{lx:.1f}" y="{ly + 3:.1f}" text-anchor="middle" font-size="11" fill="#334155">{label_text}</text>'
            )

    # Render vertices
    for v in vertices:
        style = v["style"]
        ax, ay, w, h = v["ax"], v["ay"], v["w"], v["h"]
        cx, cy = ax + w / 2.0, ay + h / 2.0
        fill = _safe_color(style.get("fillColor"), "#f8fafc")
        stroke = _safe_color(style.get("strokeColor"), "#475569")
        font_color = _safe_color(style.get("fontColor"), "#0f172a")
        font_size = max(8.0, min(28.0, _num(style.get("fontSize"), 12.0)))
        sw = max(0.8, min(6.0, _num(style.get("strokeWidth"), 1.25)))
        shape = style.get("shape", "").lower()
        is_ellipse = "ellipse" in style or shape == "ellipse"
        is_rhombus = "rhombus" in style or shape == "rhombus"
        rx = 6.0 if style.get("rounded") == "1" else 0.0
        dash = ' stroke-dasharray="5,3"' if style.get("dashed") == "1" else ""

        if is_ellipse:
            parts.append(
                f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{w / 2:.1f}" ry="{h / 2:.1f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"{dash}/>'
            )
        elif is_rhombus:
            pts_str = (
                f"{cx:.1f},{ay:.1f} {ax + w:.1f},{cy:.1f} {cx:.1f},{ay + h:.1f} {ax:.1f},{cy:.1f}"
            )
            parts.append(
                f'<polygon points="{pts_str}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"{dash}/>'
            )
        else:
            parts.append(
                f'<rect x="{ax:.1f}" y="{ay:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:.1f}"{dash}/>'
            )

        if v["value"]:
            lines = v["value"].splitlines()[:8]
            line_h = font_size * 1.25
            total_h = line_h * len(lines)
            start_y = cy - total_h / 2.0 + font_size * 0.85
            for i, raw_line in enumerate(lines):
                escaped = html.escape(raw_line[:120], quote=True)
                parts.append(
                    f'<text x="{cx:.1f}" y="{start_y + i * line_h:.1f}" text-anchor="middle" '
                    f'font-size="{font_size:.1f}" fill="{font_color}">{escaped}</text>'
                )

    parts.append("</svg>")
    return "".join(parts), len(vertices), len(edges)


def drawio_preview(project, body: dict) -> dict:
    """Parse a .drawio file (plain or compressed) and return a clean XSS-safe SVG preview."""
    data = _read_asset(project, body.get("path"), DRAWIO_EXTENSIONS)
    pages = _extract_drawio_pages(data)
    active_idx = int(body.get("page", 0))
    if not 0 <= active_idx < len(pages):
        raise ValueError("Diagram page out of range.")
    _, model = pages[active_idx]
    svg, node_count, edge_count = _render_drawio_svg(model)
    return {
        "pages": [name for name, _ in pages],
        "page": active_idx,
        "total": len(pages),
        "svg": svg,
        "nodeCount": node_count,
        "edgeCount": edge_count,
    }
