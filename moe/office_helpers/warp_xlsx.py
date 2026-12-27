"""Clean Excel (.xlsx) workbook builder and inspector built on openpyxl."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import openpyxl
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

EXCEL_ERROR_TOKENS = (
    "#REF!",
    "#DIV/0!",
    "#NAME?",
    "#VALUE!",
    "#N/A",
    "#NUM!",
    "#NULL!",
)

_HEADER_FILL = PatternFill("solid", fgColor="1E293B")
_HEADER_FONT = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_TITLE_FONT = Font(name="Calibri", size=13, bold=True, color="0F172A")
_BODY_FONT = Font(name="Calibri", size=10.5, color="1E293B")
_ZEBRA_FILL = PatternFill("solid", fgColor="F8FAFC")
_SUMMARY_FILL = PatternFill("solid", fgColor="E2E8F0")
_SUMMARY_FONT = Font(name="Calibri", size=10.5, bold=True, color="0F172A")
_THIN_SIDE = Side(style="thin", color="CBD5E1")
_TOP_MED = Side(style="medium", color="475569")
_CELL_BORDER = Border(
    left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE
)
_SUMMARY_BORDER = Border(
    left=_THIN_SIDE, right=_THIN_SIDE, top=_TOP_MED, bottom=_THIN_SIDE
)

_AVG_HINT_RE = re.compile(r"\b(avg|average|mean|rate|pct|percent|ratio|score|acc|accuracy|f1)\b|%", re.I)
_PCT_HINT_RE = re.compile(r"(%|percent|pct|rate|ratio|accuracy)", re.I)
_CELL_COORD_RE = re.compile(r"^[A-Z]{1,3}\d+$", re.I)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _default_num_format(header: str, values: list[Any]) -> str | None:
    numeric = [v for v in values if _is_number(v)]
    if not numeric:
        return None
    if _PCT_HINT_RE.search(header or "") and all(-2.0 <= v <= 2.0 for v in numeric):
        return "0.0%"
    if all(isinstance(v, int) or (isinstance(v, float) and v.is_integer()) for v in numeric):
        return "#,##0"
    return "#,##0.00"


def _resolve_col_index(key: Any, headers: Sequence[str]) -> int | None:
    if isinstance(key, int):
        if 1 <= key <= len(headers):
            return key
        return None
    s = str(key).strip()
    for idx, h in enumerate(headers, start=1):
        if str(h).strip().lower() == s.lower():
            return idx
    if re.fullmatch(r"[A-Za-z]{1,3}", s):
        col = 0
        for ch in s.upper():
            col = col * 26 + (ord(ch) - 64)
        return col
    return None


def write_table_sheet(
    wb_or_path: Any,
    sheet_name: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    formulas: Mapping[Any, str] | None = None,
    summary_row: bool = True,
    chart: Mapping[str, Any] | None = None,
    out_path: str | Path | None = None,
    number_formats: Mapping[str, str] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Create or replace a formatted data sheet with formulas and optional native chart.

    ``formulas`` accepts either:
      - column-level templates keyed by header name, column letter, or 1-based index,
        e.g. ``{"Total": "=B{r}*C{r}"}`` (formatted with ``r=row_num`` for each row)
      - explicit cell coordinates, e.g. ``{"D6": "=SUM(D2:D5)"}``

    ``chart`` accepts ``{"type": "bar"|"line", "title": "...", "x_col": 1, "y_cols": [2, 3], "position": "F2"}``.
    """
    if isinstance(wb_or_path, (str, Path)):
        src = Path(wb_or_path)
        if src.is_file():
            wb = openpyxl.load_workbook(str(src))
        else:
            wb = openpyxl.Workbook()
        save_to = Path(out_path) if out_path is not None else src
    else:
        wb = wb_or_path
        save_to = Path(out_path) if out_path is not None else None

    if sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        wb.remove(ws)
    # Remove default blank "Sheet" only when creating the very first named sheet.
    if wb.sheetnames == ["Sheet"] and wb["Sheet"].max_row == 1 and wb["Sheet"]["A1"].value is None:
        ws = wb["Sheet"]
        ws.title = sheet_name
    else:
        ws = wb.create_sheet(title=sheet_name)

    ws.views.sheetView[0].showGridLines = True
    n_cols = len(headers)
    header_row = 1
    if title:
        ws.cell(row=1, column=1, value=str(title))
        if n_cols > 1:
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
        t_cell = ws.cell(row=1, column=1)
        t_cell.font = _TITLE_FONT
        t_cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.row_dimensions[1].height = 24
        header_row = 2

    # Header row
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=c_idx, value=str(h))
        cell.font = _HEADER_FONT
        cell.fill = _HEADER_FILL
        cell.border = _CELL_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[header_row].height = 24

    # Prepare column formula templates vs explicit cell formulas
    col_formulas: dict[int, str] = {}
    cell_formulas: dict[str, str] = {}
    if formulas:
        for key, expr in formulas.items():
            if isinstance(key, str) and _CELL_COORD_RE.match(key.strip()):
                cell_formulas[key.strip().upper()] = expr
            else:
                ci = _resolve_col_index(key, headers)
                if ci is not None:
                    col_formulas[ci] = expr

    data_start = header_row + 1
    col_values: list[list[Any]] = [[] for _ in range(max(n_cols, 1))]
    formula_count = 0

    for r_offset, row_data in enumerate(rows):
        r_num = data_start + r_offset
        is_alt = r_offset % 2 == 1
        for c_idx in range(1, n_cols + 1):
            val = row_data[c_idx - 1] if c_idx - 1 < len(row_data) else None
            if c_idx in col_formulas:
                expr = col_formulas[c_idx]
                rendered = expr.format(r=r_num) if "{r}" in expr else expr
                cell = ws.cell(row=r_num, column=c_idx, value=rendered)
                formula_count += 1
            else:
                cell = ws.cell(row=r_num, column=c_idx, value=val)
                if isinstance(val, str) and val.startswith("="):
                    formula_count += 1
                if c_idx - 1 < len(col_values):
                    col_values[c_idx - 1].append(val)
            cell.font = _BODY_FONT
            if is_alt:
                cell.fill = _ZEBRA_FILL
            cell.border = _CELL_BORDER
            cell.alignment = Alignment(
                horizontal="right" if _is_number(val) or c_idx in col_formulas else "left",
                vertical="center",
            )
        ws.row_dimensions[r_num].height = 19

    data_end = data_start + len(rows) - 1

    # Number formats
    for c_idx, h in enumerate(headers, start=1):
        fmt = None
        if number_formats and str(h) in number_formats:
            fmt = number_formats[str(h)]
        elif number_formats and get_column_letter(c_idx) in number_formats:
            fmt = number_formats[get_column_letter(c_idx)]
        else:
            fmt = _default_num_format(str(h), col_values[c_idx - 1])
        if fmt and len(rows) > 0:
            for r_num in range(data_start, data_end + 1):
                ws.cell(row=r_num, column=c_idx).number_format = fmt

    # Explicit cell formulas
    for coord, expr in cell_formulas.items():
        ws[coord] = expr
        formula_count += 1

    # Summary row with live Excel formulas
    summary_row_num = None
    if summary_row and len(rows) > 0 and n_cols > 0:
        summary_row_num = data_end + 1
        label_cell = ws.cell(row=summary_row_num, column=1, value="Summary")
        label_cell.font = _SUMMARY_FONT
        label_cell.fill = _SUMMARY_FILL
        label_cell.border = _SUMMARY_BORDER
        label_cell.alignment = Alignment(horizontal="left", vertical="center")

        for c_idx in range(2, n_cols + 1):
            col_ltr = get_column_letter(c_idx)
            hdr = str(headers[c_idx - 1])
            vals = col_values[c_idx - 1]
            has_nums = any(_is_number(v) for v in vals) or c_idx in col_formulas
            s_cell = ws.cell(row=summary_row_num, column=c_idx)
            s_cell.fill = _SUMMARY_FILL
            s_cell.border = _SUMMARY_BORDER
            s_cell.font = _SUMMARY_FONT
            if has_nums:
                fn = "AVERAGE" if _AVG_HINT_RE.search(hdr) else "SUM"
                s_cell.value = f"={fn}({col_ltr}{data_start}:{col_ltr}{data_end})"
                s_cell.alignment = Alignment(horizontal="right", vertical="center")
                fmt = (
                    (number_formats or {}).get(hdr)
                    or _default_num_format(hdr, vals)
                    or "#,##0.00"
                )
                s_cell.number_format = fmt
                formula_count += 1
        ws.row_dimensions[summary_row_num].height = 21

    # Freeze header row
    ws.freeze_panes = f"A{data_start}"

    # Auto-fit column widths
    for c_idx in range(1, n_cols + 1):
        col_ltr = get_column_letter(c_idx)
        max_len = len(str(headers[c_idx - 1]))
        for r_num in range(data_start, (summary_row_num or data_end) + 1):
            v = ws.cell(row=r_num, column=c_idx).value
            if v is None:
                continue
            s = str(v)
            if s.startswith("="):
                max_len = max(max_len, 12)
            else:
                max_len = max(max_len, len(s))
        ws.column_dimensions[col_ltr].width = min(48, max(10, max_len + 4))

    # Optional native openpyxl chart
    has_chart = False
    if chart and len(rows) > 0:
        c_type = str(chart.get("type", "bar")).strip().lower()
        c_obj: BarChart | LineChart = LineChart() if c_type == "line" else BarChart()
        c_obj.title = str(chart.get("title") or sheet_name)
        c_obj.style = 10
        x_col = _resolve_col_index(chart.get("x_col", 1), headers) or 1
        raw_y = chart.get("y_cols")
        if raw_y:
            y_cols = [
                ci for ci in (_resolve_col_index(k, headers) for k in raw_y) if ci is not None
            ]
        else:
            y_cols = [
                c_idx
                for c_idx in range(2, n_cols + 1)
                if any(_is_number(v) for v in col_values[c_idx - 1]) or c_idx in col_formulas
            ]
        if y_cols:
            for yc in y_cols:
                data_ref = Reference(
                    ws, min_col=yc, max_col=yc, min_row=header_row, max_row=data_end
                )
                c_obj.add_data(data_ref, titles_from_data=True)
            cats_ref = Reference(
                ws, min_col=x_col, min_row=data_start, max_row=data_end
            )
            c_obj.set_categories(cats_ref)
            pos = str(chart.get("position") or f"{get_column_letter(n_cols + 2)}{header_row}")
            c_obj.width = float(chart.get("width", 16))
            c_obj.height = float(chart.get("height", 9.5))
            ws.add_chart(c_obj, pos)
            has_chart = True

    if save_to is not None:
        save_to.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(save_to))

    return {
        "path": str(save_to) if save_to is not None else None,
        "sheet_name": sheet_name,
        "rows": len(rows),
        "cols": n_cols,
        "formula_count": formula_count,
        "has_chart": has_chart,
        "summary_row": summary_row_num,
    }


def _is_error_cell(val: Any) -> bool:
    return isinstance(val, str) and any(val.strip().upper().startswith(tok) for tok in EXCEL_ERROR_TOKENS)


def inspect_xlsx(path: str | Path, max_rows: int = 40) -> dict[str, Any]:
    """Inspect workbook sheets, dimensions, headers, sample values, formulas, and errors."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Workbook not found: {src}")

    wb_f = openpyxl.load_workbook(str(src), data_only=False)
    wb_v = openpyxl.load_workbook(str(src), data_only=True)

    sheets: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    total_formulas = 0

    for name in wb_f.sheetnames:
        ws_f = wb_f[name]
        ws_v = wb_v[name]
        max_r = ws_f.max_row or 0
        max_c = ws_f.max_column or 0

        headers: list[Any] = []
        if max_r >= 1:
            headers = [ws_v.cell(row=1, column=c).value if ws_v.cell(row=1, column=c).value is not None else ws_f.cell(row=1, column=c).value for c in range(1, max_c + 1)]

        sample_rows: list[list[Any]] = []
        formulas: list[dict[str, Any]] = []
        sheet_errors: list[dict[str, Any]] = []

        limit = min(max_r, max(1, max_rows))
        for r in range(1, max_r + 1):
            row_vals: list[Any] = []
            for c in range(1, max_c + 1):
                cf = ws_f.cell(row=r, column=c)
                cv = ws_v.cell(row=r, column=c)
                f_val = cf.value
                v_val = cv.value
                coord = cf.coordinate

                if isinstance(f_val, str) and f_val.startswith("="):
                    formulas.append(
                        {"cell": coord, "formula": f_val, "value": v_val}
                    )
                    total_formulas += 1

                err_val = None
                if _is_error_cell(v_val):
                    err_val = v_val
                elif _is_error_cell(f_val):
                    err_val = f_val
                if err_val is not None:
                    err = {
                        "sheet": name,
                        "cell": coord,
                        "error": err_val,
                        "formula": f_val if isinstance(f_val, str) and f_val.startswith("=") else None,
                    }
                    sheet_errors.append(err)
                    all_errors.append(err)

                if r <= limit:
                    row_vals.append(v_val if v_val is not None else f_val)
            if r >= 2 and r <= limit:
                sample_rows.append(row_vals)

        sheets.append(
            {
                "name": name,
                "dimensions": ws_f.dimensions,
                "rows": max_r,
                "cols": max_c,
                "headers": headers,
                "sample_rows": sample_rows,
                "formula_count": len(formulas),
                "formulas": formulas[:80],
                "error_cells": sheet_errors,
            }
        )

    wb_f.close()
    wb_v.close()

    return {
        "path": str(src),
        "sheet_names": [s["name"] for s in sheets],
        "sheet_count": len(sheets),
        "total_formulas": total_formulas,
        "error_count": len(all_errors),
        "errors": all_errors,
        "sheets": sheets,
    }
