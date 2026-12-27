"""Bounded, read-only renderers for formats the browser cannot preview itself."""

import base64
import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import projects


def media_range(size, header):
    """Single byte ranges only. Never silently serve the whole file for invalid input."""
    import re

    if not header:
        return (200, 0, size)
    m = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header)
    if m and size:
        start, end = m.groups()
        if start:
            start = int(start)
            stop = min(size, int(end) + 1) if end else size
            if start < stop:
                return 206, start, stop
        elif end and int(end):
            return 206, max(0, size - int(end)), size
    return 416, 0, 0


def read_asset(project, path, extensions):
    if not isinstance(path, str) or Path(path).suffix.lower()[1:] not in extensions:
        raise ValueError("Unsupported document.")
    data = projects.read(project.draft, path)
    if data is None:
        raise ValueError("This file is no longer in the draft.")
    return data


def pdf_page(project, b):
    data = read_asset(project, b.get("path"), {"pdf"})
    try:
        import pymupdf
    except ImportError as exc:
        raise ValueError("Install PyMuPDF to view PDFs.") from exc
    page = int(b.get("page", 1))
    size = max(400, min(1800, int(b.get("size", 1200))))
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Open an unencrypted PDF.")
            if not 1 <= page <= doc.page_count:
                raise ValueError("Page out of range.")
            sheet = doc[page - 1]
            scale = min(4, size / max(sheet.rect.width, sheet.rect.height, 1))
            pix = sheet.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            if pix.width * pix.height > 4000000:
                raise ValueError("Page dimensions are too large.")
            return dict(
                page=page,
                total=doc.page_count,
                image="data:image/png;base64," + base64.b64encode(pix.tobytes("png")).decode(),
            )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not render this PDF page.") from exc


def quote(key):
    return '"' + key.replace('"', '""') + '"'


def database(project, b):
    data = read_asset(project, b.get("path"), projects.DATABASE_TYPES)
    if not data.startswith(b"SQLite format 3\x00"):
        raise ValueError("This file is not a SQLite database.")
    # Isolate the draft and its journal from SQLite. No path or query comes from the browser.
    with tempfile.TemporaryDirectory() as root:
        copy = Path(root) / "snapshot.sqlite"
        copy.write_bytes(data)
        try:
            with closing(
                sqlite3.connect(copy.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=1)
            ) as db:
                deadline = time.monotonic() + 1
                db.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA temp_store=MEMORY")
                # Exclude virtual tables, shadow tables and views. Only physically stored columns.
                tables = sorted(
                    row[1]
                    for row in db.execute("PRAGMA main.table_list")
                    if row[0] == "main"
                    and row[2] == "table"
                    and not row[1].lower().startswith("sqlite_")
                    and len(row[1]) <= 120
                )[:150]
                if not tables:
                    return dict(tables=[], rows=[], columns=[], offset=0, more=False)
                key = b.get("table", tables[0])
                if key not in tables:
                    raise ValueError("Select an ordinary table in this snapshot.")
                cols = [
                    row[1]
                    for row in db.execute("PRAGMA main.table_info(" + quote(key) + ")")
                    if len(row[1]) <= 180
                ][:32]
                if not cols:
                    raise ValueError("No displayable columns.")
                offset = max(0, min(5000000, int(b.get("offset", 0))))
                order = b.get("order")
                if order is not None and order not in cols:
                    raise ValueError("Unknown sort column.")
                sort = (
                    " ORDER BY " + quote(order) + (" DESC" if b.get("descending") else " ASC")
                    if order
                    else ""
                )

                def authorize(action, arg1, arg2, database, caller):
                    if caller:
                        return sqlite3.SQLITE_DENY
                    if action == sqlite3.SQLITE_SELECT or (
                        action == sqlite3.SQLITE_READ and database == "main" and arg1 == key
                    ):
                        return sqlite3.SQLITE_OK
                    if action == sqlite3.SQLITE_FUNCTION and arg2 in ("substr", "length", "typeof"):
                        return sqlite3.SQLITE_OK
                    return sqlite3.SQLITE_DENY

                db.set_authorizer(authorize)
                values = []
                for col in cols:
                    q = quote(col)
                    values.append(
                        "CASE WHEN typeof("
                        + q
                        + ")='blob' THEN '[binary, '||length("
                        + q
                        + ")||' bytes]' "
                        "WHEN typeof(" + q + ")='text' THEN substr(" + q + ",1,256) ELSE " + q + " END"
                    )
                sql = (
                    "SELECT "
                    + ",".join(values)
                    + " FROM main."
                    + quote(key)
                    + sort
                    + " LIMIT 51 OFFSET ?"
                )
                db.text_factory = lambda raw: raw.decode("utf-8", "replace")
                rows = list(db.execute(sql, (offset,)))
                return dict(
                    tables=tables,
                    table=key,
                    columns=cols,
                    offset=offset,
                    more=len(rows) > 50,
                    rows=[[None if v is None else str(v) for v in r] for r in rows[:50]],
                )
        except sqlite3.Error as exc:
            raise ValueError("SQLite could not read this table within the preview limits.") from exc


def notebook_output(run):
    if run.kind != "notebook" or run.alive() or run.stopped:
        raise ValueError("Wait for an approved notebook execution to finish.")
    data = projects.read(run.home, run.key)
    if not data:
        raise ValueError("No notebook output found.")
    doc = json.loads(data)
    if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
        raise ValueError("Invalid notebook.")
    return dict(path=run.key, book=doc)


def mock_extension(p, rel):
    """Return a mock only for declared HTML surfaces of an MV3 extension."""
    for base in list(Path(rel).parents)[:7]:
        try:
            manifest = projects.read(p.draft, (base / "manifest.json").as_posix())
            if not manifest or len(manifest) > 150000:
                continue
            spec = json.loads(manifest)
            if not isinstance(spec, dict) or spec.get("manifest_version") != 3:
                continue
            choices = [spec.get("options_page")]
            for section, name in (
                ("action", "default_popup"),
                ("options_ui", "page"),
                ("side_panel", "default_path"),
                ("chrome_url_overrides", "newtab"),
            ):
                item = spec.get(section)
                if isinstance(item, dict):
                    choices.append(item.get(name))
            if any(isinstance(k, str) and (base / k.lstrip("/")).as_posix() == rel for k in choices):
                return base.as_posix()
        except (ValueError, TypeError, OSError, RecursionError):
            pass
    return None
