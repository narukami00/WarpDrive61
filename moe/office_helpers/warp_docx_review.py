"""Surgical, template-preserving OOXML review helpers for Word (.docx) files.

All edits manipulate OOXML directly via ``lxml.etree`` inside the ``.docx`` zip
archive so paragraph styles, run formatting, headers, footers, tables, images,
and numbering remain intact and Microsoft Word opens the output cleanly with
zero repair warnings.
"""

from __future__ import annotations

import copy
import datetime as _dt
import io
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable

from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
XML_NS = "http://www.w3.org/XML/1998/namespace"

COMMENTS_REL_TYPE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/comments"
)
COMMENTS_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"
)

NS = {"w": W_NS, "r": R_NS}


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _xml_space(el: etree._Element, text: str) -> None:
    el.text = text
    if text != text.strip() or "  " in text or "\n" in text or "\t" in text:
        el.set(f"{{{XML_NS}}}space", "preserve")


def _iso_now(date: str | None = None) -> str:
    if date:
        return date
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _initials(author: str) -> str:
    parts = [p for p in re.split(r"\s+", (author or "WD").strip()) if p]
    if not parts:
        return "WD"
    return "".join(p[0].upper() for p in parts[:3])


def _max_existing_id(parts: dict[str, bytes]) -> int:
    max_id = 0
    id_attr = _w("id")
    for name in ("word/document.xml", "word/comments.xml"):
        data = parts.get(name)
        if not data:
            continue
        try:
            root = etree.fromstring(data)
        except etree.XMLSyntaxError:
            continue
        for el in root.iter():
            raw = el.get(id_attr)
            if raw is not None and raw.isdigit():
                val = int(raw)
                if val > max_id:
                    max_id = val
    return max_id


def _load_zip(path: str | Path) -> dict[str, bytes]:
    items: dict[str, bytes] = {}
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith("/"):
                continue
            items[info.filename] = zf.read(info)
    return items


def _save_zip(items: dict[str, bytes], dst: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(suffix=".docx", dir=str(dst.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_name, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in items.items():
                zout.writestr(name, data)
        shutil.move(tmp_name, dst)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _ensure_comments_infrastructure(items: dict[str, bytes]) -> etree._Element:
    """Ensure ``word/comments.xml``, rels entry, and Content_Types override exist."""
    # 1. word/comments.xml
    if "word/comments.xml" in items:
        comments_root = etree.fromstring(items["word/comments.xml"])
    else:
        comments_root = etree.Element(_w("comments"), nsmap={"w": W_NS, "r": R_NS})

    # 2. [Content_Types].xml
    ct_name = "[Content_Types].xml"
    ct_root = etree.fromstring(items[ct_name])
    has_override = any(
        el.get("PartName") == "/word/comments.xml"
        for el in ct_root.findall(f"{{{CT_NS}}}Override")
    )
    if not has_override:
        ov = etree.SubElement(ct_root, f"{{{CT_NS}}}Override")
        ov.set("PartName", "/word/comments.xml")
        ov.set("ContentType", COMMENTS_CONTENT_TYPE)
        items[ct_name] = etree.tostring(
            ct_root, xml_declaration=True, encoding="UTF-8", standalone=True
        )

    # 3. word/_rels/document.xml.rels
    rels_name = "word/_rels/document.xml.rels"
    if rels_name in items:
        rels_root = etree.fromstring(items[rels_name])
    else:
        rels_root = etree.Element(f"{{{REL_NS}}}Relationships", nsmap={None: REL_NS})

    has_rel = any(
        el.get("Type") == COMMENTS_REL_TYPE
        for el in rels_root.findall(f"{{{REL_NS}}}Relationship")
    )
    if not has_rel:
        existing_ids = set()
        for el in rels_root.findall(f"{{{REL_NS}}}Relationship"):
            rid = el.get("Id", "")
            m = re.fullmatch(r"rId(\d+)", rid)
            if m:
                existing_ids.add(int(m.group(1)))
        next_num = (max(existing_ids) + 1) if existing_ids else 1
        rel = etree.SubElement(rels_root, f"{{{REL_NS}}}Relationship")
        rel.set("Id", f"rId{next_num}")
        rel.set("Type", COMMENTS_REL_TYPE)
        rel.set("Target", "comments.xml")
        items[rels_name] = etree.tostring(
            rels_root, xml_declaration=True, encoding="UTF-8", standalone=True
        )

    return comments_root


def _append_comment_node(
    comments_root: etree._Element,
    comment_id: int,
    comment_text: str,
    author: str,
    date: str,
) -> None:
    c_el = etree.SubElement(comments_root, _w("comment"))
    c_el.set(_w("id"), str(comment_id))
    c_el.set(_w("author"), author)
    c_el.set(_w("date"), date)
    c_el.set(_w("initials"), _initials(author))
    for line in (comment_text or "").splitlines() or [""]:
        p_el = etree.SubElement(c_el, _w("p"))
        r_el = etree.SubElement(p_el, _w("r"))
        t_el = etree.SubElement(r_el, _w("t"))
        _xml_space(t_el, line)


def _make_run_with_text(
    rpr_template: etree._Element | None, text: str, deleted: bool = False
) -> etree._Element:
    r_el = etree.Element(_w("r"))
    if rpr_template is not None:
        r_el.append(copy.deepcopy(rpr_template))
    t_tag = _w("delText") if deleted else _w("t")
    t_el = etree.SubElement(r_el, t_tag)
    _xml_space(t_el, text)
    return r_el


def _make_comment_ref_run(comment_id: int) -> etree._Element:
    r_el = etree.Element(_w("r"))
    rpr = etree.SubElement(r_el, _w("rPr"))
    rs = etree.SubElement(rpr, _w("rStyle"))
    rs.set(_w("val"), "CommentReference")
    ref = etree.SubElement(r_el, _w("commentReference"))
    ref.set(_w("id"), str(comment_id))
    return r_el


def _paragraph_editable_runs(p_el: etree._Element) -> list[dict[str, Any]]:
    """Collect direct child ``<w:r>`` elements carrying ``<w:t>`` (excluding ``<w:del>``)."""
    entries: list[dict[str, Any]] = []
    cursor = 0
    for child in list(p_el):
        if child.tag != _w("r"):
            continue
        # Only rewrite simple text runs (skip runs with drawings/tabs/breaks mixed unless pure text)
        t_nodes = child.findall(_w("t"))
        if not t_nodes:
            continue
        non_text_children = [
            sub
            for sub in child
            if sub.tag not in (_w("rPr"), _w("t"))
        ]
        if non_text_children:
            continue
        txt = "".join(t.text or "" for t in t_nodes)
        rpr = child.find(_w("rPr"))
        entries.append(
            {
                "el": child,
                "rpr": rpr,
                "text": txt,
                "start": cursor,
                "end": cursor + len(txt),
            }
        )
        cursor += len(txt)
    return entries


def _split_runs_at_span(
    p_el: etree._Element,
    match_start: int,
    match_end: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Ensure exact run boundaries align with ``[match_start, match_end)``.

    Returns ``(matched_run_entries, insert_index, end_index)`` where
    ``p_el[insert_index:end_index]`` are the exact matched ``<w:r>`` elements.
    """
    runs = _paragraph_editable_runs(p_el)
    affected = [
        r for r in runs if r["end"] > match_start and r["start"] < match_end
    ]
    if not affected:
        return [], -1, -1

    first_el = affected[0]["el"]
    last_el = affected[-1]["el"]
    children = list(p_el)
    idx_first = children.index(first_el)
    idx_last = children.index(last_el)

    replacement_nodes: list[etree._Element] = []
    matched_entries: list[dict[str, Any]] = []
    matched_start_pos = -1
    matched_end_pos = -1

    # Rebuild only the affected direct-child span preserving any interleaved non-text nodes.
    affected_by_el = {r["el"]: r for r in affected}
    for pos in range(idx_first, idx_last + 1):
        node = children[pos]
        info = affected_by_el.get(node)
        if info is None:
            replacement_nodes.append(node)
            continue
        txt = info["text"]
        rpr = info["rpr"]
        r_start = info["start"]
        rel_s = max(0, match_start - r_start)
        rel_e = min(len(txt), match_end - r_start)
        prefix = txt[:rel_s]
        middle = txt[rel_s:rel_e]
        suffix = txt[rel_e:]

        if prefix:
            replacement_nodes.append(_make_run_with_text(rpr, prefix, deleted=False))
        if middle:
            mid_el = _make_run_with_text(rpr, middle, deleted=False)
            if matched_start_pos == -1:
                matched_start_pos = len(replacement_nodes)
            replacement_nodes.append(mid_el)
            matched_end_pos = len(replacement_nodes)
            matched_entries.append({"el": mid_el, "rpr": rpr, "text": middle})
        if suffix:
            replacement_nodes.append(_make_run_with_text(rpr, suffix, deleted=False))

    # Replace slice [idx_first : idx_last + 1] in p_el.
    for old_node in children[idx_first : idx_last + 1]:
        p_el.remove(old_node)
    for offset, new_node in enumerate(replacement_nodes):
        p_el.insert(idx_first + offset, new_node)

    return (
        matched_entries,
        idx_first + matched_start_pos,
        idx_first + matched_end_pos,
    )


def _apply_one_tracked_edit(
    doc_root: etree._Element,
    find_text: str,
    replace_text: str,
    author: str,
    date: str,
    next_id: Any,
    comment_text: str | None = None,
    comments_root: etree._Element | None = None,
) -> tuple[bool, bool]:
    """Find first occurrence of ``find_text`` in any paragraph and apply ``<w:del>``/``<w:ins>``.

    Returns ``(applied, comment_added)``.
    """
    if not find_text:
        return False, False

    for p_el in doc_root.findall(f".//{_w('p')}"):
        runs = _paragraph_editable_runs(p_el)
        if not runs:
            continue
        full_text = "".join(r["text"] for r in runs)
        pos = full_text.find(find_text)
        if pos == -1:
            continue

        matched_entries, start_idx, end_idx = _split_runs_at_span(
            p_el, pos, pos + len(find_text)
        )
        if not matched_entries or start_idx < 0:
            continue

        first_rpr = matched_entries[0]["rpr"]
        del_id = next_id()
        del_el = etree.Element(_w("del"))
        del_el.set(_w("id"), str(del_id))
        del_el.set(_w("author"), author)
        del_el.set(_w("date"), date)
        for m in matched_entries:
            del_el.append(_make_run_with_text(m["rpr"], m["text"], deleted=True))

        new_nodes: list[etree._Element] = [del_el]
        if replace_text:
            ins_id = next_id()
            ins_el = etree.Element(_w("ins"))
            ins_el.set(_w("id"), str(ins_id))
            ins_el.set(_w("author"), author)
            ins_el.set(_w("date"), date)
            ins_el.append(_make_run_with_text(first_rpr, replace_text, deleted=False))
            new_nodes.append(ins_el)

        comment_added = False
        if comment_text and comments_root is not None:
            cid = next_id()
            _append_comment_node(comments_root, cid, comment_text, author, date)
            rs = etree.Element(_w("commentRangeStart"))
            rs.set(_w("id"), str(cid))
            re_el = etree.Element(_w("commentRangeEnd"))
            re_el.set(_w("id"), str(cid))
            new_nodes = [rs, *new_nodes, re_el, _make_comment_ref_run(cid)]
            comment_added = True

        # Remove original matched runs (only those in matched_entries) and insert revision nodes.
        matched_set = {m["el"] for m in matched_entries}
        children = list(p_el)
        removed = False
        insert_at = start_idx
        for node in children[start_idx:end_idx]:
            if node in matched_set:
                p_el.remove(node)
                removed = True
        if not removed:
            continue
        for offset, node in enumerate(new_nodes):
            p_el.insert(insert_at + offset, node)
        return True, comment_added

    return False, False


def _attach_comment_in_doc(
    doc_root: etree._Element,
    comments_root: etree._Element,
    target_text: str,
    comment_text: str,
    author: str,
    date: str,
    next_id: Any,
) -> bool:
    if not target_text:
        return False
    for p_el in doc_root.findall(f".//{_w('p')}"):
        runs = _paragraph_editable_runs(p_el)
        if not runs:
            continue
        full_text = "".join(r["text"] for r in runs)
        pos = full_text.find(target_text)
        if pos == -1:
            continue

        matched_entries, start_idx, end_idx = _split_runs_at_span(
            p_el, pos, pos + len(target_text)
        )
        if not matched_entries or start_idx < 0:
            continue

        cid = next_id()
        _append_comment_node(comments_root, cid, comment_text, author, date)
        rs = etree.Element(_w("commentRangeStart"))
        rs.set(_w("id"), str(cid))
        re_el = etree.Element(_w("commentRangeEnd"))
        re_el.set(_w("id"), str(cid))
        p_el.insert(start_idx, rs)
        # end_idx shifted by +1 due to commentRangeStart insertion.
        p_el.insert(end_idx + 1, re_el)
        p_el.insert(end_idx + 2, _make_comment_ref_run(cid))
        return True
    return False


def apply_tracked_changes(
    src_path: str | Path,
    edits: Iterable[dict[str, Any]],
    out_path: str | Path | None = None,
    author: str = "WarpDrive61",
    date: str | None = None,
) -> dict[str, Any]:
    """Apply real OOXML ``<w:del>``/``<w:ins>`` tracked changes to a ``.docx``.

    Each item in ``edits`` is a dict: ``{"find": "...", "replace": "...", "comment": "...?"}``.
    Preserves styles, headers, footers, tables, images, and existing revisions.
    """
    src = Path(src_path)
    dst = Path(out_path) if out_path is not None else src
    if not src.is_file():
        raise FileNotFoundError(f"Word document not found: {src}")

    items = _load_zip(src)
    doc_root = etree.fromstring(items["word/document.xml"])
    edit_list = list(edits)
    needs_comments = any(bool(e.get("comment")) for e in edit_list)
    comments_root = _ensure_comments_infrastructure(items) if needs_comments else None

    counter = _max_existing_id(items)

    def next_id() -> int:
        nonlocal counter
        counter += 1
        return counter

    timestamp = _iso_now(date)
    applied = 0
    comments_added = 0
    not_found: list[str] = []

    for edit in edit_list:
        find_text = str(edit.get("find", ""))
        replace_text = str(edit.get("replace", ""))
        comment_text = edit.get("comment")
        ok, c_ok = _apply_one_tracked_edit(
            doc_root,
            find_text,
            replace_text,
            author=author,
            date=timestamp,
            next_id=next_id,
            comment_text=str(comment_text) if comment_text else None,
            comments_root=comments_root,
        )
        if ok:
            applied += 1
            if c_ok:
                comments_added += 1
        else:
            not_found.append(find_text)

    items["word/document.xml"] = etree.tostring(
        doc_root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    if comments_root is not None and comments_added > 0:
        items["word/comments.xml"] = etree.tostring(
            comments_root, xml_declaration=True, encoding="UTF-8", standalone=True
        )

    _save_zip(items, dst)
    return {
        "path": str(dst),
        "applied": applied,
        "comments_added": comments_added,
        "not_found": not_found,
        "author": author,
    }


def add_margin_comment(
    doc_or_path: Any,
    target_text: str,
    comment_text: str,
    author: str = "WarpDrive61",
    out_path: str | Path | None = None,
    date: str | None = None,
) -> dict[str, Any]:
    """Attach a real OOXML margin comment anchored to ``target_text`` in a ``.docx``.

    ``doc_or_path`` may be a file path (``str | Path``) or a ``python-docx`` ``Document``.
    When a ``Document`` object is supplied, ``out_path`` must be provided.
    """
    if isinstance(doc_or_path, (str, Path)):
        src = Path(doc_or_path)
        if not src.is_file():
            raise FileNotFoundError(f"Word document not found: {src}")
        dst = Path(out_path) if out_path is not None else src
        items = _load_zip(src)
    else:
        if out_path is None:
            raise ValueError(
                "out_path is required when passing a python-docx Document object."
            )
        dst = Path(out_path)
        buf = io.BytesIO()
        doc_or_path.save(buf)
        buf.seek(0)
        items = {}
        with zipfile.ZipFile(buf, "r") as zf:
            for info in zf.infolist():
                if info.filename.endswith("/"):
                    continue
                items[info.filename] = zf.read(info)

    doc_root = etree.fromstring(items["word/document.xml"])
    comments_root = _ensure_comments_infrastructure(items)
    counter = _max_existing_id(items)

    def next_id() -> int:
        nonlocal counter
        counter += 1
        return counter

    timestamp = _iso_now(date)
    found = _attach_comment_in_doc(
        doc_root,
        comments_root,
        target_text=target_text,
        comment_text=comment_text,
        author=author,
        date=timestamp,
        next_id=next_id,
    )
    if not found:
        return {
            "path": str(dst),
            "added": False,
            "comment_id": None,
            "target_text": target_text,
            "author": author,
        }

    items["word/document.xml"] = etree.tostring(
        doc_root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    items["word/comments.xml"] = etree.tostring(
        comments_root, xml_declaration=True, encoding="UTF-8", standalone=True
    )
    _save_zip(items, dst)
    return {
        "path": str(dst),
        "added": True,
        "comment_id": counter,
        "target_text": target_text,
        "author": author,
    }


def _collect_text(el: etree._Element, deleted: bool = False) -> str:
    tag = _w("delText") if deleted else _w("t")
    return "".join(t.text or "" for t in el.findall(f".//{tag}"))


def inspect_docx(path: str | Path) -> dict[str, Any]:
    """Return structured metadata about headings, styles, tables, comments, and revisions."""
    from docx import Document

    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Word document not found: {src}")

    doc = Document(str(src))
    headings: list[dict[str, Any]] = []
    style_counts: dict[str, int] = {}

    for idx, p in enumerate(doc.paragraphs):
        style_name = p.style.name if p.style is not None else "Normal"
        style_counts[style_name] = style_counts.get(style_name, 0) + 1
        txt = (p.text or "").strip()
        if not txt:
            continue
        m_h = re.match(r"^Heading\s+(\d+)$", style_name, re.IGNORECASE)
        if m_h or style_name.lower() == "title":
            headings.append(
                {
                    "paragraph": idx,
                    "level": int(m_h.group(1)) if m_h else 0,
                    "style": style_name,
                    "text": txt[:240],
                }
            )

    tables: list[dict[str, Any]] = []
    for t_idx, tbl in enumerate(doc.tables):
        rows = len(tbl.rows)
        cols = len(tbl.columns)
        header = []
        if rows > 0:
            header = [
                (cell.text or "").strip().replace("\n", " ")[:80]
                for cell in tbl.rows[0].cells
            ]
        tables.append(
            {
                "index": t_idx,
                "rows": rows,
                "cols": cols,
                "headers": header,
            }
        )

    headers_info: list[dict[str, Any]] = []
    footers_info: list[dict[str, Any]] = []
    for s_idx, section in enumerate(doc.sections):
        ht = "\n".join(p.text for p in section.header.paragraphs).strip()
        if ht:
            headers_info.append({"section": s_idx, "text": ht[:240]})
        ft = "\n".join(p.text for p in section.footer.paragraphs).strip()
        if ft:
            footers_info.append({"section": s_idx, "text": ft[:240]})

    # Parse raw OOXML for comments and tracked changes.
    items = _load_zip(src)
    comments: list[dict[str, Any]] = []
    if "word/comments.xml" in items:
        c_root = etree.fromstring(items["word/comments.xml"])
        for c_el in c_root.findall(_w("comment")):
            comments.append(
                {
                    "id": c_el.get(_w("id"), ""),
                    "author": c_el.get(_w("author"), ""),
                    "date": c_el.get(_w("date"), ""),
                    "text": _collect_text(c_el, deleted=False).strip()[:300],
                }
            )

    insertions: list[dict[str, Any]] = []
    deletions: list[dict[str, Any]] = []
    if "word/document.xml" in items:
        d_root = etree.fromstring(items["word/document.xml"])
        for ins in d_root.findall(f".//{_w('ins')}"):
            insertions.append(
                {
                    "id": ins.get(_w("id"), ""),
                    "author": ins.get(_w("author"), ""),
                    "date": ins.get(_w("date"), ""),
                    "text": _collect_text(ins, deleted=False)[:200],
                }
            )
        for dl in d_root.findall(f".//{_w('del')}"):
            deletions.append(
                {
                    "id": dl.get(_w("id"), ""),
                    "author": dl.get(_w("author"), ""),
                    "date": dl.get(_w("date"), ""),
                    "text": _collect_text(dl, deleted=True)[:200],
                }
            )

    return {
        "path": str(src),
        "paragraph_count": len(doc.paragraphs),
        "headings": headings,
        "styles": style_counts,
        "tables": tables,
        "headers": headers_info,
        "footers": footers_info,
        "comments": comments,
        "tracked_changes": {
            "insertion_count": len(insertions),
            "deletion_count": len(deletions),
            "insertions": insertions[:25],
            "deletions": deletions[:25],
        },
    }
