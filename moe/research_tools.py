"""Academic, reference, and local structured document research tools for Pi.

CLI entry points (JSON on stdin, UTF-8 JSON on stdout):
  python -P research_tools.py --search     -> arXiv, Wikipedia, and/or live web search
  python -P research_tools.py --document   -> structured reader for local CSV/TSV/JSON/MD/PDF/text
"""

import ast
import csv
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

USER_AGENT = "WarpDrive61-Research/1.0 (+local-agent)"
TIMEOUT_S = 14


def _http_get(url, timeout=TIMEOUT_S):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/xml, application/json, text/plain;q=0.9, */*;q=0.5",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(2 * 1024 * 1024).decode("utf8", errors="replace")


def parse_arxiv_atom(xml_text: str, max_results: int = 5):
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    results = []
    for entry in root.findall("atom:entry", ns)[:max_results]:
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
        url = (entry.findtext("atom:id", "", ns) or "").strip()
        published = (entry.findtext("atom:published", "", ns) or "")[:10]
        authors = [
            (a.findtext("atom:name", "", ns) or "").strip()
            for a in entry.findall("atom:author", ns)
        ][:4]
        author_str = ", ".join(a for a in authors if a)
        if not title or not url:
            continue
        snippet = f"[{published}] {author_str}: {summary}" if author_str else f"[{published}] {summary}"
        results.append(
            {
                "title": title[:180],
                "url": url,
                "snippet": snippet[:420],
                "source": "arxiv",
                "published": published,
                "authors": authors,
            }
        )
    return results


def search_arxiv(query: str, max_results: int = 5):
    q = urllib.parse.quote(query.strip())
    url = (
        f"https://export.arxiv.org/api/query?search_query=all:{q}"
        f"&start=0&max_results={max(1, min(10, int(max_results)))}"
        "&sortBy=relevance&sortOrder=descending"
    )
    return parse_arxiv_atom(_http_get(url), max_results=max_results)


def parse_wikipedia_json(raw_json: str, max_results: int = 5):
    data = json.loads(raw_json)
    hits = (data.get("query") or {}).get("search") or []
    results = []
    for item in hits[:max_results]:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        snippet = re.sub(r"<[^>]+>", "", str(item.get("snippet", "")))
        snippet = re.sub(r"\s+", " ", snippet).strip()
        slug = urllib.parse.quote(title.replace(" ", "_"))
        results.append(
            {
                "title": title[:180],
                "url": f"https://en.wikipedia.org/wiki/{slug}",
                "snippet": snippet[:380],
                "source": "wikipedia",
            }
        )
    return results


def search_wikipedia(query: str, max_results: int = 5):
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query.strip(),
            "srlimit": max(1, min(10, int(max_results))),
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    return parse_wikipedia_json(_http_get(url), max_results=max_results)


def search_crossref(query, limit):
    """Fetch one DOI or search publication metadata. No requests to publisher links."""
    q = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", query, flags=re.I)
    direct = bool(re.fullmatch(r"10\.\d{4,9}/\S+", q))
    path = ("/" + urllib.parse.quote(q, safe="/") if direct else
            "?" + urllib.parse.urlencode({"query.bibliographic": q, "rows": limit}))
    raw = json.loads(_http_get("https://api.crossref.org/works" + path))["message"]
    items = [raw] if direct else raw.get("items", [])
    out = []

    def clean(value):
        from html import unescape
        return " ".join(re.sub(r"<[^>]*>", "", unescape(str(value))).split())[:360]

    def field(value):
        return re.sub(r"([&%$#_])", r"\\\1", clean(value).translate(
            str.maketrans({"\\": "", "{": "", "}": ""})))

    for item in items[:limit]:
        doi = str(item.get("DOI", ""))
        if not re.fullmatch(r"10\.\d{4,9}/\S+", doi):
            continue
        title = clean((item.get("title") or [doi])[0])
        people = item.get("author") or []
        authors = [clean(", ".join(p[k] for k in ("family", "given") if p.get(k))
                         or p.get("name", "")) for p in people[:10]]
        if len(people) > 10:
            authors.append("others")
        date = item.get("published") or item.get("issued") or {}
        year = str((date.get("date-parts") or [[""]])[0][0])
        venue = clean((item.get("container-title") or [""])[0])
        kind = item.get("type")
        tag = {"journal-article": "article", "proceedings-article": "inproceedings"}.get(kind, "misc")
        key = re.sub("[^A-Za-z0-9]", "", doi)
        fields = {"title": title, "author": " and ".join(filter(None, authors)),
                  "year": year, "doi": doi}
        if tag == "article":
            fields["journal"] = venue
        elif tag == "inproceedings":
            fields["booktitle"] = venue
        pairs = [f"{k}={{{field(v)}}}" for k, v in fields.items() if v]
        out.append({"title": title, "url": "https://doi.org/" + urllib.parse.quote(doi, safe="/"),
                    "source": "crossref", "doi": doi,
                    "snippet": " · ".join(filter(None, [", ".join(authors[:3]), venue, year])),
                    "bibtex": "@" + tag + "{" + key + ", " + ", ".join(pairs) + "}"})
    return out


def research_search(query: str, source: str = "all", max_results: int = 5):
    q = str(query or "").strip()
    if not q or len(q) > 400:
        raise ValueError("Provide a research query (1–400 characters).")
    src = str(source or "all").strip().lower()
    if src not in ("all", "arxiv", "wikipedia", "web", "crossref"):
        raise ValueError("source must be one of: all, arxiv, wikipedia, web, crossref")
    limit = max(1, min(10, int(max_results or 5)))

    combined = []
    providers = []
    errors = []

    if src == "crossref":
        try:
            combined.extend(search_crossref(q, limit))
            providers.append("crossref")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            errors.append(f"crossref: {str(exc)[:120]}")

    if src in ("arxiv", "all"):
        try:
            items = search_arxiv(q, limit if src == "arxiv" else max(2, limit // 2))
            if items:
                providers.append("arxiv")
                combined.extend(items)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"arxiv: {str(exc)[:120]}")

    if src in ("wikipedia", "all"):
        try:
            items = search_wikipedia(q, limit if src == "wikipedia" else max(2, limit // 2))
            if items:
                providers.append("wikipedia")
                combined.extend(items)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wikipedia: {str(exc)[:120]}")

    if src in ("web", "all"):
        try:
            import websearch

            ws = websearch.search(q, max_results=limit if src == "web" else max(3, limit))
            if ws.get("results"):
                providers.append(ws.get("provider") or "web")
                for r in ws["results"]:
                    combined.append({**r, "source": ws.get("provider") or "web"})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"web: {str(exc)[:120]}")

    # Deduplicate by URL while preserving source diversity
    seen = set()
    unique = []
    for item in combined:
        u = item.get("url", "")
        if not u or u in seen:
            continue
        seen.add(u)
        unique.append(item)
        if len(unique) >= max(limit, 8 if src == "all" else limit):
            break

    return {
        "ok": bool(unique) or not errors,
        "query": q,
        "provider": "+".join(providers) if providers else src,
        "results": unique,
        "errors": errors,
    }


def _describe_csv(text: str, delimiter: str, max_rows: int):
    reader = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not reader:
        return "Empty table (0 rows)."
    header = reader[0]
    body = reader[1:]
    lines = [
        f"Rows: {len(body)} (+ 1 header), Columns ({len(header)}): {', '.join(header[:24])}",
        "",
        "Sample rows:",
    ]
    for idx, row in enumerate(body[:max_rows], 1):
        pairs = [f"{header[i] if i < len(header) else f'col{i}'}={v}" for i, v in enumerate(row[:16])]
        lines.append(f"  {idx}. " + " | ".join(pairs))
    # Quick numeric column stats if feasible
    num_stats = []
    for col_i, col_name in enumerate(header[:16]):
        vals = []
        for row in body[:2000]:
            if col_i < len(row):
                try:
                    vals.append(float(row[col_i].replace(",", "").strip()))
                except ValueError:
                    pass
        if len(vals) >= max(2, len(body[:2000]) // 2):
            num_stats.append(
                f"  - {col_name}: n={len(vals)}, min={min(vals):.4g}, max={max(vals):.4g}, mean={sum(vals)/len(vals):.4g}"
            )
    if num_stats:
        lines += ["", "Numeric summary:"] + num_stats
    return "\n".join(lines)


def _describe_json(text: str):
    obj = json.loads(text)
    lines = [f"Top-level JSON type: {type(obj).__name__}"]
    if isinstance(obj, dict):
        lines.append(f"Keys ({len(obj)}): {', '.join(list(obj.keys())[:30])}")
        for k in list(obj.keys())[:12]:
            v = obj[k]
            if isinstance(v, list):
                lines.append(f"  - {k}: list[{len(v)}]")
            elif isinstance(v, dict):
                lines.append(f"  - {k}: dict({len(v)} keys)")
            else:
                lines.append(f"  - {k}: {repr(v)[:100]}")
    elif isinstance(obj, list):
        lines.append(f"Length: {len(obj)}")
        if obj and isinstance(obj[0], dict):
            lines.append("First item keys: " + ", ".join(list(obj[0].keys())[:24]))
        for i, item in enumerate(obj[:5]):
            lines.append(f"  [{i}] {json.dumps(item, ensure_ascii=False)[:180]}")
    return "\n".join(lines)


def _describe_markdown(text: str, start_line: int, max_lines: int):
    raw_lines = text.splitlines()
    headings = [
        f"L{i + 1}: {ln.strip()}"
        for i, ln in enumerate(raw_lines)
        if re.match(r"^#{1,6}\s+", ln)
    ]
    sliced = raw_lines[start_line : start_line + max_lines]
    parts = [f"Markdown document: {len(raw_lines)} lines, {len(text):,} chars"]
    if headings:
        parts.append("Outline:\n" + "\n".join("  " + h for h in headings[:40]))
    parts.append(
        f"Excerpt (lines {start_line + 1}–{start_line + len(sliced)}):\n"
        + "\n".join(sliced)
    )
    return "\n\n".join(parts)


def read_document(draft_dir: Path, rel_path: str, *, start_line: int = 1, max_lines: int = 120, pages=None, render_dir=None):
    from projects import DENY, SKIP, linked

    p = str(rel_path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if not p or len(p) > 500 or p.startswith("/") or ":" in p:
        raise ValueError("Invalid relative file path.")
    bits = p.split("/")
    if any(not x or x in (".", "..") or DENY.search(x) or x.lower() in SKIP for x in bits):
        raise ValueError("Protected or invalid document path.")
    root = Path(draft_dir).resolve(strict=True)
    target = root
    for part in bits:
        target = target / part
        if target.exists() and linked(target.lstat()):
            raise ValueError("Linked paths are not allowed.")
    if not target.exists():
        raise ValueError(f"File not found inside project: {p}")
    target = target.resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"File not found inside project: {p}")

    ext = target.suffix.lower()
    size = target.stat().st_size
    size_limit = 24 * 1024 * 1024 if ext in (".pdf", ".docx", ".pptx", ".xlsx") else 4 * 1024 * 1024
    if size > size_limit:
        raise ValueError(f"Document exceeds {size_limit // (1024 * 1024)} MiB local reader limit.")

    if ext in (".docx", ".pptx", ".xlsx") or (ext == ".pdf" and pages):
        import doc_tools

        return doc_tools.read_office_document(
            root,
            p,
            pages=pages,
            max_chars=9000,
            render_dir=Path(render_dir) if render_dir else None,
        )

    start_idx = max(0, int(start_line or 1) - 1)
    line_cap = max(10, min(300, int(max_lines or 120)))

    if ext == ".pdf":
        text = ""
        for mod_name in ("pypdf", "PyPDF2", "fitz"):
            try:
                if mod_name == "fitz":
                    import fitz

                    doc = fitz.open(str(target))
                    pages = [page.get_text() for page in doc[:20]]
                    text = "\n\n--- Page Break ---\n\n".join(pages)
                    break
                else:
                    mod = __import__(mod_name)
                    reader = mod.PdfReader(str(target))
                    pages = [(pg.extract_text() or "") for pg in reader.pages[:20]]
                    text = "\n\n--- Page Break ---\n\n".join(pages)
                    break
            except Exception:  # noqa: BLE001
                continue
        if not text:
            raise ValueError(
                "PDF text extraction requires pypdf or PyMuPDF (fitz), neither of which is installed in this Python environment."
            )
        raw_lines = text.splitlines()
        excerpt = "\n".join(raw_lines[start_idx : start_idx + line_cap])
        return {
            "ok": True,
            "path": p,
            "kind": "pdf",
            "bytes": size,
            "content": f"PDF ({size:,} bytes, {len(raw_lines)} extracted lines)\n\n{excerpt}"[:9000],
        }

    text = target.read_text(encoding="utf8", errors="replace")
    if ext in (".csv", ".tsv"):
        out = _describe_csv(text, "\t" if ext == ".tsv" else ",", min(max_lines, 30))
        kind = ext[1:]
    elif ext == ".json":
        out = _describe_json(text)
        kind = "json"
    elif ext in (".md", ".markdown"):
        out = _describe_markdown(text, start_idx, line_cap)
        kind = "markdown"
    else:
        raw_lines = text.splitlines()
        excerpt = "\n".join(raw_lines[start_idx : start_idx + line_cap])
        out = f"Document ({len(raw_lines)} lines, {size:,} bytes)\n\n{excerpt}"
        kind = ext[1:] or "text"

    return {
        "ok": True,
        "path": p,
        "kind": kind,
        "bytes": size,
        "content": out[:9000],
    }


def _outline_python(text: str):
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        out = [f"SyntaxError at L{exc.lineno}: {exc.msg}"]
        for i, ln in enumerate(lines, 1):
            m = re.match(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_]\w*)", ln)
            if m:
                out.append(f"{m.group(1)}L{i}: {m.group(2)} {m.group(3)}")
        return out

    out = []

    def walk(nodes, indent=""):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in node.bases[:3]) if hasattr(ast, "unparse") else ""
                sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                out.append(f"{indent}L{node.lineno}-{end_ln}: {sig}")
                walk(node.body, indent + "  ")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args = [a.arg for a in node.args.args[:6]]
                if len(node.args.args) > 6:
                    args.append("...")
                end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
                out.append(f"{indent}L{node.lineno}-{end_ln}: {prefix} {node.name}({', '.join(args)})")
                for sub in node.body:
                    if isinstance(sub, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        walk([sub], indent + "  ")

    walk(tree.body)
    return out


def _brace_end_line(lines, start_idx):
    depth = 0
    seen = False
    for idx in range(start_idx, len(lines)):
        s = re.sub(r"//.*$|'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`(?:\\.|[^`\\])*`", "", lines[idx])
        for ch in s:
            if ch == "{":
                depth += 1
                seen = True
            elif ch == "}":
                depth -= 1
                if seen and depth <= 0:
                    return idx + 1
    return start_idx + 1


def _outline_js_like(lines, offset=0):
    out = []
    class_re = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)(?:\s+extends\s+([\w$.]+))?")
    fn_re = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(([^)]{0,80})\)")
    arrow_re = re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s+)?(?:\(([^)]{0,80})\)|([A-Za-z_$][\w$]*))\s*=>")
    method_re = re.compile(r"^(\s{2,8})(?:static\s+|async\s+|get\s+|set\s+|private\s+|public\s+|protected\s+)*([A-Za-z_$][\w$]*)\s*\(([^)]{0,80})\)\s*\{")
    kw_skip = {"if", "for", "while", "switch", "catch", "else", "return", "new", "typeof", "await"}
    for idx, ln in enumerate(lines):
        lineno = idx + 1 + offset
        m = class_re.match(ln)
        if m:
            end_ln = _brace_end_line(lines, idx) + offset
            ext = f" extends {m.group(2)}" if m.group(2) else ""
            out.append(f"L{lineno}-{end_ln}: class {m.group(1)}{ext}")
            continue
        m = fn_re.match(ln)
        if m:
            end_ln = _brace_end_line(lines, idx) + offset
            out.append(f"L{lineno}-{end_ln}: function {m.group(1)}({m.group(2).strip()})")
            continue
        m = arrow_re.match(ln)
        if m:
            end_ln = _brace_end_line(lines, idx) + offset if "{" in ln else lineno
            params = (m.group(2) if m.group(2) is not None else (m.group(3) or "")).strip()
            out.append(f"L{lineno}-{end_ln}: const {m.group(1)} = ({params}) =>")
            continue
        m = method_re.match(ln)
        if m and m.group(2) not in kw_skip:
            end_ln = _brace_end_line(lines, idx) + offset
            out.append(f"  L{lineno}-{end_ln}: {m.group(2)}({m.group(3).strip()})")
    return out


def _outline_rust(lines):
    out = []
    pat = re.compile(
        r"^(\s*)(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?"
        r"(struct|enum|trait|impl|fn|mod|type|const)\s+([^{;]{1,90})"
    )
    for idx, ln in enumerate(lines):
        m = pat.match(ln)
        if not m:
            continue
        indent = "  " if len(m.group(1)) >= 4 else ""
        sig = f"{m.group(2)} {m.group(3).strip()}"
        end_ln = _brace_end_line(lines, idx) if "{" in ln else idx + 1
        out.append(f"{indent}L{idx + 1}-{end_ln}: {sig}")
    return out


def _outline_css(lines):
    out = []
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("/*") or s.startswith("*"):
            continue
        if s.startswith(("@keyframes", "@media", ":root")) or (not ln.startswith((" ", "\t")) and "{" in s):
            end_ln = _brace_end_line(lines, idx)
            head = s.split("{", 1)[0].strip()[:80]
            if head:
                out.append(f"L{idx + 1}-{end_ln}: {head}")
    return out


def outline_file(draft_dir: Path, rel_path: str):
    from projects import DENY, SKIP, linked

    p = str(rel_path or "").strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if not p or len(p) > 500 or p.startswith("/") or ":" in p:
        raise ValueError("Invalid relative file path.")
    bits = p.split("/")
    if any(not x or x in (".", "..") or DENY.search(x) or x.lower() in SKIP for x in bits):
        raise ValueError("Protected or invalid path.")
    root = Path(draft_dir).resolve(strict=True)
    target = root
    for part in bits:
        target = target / part
        if target.exists() and linked(target.lstat()):
            raise ValueError("Linked paths are not allowed.")
    if not target.exists():
        raise ValueError(f"File not found inside project: {p}")
    target = target.resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"File not found inside project: {p}")
    size = target.stat().st_size
    if size > 2 * 1024 * 1024:
        raise ValueError("File exceeds 2 MiB outline limit.")
    text = target.read_text(encoding="utf8", errors="replace")
    lines = text.splitlines()
    ext = target.suffix.lower()
    if ext in (".py", ".pyi"):
        items = _outline_python(text)
    elif ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
        items = _outline_js_like(lines)
    elif ext in (".html", ".htm"):
        items = []
        in_script = False
        buf, buf_start = [], 0
        for idx, ln in enumerate(lines):
            if re.search(r"<script\b[^>]*>", ln, re.I) and not re.search(r"\bsrc=", ln, re.I):
                in_script = True
                buf, buf_start = [], idx + 1
                items.append(f"L{idx + 1}: <script> block")
                continue
            if in_script and re.search(r"</script>", ln, re.I):
                items.extend("  " + x for x in _outline_js_like(buf, offset=buf_start))
                in_script = False
                continue
            if in_script:
                buf.append(ln)
            else:
                for m in re.finditer(r"<(?:canvas|svg|section|main|header|footer|div|button)\b[^>]*\bid=[\"']([^\"']+)[\"']", ln, re.I):
                    items.append(f"L{idx + 1}: #{m.group(1)}")
    elif ext == ".rs":
        items = _outline_rust(lines)
    elif ext == ".css":
        items = _outline_css(lines)
    elif ext in (".md", ".markdown"):
        items = [f"L{i + 1}: {ln.strip()}" for i, ln in enumerate(lines) if re.match(r"^#{1,6}\s+", ln)]
    else:
        items = [f"L{i + 1}: {ln.strip()[:100]}" for i, ln in enumerate(lines[:40]) if ln.strip()]

    header = f"Outline of {p} ({len(lines)} lines, {size:,} bytes, {len(items)} symbols):"
    body = "\n".join(items[:240]) if items else "(no top-level symbols detected)"
    if len(items) > 240:
        body += f"\n... ({len(items) - 240} more symbols)"
    return {
        "ok": True,
        "path": p,
        "lines": len(lines),
        "symbols": len(items),
        "content": (header + "\n" + body)[:8500],
    }


def _emit(obj):
    sys.stdout.buffer.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
        params = json.loads(raw) if raw else {}
        if mode == "--search":
            res = research_search(
                params.get("query", ""),
                params.get("source", "all"),
                params.get("max_results", 5),
            )
            _emit(res)
        elif mode == "--document":
            res = read_document(
                Path.cwd(),
                params.get("path", ""),
                start_line=params.get("start_line", 1),
                max_lines=params.get("max_lines", 120),
                pages=params.get("pages"),
                render_dir=params.get("render_dir"),
            )
            _emit(res)
        elif mode == "--outline":
            res = outline_file(Path.cwd(), params.get("path", ""))
            _emit(res)
        else:
            _emit({"ok": False, "error": "Specify --search, --document, or --outline"})
            sys.exit(2)
    except Exception as exc:  # noqa: BLE001
        _emit({"ok": False, "error": str(exc)[:400]})
        sys.exit(1)


if __name__ == "__main__":
    main()
