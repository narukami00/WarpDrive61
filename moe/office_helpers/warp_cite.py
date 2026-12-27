"""Verified academic bibliography lookup, ISO-4 abbreviation, and citation auditor.

Uses Python stdlib only (``urllib.request``) with injectable ``fetcher`` hooks so
unit tests run deterministically offline.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

FetcherFn = Callable[[str, int], dict[str, Any]]

ISO4_ABBREVIATIONS: dict[str, str] = {
    "Journal of Machine Learning Research": "J. Mach. Learn. Res.",
    "Transactions on Machine Learning Research": "Trans. Mach. Learn. Res.",
    "IEEE Transactions on Pattern Analysis and Machine Intelligence": "IEEE Trans. Pattern Anal. Mach. Intell.",
    "IEEE Transactions on Neural Networks and Learning Systems": "IEEE Trans. Neural Netw. Learn. Syst.",
    "IEEE Transactions on Image Processing": "IEEE Trans. Image Process.",
    "IEEE Transactions on Knowledge and Data Engineering": "IEEE Trans. Knowl. Data Eng.",
    "IEEE Transactions on Software Engineering": "IEEE Trans. Softw. Eng.",
    "IEEE Transactions on Information Theory": "IEEE Trans. Inf. Theory",
    "IEEE Transactions on Signal Processing": "IEEE Trans. Signal Process.",
    "IEEE Transactions on Computers": "IEEE Trans. Comput.",
    "IEEE Transactions on Visualization and Computer Graphics": "IEEE Trans. Vis. Comput. Graph.",
    "IEEE Transactions on Audio, Speech, and Language Processing": "IEEE Trans. Audio Speech Lang. Process.",
    "IEEE/ACM Transactions on Networking": "IEEE/ACM Trans. Netw.",
    "IEEE Transactions on Mobile Computing": "IEEE Trans. Mob. Comput.",
    "IEEE Transactions on Parallel and Distributed Systems": "IEEE Trans. Parallel Distrib. Syst.",
    "IEEE Transactions on Dependable and Secure Computing": "IEEE Trans. Dependable Secure Comput.",
    "IEEE Access": "IEEE Access",
    "Proceedings of the IEEE": "Proc. IEEE",
    "Communications of the ACM": "Commun. ACM",
    "Journal of the ACM": "J. ACM",
    "ACM Computing Surveys": "ACM Comput. Surv.",
    "ACM Transactions on Graphics": "ACM Trans. Graph.",
    "ACM Transactions on Computer Systems": "ACM Trans. Comput. Syst.",
    "ACM Transactions on Programming Languages and Systems": "ACM Trans. Program. Lang. Syst.",
    "ACM Transactions on Software Engineering and Methodology": "ACM Trans. Softw. Eng. Methodol.",
    "ACM Transactions on Information Systems": "ACM Trans. Inf. Syst.",
    "ACM Transactions on Database Systems": "ACM Trans. Database Syst.",
    "ACM Transactions on Intelligent Systems and Technology": "ACM Trans. Intell. Syst. Technol.",
    "Artificial Intelligence": "Artif. Intell.",
    "Machine Learning": "Mach. Learn.",
    "Neural Computation": "Neural Comput.",
    "Neural Networks": "Neural Netw.",
    "Pattern Recognition": "Pattern Recognit.",
    "Computer Vision and Image Understanding": "Comput. Vis. Image Underst.",
    "International Journal of Computer Vision": "Int. J. Comput. Vis.",
    "Computational Linguistics": "Comput. Linguist.",
    "Transactions of the Association for Computational Linguistics": "Trans. Assoc. Comput. Linguist.",
    "Natural Language Engineering": "Nat. Lang. Eng.",
    "Journal of Artificial Intelligence Research": "J. Artif. Intell. Res.",
    "Information Sciences": "Inf. Sci.",
    "Information Processing & Management": "Inf. Process. Manag.",
    "Knowledge-Based Systems": "Knowl.-Based Syst.",
    "Expert Systems with Applications": "Expert Syst. Appl.",
    "Neurocomputing": "Neurocomputing",
    "Data Mining and Knowledge Discovery": "Data Min. Knowl. Discov.",
    "Theoretical Computer Science": "Theor. Comput. Sci.",
    "SIAM Journal on Computing": "SIAM J. Comput.",
    "SIAM Journal on Optimization": "SIAM J. Optim.",
    "Journal of Parallel and Distributed Computing": "J. Parallel Distrib. Comput.",
    "Nature": "Nature",
    "Nature Machine Intelligence": "Nat. Mach. Intell.",
    "Nature Communications": "Nat. Commun.",
    "Nature Methods": "Nat. Methods",
    "Nature Medicine": "Nat. Med.",
    "Nature Biotechnology": "Nat. Biotechnol.",
    "Science": "Science",
    "Science Advances": "Sci. Adv.",
    "Proceedings of the National Academy of Sciences": "Proc. Natl. Acad. Sci. U.S.A.",
    "Cell": "Cell",
    "The Lancet": "Lancet",
    "Physical Review Letters": "Phys. Rev. Lett.",
    "Physical Review X": "Phys. Rev. X",
    "Advances in Neural Information Processing Systems": "Adv. Neural Inf. Process. Syst.",
    "Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition": "Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit.",
    "International Conference on Machine Learning": "Int. Conf. Mach. Learn.",
    "International Conference on Learning Representations": "Int. Conf. Learn. Represent.",
    "Bioinformatics": "Bioinformatics",
    "Nucleic Acids Research": "Nucleic Acids Res.",
    "PLOS Computational Biology": "PLoS Comput. Biol.",
}

_ISO4_LOWER = {k.lower(): v for k, v in ISO4_ABBREVIATIONS.items()}

_CITE_CMD_RE = re.compile(
    r"\\(?:cite|citep|citet|citealp|citealt|citeauthor|citeyear|citeyearpar|"
    r"autocite|textcite|parencite|nocite|supercite)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]+)\}"
)
_BIB_CMD_RE = re.compile(r"\\(?:bibliography|addbibresource)\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")
_TEX_COMMENT_RE = re.compile(r"(?<!\\)%.*$")
_DOCX_NUMERIC_CITE_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
_DOCX_AUTHOR_YEAR_RE = re.compile(
    r"[\(\[]([A-Z][A-Za-zÀ-ÿ'’\-]+(?:\s+et\s+al\.|\s+(?:&|and)\s+[A-Z][A-Za-zÀ-ÿ'’\-]+)?,?\s*(?:19|20)\d{2}[a-z]?)[\)\]]"
)


def _default_fetcher(url: str, timeout: int = 12) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "WarpDrive61/1.0 (Academic Citation Helper; mailto:research@example.org)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def abbreviate_journal(name: str | None) -> str:
    """Return curated ISO-4 abbreviation for ``name``, or normalized original."""
    if not name:
        return ""
    cleaned = re.sub(r"\s+", " ", name).strip()
    return _ISO4_LOWER.get(cleaned.lower(), cleaned)


def _clean_doi(doi: str) -> str:
    s = (doi or "").strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    s = re.sub(r"^doi:\s*", "", s, flags=re.I)
    return s.strip()


def _parse_openalex_work(item: dict[str, Any], fallback_doi: str = "") -> dict[str, Any]:
    authors = []
    for auth in item.get("authorships") or []:
        if isinstance(auth, dict):
            name = ((auth.get("author") or {}).get("display_name") or "").strip()
            if name:
                authors.append(name)
    loc = item.get("primary_location") or {}
    src = loc.get("source") or {}
    journal = str(src.get("display_name") or "").strip()
    bib = item.get("biblio") or {}
    pages = ""
    fp, lp = bib.get("first_page"), bib.get("last_page")
    if fp and lp:
        pages = f"{fp}-{lp}"
    elif fp:
        pages = str(fp)
    doi = _clean_doi(str(item.get("doi") or "")) or fallback_doi
    oa_type = str(item.get("type") or "article").lower()
    if "conference" in oa_type or "proceedings" in oa_type:
        entry_type = "inproceedings"
    elif "preprint" in oa_type:
        entry_type = "misc"
    else:
        entry_type = "article"
    return {
        "doi": doi,
        "title": str(item.get("title") or item.get("display_name") or "").strip(),
        "authors": authors,
        "year": item.get("publication_year"),
        "journal": journal,
        "volume": str(bib.get("volume") or "").strip(),
        "issue": str(bib.get("issue") or "").strip(),
        "pages": pages,
        "publisher": str(src.get("host_organization_name") or "").strip(),
        "entry_type": entry_type,
        "url": str(loc.get("landing_page_url") or item.get("id") or (f"https://doi.org/{doi}" if doi else "")).strip(),
        "cited_by_count": item.get("cited_by_count", 0),
    }


def lookup_doi(
    doi: str,
    fetcher: FetcherFn | None = None,
    timeout: int = 12,
) -> dict[str, Any] | None:
    """Resolve DOI metadata via Crossref REST API, falling back to OpenAlex (e.g. DataCite/arXiv DOIs)."""
    clean = _clean_doi(doi)
    if not clean:
        raise ValueError("DOI cannot be empty.")
    fetch = fetcher or _default_fetcher
    url = f"https://api.crossref.org/works/{urllib.parse.quote(clean, safe='')}"
    payload = None
    try:
        payload = fetch(url, timeout)
    except Exception:
        payload = None

    if not isinstance(payload, dict) or not (payload.get("message") or payload.get("title")):
        # Crossref does not index DataCite DOIs (such as 10.48550/arXiv.*); try OpenAlex.
        oa_url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(clean, safe='/')}"
        try:
            oa_payload = fetch(oa_url, timeout)
            if isinstance(oa_payload, dict) and (oa_payload.get("title") or oa_payload.get("display_name")):
                return _parse_openalex_work(oa_payload, fallback_doi=clean)
        except Exception:
            return None
        return None

    msg = payload.get("message", payload) if isinstance(payload, dict) else {}

    titles = msg.get("title") or []
    title = titles[0] if isinstance(titles, list) and titles else str(titles or "")
    journals = msg.get("container-title") or []
    journal = journals[0] if isinstance(journals, list) and journals else str(journals or "")

    authors: list[str] = []
    for a in msg.get("author") or []:
        if isinstance(a, dict):
            given = (a.get("given") or "").strip()
            family = (a.get("family") or "").strip()
            full = " ".join(p for p in (given, family) if p) or (a.get("name") or "").strip()
            if full:
                authors.append(full)
        elif isinstance(a, str) and a.strip():
            authors.append(a.strip())

    year: int | None = None
    for date_key in ("published-print", "published-online", "issued", "created"):
        part = msg.get(date_key) or {}
        date_parts = part.get("date-parts") if isinstance(part, dict) else None
        if date_parts and isinstance(date_parts, list) and date_parts[0]:
            try:
                year = int(date_parts[0][0])
                break
            except (TypeError, ValueError):
                pass

    cr_type = str(msg.get("type") or "journal-article").lower()
    entry_type = "article"
    if "proceedings" in cr_type or "conference" in cr_type:
        entry_type = "inproceedings"
    elif "book-chapter" in cr_type:
        entry_type = "incollection"
    elif "book" in cr_type:
        entry_type = "book"
    elif "preprint" in cr_type or "posted-content" in cr_type:
        entry_type = "misc"

    return {
        "doi": clean,
        "title": re.sub(r"\s+", " ", title).strip(),
        "authors": authors,
        "year": year,
        "journal": re.sub(r"\s+", " ", journal).strip(),
        "volume": str(msg.get("volume") or "").strip(),
        "issue": str(msg.get("issue") or "").strip(),
        "pages": str(msg.get("page") or "").strip(),
        "publisher": str(msg.get("publisher") or "").strip(),
        "entry_type": entry_type,
        "url": str(msg.get("URL") or f"https://doi.org/{clean}").strip(),
    }


def search_openalex(
    query: str,
    max_results: int = 5,
    fetcher: FetcherFn | None = None,
    timeout: int = 12,
) -> list[dict[str, Any]]:
    """Search OpenAlex works and return normalized citation metadata dicts."""
    q = (query or "").strip()
    if not q:
        raise ValueError("Query cannot be empty.")
    limit = max(1, min(25, int(max_results)))
    fetch = fetcher or _default_fetcher
    url = (
        f"https://api.openalex.org/works?search={urllib.parse.quote(q)}"
        f"&per-page={limit}"
    )
    payload = fetch(url, timeout)
    results: list[dict[str, Any]] = []
    for item in (payload.get("results") if isinstance(payload, dict) else []) or []:
        if not isinstance(item, dict):
            continue
        results.append(_parse_openalex_work(item))
    return results


def _make_bib_key(meta: dict[str, Any]) -> str:
    authors = meta.get("authors") or []
    surname = "ref"
    if authors:
        first = str(authors[0]).strip()
        if "," in first:
            surname = first.split(",", 1)[0]
        else:
            surname = first.split()[-1] if first.split() else "ref"
    surname = re.sub(r"[^A-Za-z0-9]", "", surname).lower() or "ref"
    year = str(meta.get("year") or "nd")
    title = str(meta.get("title") or "")
    stop = {"a", "an", "the", "on", "of", "for", "in", "to", "with", "and", "by"}
    words = [re.sub(r"[^A-Za-z0-9]", "", w).lower() for w in title.split()]
    sig = next((w for w in words if w and w not in stop), "work")
    return f"{surname}{year}{sig}"


def _escape_bib_value(val: str) -> str:
    return val.replace("\r", " ").replace("\n", " ").strip()


def format_bibtex(
    meta: dict[str, Any],
    abbrev_journal: bool = True,
    key: str | None = None,
) -> str:
    """Format normalized paper metadata as a clean BibTeX entry."""
    entry_type = str(meta.get("entry_type") or "article").strip().lower()
    if entry_type not in (
        "article",
        "inproceedings",
        "book",
        "incollection",
        "misc",
        "phdthesis",
        "techreport",
    ):
        entry_type = "article"

    cite_key = key or _make_bib_key(meta)
    fields: list[tuple[str, str]] = []

    authors = meta.get("authors") or []
    if authors:
        fields.append(("author", " and ".join(str(a).strip() for a in authors if str(a).strip())))
    if meta.get("title"):
        fields.append(("title", _escape_bib_value(str(meta["title"]))))

    venue = str(meta.get("journal") or meta.get("booktitle") or "").strip()
    if venue:
        if abbrev_journal:
            venue = abbreviate_journal(venue)
        field_name = "booktitle" if entry_type in ("inproceedings", "incollection") else "journal"
        fields.append((field_name, _escape_bib_value(venue)))

    if meta.get("year"):
        fields.append(("year", str(meta["year"]).strip()))
    if meta.get("volume"):
        fields.append(("volume", str(meta["volume"]).strip()))
    if meta.get("issue"):
        fields.append(("number", str(meta["issue"]).strip()))
    if meta.get("pages"):
        pages = str(meta["pages"]).replace("–", "--")
        if re.fullmatch(r"\d+-\d+", pages):
            pages = pages.replace("-", "--")
        fields.append(("pages", pages))
    if meta.get("doi"):
        fields.append(("doi", _clean_doi(str(meta["doi"]))))
    if meta.get("url") and not meta.get("doi"):
        fields.append(("url", str(meta["url"]).strip()))

    lines = [f"@{entry_type}{{{cite_key},"]
    for idx, (fname, fval) in enumerate(fields):
        comma = "," if idx < len(fields) - 1 else ""
        lines.append(f"  {fname:<9} = {{{fval}}}{comma}")
    lines.append("}")
    return "\n".join(lines)


def parse_bibtex(text: str) -> dict[str, Any]:
    """Parse BibTeX content cleanly, detecting duplicates and malformed entries."""
    entries: dict[str, dict[str, Any]] = {}
    duplicate_keys: list[str] = []
    malformed: list[dict[str, Any]] = []

    i = 0
    n = len(text)
    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*([{(])", text[at:])
        if not m:
            i = at + 1
            continue
        entry_type = m.group(1).lower()
        open_ch = m.group(2)
        close_ch = "}" if open_ch == "{" else ")"
        start_body = at + m.end()

        # Scan balanced braces/parens while tracking quotes.
        depth = 1
        j = start_body
        in_quote = False
        while j < n and depth > 0:
            ch = text[j]
            if ch == '"' and (j == 0 or text[j - 1] != "\\"):
                in_quote = not in_quote
            elif not in_quote:
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
            j += 1

        if depth != 0:
            malformed.append(
                {
                    "line": text.count("\n", 0, at) + 1,
                    "entry_type": entry_type,
                    "reason": "Unclosed entry brace/parenthesis.",
                }
            )
            break

        body = text[start_body : j - 1]
        i = j

        if entry_type in ("comment", "string", "preamble"):
            continue

        comma = body.find(",")
        if comma == -1:
            malformed.append(
                {
                    "line": text.count("\n", 0, at) + 1,
                    "entry_type": entry_type,
                    "reason": "Missing comma after citation key.",
                }
            )
            continue

        key = body[:comma].strip()
        if not key or re.search(r"\s", key):
            malformed.append(
                {
                    "line": text.count("\n", 0, at) + 1,
                    "entry_type": entry_type,
                    "key": key,
                    "reason": "Missing or invalid citation key.",
                }
            )
            continue

        raw_fields = body[comma + 1 :]
        fields: dict[str, str] = {}
        k = 0
        nf = len(raw_fields)
        entry_bad = False
        while k < nf:
            while k < nf and raw_fields[k] in " \t\r\n,":
                k += 1
            if k >= nf:
                break
            fm = re.match(r"([A-Za-z][A-Za-z0-9_\-]*)\s*=\s*", raw_fields[k:])
            if not fm:
                malformed.append(
                    {
                        "line": text.count("\n", 0, at) + 1,
                        "key": key,
                        "reason": f"Malformed field near: {raw_fields[k:k+30].strip()!r}",
                    }
                )
                entry_bad = True
                break
            fname = fm.group(1).lower()
            k += fm.end()
            if k >= nf:
                entry_bad = True
                break
            if raw_fields[k] == "{":
                d = 1
                v_start = k + 1
                k += 1
                while k < nf and d > 0:
                    if raw_fields[k] == "{" and raw_fields[k - 1] != "\\":
                        d += 1
                    elif raw_fields[k] == "}" and raw_fields[k - 1] != "\\":
                        d -= 1
                    k += 1
                fval = raw_fields[v_start : k - 1]
            elif raw_fields[k] == '"':
                v_start = k + 1
                k += 1
                while k < nf:
                    if raw_fields[k] == '"' and raw_fields[k - 1] != "\\":
                        break
                    k += 1
                fval = raw_fields[v_start:k]
                k += 1
            else:
                v_start = k
                while k < nf and raw_fields[k] not in ",\r\n":
                    k += 1
                fval = raw_fields[v_start:k].strip()
            fields[fname] = re.sub(r"\s+", " ", fval).strip()

        if key in entries:
            if key not in duplicate_keys:
                duplicate_keys.append(key)
        else:
            entries[key] = {"type": entry_type, "key": key, "fields": fields}

        if not entry_bad and entry_type in ("article", "inproceedings", "book", "incollection"):
            missing_req = [
                req for req in ("title", "author", "year") if not fields.get(req)
            ]
            if missing_req:
                malformed.append(
                    {
                        "line": text.count("\n", 0, at) + 1,
                        "key": key,
                        "reason": f"Missing required field(s): {', '.join(missing_req)}",
                    }
                )

    return {
        "entries": entries,
        "keys": list(entries.keys()),
        "duplicate_keys": duplicate_keys,
        "malformed_entries": malformed,
    }


def _strip_tex_comments(tex: str) -> str:
    return "\n".join(_TEX_COMMENT_RE.sub("", line) for line in tex.splitlines())


def _safe_child(root: Path, candidate: str | Path) -> Path:
    p = Path(candidate)
    if not p.is_absolute():
        p = root / p
    resolved_root = root.resolve(strict=False)
    resolved_p = p.resolve(strict=False)
    if not resolved_p.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes draft directory: {candidate}")
    return resolved_p


def audit_citations(
    draft_dir: str | Path,
    tex_or_docx_path: str | Path,
    bib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit citations in a ``.tex`` or ``.docx`` file against a ``.bib`` database."""
    root = Path(draft_dir)
    doc_p = _safe_child(root, tex_or_docx_path)
    if not doc_p.is_file():
        raise FileNotFoundError(f"Document not found: {doc_p}")

    ext = doc_p.suffix.lower()
    cited_keys: list[str] = []
    numeric_citations: list[str] = []
    author_year_citations: list[str] = []
    discovered_bibs: list[Path] = []

    if ext == ".tex":
        raw_tex = doc_p.read_text(encoding="utf-8", errors="replace")
        clean_tex = _strip_tex_comments(raw_tex)
        for m in _CITE_CMD_RE.finditer(clean_tex):
            for key in m.group(1).split(","):
                k = key.strip()
                if k and k not in cited_keys:
                    cited_keys.append(k)
        for m in _BIB_CMD_RE.finditer(clean_tex):
            for item in m.group(1).split(","):
                name = item.strip()
                if not name:
                    continue
                if not name.lower().endswith(".bib"):
                    name += ".bib"
                cand = doc_p.parent / name
                if cand.is_file():
                    discovered_bibs.append(cand)
    elif ext == ".docx":
        from docx import Document

        doc = Document(str(doc_p))
        chunks = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                chunks.extend(cell.text for cell in row.cells)
        text = "\n".join(chunks)
        for m in _DOCX_NUMERIC_CITE_RE.finditer(text):
            tok = m.group(0)
            if tok not in numeric_citations:
                numeric_citations.append(tok)
        for m in _DOCX_AUTHOR_YEAR_RE.finditer(text):
            tok = m.group(1)
            if tok not in author_year_citations:
                author_year_citations.append(tok)
    else:
        raise ValueError(f"Unsupported citation audit format: {ext}")

    bib_p: Path | None = None
    if bib_path is not None:
        bib_p = _safe_child(root, bib_path)
        if not bib_p.is_file():
            raise FileNotFoundError(f"BibTeX file not found: {bib_p}")
    elif discovered_bibs:
        bib_p = discovered_bibs[0]
    else:
        candidates = sorted(doc_p.parent.glob("*.bib"))
        if candidates:
            bib_p = candidates[0]

    parsed = {
        "entries": {},
        "keys": [],
        "duplicate_keys": [],
        "malformed_entries": [],
    }
    if bib_p is not None:
        parsed = parse_bibtex(bib_p.read_text(encoding="utf-8", errors="replace"))

    bib_keys = set(parsed["keys"])
    missing_bib_keys = [k for k in cited_keys if k not in bib_keys] if ext == ".tex" else []
    uncited_bib_keys = (
        [k for k in parsed["keys"] if k not in set(cited_keys)]
        if ext == ".tex" and bib_p is not None
        else []
    )

    ok = (
        not missing_bib_keys
        and not parsed["duplicate_keys"]
        and not parsed["malformed_entries"]
    )
    summary_parts = []
    if ext == ".tex":
        summary_parts.append(f"{len(cited_keys)} cited")
    else:
        summary_parts.append(
            f"{len(numeric_citations)} numeric / {len(author_year_citations)} author-year"
        )
    summary_parts.append(f"{len(parsed['keys'])} bib entries")
    if missing_bib_keys:
        summary_parts.append(f"{len(missing_bib_keys)} missing")
    if uncited_bib_keys:
        summary_parts.append(f"{len(uncited_bib_keys)} uncited")
    if parsed["duplicate_keys"]:
        summary_parts.append(f"{len(parsed['duplicate_keys'])} duplicate")
    if parsed["malformed_entries"]:
        summary_parts.append(f"{len(parsed['malformed_entries'])} malformed")

    return {
        "ok": ok,
        "doc_path": str(doc_p),
        "bib_path": str(bib_p) if bib_p is not None else None,
        "cited_keys": cited_keys,
        "bib_keys": parsed["keys"],
        "missing_bib_keys": missing_bib_keys,
        "uncited_bib_keys": uncited_bib_keys,
        "duplicate_keys": parsed["duplicate_keys"],
        "malformed_entries": parsed["malformed_entries"],
        "numeric_citations": numeric_citations,
        "author_year_citations": author_year_citations,
        "summary": ", ".join(summary_parts),
    }
