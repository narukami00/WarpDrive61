"""Portable SKILL.md discovery, parsing, matching, and safe asset reading for WarpDrive61.

Zero external dependencies (pure Python stdlib). Supports standard YAML frontmatter
including single-line values, quoted strings, folded (`>` / `>-`) and literal (`|` / `|-`)
multiline scalars, and inline or block lists.

Priority order (highest wins on slug collision):
  1. Project-local: `<project_draft>/skills/<slug>/SKILL.md`
                    `<project_draft>/.agents/skills/<slug>/SKILL.md`
  2. Custom (user-writable): `<custom_root>/<slug>/SKILL.md` (default `moe/target/workbench/skills`)
  3. External (read-only): `~/.gemini/config/skills/<slug>/SKILL.md`
                           `~/.agents/skills/<slug>/SKILL.md`
  4. Built-in (read-only): `moe/skills/<slug>/SKILL.md`
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
BUILTIN_ROOT = HERE / "skills"
DEFAULT_CUSTOM_ROOT = HERE / "target" / "workbench" / "skills"
EXTERNAL_ROOTS: tuple[Path, ...] = (
    Path.home() / ".gemini" / "config" / "skills",
    Path.home() / ".agents" / "skills",
    Path.home() / ".codex" / "skills",
    Path.home() / ".claude" / "skills",
)

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,48}$")
ALLOWED_ASSET_ROOTS = ("references", "scripts", "templates", "assets")
IGNORED_FILENAMES = {".ds_store", "thumbs.db"}
IGNORED_SUFFIXES = {".pyc", ".pyo", ".pyd"}
BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tiff", ".tif",
    ".pdf", ".zip", ".gz", ".tar", ".7z", ".rar", ".whl",
    ".pptx", ".ppt", ".docx", ".doc", ".xlsx", ".xls",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a",
    ".mp4", ".webm", ".mov", ".avi", ".mkv",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".cubin", ".pt", ".pth", ".safetensors",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
}

_FRONTMATTER_KEY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):(.*)$")
_EXPLICIT_SLASH_RE = re.compile(r"(?:^|(?<=[\s(\[\"'`]))/([a-zA-Z0-9][a-zA-Z0-9_-]{0,48})(?=$|[\s.,;:!?)\]'\"`])")


# ---------------------------------------------------------------------------
# YAML frontmatter parser (pure stdlib)
# ---------------------------------------------------------------------------

def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        inner = value[1:-1]
        return (
            inner.replace(r"\\", "\x00")
            .replace(r'\"', '"')
            .replace(r"\n", "\n")
            .replace(r"\t", "\t")
            .replace(r"\r", "\r")
            .replace("\x00", "\\")
        )
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    return value


def _strip_inline_comment(value: str) -> str:
    """Strip unquoted ` # comment` from a scalar YAML value."""
    in_single = False
    in_double = False
    escaped = False
    for i, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if i == 0 or value[i - 1].isspace():
                return value[:i].rstrip()
    return value


def _parse_inline_list(value: str) -> list[str]:
    """Parse a simple YAML flow sequence like `[a, "b, c", 'd']`."""
    inner = value.strip()[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            item = _unquote("".join(buf).strip())
            if item:
                items.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = _unquote("".join(buf).strip())
    if tail:
        items.append(tail)
    return items


def _fold_lines(lines: list[str]) -> str:
    """Fold YAML `>` block scalar lines into paragraphs."""
    paragraphs: list[str] = []
    current: list[str] = []
    for line in lines:
        if line == "":
            if current:
                paragraphs.append(" ".join(current))
                current = []
            else:
                paragraphs.append("")
        else:
            current.append(line.strip())
    if current:
        paragraphs.append(" ".join(current))
    return "\n".join(paragraphs)


def _consume_block_scalar(lines: list[str], start_idx: int, header: str) -> tuple[str, int]:
    """Parse a YAML `>`, `>-`, `>+`, `|`, `|-`, `|+` block scalar."""
    folded = header.startswith(">")
    chomp = ""
    if "-" in header:
        chomp = "strip"
    elif "+" in header:
        chomp = "keep"
    else:
        chomp = "clip"

    # Optional explicit indentation indicator (e.g. `>2` or `|-2`).
    explicit_indent: int | None = None
    for ch in header[1:]:
        if ch.isdigit():
            explicit_indent = int(ch)
            break

    block: list[str] = []
    base_indent: int | None = explicit_indent
    i = start_idx
    while i < len(lines):
        raw_line = lines[i]
        if raw_line.strip() == "":
            block.append("")
            i += 1
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if base_indent is None:
            if indent == 0:
                break
            base_indent = indent
        if indent < base_indent:
            break
        block.append(raw_line[base_indent:])
        i += 1

    # Handle trailing blank lines according to chomping indicator.
    trailing_blanks = 0
    while block and block[-1] == "":
        block.pop()
        trailing_blanks += 1

    if not block:
        return ("", i)

    if folded:
        text = _fold_lines(block)
    else:
        text = "\n".join(block)

    if chomp == "keep":
        text += "\n" * (trailing_blanks + 1)
    elif chomp == "clip":
        text += "\n"
    # strip: no trailing newline

    return (text.rstrip() if chomp == "strip" else text, i)


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Parse YAML frontmatter and return `(meta_dict, markdown_body)`.

    If no valid frontmatter block is present, returns `({}, normalized_raw)`.
    """
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return ({}, text)

    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() in ("---", "..."):
            end_idx = i
            break
    if end_idx is None:
        return ({}, text)

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    meta: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        match = _FRONTMATTER_KEY_RE.match(line)
        if not match:
            i += 1
            continue
        key = match.group(1).strip()
        rest = _strip_inline_comment(match.group(2)).strip()

        # Block scalar: >, >-, >+, |, |-, |+
        if re.fullmatch(r"[>|][+-]?\d?", rest):
            value, next_i = _consume_block_scalar(fm_lines, i + 1, rest)
            meta[key] = value
            i = next_i
            continue

        # Inline flow list: [a, b, c]
        if rest.startswith("[") and rest.endswith("]"):
            meta[key] = _parse_inline_list(rest)
            i += 1
            continue

        # Empty value -> maybe a block list on following indented lines
        if rest == "":
            items: list[str] = []
            j = i + 1
            while j < len(fm_lines):
                nxt = fm_lines[j]
                nxt_stripped = nxt.strip()
                if not nxt_stripped or nxt_stripped.startswith("#"):
                    j += 1
                    continue
                if nxt_stripped.startswith("- ") or nxt_stripped == "-":
                    item_val = nxt_stripped[1:].strip()
                    items.append(_unquote(_strip_inline_comment(item_val).strip()))
                    j += 1
                    continue
                # Stop if next key at indent 0 or non-list line
                if not nxt.startswith(" ") and not nxt.startswith("\t"):
                    break
                if _FRONTMATTER_KEY_RE.match(nxt_stripped):
                    break
                j += 1
            if items:
                meta[key] = [x for x in items if x != ""]
                i = j
            else:
                meta[key] = ""
                i += 1
            continue

        # Inline scalar
        low = rest.lower()
        if low == "true":
            meta[key] = True
        elif low == "false":
            meta[key] = False
        elif low in ("null", "~"):
            meta[key] = None
        else:
            meta[key] = _unquote(rest)
        i += 1

    return (meta, body)


def _as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [s.strip() for s in value.split(",") if s.strip()]
    return []


def _yaml_quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").strip()
    return f'"{escaped}"'


# ---------------------------------------------------------------------------
# Discovery & filesystem helpers
# ---------------------------------------------------------------------------

def _resolve_custom_root(custom_root: str | Path | None) -> Path:
    if custom_root is None:
        return DEFAULT_CUSTOM_ROOT
    return Path(custom_root)


def _iter_discovery_roots(
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    include_external: bool = True,
) -> list[tuple[str, Path, bool]]:
    """Return ordered `(source, root_path, editable)` tuples (highest priority first)."""
    roots: list[tuple[str, Path, bool]] = []
    if project_draft:
        draft = Path(project_draft)
        roots.append(("project", draft / "skills", False))
        roots.append(("project", draft / ".agents" / "skills", False))
    roots.append(("custom", _resolve_custom_root(custom_root), True))
    if include_external:
        for ext in EXTERNAL_ROOTS:
            roots.append(("external", ext, False))
    roots.append(("builtin", BUILTIN_ROOT, False))
    return roots


def _is_within(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except Exception:
        return False


def _collect_assets(skill_dir: Path) -> list[str]:
    """Enumerate relative POSIX paths of text/script assets under allowed asset folders."""
    assets: list[str] = []
    resolved_dir = skill_dir.resolve()
    for folder in ALLOWED_ASSET_ROOTS:
        sub = skill_dir / folder
        if not sub.is_dir() or sub.is_symlink():
            continue
        for root, dirs, files in os.walk(sub):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
            for fname in sorted(files):
                if fname.lower() in IGNORED_FILENAMES:
                    continue
                fpath = Path(root) / fname
                if fpath.suffix.lower() in IGNORED_SUFFIXES:
                    continue
                if fpath.is_symlink():
                    continue
                try:
                    rel = fpath.resolve().relative_to(resolved_dir).as_posix()
                except Exception:
                    continue
                assets.append(rel)
    return sorted(assets)


def _load_skill_entry(
    skill_dir: Path,
    slug: str,
    source: str,
    editable: bool,
    include_body: bool = False,
) -> dict[str, Any] | None:
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file() or skill_md.is_symlink():
        return None
    try:
        raw = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    meta, body = parse_frontmatter(raw)
    name = str(meta.get("name") or slug).strip() or slug
    raw_desc = str(meta.get("description") or "").strip()
    # Collapse excess whitespace for concise summary while preserving meaning.
    description = re.sub(r"\s+", " ", raw_desc).strip()
    tags = _as_str_list(meta.get("tags"))
    triggers = _as_str_list(meta.get("triggers"))
    domains = _as_str_list(meta.get("domains"))
    assets = _collect_assets(skill_dir)
    resolved_dir = skill_dir.resolve()

    entry: dict[str, Any] = {
        "slug": slug,
        "name": name,
        "description": description,
        "source": source,
        "editable": bool(editable),
        "dir": str(resolved_dir),
        "hasScripts": any(a.startswith("scripts/") for a in assets),
        "hasReferences": any(a.startswith("references/") for a in assets),
        "assets": assets,
        "tags": tags,
        "triggers": triggers,
    }
    if domains:
        entry["domains"] = domains
    if include_body:
        entry["body"] = body
        entry["raw"] = raw
        entry["scripts"] = [
            {"rel": a, "abs": str((resolved_dir / a).resolve())}
            for a in assets
            if a.startswith("scripts/")
        ]
        entry["references"] = [
            {"rel": a, "abs": str((resolved_dir / a).resolve())}
            for a in assets
            if a.startswith("references/")
        ]
        entry["templates"] = [
            {"rel": a, "abs": str((resolved_dir / a).resolve())}
            for a in assets
            if a.startswith("templates/")
        ]
    return entry


def _discover_raw(
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    include_external: bool = True,
) -> dict[str, tuple[str, Path, bool]]:
    """Map slug -> `(source, skill_dir, editable)` using priority order."""
    found: dict[str, tuple[str, Path, bool]] = {}
    for source, root, editable in _iter_discovery_roots(
        project_draft=project_draft,
        custom_root=custom_root,
        include_external=include_external,
    ):
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child.is_symlink():
                continue
            slug = child.name.lower()
            if not SLUG_RE.match(slug):
                continue
            if slug in found:
                continue
            if not _is_within(child, root):
                continue
            skill_md = child / "SKILL.md"
            if skill_md.is_file() and not skill_md.is_symlink():
                found[slug] = (source, child, editable)
    return found


def list_skills(
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    """Return sorted list of discovered skill summaries across all roots."""
    discovered = _discover_raw(
        project_draft=project_draft,
        custom_root=custom_root,
        include_external=include_external,
    )
    items: list[dict[str, Any]] = []
    for slug in sorted(discovered.keys()):
        source, skill_dir, editable = discovered[slug]
        entry = _load_skill_entry(skill_dir, slug, source, editable, include_body=False)
        if entry is not None:
            items.append(entry)
    return items


def get_skill(
    slug: str,
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    include_external: bool = True,
) -> dict[str, Any] | None:
    """Return full skill dict (with `body`, `raw`, `scripts`, `references`) or None."""
    norm = (slug or "").strip().lower()
    if not SLUG_RE.match(norm):
        return None
    discovered = _discover_raw(
        project_draft=project_draft,
        custom_root=custom_root,
        include_external=include_external,
    )
    hit = discovered.get(norm)
    if hit is None:
        return None
    source, skill_dir, editable = hit
    return _load_skill_entry(skill_dir, norm, source, editable, include_body=True)


# ---------------------------------------------------------------------------
# Safe asset reading
# ---------------------------------------------------------------------------

def _is_binary_bytes(sample: bytes) -> bool:
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Tolerate slightly broken UTF-8 at chunk boundary only if mostly printable.
        return True


def read_skill_asset(
    slug: str,
    rel_path: str = "SKILL.md",
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    max_chars: int = 9000,
    include_external: bool = True,
) -> dict[str, Any]:
    """Safely read `SKILL.md` or a sibling text file inside `references/`, `scripts/`, or `templates/`.

    Blocks path traversal (`..`), absolute paths, symlinks escaping the skill directory,
    disallowed subdirectories, and binary files.
    """
    norm_slug = (slug or "").strip().lower()
    if not SLUG_RE.match(norm_slug):
        raise ValueError(f"Invalid skill slug: {slug!r}")

    discovered = _discover_raw(
        project_draft=project_draft,
        custom_root=custom_root,
        include_external=include_external,
    )
    hit = discovered.get(norm_slug)
    if hit is None:
        raise FileNotFoundError(f"Skill not found: {norm_slug}")
    _, skill_dir, _ = hit
    resolved_dir = skill_dir.resolve()

    raw_rel = (rel_path or "SKILL.md").strip().replace("\\", "/")
    if not raw_rel or raw_rel.startswith("/") or re.match(r"^[A-Za-z]:", raw_rel):
        raise ValueError(f"Invalid relative asset path: {rel_path!r}")
    parts = [p for p in raw_rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Path traversal blocked: {rel_path!r}")

    # Only allow SKILL.md at root or files inside ALLOWED_ASSET_ROOTS.
    if len(parts) == 1:
        if parts[0].lower() != "skill.md":
            raise ValueError(f"Asset not permitted at skill root: {rel_path!r}")
        canonical_rel = "SKILL.md"
    else:
        if parts[0] not in ALLOWED_ASSET_ROOTS:
            raise ValueError(f"Asset directory not permitted: {parts[0]!r}")
        canonical_rel = "/".join(parts)

    candidate = skill_dir / canonical_rel
    # Block symlinks along the path from skill_dir to candidate.
    walk = skill_dir
    for part in parts:
        walk = walk / part
        if walk.is_symlink():
            raise ValueError(f"Symlink asset blocked: {rel_path!r}")

    resolved_target = candidate.resolve()
    if not _is_within(resolved_target, resolved_dir):
        raise ValueError(f"Path escapes skill directory: {rel_path!r}")
    if not resolved_target.is_file():
        raise FileNotFoundError(f"Skill asset not found: {norm_slug}/{canonical_rel}")

    if resolved_target.suffix.lower() in BINARY_EXTENSIONS:
        raise ValueError(f"Binary asset refused: {canonical_rel}")

    raw_bytes = resolved_target.read_bytes()
    if _is_binary_bytes(raw_bytes[:4096]):
        raise ValueError(f"Binary asset refused: {canonical_rel}")

    text = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
    total_chars = len(text)
    limit = max(200, int(max_chars))
    truncated = total_chars > limit
    if truncated:
        text = text[:limit] + f"\n\n[... truncated at {limit} of {total_chars} chars ...]"

    return {
        "slug": norm_slug,
        "rel": canonical_rel,
        "path": str(resolved_target),
        "content": text,
        "truncated": truncated,
        "totalChars": total_chars,
    }


# ---------------------------------------------------------------------------
# Explicit `/slug` extraction & smart auto-matching
# ---------------------------------------------------------------------------

def _skill_domain_keys(skill: dict[str, Any]) -> set[str]:
    """Identify coarse domain bucket(s) for conflict avoidance."""
    slug = str(skill.get("slug", "")).lower()
    tags = {str(t).lower() for t in (skill.get("tags") or [])}
    domains = {str(d).lower() for d in (skill.get("domains") or [])}
    text = f"{slug} {skill.get('name', '').lower()}"
    keys: set[str] = set(domains)
    if "slides" in slug or "deck" in slug or "pptx" in tags or "slides" in tags or "presentation" in text:
        keys.add("slides")
    if "latex" in slug or "beamer" in slug or "tex" in tags or "latex" in tags:
        keys.add("latex")
    if "docx" in slug or "lab-report" in slug or "word" in tags or "docx" in tags:
        keys.add("docx")
    if "review-doc" in slug or "redline" in tags or "review" in domains:
        keys.add("review-doc")
    if "cite" in slug or "bib" in slug or "citation" in tags or "bibtex" in tags:
        keys.add("cite")
    if "plot" in slug or "chart" in slug or "matplotlib" in tags or "xlsx" in tags:
        keys.add("plot")
    if "diagram" in slug or "drawio" in slug or "mermaid" in slug or "tikz" in tags:
        keys.add("diagram")
    if "paintover" in slug or "paintover" in tags or "paintover" in domains:
        keys.add("paintover")
    return keys


def extract_explicit_skills(
    prompt: str,
    available_skills: Iterable[dict[str, Any]],
) -> tuple[list[str], str]:
    """Extract explicit `/slug` mentions from `prompt` matching `available_skills`.

    Ignores URLs (`https://...`), filesystem paths (`/usr/bin`), and unknown tokens.
    Returns `(matched_slugs, cleaned_prompt)`.
    """
    text = prompt or ""
    known = {str(s["slug"]).lower() for s in available_skills if s.get("slug")}
    if not known or "/" not in text:
        return ([], text.strip())

    matched: list[str] = []
    seen: set[str] = set()

    def _replace(m: re.Match[str]) -> str:
        token = m.group(1).lower()
        end = m.end()
        # Ignore if immediately followed by `/` (e.g. `/usr/bin` or `foo/bar/baz`)
        if end < len(text) and text[end] == "/":
            return m.group(0)
        if token in known:
            if token not in seen:
                seen.add(token)
                matched.append(token)
            return ""
        return m.group(0)

    cleaned = _EXPLICIT_SLASH_RE.sub(_replace, text)
    if matched:
        # Collapse extra spaces left by stripping `/slug`, keeping intentional newlines.
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r" *\n *", "\n", cleaned).strip()
    else:
        cleaned = text.strip()

    return (matched, cleaned)


_AUTO_RULES: tuple[tuple[str, re.Pattern[str], set[str]], ...] = (
    (
        "review-doc",
        re.compile(r"\b(track(?:ed)?\s+changes?|redline|margin\s+comments?|review\s+(?:this|my|the)\s+(?:doc|docx|word|draft|paper|report)|advisor\s+(?:review|feedback))\b", re.I),
        set(),
    ),
    (
        "slides",
        re.compile(r"\b(powerpoint|pptx|slide\s*deck|slides|presentation|pitch\s*deck|defense\s+deck|keynote)\b", re.I),
        {".pptx", ".ppt"},
    ),
    (
        "latex",
        re.compile(r"\b(latex|beamer|pdflatex|xelatex|lualatex|miktex|overleaf|booktabs|ieee(?:tran)?\s+(?:paper|format|template)|\.tex\b)\b", re.I),
        {".tex", ".sty", ".cls"},
    ),
    (
        "docx",
        re.compile(r"\b(docx|word\s+doc(?:ument)?|python-docx|lab\s+report|\.docx\b)\b", re.I),
        {".docx", ".doc"},
    ),
    (
        "cite",
        re.compile(r"\b(bibtex|biblatex|citations?|doi\b|references\.bib|openalex|crossref|cite\s+(?:papers?|sources?|properly)|audit\s+citations?)\b", re.I),
        {".bib"},
    ),
    (
        "plot",
        re.compile(r"\b(matplotlib|seaborn|plot(?:ting|s)?|chart(?:s)?|histogram|scatter|bar\s+chart|box\s*plot|error\s+bars?|p-?value|t-?test|anova|scipy|pandas|xlsx|excel|spreadsheet|workbook|formulas?)\b", re.I),
        {".xlsx", ".xls", ".csv"},
    ),
    (
        "rra-paintover",
        re.compile(r"\b(paintover|paint\s*over|redraw\s+(?:local|the|this)|repaint|sprite\s+(?:edit|fix|patch|cuff|arm|sleeve|bracer|clothing|anatomy)|2d\s+illustration\s+(?:edit|fix|patch)|match\s+shading\s+and\s+ink)\b", re.I),
        set(),
    ),
    (
        "diagram",
        re.compile(r"\b(tikz|pgfplots|mermaid|graphviz|dot\s+diagram|drawio|draw\.io|architecture\s+diagram|flowchart|sequence\s+diagram|er\s+diagram|system\s+diagram)\b", re.I),
        {".drawio", ".dot", ".mmd"},
    ),
)


def auto_match_skills(
    prompt: str,
    files: Iterable[str | Path] | None,
    available_skills: Iterable[dict[str, Any]],
    pinned_slugs: Iterable[str] = (),
    explicit_slugs: Iterable[str] = (),
    max_skills: int = 2,
) -> list[str]:
    """Select up to `max_skills` skills combining pinned skills and smart auto-detection.

    Respects `explicit_slugs` and `pinned_slugs`, and avoids adding a generic built-in
    skill (e.g. `slides`) when a specialized skill covering the same domain (e.g. `rrra-slides`)
    is already selected.
    """
    by_slug: dict[str, dict[str, Any]] = {
        str(s["slug"]).lower(): s for s in available_skills if s.get("slug")
    }
    if not by_slug:
        return []

    selected: list[str] = []
    covered_domains: set[str] = set()

    def _add(slug: str) -> None:
        if len(selected) >= max_skills:
            return
        if slug not in by_slug or slug in selected:
            return
        selected.append(slug)
        covered_domains.update(_skill_domain_keys(by_slug[slug]))

    # Track domains already covered by explicit /slug invocations so we don't duplicate them.
    explicit_list = [str(s).strip().lower() for s in (explicit_slugs or ()) if str(s).strip()]
    for slug in explicit_list:
        if slug in by_slug:
            covered_domains.update(_skill_domain_keys(by_slug[slug]))

    # 1. Pinned project skills first (skip if domain already covered by an explicit skill).
    for slug in pinned_slugs or ():
        norm = str(slug).strip().lower()
        if not norm or norm in explicit_list:
            continue
        if norm in by_slug:
            if _skill_domain_keys(by_slug[norm]) & covered_domains:
                continue
            _add(norm)

    if len(selected) >= max_skills:
        return selected

    # 2. Score auto-match rules against prompt & attached filenames.
    prompt_text = prompt or ""
    exts = {Path(str(f)).suffix.lower() for f in (files or ()) if str(f).strip()}
    scored: list[tuple[int, int, str]] = []
    for order, (rule_slug, pattern, rule_exts) in enumerate(_AUTO_RULES):
        if rule_slug not in by_slug or rule_slug in explicit_list or rule_slug in selected:
            continue
        if rule_slug in covered_domains:
            continue
        score = 0
        if exts & rule_exts:
            score += 3
        if pattern.search(prompt_text):
            score += 2
        if score > 0:
            scored.append((-score, order, rule_slug))

    scored.sort()
    for _, _, rule_slug in scored:
        if len(selected) >= max_skills:
            break
        if rule_slug in covered_domains:
            continue
        _add(rule_slug)

    return selected


# ---------------------------------------------------------------------------
# Per-turn prompt injection builder (KV-cache safe: user turn only)
# ---------------------------------------------------------------------------

def build_skill_injection(
    slugs: Iterable[str],
    project_draft: str | Path | None = None,
    custom_root: str | Path | None = None,
    style_ref: str | None = None,
    max_chars: int = 7000,
    include_external: bool = True,
) -> str:
    """Format a compact Markdown skill playbook block for per-turn user-message injection."""
    unique_slugs: list[str] = []
    for s in slugs or ():
        norm = str(s).strip().lower()
        if norm and norm not in unique_slugs:
            unique_slugs.append(norm)
    if not unique_slugs:
        return ""

    loaded: list[dict[str, Any]] = []
    for slug in unique_slugs:
        skill = get_skill(
            slug,
            project_draft=project_draft,
            custom_root=custom_root,
            include_external=include_external,
        )
        if skill is not None:
            loaded.append(skill)

    if not loaded:
        return ""

    budget = max(800, int(max_chars))
    per_skill_budget = max(600, (budget - 260) // len(loaded))

    sections: list[str] = [
        "## Active Skills (Per-Turn Playbook)",
        "Follow these skill instructions for this turn. Use `read_skill` to inspect any listed reference/script before invoking it.",
    ]
    if style_ref:
        sections.append(f"- **Style reference:** {style_ref.strip()}")

    for skill in loaded:
        header = f"### Skill: `/{skill['slug']}` — {skill['name']} ({skill['source']})"
        lines = [header]
        if skill.get("dir"):
            lines.append(f"Directory: `{skill['dir']}`")
        scripts = skill.get("scripts") or []
        if scripts:
            lines.append("Scripts:")
            for s in scripts[:12]:
                lines.append(f"- `{s['rel']}` → `python \"{s['abs']}\"`")
        refs = skill.get("references") or []
        if refs:
            lines.append("References:")
            for r in refs[:12]:
                lines.append(f"- `{r['rel']}` → `{r['abs']}`")
        templates = skill.get("templates") or []
        if templates:
            lines.append("Templates:")
            for t in templates[:12]:
                lines.append(f"- `{t['rel']}` → `{t['abs']}`")

        meta_block = "\n".join(lines)
        body = (skill.get("body") or "").strip()
        remaining = max(200, per_skill_budget - len(meta_block) - 4)
        if len(body) > remaining:
            body = body[:remaining].rstrip() + f"\n\n[... truncated; call read_skill(slug=\"{skill['slug']}\", asset=\"SKILL.md\") for full instructions ...]"
        sections.append(f"{meta_block}\n\n{body}" if body else meta_block)

    result = "\n\n".join(sections).strip()
    if len(result) > budget:
        result = result[: budget - 48].rstrip() + "\n\n[... skill injection truncated ...]"
    return result


# ---------------------------------------------------------------------------
# Custom skill CRUD (strictly scoped to custom_root)
# ---------------------------------------------------------------------------

def _render_skill_md(
    name: str,
    description: str,
    body: str,
    tags: list[str] | None = None,
    triggers: list[str] | None = None,
) -> str:
    fm_lines = [
        "---",
        f"name: {_yaml_quote(name)}",
        f"description: {_yaml_quote(description)}",
    ]
    if tags:
        fm_lines.append("tags: [" + ", ".join(_yaml_quote(t) for t in tags if t.strip()) + "]")
    if triggers:
        fm_lines.append("triggers: [" + ", ".join(_yaml_quote(t) for t in triggers if t.strip()) + "]")
    fm_lines.append("---")
    fm_lines.append("")
    fm_lines.append((body or "").strip())
    fm_lines.append("")
    return "\n".join(fm_lines)


def save_custom_skill(
    slug: str,
    name: str,
    description: str,
    body: str,
    custom_root: str | Path | None = None,
    tags: list[str] | None = None,
    triggers: list[str] | None = None,
) -> dict[str, Any]:
    """Create or update a user-writable custom skill inside `custom_root` (atomic write)."""
    norm_slug = (slug or "").strip().lower()
    if not SLUG_RE.match(norm_slug):
        raise ValueError(
            f"Invalid slug {slug!r}: must match {SLUG_RE.pattern}"
        )
    clean_name = (name or norm_slug).strip()
    clean_desc = re.sub(r"\s+", " ", (description or "").strip())

    root = _resolve_custom_root(custom_root)
    skill_dir = root / norm_slug
    skill_dir.mkdir(parents=True, exist_ok=True)
    if not _is_within(skill_dir, root):
        raise ValueError("Skill directory escapes custom root")

    target = skill_dir / "SKILL.md"
    content = _render_skill_md(clean_name, clean_desc, body, tags=tags, triggers=triggers)

    fd, tmp_path = tempfile.mkstemp(prefix=".skill_", suffix=".tmp", dir=str(skill_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    entry = _load_skill_entry(skill_dir, norm_slug, "custom", True, include_body=True)
    if entry is None:
        raise RuntimeError(f"Failed to reload saved custom skill: {norm_slug}")
    return entry


def delete_custom_skill(
    slug: str,
    custom_root: str | Path | None = None,
) -> bool:
    """Delete a custom skill directory strictly inside `custom_root`. Returns True if deleted."""
    norm_slug = (slug or "").strip().lower()
    if not SLUG_RE.match(norm_slug):
        raise ValueError(
            f"Invalid slug {slug!r}: must match {SLUG_RE.pattern}"
        )
    root = _resolve_custom_root(custom_root)
    if not root.is_dir():
        return False
    skill_dir = root / norm_slug
    if not skill_dir.exists() and not skill_dir.is_symlink():
        return False
    if skill_dir.is_symlink() or not _is_within(skill_dir, root):
        raise ValueError("Refusing to delete path outside custom root")
    shutil.rmtree(skill_dir)
    return True


# ---------------------------------------------------------------------------
# CLI mode for warp-pi.mjs `read_skill` tool
# ---------------------------------------------------------------------------

def _cli_read() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw or "{}")
        if not isinstance(payload, dict):
            raise ValueError("JSON object expected on stdin")
        slug = payload.get("slug", "")
        asset = payload.get("asset") or "SKILL.md"
        project_draft = payload.get("project_draft") or None
        custom_root = payload.get("custom_root") or None
        max_chars = int(payload.get("max_chars") or 9000)
        result = read_skill_asset(
            slug=slug,
            rel_path=asset,
            project_draft=project_draft,
            custom_root=custom_root,
            max_chars=max_chars,
        )
        print(json.dumps({"ok": True, **result}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--read" in args:
        return _cli_read()
    if "--list" in args:
        print(json.dumps(list_skills(), ensure_ascii=False, indent=2))
        return 0
    print(
        "Usage: python -P skills_engine.py --read < request.json | --list",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
