"""Modular Work Mode Extras: Golden Snapshots, Iterative Chat Research, and Steer Image Saver."""

import base64
import binascii
import io
import json
import re
import shutil
import time
import uuid
from pathlib import Path
from urllib.parse import unquote, urlsplit

import projects
import research_tools
import websearch

MAX_SNAPSHOTS = 20
MAX_SNAP_NAME = 80
MAX_SNAP_NOTE = 240
MAX_STEER_IMAGES = 2
MAX_STEER_BYTES = int(1.5 * 1024 * 1024)
MAX_DIFF_IMAGE_BYTES = 20 * 1024 * 1024
SHOT_FILE_RE = re.compile(r"^shot-[0-9]+-[a-f0-9]{6}\.png$")
DIFF_URL_RE = re.compile(
    r"^/preview/([^/]+)/\.(shot|snapshots)/([A-Za-z0-9][A-Za-z0-9._-]{0,120}\.png)$"
)
SNAP_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,40}$")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


def _golden_dir(project):
    return project.home / "golden"


def _index_path(project):
    return _golden_dir(project) / "index.json"


def _read_index(project):
    path = _index_path(project)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_index(project, items):
    _golden_dir(project).mkdir(parents=True, exist_ok=True)
    projects.atomic(
        _index_path(project),
        json.dumps(items, ensure_ascii=False, indent=2).encode("utf8"),
    )


def _new_shot_name():
    return f"shot-{int(time.time())}-{uuid.uuid4().hex[:6]}.png"


def _shot_url(project, shot_file):
    if not shot_file or not SHOT_FILE_RE.match(str(shot_file)):
        return ""
    pid = project.meta.get("id", "")
    return f"/preview/{pid}/.shot/{shot_file}" if pid else ""


def _extract_shot_file(shot):
    if not isinstance(shot, dict):
        return ""
    for key in ("file", "shotFile", "url"):
        val = str(shot.get(key) or "")
        if not val:
            continue
        name = val.rsplit("/", 1)[-1].split("?", 1)[0]
        if SHOT_FILE_RE.match(name):
            return name
    return ""


def _latest_turn_shot(project):
    """Return path to latest turn screenshot in project.shots (preferring completed turns)."""
    if not project.shots.is_dir():
        return None
    turns = project.meta.get("turns") or []
    for preferred_done in (True, False):
        for turn in reversed(turns):
            if preferred_done and turn.get("state") != "done":
                continue
            shots = turn.get("shots") or []
            for shot in reversed(shots):
                name = _extract_shot_file(shot)
                if name:
                    candidate = project.shots / name
                    if candidate.is_file():
                        return candidate
    return None


def _snapshot_quality(png_bytes):
    """Compute lightweight visual quality summary from a snapshot PNG, if possible."""
    if not png_bytes:
        return None
    try:
        import visual_review

        stats = visual_review.measure(png_bytes)
        regs = stats.get("regions") or {}
        edge_vals = [float(r.get("edgePct", 0.0)) for r in regs.values() if isinstance(r, dict)]
        edge_pct = round(sum(edge_vals) / len(edge_vals), 1) if edge_vals else 0.0
        return {
            "flatTiles": int(stats.get("flatTiles", 0)),
            "meanLuma": round(float(stats.get("meanLuma", 0.0)), 1),
            "edgePct": edge_pct,
        }
    except Exception:  # noqa: BLE001
        return None


def _resolve_project_image_url(project, url):
    """Strictly resolve a /preview/<id>/.shot|snapshots/<file>.png URL inside project."""
    raw = str(url or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise ValueError("Invalid screenshot URL.")
    path = unquote(urlsplit(raw).path)
    if ".." in path or "\x00" in path or "\\" in path:
        raise ValueError("Invalid screenshot URL path.")
    m = DIFF_URL_RE.match(path)
    if not m:
        raise ValueError("Screenshot URL must point to this project's .shot or .snapshots folder.")
    pid, bucket, filename = m.group(1), m.group(2), m.group(3)
    expected_pid = str(project.meta.get("id") or "")
    if not expected_pid or pid != expected_pid:
        raise ValueError("Screenshot URL does not belong to the selected project.")
    if ".." in filename:
        raise ValueError("Invalid screenshot filename.")
    base_dir = project.shots if bucket == "shot" else (project.home / "snapshots")
    if not base_dir.is_dir():
        raise ValueError("Screenshot directory does not exist.")
    base_resolved = base_dir.resolve(strict=True)
    target = (base_dir / filename).resolve(strict=True)
    if target.parent != base_resolved or not target.is_file():
        raise ValueError("Screenshot path escapes project directory.")
    if target.stat().st_size > MAX_DIFF_IMAGE_BYTES:
        raise ValueError("Screenshot exceeds maximum comparison size.")
    return target


def shot_diff(project, before_url, after_url):
    """Compute quantitative visual diff metrics between two project screenshots."""
    before_path = _resolve_project_image_url(project, before_url)
    after_path = _resolve_project_image_url(project, after_url)
    import visual_review

    return visual_review.diff_metrics(before_path.read_bytes(), after_path.read_bytes())


def _format_record(project, rec):
    shot_file = rec.get("shotFile") or ""
    if shot_file and (not SHOT_FILE_RE.match(shot_file) or not (project.shots / shot_file).is_file()):
        shot_file = ""
    out = {
        "id": rec["id"],
        "name": rec["name"],
        "note": rec.get("note", ""),
        "createdAt": rec.get("createdAt", 0),
        "turnCount": rec.get("turnCount", 0),
        "fileCount": rec.get("fileCount", 0),
        "shotFile": shot_file,
        "shotUrl": _shot_url(project, shot_file),
    }
    quality = rec.get("quality")
    if isinstance(quality, dict):
        out["quality"] = {
            "flatTiles": int(quality.get("flatTiles", 0)),
            "meanLuma": round(float(quality.get("meanLuma", 0.0)), 1),
            "edgePct": round(float(quality.get("edgePct", 0.0)), 1),
        }
    return out


def list_snapshots(project):
    """Return all golden snapshots for a project, sorted newest-first."""
    items = _read_index(project)
    items.sort(key=lambda x: x.get("createdAt", 0), reverse=True)
    return [_format_record(project, item) for item in items if isinstance(item, dict) and item.get("id")]


def save_snapshot(project, name, note=""):
    """Pin the current non-excluded draft files as a named Golden Snapshot."""
    clean_name = str(name or "").strip()
    if not clean_name or len(clean_name) > MAX_SNAP_NAME:
        raise ValueError(f"Snapshot name must be 1–{MAX_SNAP_NAME} characters.")
    clean_note = str(note or "").strip()[:MAX_SNAP_NOTE]

    if not project.draft.is_dir():
        raise ValueError("Project draft folder does not exist.")
    names, _ = projects.scan(project.draft, True)

    golden = _golden_dir(project)
    golden.mkdir(parents=True, exist_ok=True)
    snap_id = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
    snap_dir = golden / snap_id
    files_dir = snap_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    try:
        for rel in names:
            data = projects.read(project.draft, rel)
            if data is None:
                continue
            dest = files_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

        shot_file = ""
        quality = None
        latest_shot = _latest_turn_shot(project)
        if latest_shot is not None:
            project.shots.mkdir(parents=True, exist_ok=True)
            for _ in range(8):
                cand = _new_shot_name()
                if not (project.shots / cand).exists():
                    shot_file = cand
                    break
            if shot_file:
                shutil.copy2(latest_shot, project.shots / shot_file)
                try:
                    quality = _snapshot_quality((project.shots / shot_file).read_bytes())
                except OSError:
                    quality = None

        record = {
            "id": snap_id,
            "name": clean_name,
            "note": clean_note,
            "createdAt": round(time.time(), 3),
            "turnCount": len(project.meta.get("turns") or []),
            "fileCount": len(names),
            "shotFile": shot_file,
        }
        if quality is not None:
            record["quality"] = quality

        items = _read_index(project)
        items.insert(0, record)
        items.sort(key=lambda x: x.get("createdAt", 0), reverse=True)

        # Enforce max 20 snapshots per project, pruning oldest entries.
        kept = items[:MAX_SNAPSHOTS]
        pruned = items[MAX_SNAPSHOTS:]
        kept_shots = {it.get("shotFile") for it in kept if it.get("shotFile")}
        for old in pruned:
            old_id = str(old.get("id") or "")
            if SNAP_ID_RE.match(old_id):
                old_dir = golden / old_id
                if old_dir.parent == golden and old_dir.is_dir():
                    shutil.rmtree(old_dir, ignore_errors=True)
            old_shot = old.get("shotFile") or ""
            if old_shot and old_shot not in kept_shots and SHOT_FILE_RE.match(old_shot):
                (project.shots / old_shot).unlink(missing_ok=True)

        _write_index(project, kept)
        return _format_record(project, record)
    except Exception:
        if snap_dir.is_dir() and snap_dir.parent == golden:
            shutil.rmtree(snap_dir, ignore_errors=True)
        raise


def _remove_empty_dirs(root):
    """Remove empty subdirectories inside root without removing root itself."""
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and path != root:
            try:
                if not any(path.iterdir()):
                    path.rmdir()
            except OSError:
                pass


def restore_snapshot(project, snap_id):
    """Replace project.draft contents with the files from a saved Golden Snapshot."""
    sid = str(snap_id or "").strip()
    if not SNAP_ID_RE.match(sid):
        raise ValueError("Invalid snapshot id.")
    items = _read_index(project)
    record = next((it for it in items if it.get("id") == sid), None)
    golden = _golden_dir(project)
    files_dir = golden / sid / "files"
    if not record or not files_dir.is_dir():
        raise ValueError("Golden snapshot not found.")

    if project.draft.resolve(strict=True) != project.draft or project.draft.parent != project.home:
        raise ValueError("Invalid session draft storage.")

    snap_names, _ = projects.scan(files_dir, True)
    snap_set = set(snap_names)

    current_names, _ = projects.scan(project.draft, True)
    for rel in current_names:
        if rel not in snap_set:
            projects.safe(project.draft, rel).unlink(missing_ok=True)

    for rel in snap_names:
        data = projects.read(files_dir, rel)
        if data is not None:
            projects.atomic(projects.safe(project.draft, rel), data)

    _remove_empty_dirs(project.draft)
    project.inspect()
    project.save()

    return {
        "restored": _format_record(project, record),
        "snapshots": list_snapshots(project),
    }


def delete_snapshot(project, snap_id):
    """Delete a saved Golden Snapshot and update index.json."""
    sid = str(snap_id or "").strip()
    if not SNAP_ID_RE.match(sid):
        raise ValueError("Invalid snapshot id.")
    items = _read_index(project)
    remaining = [it for it in items if it.get("id") != sid]
    if len(remaining) == len(items):
        raise ValueError("Golden snapshot not found.")

    removed = next(it for it in items if it.get("id") == sid)
    golden = _golden_dir(project)
    snap_dir = golden / sid
    if snap_dir.parent == golden and snap_dir.is_dir():
        shutil.rmtree(snap_dir, ignore_errors=True)

    old_shot = removed.get("shotFile") or ""
    still_used = {it.get("shotFile") for it in remaining if it.get("shotFile")}
    if old_shot and old_shot not in still_used and SHOT_FILE_RE.match(old_shot):
        (project.shots / old_shot).unlink(missing_ok=True)

    _write_index(project, remaining)
    return {"deleted": sid, "snapshots": list_snapshots(project)}


def _fetch_excerpt(url, max_chars=2800):
    fetcher = getattr(websearch, "fetch_url", None) or getattr(websearch, "fetch_page", None)
    if not callable(fetcher):
        raise RuntimeError("No web fetcher available.")
    fetched = fetcher(url, max_chars=max_chars)
    if isinstance(fetched, str):
        return fetched[:max_chars].strip()
    if isinstance(fetched, dict):
        text = fetched.get("excerpt") or fetched.get("content") or fetched.get("text") or ""
        return str(text)[:max_chars].strip()
    return ""


def chat_research(query, max_results=5, fetch_top=2):
    """Run multi-source search and enrich top unique URLs with readable excerpts."""
    q = str(query or "").strip()
    if not q or len(q) > 400:
        raise ValueError("Enter a research query between 1 and 400 characters.")
    limit = max(1, min(10, int(max_results or 5)))
    top_n = max(0, min(5, int(fetch_top if fetch_top is not None else 2)))

    errors = []
    provider = "web"
    raw_results = []

    try:
        res = research_tools.research_search(q, source="all", max_results=limit)
        if isinstance(res, dict):
            provider = str(res.get("provider") or "all")
            raw_results = list(res.get("results") or [])
            for err in res.get("errors") or []:
                errors.append(str(err)[:160])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"research_search: {str(exc)[:140]}")

    if not raw_results:
        try:
            ws = websearch.search(q, max_results=limit)
            if isinstance(ws, dict):
                provider = str(ws.get("provider") or "web")
                raw_results = list(ws.get("results") or [])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"websearch: {str(exc)[:140]}")

    results = []
    seen = set()
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        results.append(
            {
                "title": str(item.get("title") or "").strip()[:180],
                "url": url,
                "snippet": str(item.get("snippet") or "").strip()[:420],
                "source": str(item.get("source") or provider),
            }
        )
        if len(results) >= limit:
            break

    fetched_count = 0
    for item in results:
        if fetched_count >= top_n:
            break
        url = item["url"]
        if not url.lower().startswith(("http://", "https://")):
            continue
        fetched_count += 1
        try:
            excerpt = _fetch_excerpt(url, max_chars=2800)
            if excerpt:
                item["excerpt"] = excerpt
        except Exception as exc:  # noqa: BLE001
            errors.append(f"fetch {url[:80]}: {str(exc)[:120]}")

    return {
        "ok": True,
        "query": q,
        "provider": provider,
        "results": results,
        "errors": errors,
    }


def _detect_image_type(data):
    if data.startswith(PNG_MAGIC):
        return "png"
    if data.startswith(JPEG_MAGIC):
        return "jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return ""


def _to_png_bytes(data, kind):
    if kind == "png":
        return data
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("JPEG/WebP steer images require Pillow; attach a PNG image instead.") from exc
    with Image.open(io.BytesIO(data)) as img:
        out = io.BytesIO()
        img.convert("RGBA" if "A" in img.getbands() else "RGB").save(out, format="PNG")
        return out.getvalue()


def _clean_label(name, index):
    raw = Path(str(name or f"steer-{index + 1}.png")).name
    cleaned = re.sub(r"[^\w.\- ]+", "", raw).strip()[:64]
    return cleaned or f"steer-{index + 1}.png"


def save_steer_images(project, images):
    """Validate and save up to 2 steering images into project.shots as shot-<ts>-<6hex>.png."""
    if not images:
        return []
    if not isinstance(images, list) or len(images) > MAX_STEER_IMAGES:
        raise ValueError(f"Attach at most {MAX_STEER_IMAGES} steering images.")

    project.shots.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, item in enumerate(images):
        if not isinstance(item, dict):
            raise ValueError("Invalid image payload.")
        b64 = str(item.get("base64") or "").strip()
        if not b64:
            raise ValueError("Image data is empty.")
        if b64.startswith("data:") and "," in b64:
            b64 = b64.split(",", 1)[1].strip()
        try:
            raw = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid base64 image data.") from exc
        if len(raw) > MAX_STEER_BYTES:
            raise ValueError("Each steering image must be 1.5 MiB or smaller.")
        kind = _detect_image_type(raw)
        if not kind:
            raise ValueError("Only PNG, JPEG, or WebP steering images are supported.")
        png_data = _to_png_bytes(raw, kind)

        filename = ""
        for _ in range(8):
            cand = _new_shot_name()
            if not (project.shots / cand).exists():
                filename = cand
                break
        if not filename:
            raise RuntimeError("Could not allocate a unique screenshot filename.")

        projects.atomic(project.shots / filename, png_data)
        saved.append(
            {
                "file": filename,
                "label": _clean_label(item.get("name"), idx),
                "mimeType": "image/png",
            }
        )
    return saved
