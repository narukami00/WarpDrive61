"""Bounded local Python execution sandbox for WarpDrive61 Chat Mode Python Lab.

Executes user-initiated Python snippets inside an isolated job directory under
``target/chat-lab/<job_id>/`` using ``sys.executable -I`` with:
- ``MPLBACKEND=Agg`` and automatic capture of open matplotlib figures on
  ``plt.show()`` and at script exit (200 DPI PNGs: ``plot_1.png``, ...).
- ``moe`` and ``moe/office_helpers`` added to ``sys.path`` so office helpers
  (``warp_pptx_anim``, ``warp_docx_review``, ``warp_xlsx``, ``warp_cite``) are
  directly importable when present.
- Strict input filename sanitization, timeout enforcement, bounded stdout/stderr
  capture, base64 inline image previews, and validated artifact downloads.
"""

from __future__ import annotations

import base64
import mimetypes
import os
import re
import secrets
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

MAX_CODE_BYTES = 200 * 1024
MAX_STDOUT_BYTES = 16 * 1024
MAX_STDERR_BYTES = 8 * 1024
MAX_INLINE_IMAGES = 4
MAX_INLINE_IMAGE_BYTES = 4 * 1024 * 1024
MAX_ATTACH_FILES = 16
MAX_ATTACH_TOTAL_BYTES = 20 * 1024 * 1024
MAX_ARTIFACTS = 32
DEFAULT_KEEP_JOBS = 40
DEFAULT_TIMEOUT_S = 20.0
MAX_TIMEOUT_S = 120.0

JOB_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\- ()]{0,119}$")

RESERVED_FILENAMES = frozenset({
    "_warp_runner.py",
    "_warp_snippet.py",
    "sitecustomize.py",
    "usercustomize.py",
})

ARTIFACT_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".csv": "text/csv; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".tex": "application/x-tex; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}

INLINE_IMAGE_EXTS = frozenset({".png", ".svg"})

_DEFAULT_MOE_DIR = Path(__file__).resolve().parent

_RUNNER_SOURCE = r'''
import os
import sys
import json
import builtins

_CFG = json.loads(os.environ.get("_WARP_LAB_CFG", "{}"))
_JOB_DIR = _CFG["job_dir"]
_SNIPPET = _CFG["snippet"]
_MOE_DIR = _CFG["moe_dir"]
_HELPERS_DIR = _CFG["helpers_dir"]
_EXTRA_SITE = _CFG.get("extra_site") or []

# Ensure clean import paths even under `python -I`
for _p in (_HELPERS_DIR, _MOE_DIR, _JOB_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
# Append user/host site-packages at the END so stdlib keeps strict precedence
for _sp in _EXTRA_SITE:
    if _sp and os.path.isdir(_sp) and _sp not in sys.path:
        sys.path.append(_sp)

os.environ.setdefault("MPLBACKEND", "Agg")

_plot_counter = 0
_saved_fig_ids = set()

def _next_plot_path():
    global _plot_counter
    while True:
        _plot_counter += 1
        candidate = os.path.join(_JOB_DIR, f"plot_{_plot_counter}.png")
        if not os.path.exists(candidate):
            return candidate

def _save_open_figures(force=False):
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    try:
        fignums = list(plt.get_fignums())
    except Exception:
        return
    for num in fignums:
        try:
            fig = plt.figure(num)
            fid = id(fig)
            if not force and fid in _saved_fig_ids:
                continue
            # Skip completely empty figures with no axes
            if not fig.axes and not fig.texts and not fig.images:
                continue
            out = _next_plot_path()
            fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
            _saved_fig_ids.add(fid)
        except Exception:
            pass

_orig_import = builtins.__import__
_patched_plt = False

def _patch_pyplot(mod):
    global _patched_plt
    if _patched_plt:
        return
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is None:
        return
    try:
        try:
            plt.switch_backend("Agg")
        except Exception:
            pass
        _orig_show = plt.show
        def _warp_show(*args, **kwargs):
            _save_open_figures(force=True)
            try:
                plt.close("all")
            except Exception:
                pass
            return None
        plt.show = _warp_show
        # Track explicit savefig calls so we don't duplicate figures that were already saved
        _orig_savefig = plt.savefig
        def _warp_savefig(*args, **kwargs):
            res = _orig_savefig(*args, **kwargs)
            try:
                _saved_fig_ids.add(id(plt.gcf()))
            except Exception:
                pass
            return res
        plt.savefig = _warp_savefig
        _patched_plt = True
    except Exception:
        pass

def _warp_import(name, globals=None, locals=None, fromlist=(), level=0):
    mod = _orig_import(name, globals, locals, fromlist, level)
    if not _patched_plt and (name == "matplotlib.pyplot" or name == "matplotlib" or "matplotlib.pyplot" in sys.modules):
        _patch_pyplot(mod)
    return mod

builtins.__import__ = _warp_import

try:
    with open(_SNIPPET, "r", encoding="utf-8") as _f:
        _src = _f.read()
    _code_obj = compile(_src, "snippet.py", "exec")
    _ns = {"__name__": "__main__", "__file__": _SNIPPET}
    exec(_code_obj, _ns)
finally:
    builtins.__import__ = _orig_import
    _save_open_figures(force=False)
'''


def _lab_root(work_root: str | os.PathLike[str] | None = None) -> Path:
    base = Path(work_root).resolve() if work_root is not None else _DEFAULT_MOE_DIR
    return base / "target" / "chat-lab"


def _sanitize_filename(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Filename must be a string")
    raw = name.strip()
    if not raw or "\x00" in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"Invalid filename: {name!r}")
    if raw in (".", "..") or raw.startswith(".") or ".." in raw:
        raise ValueError(f"Invalid filename: {name!r}")
    if raw.lower() in RESERVED_FILENAMES:
        raise ValueError(f"Reserved filename: {name!r}")
    if not SAFE_NAME_RE.match(raw):
        raise ValueError(f"Unsafe filename characters: {name!r}")
    return raw


def _truncate_utf8(data: bytes, max_bytes: int) -> tuple[str, bool]:
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False
    clipped = data[:max_bytes]
    return clipped.decode("utf-8", errors="replace"), True


def _normalize_files(files: Any) -> list[tuple[str, bytes]]:
    if not files:
        return []
    entries: list[tuple[str, bytes]] = []
    if isinstance(files, dict):
        items = [{"name": k, "content": v} for k, v in files.items()]
    elif isinstance(files, (list, tuple)):
        items = list(files)
    else:
        raise ValueError("files must be a dict or list of file objects")

    if len(items) > MAX_ATTACH_FILES:
        raise ValueError(f"Too many attached files (max {MAX_ATTACH_FILES})")

    total = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each attached file must be a dict with name and content")
        fname = _sanitize_filename(str(item.get("name", "")))
        enc = str(item.get("encoding", "utf-8")).lower()
        if "data" in item and isinstance(item["data"], (bytes, bytearray)):
            blob = bytes(item["data"])
        elif enc == "base64":
            raw_b64 = item.get("data", item.get("content", ""))
            if not isinstance(raw_b64, str):
                raise ValueError(f"Base64 content for {fname} must be a string")
            if raw_b64.startswith("data:") and "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            blob = base64.b64decode(raw_b64, validate=False)
        else:
            content = item.get("content", item.get("data", ""))
            if isinstance(content, (bytes, bytearray)):
                blob = bytes(content)
            else:
                blob = str(content).encode("utf-8")
        total += len(blob)
        if total > MAX_ATTACH_TOTAL_BYTES:
            raise ValueError("Attached files exceed total size limit (20 MB)")
        entries.append((fname, blob))
    return entries


def _mime_for_ext(ext: str, path: Path | None = None) -> str:
    low = ext.lower()
    if low in ARTIFACT_MIMES:
        return ARTIFACT_MIMES[low]
    if path is not None:
        guessed, _ = mimetypes.guess_type(str(path))
        if guessed:
            return guessed
    return "application/octet-stream"


def _natural_sort_key(name: str) -> tuple[Any, ...]:
    parts = re.split(r"(\d+)", name.lower())
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


def _clean_env(cfg_json: str, job_dir: Path) -> dict[str, str]:
    keep_keys = (
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "PATH",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LOCALAPPDATA",
        "APPDATA",
        "LANG",
        "LC_ALL",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    )
    env: dict[str, str] = {}
    for k in keep_keys:
        v = os.environ.get(k)
        if v is not None:
            env[k] = v
    tmp_dir = job_dir / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(tmp_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["_WARP_LAB_CFG"] = cfg_json
    return env


def cleanup_old_jobs(
    work_root: str | os.PathLike[str] | None = None,
    keep: int = DEFAULT_KEEP_JOBS,
) -> int:
    """Prune oldest chat-lab job directories beyond ``keep``. Returns count removed."""
    root = _lab_root(work_root)
    if not root.is_dir():
        return 0
    keep_n = max(0, int(keep))
    dirs: list[tuple[float, Path]] = []
    try:
        for child in root.iterdir():
            if child.is_dir() and JOB_ID_RE.match(child.name):
                try:
                    mtime = child.stat().st_mtime
                except OSError:
                    mtime = 0.0
                dirs.append((mtime, child))
    except OSError:
        return 0
    dirs.sort(key=lambda pair: pair[0], reverse=True)
    removed = 0
    for _, old_dir in dirs[keep_n:]:
        try:
            shutil.rmtree(old_dir)
            removed += 1
        except OSError:
            pass
    return removed


def read_artifact(
    job_id: str,
    filename: str,
    work_root: str | os.PathLike[str] | None = None,
) -> tuple[bytes, str]:
    """Read a generated artifact from ``target/chat-lab/<job_id>/<filename>``.

    Raises ``ValueError`` for invalid job ids, traversal attempts, or disallowed
    extensions, and ``FileNotFoundError`` if the artifact does not exist.
    """
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise ValueError("Invalid job_id")
    safe_name = _sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ARTIFACT_MIMES:
        raise ValueError(f"Unsupported artifact type: {ext or '(none)'}")

    root = _lab_root(work_root).resolve()
    job_dir = (root / job_id).resolve()
    if job_dir.parent != root or not job_dir.is_dir():
        raise FileNotFoundError("Job not found")

    target = (job_dir / safe_name).resolve()
    if target.parent != job_dir or not target.is_file():
        raise FileNotFoundError("Artifact not found")

    return target.read_bytes(), _mime_for_ext(ext, target)


def run_python_snippet(
    code: str,
    *,
    files: Any = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    work_root: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Execute a bounded Python snippet inside an isolated chat-lab job folder.

    Returns a JSON-serializable result dict containing ``ok``, ``jobId``,
    ``stdout``, ``stderr``, ``stdoutTruncated``, ``stderrTruncated``,
    ``exitCode``, ``timedOut``, ``elapsed``, ``images`` (up to 4 base64 data
    URLs), and ``artifacts`` (downloadable file metadata).
    """
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Python snippet must be a non-empty string")
    code_bytes = code.encode("utf-8")
    if len(code_bytes) > MAX_CODE_BYTES:
        raise ValueError(f"Python snippet exceeds {MAX_CODE_BYTES // 1024} KB limit")

    clamped_timeout = max(0.25, min(float(timeout_s), MAX_TIMEOUT_S))
    attached = _normalize_files(files)

    base_moe = Path(work_root).resolve() if work_root is not None else _DEFAULT_MOE_DIR
    root = base_moe / "target" / "chat-lab"
    root.mkdir(parents=True, exist_ok=True)

    job_id = secrets.token_hex(8)  # 16 lowercase hex chars
    job_dir = root / job_id
    job_dir.mkdir(parents=True, exist_ok=False)

    input_mtimes: dict[str, int] = {}
    for fname, blob in attached:
        dest = (job_dir / fname).resolve()
        if dest.parent != job_dir.resolve():
            raise ValueError(f"Invalid destination path for {fname}")
        dest.write_bytes(blob)
        try:
            input_mtimes[fname] = dest.stat().st_mtime_ns
        except OSError:
            input_mtimes[fname] = 0

    snippet_path = job_dir / "_warp_snippet.py"
    snippet_path.write_bytes(code_bytes)

    runner_path = job_dir / "_warp_runner.py"
    runner_path.write_text(_RUNNER_SOURCE, encoding="utf-8")

    # Prefer work_root/office_helpers if present, else fall back to moe/office_helpers
    helpers_dir = base_moe / "office_helpers"
    if not helpers_dir.is_dir():
        helpers_dir = _DEFAULT_MOE_DIR / "office_helpers"
    import_moe_dir = base_moe if (base_moe / "office_helpers").is_dir() else _DEFAULT_MOE_DIR

    import json as _json

    extra_site: list[str] = []
    try:
        user_sp = site.getusersitepackages()
        if isinstance(user_sp, str) and os.path.isdir(user_sp):
            extra_site.append(user_sp)
    except Exception:
        pass
    for sp in sys.path:
        if isinstance(sp, str) and "site-packages" in sp.lower() and os.path.isdir(sp) and sp not in extra_site:
            extra_site.append(sp)

    cfg_json = _json.dumps({
        "job_dir": str(job_dir),
        "snippet": str(snippet_path),
        "moe_dir": str(import_moe_dir),
        "helpers_dir": str(helpers_dir),
        "extra_site": extra_site,
    })

    env = _clean_env(cfg_json, job_dir)
    cmd = [sys.executable, "-I", str(runner_path)]

    start = time.perf_counter()
    timed_out = False
    raw_stdout = b""
    raw_stderr = b""
    exit_code = 0

    popen_kwargs: dict[str, Any] = {
        "cwd": str(job_dir),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            raw_stdout, raw_stderr = proc.communicate(timeout=clamped_timeout)
            exit_code = int(proc.returncode or 0)
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = 124
            try:
                proc.kill()
            except OSError:
                pass
            try:
                out_after, err_after = proc.communicate(timeout=2)
                raw_stdout = out_after or b""
                raw_stderr = err_after or b""
            except Exception:
                pass
            note = f"\n[Python Lab] Execution timed out after {clamped_timeout:.1f}s.\n".encode("utf-8")
            raw_stderr = (raw_stderr or b"") + note
    except OSError as exc:
        exit_code = 1
        raw_stderr = f"Failed to launch Python sandbox: {exc}\n".encode("utf-8")
    finally:
        elapsed = time.perf_counter() - start
        # Remove temporary runner internals so only user artifacts remain cleanly
        for internal in (runner_path, snippet_path):
            try:
                internal.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            shutil.rmtree(job_dir / "_tmp", ignore_errors=True)
        except Exception:
            pass

    stdout_text, stdout_trunc = _truncate_utf8(raw_stdout, MAX_STDOUT_BYTES)
    stderr_text, stderr_trunc = _truncate_utf8(raw_stderr, MAX_STDERR_BYTES)

    # Collect generated artifacts & inline image previews
    artifacts: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []

    candidates: list[Path] = []
    try:
        for child in job_dir.iterdir():
            if not child.is_file():
                continue
            name = child.name
            if name.startswith(".") or name.lower() in RESERVED_FILENAMES:
                continue
            if not SAFE_NAME_RE.match(name):
                continue
            ext = child.suffix.lower()
            if ext not in ARTIFACT_MIMES:
                continue
            # Skip unmodified pre-attached input files
            if name in input_mtimes:
                try:
                    if child.stat().st_mtime_ns == input_mtimes[name]:
                        continue
                except OSError:
                    continue
            candidates.append(child)
    except OSError:
        candidates = []

    candidates.sort(key=lambda p: _natural_sort_key(p.name))

    for path in candidates[:MAX_ARTIFACTS]:
        ext = path.suffix.lower()
        try:
            size = path.stat().st_size
        except OSError:
            continue
        mime = _mime_for_ext(ext, path)
        artifacts.append({
            "name": path.name,
            "size": size,
            "mime": mime,
            "jobId": job_id,
            "url": f"/control/chat_lab_file/{job_id}/{quote(path.name)}",
        })
        if ext in INLINE_IMAGE_EXTS and len(images) < MAX_INLINE_IMAGES and 0 < size <= MAX_INLINE_IMAGE_BYTES:
            try:
                blob = path.read_bytes()
                b64 = base64.b64encode(blob).decode("ascii")
                images.append({
                    "name": path.name,
                    "mime": mime,
                    "dataUrl": f"data:{mime};base64,{b64}",
                })
            except OSError:
                pass

    cleanup_old_jobs(work_root=work_root, keep=DEFAULT_KEEP_JOBS)

    return {
        "ok": exit_code == 0 and not timed_out,
        "jobId": job_id,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "stdoutTruncated": stdout_trunc,
        "stderrTruncated": stderr_trunc,
        "exitCode": exit_code,
        "timedOut": timed_out,
        "elapsed": round(elapsed, 3),
        "images": images,
        "artifacts": artifacts,
    }
