"""Safe, bounded dynamic test runner for trusted drafts (Python, Node, MV3 extensions)."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from projects import parse_file, safe, scan

SAFE_ENV_KEYS = {
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
    "COMSPEC",
    "PATHEXT",
    "SYSTEMDRIVE",
}


def _clean_env():
    return {k: v for k, v in os.environ.items() if k.upper() in SAFE_ENV_KEYS}


def _run_proc(cmd, cwd, timeout=15, stdin_text=""):
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd,
            input=stdin_text.encode("utf8") if stdin_text else None,
            capture_output=True,
            timeout=timeout,
            env=_clean_env(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = res.stdout.decode("utf8", "replace")
        err = res.stderr.decode("utf8", "replace")
        return {
            "ok": res.returncode == 0,
            "code": res.returncode,
            "stdout": out[:3000],
            "stderr": err[:2000],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "code": -1,
            "stdout": "",
            "stderr": f"Timed out after {timeout}s",
        }
    except OSError as exc:
        return {"ok": False, "code": -1, "stdout": "", "stderr": str(exc)[:300]}


def validate_extension(root):
    """Static + contract verification for Manifest V3 Chrome extensions."""
    errors = []
    warnings = []
    checks = []
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "checks": [],
            "errors": ["manifest.json not found in draft"],
            "warnings": [],
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        return {
            "ok": False,
            "checks": [],
            "errors": [f"manifest.json invalid JSON: {exc}"],
            "warnings": [],
        }
    checks.append("manifest.json valid JSON")
    if manifest.get("manifest_version") != 3:
        errors.append(f"Expected manifest_version 3, got {manifest.get('manifest_version')!r}")
    for field in ("name", "version"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            errors.append(f"manifest.json missing required '{field}'")

    referenced = []
    sw = (manifest.get("background") or {}).get("service_worker")
    if sw:
        referenced.append(("background.service_worker", sw))
    popup = (manifest.get("action") or {}).get("default_popup")
    if popup:
        referenced.append(("action.default_popup", popup))
    for key, val in (manifest.get("icons") or {}).items():
        referenced.append((f"icons.{key}", val))
    for key, val in ((manifest.get("action") or {}).get("default_icon") or {}).items() if isinstance((manifest.get("action") or {}).get("default_icon"), dict) else []:
        referenced.append((f"action.default_icon.{key}", val))
    for idx, cs in enumerate(manifest.get("content_scripts") or []):
        for f in cs.get("js") or []:
            referenced.append((f"content_scripts[{idx}].js", f))
        for f in cs.get("css") or []:
            referenced.append((f"content_scripts[{idx}].css", f))

    for label, rel in referenced:
        if not isinstance(rel, str) or not (root / rel).is_file():
            errors.append(f"Missing referenced asset {label}: {rel!r}")
    checks.append(f"{len(referenced)} referenced asset(s) checked")

    # Syntax-check all JS/JSON files + detect common MV3 runtime pitfalls
    names, _ = scan(root, False)
    js_texts = {}
    for rel in names:
        p = root / rel
        if p.suffix.lower() in (".js", ".mjs", ".cjs", ".json"):
            status, detail = parse_file(p)
            if status == "error":
                errors.append(f"{rel}: {detail}")
        if p.suffix.lower() in (".js", ".mjs", ".cjs"):
            js_texts[rel] = p.read_text(encoding="utf8", errors="replace")

    # Pitfall checks across JS files
    for rel, code in js_texts.items():
        if "chrome.notifications.create" in code and "iconUrl" not in code:
            warnings.append(
                f"{rel}: chrome.notifications.create() appears to omit iconUrl (Chrome requires iconUrl for type:'basic' notifications; use a small data:image/png;base64 or bundled icon)"
            )
        if re.search(r"localStorage\b", code) and rel == sw:
            errors.append(f"{rel}: MV3 service workers cannot use localStorage; use chrome.storage.local")

    # Cross-file message contract check: find sendMessage({type: "..."}) vs listeners
    sent_types = set()
    handled_types = set()
    for code in js_texts.values():
        for m in re.finditer(r"""type\s*:\s*["']([^"']+)["']""", code):
            sent_types.add(m.group(1))
        for m in re.finditer(r"""(?:type\s*===?\s*|case\s+)["']([^"']+)["']""", code):
            handled_types.add(m.group(1))
    unhandled = sorted(t for t in sent_types if t not in handled_types and t not in ("basic", "image", "list", "progress", "text", "module", "click", "input", "change"))
    if unhandled:
        warnings.append("Message types sent without an obvious handler: " + ", ".join(unhandled[:6]))

    checks.append(f"{len(js_texts)} JS file(s) audited")
    return {
        "ok": not errors,
        "checks": checks,
        "errors": errors[:12],
        "warnings": warnings[:8],
    }


def run_check(root, kind, target="", stdin_text=""):
    root = Path(root).resolve()
    kind = (kind or "").strip().lower()
    if kind == "extension_validate":
        return validate_extension(root)
    if kind == "python_unittest":
        if target:
            file = safe(root, target)
            if file.suffix.lower() != ".py":
                raise ValueError("python_unittest target must be a .py file")
            cmd = [sys.executable, "-s", "-E", "-m", "unittest", "-v", target]
        else:
            cmd = [sys.executable, "-s", "-E", "-m", "unittest", "discover", "-v"]
        return _run_proc(cmd, root, timeout=15)
    if kind == "python_script":
        if not target:
            raise ValueError("Specify a relative .py path to run")
        file = safe(root, target)
        if file.suffix.lower() != ".py":
            raise ValueError("python_script target must be a .py file")
        return _run_proc([sys.executable, "-s", "-E", str(file)], root, timeout=12, stdin_text=stdin_text)
    node = shutil.which("node.exe") or shutil.which("node")
    if kind == "node_test":
        if not node:
            raise ValueError("Node is not available")
        cmd = [node, "--test"]
        if target:
            file = safe(root, target)
            cmd.append(str(file))
        return _run_proc(cmd, root, timeout=15)
    if kind == "node_script":
        if not node:
            raise ValueError("Node is not available")
        if not target:
            raise ValueError("Specify a relative .js/.mjs/.cjs path to run")
        file = safe(root, target)
        if file.suffix.lower() not in (".js", ".mjs", ".cjs"):
            raise ValueError("node_script target must be a .js, .mjs, or .cjs file")
        return _run_proc([node, str(file)], root, timeout=12, stdin_text=stdin_text)
    raise ValueError(
        "Unsupported test kind. Use python_unittest, python_script, node_test, node_script, or extension_validate."
    )


def format_result(kind, res):
    if kind == "extension_validate":
        status = "PASSED" if res.get("ok") else "FAILED"
        lines = [f"Extension MV3 audit {status} · " + ", ".join(res.get("checks") or [])]
        for e in res.get("errors") or []:
            lines.append("  ERROR: " + e)
        for w in res.get("warnings") or []:
            lines.append("  WARN: " + w)
        return "\n".join(lines)
    status = "PASSED" if res.get("ok") else f"FAILED (exit {res.get('code')})"
    parts = [f"{kind} {status}"]
    if res.get("stdout"):
        parts.append("stdout:\n" + res["stdout"].strip())
    if res.get("stderr"):
        parts.append("stderr:\n" + res["stderr"].strip())
    return "\n".join(parts)[:3500]


if __name__ == "__main__":
    try:
        req = json.loads(sys.stdin.buffer.read() or b"{}")
        kind = req.get("kind", "")
        res = run_check(
            Path.cwd(),
            kind,
            target=req.get("target", ""),
            stdin_text=req.get("stdin", ""),
        )
        res["summary"] = format_result(kind, res)
        sys.stdout.buffer.write(
            (json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
    except Exception as exc:  # noqa: BLE001
        sys.stdout.buffer.write(
            (json.dumps({"ok": False, "error": str(exc)[:300]}, ensure_ascii=False) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
        sys.exit(1)
