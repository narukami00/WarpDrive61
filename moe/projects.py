"""File snapshots for the local Work panel. Only the review step touches originals."""

import difflib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = ROOT / "target/workbench"
FILE_LIMIT = 512 * 1024
SKIP = {
    "node_modules",
    "venv",
    "__pycache__",
    "dist",
    "target",
    "build",
    "coverage",
    "vendor",
    "env",
    "out",
    "__snapshots__",
}
TYPES = {
    "py",
    "pyi",
    "js",
    "jsx",
    "mjs",
    "cjs",
    "ts",
    "tsx",
    "html",
    "css",
    "scss",
    "vue",
    "svelte",
    "json",
    "jsonc",
    "toml",
    "xml",
    "svg",
    "rs",
    "go",
    "java",
    "kt",
    "c",
    "cpp",
    "cc",
    "h",
    "hpp",
    "cu",
    "cs",
    "swift",
    "rb",
    "php",
    "lua",
    "sql",
    "sh",
    "ps1",
    "bat",
    "cmd",
    "yaml",
    "yml",
    "txt",
    "md",
    "rst",
    "ini",
    "cfg",
    "conf",
    "csv",
    "tsv",
    "lock",
    "dart",
    "zig",
    "gd",
    "glsl",
    "wgsl",
    "tex",
    "graphql",
}
NAMES = {"license", "makefile", "dockerfile", "readme", "cmakelists.txt", "cargo.lock"}
DENY = re.compile(
    r"(^\.|[. ]$|[:\\/\x00-\x1f]|^(?:nul|con|prn|aux|com[1-9]|lpt[1-9])(?:\.|$)|(?:secret|credentials?|api[_-]?key|password|id_rsa|private[_-]?key))",
    re.IGNORECASE,
)


def textfile(name):
    return name.lower() in NAMES or Path(name).suffix.lower()[1:] in TYPES


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def safe(root, rel):
    if not isinstance(rel, str) or len(rel) > 500 or not rel:
        raise ValueError("Invalid relative filename")
    bits = rel.split("/")
    if not textfile(bits[-1]) or any(
        not x or DENY.search(x) or x.lower() in SKIP for x in bits
    ):
        raise ValueError("Unsupported or protected path")
    if root.resolve(strict=True) != root or linked(root.lstat()):
        raise ValueError("Folder moved or linked")
    p = root
    for i, name in enumerate(bits):
        p = p / name
        if p == HOME:
            raise ValueError("Private Work data is excluded")
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        if linked(info) or (i < len(bits) - 1 and not stat.S_ISDIR(info.st_mode)):
            raise ValueError("Linked or invalid parent")
        if i == len(bits) - 1 and (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > FILE_LIMIT
        ):
            raise ValueError("Not a small, unlinked file")
    return p


def read(root, rel):
    file = safe(root, rel)
    try:
        data = file.read_bytes()
    except FileNotFoundError:
        return None
    if len(data) > FILE_LIMIT or b"\x00" in data:
        raise ValueError("Unsupported file")
    data.decode("utf8")
    return data


def scan(folder, strict=False):
    names = []
    total = omitted = 0

    def visit(path, prefix=""):
        nonlocal total, omitted
        for item in path.iterdir():
            key = prefix + item.name
            try:
                info = item.lstat()
                if (
                    item == HOME
                    or linked(info)
                    or item.name.lower() in SKIP
                    or DENY.search(item.name)
                ):
                    raise ValueError("Hidden, linked or excluded path")
                if stat.S_ISDIR(info.st_mode):
                    if len(key) > 450:
                        raise ValueError("Folder too deep")
                else:
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or not textfile(item.name)
                        or info.st_size > FILE_LIMIT
                    ):
                        raise ValueError(
                            "Only supported unlinked text files up to 512 KiB are allowed"
                        )
                    data = read(folder, key)
                    if data is None:
                        raise ValueError("File moved")
            except (OSError, ValueError):
                if strict:
                    raise
                omitted += 1
                continue
            if stat.S_ISDIR(info.st_mode):
                visit(item, key + "/")
            else:
                total += len(data)
                names.append(key)
                if len(names) > 3000 or total > 64 * 1024**2:
                    raise ValueError(
                        "Select a smaller folder (3,000 files or 64 MiB maximum)."
                    )

    visit(folder)
    return sorted(names), omitted


def atomic(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    if data is None:
        file.unlink()
        return
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        if file.exists():
            shutil.copymode(file, tmp.name)
        os.replace(tmp.name, file)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def parse_file(path):
    ext = path.suffix.lower()
    try:
        if ext in (".py", ".pyi"):
            compile(path.read_text(encoding="utf-8-sig"), path.name, "exec")
        elif ext == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
        elif ext == ".toml" and sys.version_info >= (3, 11):
            import tomllib

            tomllib.loads(path.read_text(encoding="utf-8-sig"))
        elif ext in (".js", ".mjs", ".cjs"):
            node = shutil.which("node.exe") or shutil.which("node")
            if not node:
                return "unchecked", "Install Node to check JavaScript syntax"
            modes = {".mjs": ["module"], ".cjs": ["commonjs"]}.get(
                ext, ["module", "commonjs"]
            )
            source = path.read_bytes()
            # Node parses stdin only. No project imports, preloads or execution.
            env = {k: v for k, v in os.environ.items() if k.upper() != "NODE_OPTIONS"}
            for mode in modes:
                result = subprocess.run(
                    [node, "--check", "--input-type=" + mode],
                    input=source, check=False, capture_output=True, timeout=4, env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode == 0:
                    break
            else:
                return "error", result.stderr.decode(errors="replace")[:360]
        else:
            return "unchecked", "No parser configured"
    except (
        SyntaxError,
        ValueError,
        OSError,
        RecursionError,
        subprocess.TimeoutExpired,
    ) as exc:
        return "error", str(exc)[:360]
    return "pass", "Syntax passed"


class Project:
    def __init__(self, home, meta):
        self.home = home
        self.meta = meta
        self.root = Path(meta["root"])
        self.base = home / "base"
        self.draft = home / "draft"

    @classmethod
    def open(cls, home):
        return cls(home, json.loads((home / "state.json").read_text(encoding="utf8")))

    @classmethod
    def create(cls, home, root):
        root = root.resolve(strict=True)
        if (
            not root.is_dir()
            or root == root.parent
            or root == Path.home()
            or str(root).startswith("\\\\")
        ):
            raise ValueError(
                "Pick a specific local project, not a drive or home directory"
            )
        if root.is_relative_to(HOME) and not root.is_relative_to(HOME / "playgrounds"):
            raise ValueError("Cannot select the private Work data directory")
        home.mkdir(parents=True, exist_ok=False)
        p = cls(
            home,
            {
                "id": home.name,
                "root": str(root),
                "name": root.name,
                "session": uuid.uuid4().hex,
                "revision": 0,
                "turns": [],
                "undo": None,
                "changes": [],
                "skipped": 0,
                "files": [],
            },
        )
        p.refresh()
        return p

    def save(self):
        self.meta["revision"] += 1
        atomic(
            self.home / "state.json", json.dumps(self.meta, ensure_ascii=False).encode()
        )

    def refresh(self):
        names, skipped = scan(self.root)
        # Only replace generated subdirectories of this private session.
        for target in (self.base, self.draft):
            if target.exists():
                if target.resolve() != target or target.parent != self.home:
                    raise ValueError("Invalid session storage")
                shutil.rmtree(target)
            target.mkdir()
        for key in names:
            data = read(self.root, key)
            if data is None:
                raise ValueError("Project changed during scan. Refresh it.")
            for dest in (self.base, self.draft):
                f = dest / key
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(data)
        self.meta.update(
            files=names,
            skipped=skipped,
            changes=[],
            invalid="",
            requirements=[],
            failures=[],
        )
        self.save()

    def inspect(self, review=False):
        self.meta["invalid"] = "Review copy could not be verified. Discard and refresh."
        names, _ = scan(self.draft, True)
        original = set(self.meta["files"])
        if not original.issubset(names):
            raise ValueError("Deleting files is disabled.")
        changes = []
        for key in names:
            before = read(self.base, key)
            after = read(self.draft, key)
            if before == after:
                continue
            if len(changes) >= 100:
                raise ValueError("Too many changes. Split the task.")
            if before and not after.strip():
                raise ValueError("Blank overwrite refused")
            check, detail = parse_file(self.draft / key)
            changes.append(
                {
                    "path": key,
                    "new": before is None,
                    "check": check,
                    "detail": detail,
                    "digest": hashlib.sha256(after).hexdigest(),
                }
            )
        failures = [
            x["path"] + " · " + x["detail"] for x in changes if x["check"] == "error"
        ]
        for rule in self.meta.get("requirements", []):
            data = read(self.draft, rule["path"])
            if data is None or rule["text"] not in data.decode("utf8"):
                failures.append(
                    rule["path"] + " must contain " + json.dumps(rule["text"])
                )
        changed = changes != self.meta["changes"]
        self.meta.update(changes=changes, invalid="", failures=failures)
        if not review or changed:
            self.save()
        if review and changed:
            raise ValueError("Draft changed. Refresh and review the new diff first.")
        return failures

    def view(self, key):
        new = read(self.draft, key)
        old = read(self.base, key)
        if new is None:
            raise ValueError("File not found")
        text = new.decode("utf8")
        delta = ""
        if new != old:
            a = (old or b"").decode("utf8").splitlines()
            b = text.splitlines()
            if len(a) + len(b) < 16000:
                delta = "\n".join(
                    difflib.unified_diff(
                        a, b, "before/" + key, "after/" + key, lineterm=""
                    )
                )
            if not delta:
                delta = (
                    "Only line endings changed."
                    if a == b
                    else "Large diff. Review the file contents."
                )
        return {"text": text, "diff": delta}

    def apply(self, undo=False):
        # The browser supplies a session and revision, never a filesystem path.
        if self.meta.get("invalid"):
            raise ValueError("Refresh the invalid review copy first.")
        if undo:
            if self.meta["changes"] or not self.meta["undo"]:
                raise ValueError("Review pending changes first")
            record = self.meta["undo"]
            saved = self.home / "applied" / record["id"]
            edits = [
                (k, read(saved / "after", k), read(saved / "before", k))
                for k in record["files"]
            ]
        else:
            reviewed = self.meta["changes"]
            if not reviewed:
                raise ValueError("No changes to apply")
            failures = self.inspect(review=True)
            if failures:
                raise ValueError("Verification failed. Fix the draft before applying.")
            if any(c["check"] == "error" for c in self.meta["changes"]):
                raise ValueError("Fix parser errors before applying.")
            edits = []
            for change in self.meta["changes"]:
                k = change["path"]
                data = read(self.draft, k)
                if data is None or hashlib.sha256(data).hexdigest() != change["digest"]:
                    raise ValueError("Draft changed while applying. Review it again.")
                edits.append((k, read(self.base, k), data))
            record = {"id": uuid.uuid4().hex, "files": [k for k, _, _ in edits]}
            saved = self.home / "applied" / record["id"]
        for k, old, new in edits:
            if read(self.root, k) != old:
                raise ValueError(
                    f"{k} changed on disk. No overwrite. Review the current project first."
                )
            if not undo:
                if new is None or parse_file(self.draft / k)[0] == "error":
                    raise ValueError("Draft no longer valid")
                for name, data in (("before", old), ("after", new)):
                    (saved / name).mkdir(parents=True, exist_ok=True)
                    if data is not None:
                        atomic(saved / name / k, data)
        done = []
        try:
            for k, old, new in edits:
                if read(self.root, k) != old:
                    raise ValueError("Concurrent project edit")
                atomic(safe(self.root, k), new)
                done.append((k, old, new))
        except Exception:
            for k, old, new in reversed(done):
                if read(self.root, k) == new:
                    atomic(safe(self.root, k), old)
            raise
        self.meta.update(
            undo=None if undo else record, changes=[], invalid="Refresh required"
        )
        self.save()
        self.refresh()
