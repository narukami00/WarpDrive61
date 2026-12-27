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

from goals import GoalStore

ROOT = Path(__file__).resolve().parent
HOME = ROOT / "target/workbench"
FILE_LIMIT = 4 * 1024 * 1024
SKIP = {
    "node_modules",
    "venv",
    "__pycache__",
    "dist",
    "target",
    "build",
    "coverage",
    "env",
    "out",
    "__snapshots__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".cache",
    ".vite",
    ".parcel-cache",
    ".next",
    ".turbo",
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
    "htm",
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
EXTRA_TEXT = {"ipynb", "obj", "gltf", "mmd", "mermaid", "gv", "dot", "frag", "vert", "fs", "srt", "vtt", "bib", "cls", "sty", "bst", "drawio", "tikz", "log"}
TYPES |= EXTRA_TEXT
SKIP_EXTS = {
    "aux",
    "bbl",
    "blg",
    "fdb_latexmk",
    "fls",
    "lof",
    "lot",
    "nav",
    "snm",
    "vrb",
    "toc",
    "out",
    "dvi",
    "idx",
    "ilg",
    "ind",
    "bcf",
    "pyc",
    "pyo",
}
MEDIA_TYPES = {"mp3", "wav", "ogg", "m4a", "flac", "mp4", "webm", "ogv"}
DATABASE_TYPES = {"sqlite", "sqlite3", "db"}
LARGE_ASSETS = {"pdf", "docx", "pptx", "xlsx", "glb", "bin", "stl", "woff", "woff2", "ttf", "otf"} | MEDIA_TYPES | DATABASE_TYPES
BINARY_TYPES = {"png", "jpg", "jpeg", "gif", "webp", "ico"} | LARGE_ASSETS


def file_limit(name):
    return 24 * 1024 * 1024 if Path(name).suffix.lower()[1:] in LARGE_ASSETS else FILE_LIMIT
NAMES = {"license", "makefile", "dockerfile", "readme", "cmakelists.txt", "cargo.lock"}
DENY = re.compile(
    r"(^\.|[. ]$|[:\\/\x00-\x1f]|^(?:nul|con|prn|aux|com[1-9]|lpt[1-9])(?:\.|$)|(?:secret|credentials?|api[_-]?key|password|id_rsa|private[_-]?key))",
    re.IGNORECASE,
)


def is_scratch_file(name):
    low = name.lower()
    if low.startswith("~$") or low.endswith("~") or low.endswith(".synctex.gz") or low.endswith(".run.xml"):
        return True
    return Path(low).suffix[1:] in SKIP_EXTS


def is_binary(name):
    return Path(name).suffix.lower()[1:] in BINARY_TYPES


def textfile(name):
    return name.lower() in NAMES or Path(name).suffix.lower()[1:] in TYPES


def supported_file(name):
    return textfile(name) or is_binary(name)


def linked(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def safe(root, rel):
    if not isinstance(rel, str) or len(rel) > 500 or not rel:
        raise ValueError("Invalid relative filename")
    bits = rel.split("/")
    if not supported_file(bits[-1]) or any(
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
            or info.st_size > file_limit(rel)
        ):
            raise ValueError("Not a small, unlinked file")
    return p


def read(root, rel):
    file = safe(root, rel)
    try:
        data = file.read_bytes()
    except FileNotFoundError:
        return None
    if len(data) > file_limit(rel):
        raise ValueError("Unsupported file")
    if not is_binary(rel):
        if b"\x00" in data:
            raise ValueError("Unsupported file")
        data.decode("utf8")
    return data


def scan(folder, strict=False, *, metadata_only=False):
    names = []
    extras = []
    total = omitted = 0

    def visit(path, prefix=""):
        nonlocal total, omitted
        for item in path.iterdir():
            key = prefix + item.name
            try:
                info = item.lstat()
                if item == HOME or linked(info):
                    raise ValueError(f"Hidden, linked or excluded path: {key}")
                # Always skip ephemeral build/dependency/cache directories created by
                # run_command/run_test (e.g. node_modules, __pycache__, dist, target) even
                # in strict draft scans so they are never diffed, applied, or fatal.
                if stat.S_ISDIR(info.st_mode) and item.name.lower() in SKIP:
                    omitted += 1
                    continue
                if item.name.lower() in SKIP or DENY.search(item.name):
                    raise ValueError(f"Hidden, linked or excluded path: {key}")
                # Skip ephemeral LaTeX/Office/Python compiler scratch files (e.g. .aux, .bbl,
                # .blg, .synctex.gz, ~$lock.docx) so raw pdflatex runs never break draft review.
                if stat.S_ISREG(info.st_mode) and is_scratch_file(item.name):
                    omitted += 1
                    continue
                if stat.S_ISDIR(info.st_mode):
                    if len(key) > 450:
                        raise ValueError(f"Folder too deep: {key}")
                else:
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or not supported_file(item.name)
                        or info.st_size > file_limit(item.name)
                    ):
                        raise ValueError(
                            f"Unsupported, linked, or oversized file (max {file_limit(item.name) // (1024 * 1024)} MiB): {key}"
                        )
                    if metadata_only:
                        size = info.st_size
                    else:
                        data = read(folder, key)
                        if data is None:
                            raise ValueError("File moved")
                        size = len(data)
            except (OSError, ValueError):
                if strict:
                    raise
                omitted += 1
                continue
            if stat.S_ISDIR(info.st_mode):
                visit(item, key + "/")
            elif not strict and item.suffix.lower()[1:] in LARGE_ASSETS | EXTRA_TEXT:
                # New preview assets must not crowd out source or invalidate an existing project.
                extras.append((size, key))
            else:
                total += size
                names.append(key)
                if len(names) > 3000 or total > 64 * 1024**2:
                    raise ValueError(
                        "Select a smaller folder (3,000 files or 64 MiB maximum)."
                    )

    visit(folder)
    for size, key in sorted(extras):
        if len(names) >= 3000 or total + size > 64 * 1024**2:
            omitted += 1
        else:
            names.append(key)
            total += size
    return sorted(names), omitted


def atomic(file, data):
    if data is None:
        file.unlink(missing_ok=True)
        return
    file.parent.mkdir(parents=True, exist_ok=True)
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
    if ext[1:] in BINARY_TYPES:
        return "unchecked", "Binary asset"
    try:
        if ext in (".py", ".pyi"):
            compile(path.read_text(encoding="utf-8-sig"), path.name, "exec")
        elif ext == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
        elif ext == ".toml" and sys.version_info >= (3, 11):
            import tomllib

            tomllib.loads(path.read_text(encoding="utf-8-sig"))
        elif ext in (".svg", ".xml"):
            from xml.etree import ElementTree

            ElementTree.fromstring(path.read_text(encoding="utf-8-sig"))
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
                    input=source,
                    check=False,
                    capture_output=True,
                    timeout=4,
                    env=env,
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
        self.checkpoints = home / "checkpoints"
        self.shots = home / "shots"
        self.goal = GoalStore(home)

    @classmethod
    def open(cls, home):
        p = cls(home, json.loads((home / "state.json").read_text(encoding="utf8")))
        import project_threads

        project_threads.ensure_v2(p)
        return p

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
                "allowedPrefixes": [],
            },
        )
        p.refresh()
        import project_threads

        project_threads.ensure_v2(p)
        return p

    def save(self):
        if self.meta.get("schemaVersion", 1) >= 2 and self.meta.get("activeThreadId"):
            import project_threads

            project_threads.sync_active_to_disk(self)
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

    def clear_history_artifacts(self):
        for folder in (self.checkpoints, self.shots):
            if folder.exists() and folder.resolve() == folder and folder.parent == self.home:
                shutil.rmtree(folder, ignore_errors=True)

    def save_checkpoint(self, turn_id):
        if not re.fullmatch(r"[a-f0-9]{12,32}", str(turn_id)):
            raise ValueError("Invalid checkpoint id")
        self.checkpoints.mkdir(exist_ok=True)
        dest = self.checkpoints / turn_id
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir()
        shutil.copytree(self.draft, dest / "draft")
        shutil.copytree(self.base, dest / "base")
        pi_sessions = self.home / "pi" / "sessions"
        if pi_sessions.is_dir():
            shutil.copytree(pi_sessions, dest / "pi_sessions")
        atomic(
            dest / "meta.json",
            json.dumps({"requirements": self.meta.get("requirements", [])}).encode(),
        )
        kept = sorted(
            (d for d in self.checkpoints.iterdir() if d.is_dir()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for old in kept[25:]:
            shutil.rmtree(old, ignore_errors=True)

    def has_checkpoint(self, turn_id):
        return bool(
            turn_id
            and re.fullmatch(r"[a-f0-9]{12,32}", str(turn_id))
            and (self.checkpoints / turn_id / "draft").is_dir()
        )

    def branch_checkpoint(self, index):
        turns = self.meta.get("turns", [])
        if type(index) is not int or not 0 <= index < len(turns):
            return None
        if turns[index].get("state") != "done" or self.goal.exists():
            return None
        ids = [turns[index].get("branchCheckpoint")]
        if index + 1 < len(turns):
            ids.append(turns[index + 1].get("id"))
        for tid in ids:
            if self.has_checkpoint(tid):
                checkpoint = self.checkpoints / tid
                if (checkpoint / "base").is_dir() and (checkpoint / "pi_sessions").is_dir():
                    return checkpoint
        return None

    def branch_after(self, home, index):
        """Copy a completed response from its saved draft, base and Pi state."""
        turns = self.meta.get("turns", [])
        if type(index) is not int or not 0 <= index < len(turns):
            raise ValueError("Invalid response to branch from.")
        if turns[index].get("state") != "done":
            raise ValueError("Only completed responses can be branched.")
        checkpoint = self.branch_checkpoint(index)
        if checkpoint is None:
            raise ValueError("Complete draft, baseline and Pi checkpoint after this response is unavailable; branch cannot be created.")
        home = Path(home)
        if home.exists():
            raise ValueError("Branch destination already exists.")
        import copy
        meta = copy.deepcopy(self.meta)
        meta.update(id=home.name, name=(str(meta.get("name", "Work"))[:65] + " · Branch"),
                    turns=copy.deepcopy(turns[:index + 1]), undo=None, revision=0)
        home.mkdir(parents=True, exist_ok=False)
        try:
            shutil.copytree(checkpoint / "base", home / "base")
            shutil.copytree(checkpoint / "draft", home / "draft")
            if (checkpoint / "pi_sessions").is_dir():
                shutil.copytree(checkpoint / "pi_sessions", home / "pi" / "sessions")
            if self.shots.is_dir():
                shutil.copytree(self.shots, home / "shots")
            checkpoint_ids = {checkpoint.name}
            for turn in turns[:index + 1]:
                checkpoint_ids.update((turn.get("id"), turn.get("branchCheckpoint")))
            for tid in checkpoint_ids:
                if self.has_checkpoint(tid):
                    (home / "checkpoints").mkdir(exist_ok=True)
                    shutil.copytree(self.checkpoints / tid, home / "checkpoints" / tid)
            meta["files"], meta["skipped"] = scan(home / "base")
            meta_file = checkpoint / "meta.json"
            if meta_file.is_file():
                meta["requirements"] = json.loads(meta_file.read_text(encoding="utf8")).get("requirements", [])
            branch = Project(home, meta)
            branch.inspect()
            branch.save()
            return branch
        except Exception:
            shutil.rmtree(home, ignore_errors=True)
            raise

    def restore_checkpoint(self, turn_id):
        if not self.has_checkpoint(turn_id):
            raise ValueError("No saved checkpoint is available for that turn.")
        src = self.checkpoints / turn_id
        if self.draft.exists():
            if self.draft.resolve() != self.draft or self.draft.parent != self.home:
                raise ValueError("Invalid session storage")
            shutil.rmtree(self.draft)
        shutil.copytree(src / "draft", self.draft)
        pi_sessions = self.home / "pi" / "sessions"
        if pi_sessions.exists():
            shutil.rmtree(pi_sessions)
        if (src / "pi_sessions").is_dir():
            pi_sessions.parent.mkdir(exist_ok=True)
            shutil.copytree(src / "pi_sessions", pi_sessions)
        meta_file = src / "meta.json"
        if meta_file.is_file():
            try:
                saved_meta = json.loads(meta_file.read_text(encoding="utf8"))
                self.meta["requirements"] = saved_meta.get("requirements", [])
            except (OSError, ValueError):
                pass
        self.inspect()

    def prune_checkpoints(self, valid_ids):
        if not self.checkpoints.is_dir():
            return
        keep = set(valid_ids)
        for item in self.checkpoints.iterdir():
            if item.is_dir() and item.name not in keep:
                shutil.rmtree(item, ignore_errors=True)

    def revert_file(self, key):
        dst = safe(self.draft, key)
        old = read(self.base, key)
        if old is None:
            dst.unlink(missing_ok=True)
        else:
            atomic(dst, old)
        self.inspect()

    def inspect(self, review=False):
        self.meta["invalid"] = "Review copy could not be verified. Discard and refresh."
        try:
            names, _ = scan(self.draft, True)
        except (OSError, ValueError) as exc:
            self.meta["invalid"] = f"Review copy could not be verified ({exc}). Fix or discard to recover."
            raise
        name_set = set(names)
        original = set(self.meta["files"])
        changes = []
        for key in sorted(original | name_set):
            before = read(self.base, key)
            after = read(self.draft, key) if key in name_set else None
            if before == after:
                continue
            if len(changes) >= 100:
                raise ValueError("Too many changes. Split the task.")
            if after is None:
                changes.append(
                    {
                        "path": key,
                        "new": False,
                        "deleted": True,
                        "binary": is_binary(key),
                        "check": "pass",
                        "detail": "File deleted",
                        "digest": "",
                    }
                )
                continue
            if before and not is_binary(key) and not after.strip():
                raise ValueError("Blank overwrite refused")
            check, detail = parse_file(self.draft / key)
            entry = {
                "path": key,
                "new": before is None,
                "check": check,
                "detail": detail,
                "digest": hashlib.sha256(after).hexdigest(),
            }
            if is_binary(key):
                entry["binary"] = True
            changes.append(entry)
        failures = [
            x["path"] + " · " + x["detail"] for x in changes if x["check"] == "error"
        ]
        for rule in self.meta.get("requirements", []):
            data = read(self.draft, rule["path"])
            if (
                data is None
                or is_binary(rule["path"])
                or rule["text"] not in data.decode("utf8")
            ):
                failures.append(
                    rule["path"] + " must contain " + json.dumps(rule["text"])
                )
        self.goal.check_evidence()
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
        if new is None and old is None:
            raise ValueError("File not found")
        if is_binary(key):
            if new is None:
                return {"text": "", "binary": True, "deleted": True, "diff": f"Binary file deleted: {key}"}
            size_note = f"Binary asset ({len(new):,} bytes)"
            return {
                "text": "",
                "binary": True,
                "diff": (size_note + " · " + ("Added" if old is None else "Modified")) if new != old else "",
            }
        if new is None:
            a = old.decode("utf8").splitlines()
            delta = "\n".join(
                difflib.unified_diff(a, [], "before/" + key, "/dev/null", lineterm="")
            )
            return {"text": "", "deleted": True, "diff": delta or "File deleted."}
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

    def apply(self, undo=False, paths=None):
        # The browser supplies a session and revision, never a filesystem path.
        if self.meta.get("invalid"):
            raise ValueError("Refresh the invalid review copy first.")
        partial = False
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
            selected = reviewed
            if paths is not None:
                if not isinstance(paths, list) or not paths:
                    raise ValueError("Select at least one changed file to apply.")
                wanted = set(paths)
                selected = [c for c in self.meta["changes"] if c["path"] in wanted]
                if len(selected) != len(wanted):
                    raise ValueError("Selected files do not match pending changes.")
                partial = len(selected) < len(self.meta["changes"])
            if not partial and failures:
                raise ValueError("Verification failed. Fix the draft before applying.")
            if any(c["check"] == "error" for c in selected):
                raise ValueError("Fix parser errors before applying.")
            edits = []
            for change in selected:
                k = change["path"]
                if change.get("deleted"):
                    if (self.draft / k).exists():
                        raise ValueError("Draft changed while applying. Review it again.")
                    edits.append((k, read(self.base, k), None))
                else:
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
                if new is not None and parse_file(self.draft / k)[0] == "error":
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
        if partial:
            # Update base snapshot only for the applied subset; keep remaining draft edits pending.
            files_set = set(self.meta["files"])
            for k, _, new in edits:
                atomic(safe(self.base, k), new)
                if new is None:
                    files_set.discard(k)
                else:
                    files_set.add(k)
            self.meta["files"] = sorted(files_set)
            self.meta["undo"] = record
            self.inspect()
            return
        self.meta.update(
            undo=None if undo else record, changes=[], invalid="Refresh required"
        )
        self.save()
        self.refresh()
