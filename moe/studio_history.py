"""Bounded content-addressed draft history, independent of Pi/KV checkpoints."""

from __future__ import annotations

import base64
import difflib
import hashlib
import io
import json
import re
import secrets
import tempfile
import time
from copy import deepcopy
from pathlib import Path

from projects import atomic, is_binary, linked, read, safe, scan
from studio_process import trusted_dir

MAX_VERSIONS = 18
MAX_BYTES = 160 * 1024 * 1024


def digest(value):
    return hashlib.sha256(value).hexdigest()


def identify(mapping):
    return digest(json.dumps(mapping, sort_keys=True, ensure_ascii=False).encode("utf8"))[:24]


def changes(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def scaled_image(raw):
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 16000000:
            raise ValueError("Preview image too large")
        im.thumbnail((1440, 1100))
        rgba = im.convert("RGBA")
        out = Image.new("RGB", im.size, "white")
        out.paste(rgba, mask=rgba.getchannel("A"))
        data = io.BytesIO()
        out.save(data, format="JPEG", quality=90)
        return data.getvalue()


class History:
    """Mutating operations are called with Workbench.lock held."""

    def __init__(self, p):
        self.p = p
        self.folder = trusted_dir(p.home / "studio" / "history")
        self.blobs = trusted_dir(self.folder / "objects")
        self.index = self.folder / "versions.json"
        if self.index.exists() and (linked(self.index.lstat()) or self.index.stat().st_size > 16000000):
            raise ValueError("Invalid version index")
        self.entries = json.loads(self.index.read_text("utf8")) if self.index.is_file() else []
        if not isinstance(self.entries, list):
            raise ValueError("Invalid version index")

    def path(self, key):
        if not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Invalid history object")
        path = self.blobs / key
        if path.exists():
            st = path.lstat()
            if linked(st) or st.st_nlink != 1 or st.st_size > 64000000:
                raise ValueError("Invalid history object")
        return path

    def put(self, raw):
        key = digest(raw)
        file = self.path(key)
        if not file.exists():
            atomic(file, raw)
        return key

    def get(self, key):
        if key is None:
            return None
        raw = self.path(key).read_bytes()
        if digest(raw) != key:
            raise ValueError("History object damaged")
        return raw

    def commit(self):
        keep = set()
        count = total = 0
        for entry in reversed(self.entries):
            more = (set(entry["files"].values()) | set(entry["shots"].values())) - keep
            size = sum(self.path(k).stat().st_size for k in more)
            if count and (total + size > MAX_BYTES or count >= MAX_VERSIONS):
                break
            keep.update(more)
            total += size
            count += 1
        if count:
            self.entries = self.entries[-count:]
        atomic(self.index, json.dumps(self.entries, ensure_ascii=False, separators=(",", ":")).encode())
        for path in self.blobs.iterdir():
            if (
                re.fullmatch(r"[a-f0-9]{64}", path.name)
                and path.name not in keep
                and not linked(path.lstat())
            ):
                path.unlink(missing_ok=True)

    def snapshot(self, label, *, base=False, shot=None, turn=None, manual=False):
        root = self.p.base if base else self.p.draft
        files = {}
        for k in scan(root, True, metadata_only=True)[0]:
            raw = read(root, k)
            if raw is None:
                raise ValueError("Draft changed while saving history")
            files[k] = self.put(raw)
        key = identify(files)
        if not manual and self.entries and self.entries[-1]["hash"] == key:
            return self.entries[-1]
        shots = {}
        if shot and shot[0] in files:
            shots[shot[0]] = self.put(scaled_image(shot[1]))
        if turn:
            for item in reversed(turn.get("shots") or []):
                name = item.get("file", "")
                path = item.get("entry", "")
                if len(shots) >= 2:
                    break
                if (
                    path in shots
                    or path not in files
                    or not re.fullmatch(r"shot-\d+-[a-f0-9]{6}\.png", name)
                ):
                    continue
                f = self.p.shots / name
                if f.is_file() and not linked(f.lstat()) and f.stat().st_size <= 12000000:
                    try:
                        shots[path] = self.put(scaled_image(f.read_bytes()))
                    except (OSError, ValueError, ImportError):
                        pass
        entry = dict(
            id=secrets.token_hex(10),
            hash=key,
            at=int(time.time()),
            label=str(label)[:90],
            files=files,
            shots=shots,
            turn=turn.get("id") if turn else None,
        )
        self.entries.append(entry)
        self.commit()
        return entry

    def ensure(self):
        if not self.entries:
            self.snapshot("Starting files", base=True)
        return self.snapshot("Draft")

    def find(self, uid):
        for row in self.entries:
            if row["id"] == uid:
                return row
        raise ValueError("Version expired. Refresh history.")

    def version_list(self):
        return [
            dict(
                id=r["id"],
                at=r["at"],
                label=r["label"],
                images=list(r["shots"]),
                count=len(changes(r["files"], self.entries[i - 1]["files"])) if i else 0,
            )
            for i, r in enumerate(self.entries)
        ]

    def compare(self, a, b, entry):
        left, right = self.find(a), self.find(b)
        changed = changes(left["files"], right["files"])
        detail = ""
        if entry in changed and not is_binary(entry):
            one, two = [self.get(v["files"].get(entry)) or b"" for v in (left, right)]
            if len(one) + len(two) < 128000 and one.count(b"\n") + two.count(b"\n") < 4000:
                detail = "\n".join(
                    difflib.unified_diff(
                        one.decode().splitlines(),
                        two.decode().splitlines(),
                        "before",
                        "after",
                        lineterm="",
                    )
                )[:30000]
            else:
                detail = "Large file. Use visual comparison or open its source."
        return dict(
            changed=changed, diff=detail, restorable=changes(left["files"], self.entries[-1]["files"])
        )

    def preview(self, uid, key, render=False):
        row = self.find(uid)

        def image(raw, kind):
            return {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode(), "kind": kind}

        if key not in row["files"]:
            return {"error": "File absent from this version."}
        if key in row["shots"] and not render:
            return image(self.get(row["shots"][key]), "Saved capture")
        suffix = Path(key).suffix.lower()
        if suffix in (".png", ".jpg", ".gif", ".jpeg", ".webp", ".ico"):
            return image(scaled_image(self.get(row["files"][key])), "Image")
        if suffix not in (".html", ".htm", ".svg"):
            return {"error": "Source comparison only for this file."}
        if not render:
            return {"error": "Render this revision to generate a comparison."}
        import webcheck

        # Never execute historical server code. Chrome gets a static local snapshot,
        # no network, and a temporary profile with the existing webcheck policy.
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp).resolve()
            root = home / "draft"
            root.mkdir()
            for k, name in row["files"].items():
                atomic(safe(root, k), self.get(name))
            result = webcheck.run(root, key, viewport="desktop", mode="quick", shot_dir=home / "shots")
            file = result.get("screenshot") or result.get("fallback")
            if not file:
                raise ValueError("Chrome could not render this version.")
            return image(
                scaled_image((home / "shots" / Path(file).name).read_bytes()), "Chrome · 1280 × 800"
            )

    def restore(self, uid, paths, current):
        src = self.find(uid)
        latest = self.ensure()
        if latest["id"] != current:
            raise ValueError("The draft changed. Compare again before restoring.")
        changed = changes(src["files"], latest["files"])
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(k, str) and k in changed for k in paths)
        ):
            raise ValueError("Select changed files to restore.")
        if len(set(paths)) != len(paths) or len(paths) > 100:
            raise ValueError("Select up to 100 unique paths.")
        # Verify the complete operation before touching a draft byte. File Apply
        # remains a separate user action with the existing on-disk conflict checks.
        writes = []
        for path in paths:
            dest = safe(self.p.draft, path)
            before = self.get(latest["files"].get(path))
            if read(self.p.draft, path) != before:
                raise ValueError("Draft changed.")
            after = self.get(src["files"].get(path))
            writes.append((dest, before, after))
        saved = deepcopy(self.p.meta)
        done = []
        try:
            for dest, before, after in writes:
                atomic(dest, after)
                done.append((dest, before))
            self.p.inspect()
            self.p.meta["previewRestore"] = list(paths)
            self.p.save()
            self.snapshot("Restored · " + src["label"])
        except Exception:
            for dest, raw in reversed(done):
                atomic(dest, raw)
            self.p.meta = saved
            self.p.save()
            raise
        return {"restored": len(paths)}


def handle(work, p, b):
    op = b.get("operation")
    if op == "preview":
        return History(p).preview(b["version"], b["path"], b.get("render") is True)
    with work.lock:
        history = History(p)
        if op == "compare":
            return history.compare(b["before"], b["after"], b["path"])
        if work.active == p.meta["id"] or work.goal_active == p.meta["id"]:
            raise ValueError("Review history when this project is idle.")
        if op == "restore":
            if b.get("confirm") is not True or b["revision"] != p.meta["revision"]:
                raise ValueError("Review the current draft before restoring.")
            return history.restore(b["version"], b.get("paths"), b["current"])
        if op not in ("list", "save"):
            raise ValueError("Invalid version operation.")
        if op == "save" and b.get("revision") != p.meta["revision"]:
            raise ValueError("The draft changed before the capture was saved.")
        history.ensure()
        if op == "save":
            shot = None
            if b.get("image"):
                shot = (b["path"], base64.b64decode(b["image"], validate=True))
            history.snapshot(
                str(b.get("label", "")).strip() or "Manual checkpoint", shot=shot, manual=True
            )
        return dict(entries=history.version_list(), revision=p.meta["revision"])
