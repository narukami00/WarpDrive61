"""Windows user-bound Pi replay data. No plaintext disk fallback."""
import ctypes
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

LIMIT = 16 << 20


class Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.c_void_p)]


def protected(data, decrypt=False):
    # DPAPI, current Windows user only. Never allow interactive prompts.
    buf = ctypes.create_string_buffer(data)
    src, dst = Blob(len(data), ctypes.addressof(buf)), Blob()
    api = ctypes.windll.crypt32
    fn = api.CryptUnprotectData if decrypt else api.CryptProtectData
    if not fn(ctypes.byref(src), None, None, None, None, 1, ctypes.byref(dst)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(dst.data, dst.size)
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.c_void_p(dst.data))


class Resume:
    def __init__(self, args):
        self.path = None
        self.keys = {}
        self.hints = {}
        try:
            if os.name != "nt" or int(os.getenv("WARP_Q4_CACHE_MIB", "4096")) < 80:
                return
            if os.getenv("WARP_Q4_PI_RESUME", "1") == "0":
                return
            root = os.getenv("WARP_Q4_CACHE_DIR") or (Path(os.environ["LOCALAPPDATA"]) / "WarpDrive61")
            parts = []
            for p in (args.model, args.qwen4):
                f = Path(p).resolve(strict=True)
                stat = f.stat()
                parts.append((str(f), stat.st_size, stat.st_mtime_ns))
            self.tag = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
            self.path = Path(root) / "pi-v1.dpapi"
        except (KeyError, OSError, TypeError, ValueError):
            pass

    def remember_thread(self, session, value):
        """Associate an authenticated Pi session with one exact native reply."""
        if not self.path or not isinstance(session, str) or not session:
            return
        key = hashlib.sha256(session.encode()).hexdigest()
        self.hints.pop(key, None)
        self.hints[key] = hashlib.sha256(value.encode()).hexdigest()
        if len(self.hints) > 24:
            del self.hints[next(iter(self.hints))]
        # Separate hint file keeps the previous Pi resume format readable.
        path = self.path.with_name("pi-hints-v1.dpapi")
        try:
            data = protected(json.dumps([self.tag, self.hints]).encode())
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                pending = Path(f.name)
                f.write(data)
            try:
                os.replace(pending, path)
            finally:
                pending.unlink(missing_ok=True)
        except OSError:
            pass  # No disk hint is better than failing a completed reply.

    def prediction(self, session, entries):
        if not self.path or not isinstance(session, str) or not session:
            return None
        wanted = self.hints.get(hashlib.sha256(session.encode()).hexdigest())
        if wanted:
            for value in reversed(entries.values()):
                if hashlib.sha256(value.encode()).hexdigest() == wanted:
                    return value
        return None

    def load(self, entries, prior):
        if not self.path:
            return
        try:
            if self.path.stat().st_size > LIMIT + 65536:
                return
            tag, history, tools = json.loads(protected(self.path.read_bytes(), True))
            if tag != self.tag:
                return
            if len(history) > 24 or len(tools) > 256:
                return
            if not all(isinstance(k, str) and k and isinstance(v, str) for k, v in history):
                return
            if not all(isinstance(v, str) for row in tools for v in row):
                return
            calls = {k: (a, b) for k, a, b in tools}
            entries.update(history)
            prior.update(calls)
            self.keys = dict.fromkeys(calls)
            hints = self.path.with_name("pi-hints-v1.dpapi")
            if hints.stat().st_size < 16384:
                model, pairs = json.loads(protected(hints.read_bytes(), True))
                if (model == self.tag and isinstance(pairs, dict) and len(pairs) <= 24
                        and all(isinstance(v, str) and len(v) == 64 for v in pairs.values())):
                    self.hints = pairs
        except (OSError, TypeError, ValueError, AttributeError):
            return  # Missing, unreadable or wrong Windows account. Start cold.

    def save(self, entries, prior, key):
        if not self.path:
            return
        if key:
            self.keys[key] = None
        self.keys = {k: None for k in self.keys if k in prior}
        # Include only records created by the harness, never unrelated API calls.
        tools = [(k, *prior[k]) for k in self.keys]
        history = list(entries.items())
        try:
            while True:
                data = json.dumps([self.tag, history, tools], ensure_ascii=False,
                                  separators=(",", ":")).encode()
                if len(data) <= LIMIT:
                    break
                if history:
                    del history[:(len(history) + 1) // 2]
                else:
                    del tools[:(len(tools) + 1) // 2]
            sealed = protected(data)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as f:
                pending = Path(f.name)
                f.write(sealed)
            try:
                os.replace(pending, self.path)
            finally:
                pending.unlink(missing_ok=True)
        except (OSError, TypeError, ValueError) as exc:
            print(f"Pi disk resume unavailable ({type(exc).__name__})", file=sys.stderr)
            self.path = None
