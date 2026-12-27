#!/usr/bin/env python3
"""WSL2 <-> Windows 10/11 loopback multiplexed TCP bridge over stdio.

Python 3.10+ stdlib only. Zero LAN exposure, zero admin rights, zero firewall
rules, and zero ``wsl --shutdown`` downtime.

Security invariants:
- Client listener binds strictly to ``127.0.0.1:<listen_port>``.
- Windows worker connects strictly to ``127.0.0.1:<target_port>``.
- Raw TCP forwarding preserves ``Host: 127.0.0.1:<port>`` verbatim.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from typing import Optional

HEADER = struct.Struct("!IBI")  # chan_id: uint32, msg_type: uint8, length: uint32
MSG_OPEN = 1
MSG_OPEN_OK = 2
MSG_OPEN_ERR = 3
MSG_DATA = 4
MSG_EOF = 5
MSG_CLOSE = 6
MSG_PING = 7
MSG_PONG = 8

CHUNK_SIZE = 65536
MAX_FRAME = 16 * 1024 * 1024
MAX_CHAN_BUFFER = 64 * 1024 * 1024
LOOPBACK = "127.0.0.1"

_SENTINEL_EOF = object()
_SENTINEL_CLOSE = object()
_MNT_PATH_RE = re.compile(r"^/mnt/([a-zA-Z])/(.*)$")


def _validate_port(port: int, name: str = "port") -> int:
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ValueError(f"Invalid {name}: {port!r} (must be 1..65535)")
    return port


def _set_binary_stdio() -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)


def _read_exact(stream, size: int) -> Optional[bytes]:
    if size == 0:
        return b""
    buf = bytearray(size)
    view = memoryview(buf)
    pos = 0
    while pos < size:
        chunk = stream.read(size - pos)
        if not chunk:
            return None
        n = len(chunk)
        view[pos : pos + n] = chunk
        pos += n
    return bytes(buf)


def _read_frame(stream) -> Optional[tuple[int, int, bytes]]:
    raw_hdr = _read_exact(stream, HEADER.size)
    if raw_hdr is None:
        return None
    chan_id, msg_type, length = HEADER.unpack(raw_hdr)
    if length > MAX_FRAME:
        raise ValueError(f"Frame length {length} exceeds MAX_FRAME ({MAX_FRAME})")
    payload = _read_exact(stream, length)
    if payload is None:
        return None
    return chan_id, msg_type, payload


class FrameWriter:
    """Thread-safe unbuffered binary frame writer."""

    def __init__(self, stream):
        self._stream = stream
        self._lock = threading.Lock()
        self._closed = False

    def send(self, chan_id: int, msg_type: int, payload: bytes = b"") -> bool:
        if len(payload) > MAX_FRAME:
            raise ValueError(f"Payload length {len(payload)} exceeds MAX_FRAME")
        frame = HEADER.pack(chan_id, msg_type, len(payload)) + payload
        with self._lock:
            if self._closed:
                return False
            try:
                self._stream.write(frame)
                self._stream.flush()
                return True
            except (BrokenPipeError, OSError, ValueError):
                self._closed = True
                return False

    def close(self) -> None:
        with self._lock:
            self._closed = True


def _safe_close(sock: Optional[socket.socket]) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _safe_shutdown_wr(sock: Optional[socket.socket]) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_WR)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Windows worker (--win-stdio)
# ---------------------------------------------------------------------------


class _WorkerChannel:
    __slots__ = ("chan_id", "sock", "local_eof", "remote_eof", "closed")

    def __init__(self, chan_id: int, sock: socket.socket):
        self.chan_id = chan_id
        self.sock = sock
        self.local_eof = False
        self.remote_eof = False
        self.closed = False


def run_win_stdio(target_port: int) -> int:
    """Serve multiplexed stdio frames by connecting strictly to 127.0.0.1:target_port."""
    _validate_port(target_port, "target_port")
    _set_binary_stdio()
    stdin = sys.stdin.buffer
    writer = FrameWriter(sys.stdout.buffer)

    lock = threading.Lock()
    channels: dict[int, _WorkerChannel] = {}
    opening: set[int] = set()
    cancelled: set[int] = set()

    def close_channel(chan_id: int, notify: bool = False) -> None:
        with lock:
            if chan_id in opening:
                cancelled.add(chan_id)
                opening.discard(chan_id)
            ch = channels.pop(chan_id, None)
            if ch is not None:
                ch.closed = True
                sock = ch.sock
            else:
                sock = None
        if sock is not None:
            _safe_close(sock)
        if notify:
            writer.send(chan_id, MSG_CLOSE)

    def mark_local_eof(chan_id: int) -> None:
        to_close = None
        with lock:
            ch = channels.get(chan_id)
            if ch is None or ch.closed:
                return
            ch.local_eof = True
            if ch.remote_eof:
                ch.closed = True
                channels.pop(chan_id, None)
                to_close = ch.sock
        writer.send(chan_id, MSG_EOF)
        if to_close is not None:
            _safe_close(to_close)

    def mark_remote_eof(chan_id: int) -> None:
        sock = None
        to_close = None
        with lock:
            ch = channels.get(chan_id)
            if ch is None or ch.closed:
                return
            ch.remote_eof = True
            sock = ch.sock
            if ch.local_eof:
                ch.closed = True
                channels.pop(chan_id, None)
                to_close = sock
        _safe_shutdown_wr(sock)
        if to_close is not None:
            _safe_close(to_close)

    def handle_open(chan_id: int) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10.0)
            sock.connect((LOOPBACK, target_port))
            sock.settimeout(None)
        except OSError as exc:
            _safe_close(sock)
            with lock:
                was_cancelled = chan_id in cancelled
                cancelled.discard(chan_id)
                opening.discard(chan_id)
            if not was_cancelled:
                writer.send(chan_id, MSG_OPEN_ERR, str(exc).encode("utf-8", "replace"))
            return

        with lock:
            opening.discard(chan_id)
            if chan_id in cancelled:
                cancelled.discard(chan_id)
                aborted = True
            else:
                ch = _WorkerChannel(chan_id, sock)
                channels[chan_id] = ch
                aborted = False
        if aborted:
            _safe_close(sock)
            return

        if not writer.send(chan_id, MSG_OPEN_OK):
            close_channel(chan_id, notify=False)
            return

        try:
            while True:
                data = sock.recv(CHUNK_SIZE)
                if not data:
                    mark_local_eof(chan_id)
                    return
                if not writer.send(chan_id, MSG_DATA, data):
                    close_channel(chan_id, notify=False)
                    return
        except OSError:
            with lock:
                already_closed = chan_id not in channels or channels[chan_id].closed
            close_channel(chan_id, notify=not already_closed)

    try:
        while True:
            frame = _read_frame(stdin)
            if frame is None:
                break
            chan_id, msg_type, payload = frame
            if msg_type == MSG_PING:
                writer.send(chan_id, MSG_PONG, payload)
            elif msg_type == MSG_OPEN:
                if chan_id == 0:
                    continue
                with lock:
                    if chan_id in channels or chan_id in opening:
                        writer.send(chan_id, MSG_OPEN_ERR, b"duplicate channel id")
                        continue
                    cancelled.discard(chan_id)
                    opening.add(chan_id)
                threading.Thread(
                    target=handle_open, args=(chan_id,), daemon=True
                ).start()
            elif msg_type == MSG_DATA:
                with lock:
                    ch = channels.get(chan_id)
                    sock = ch.sock if (ch is not None and not ch.closed) else None
                if sock is None:
                    continue
                try:
                    sock.sendall(payload)
                except OSError:
                    close_channel(chan_id, notify=True)
            elif msg_type == MSG_EOF:
                mark_remote_eof(chan_id)
            elif msg_type == MSG_CLOSE:
                close_channel(chan_id, notify=False)
    except (ValueError, OSError):
        pass
    finally:
        writer.close()
        with lock:
            active = list(channels.values())
            channels.clear()
            opening.clear()
            cancelled.clear()
        for ch in active:
            ch.closed = True
            _safe_close(ch.sock)
    return 0


# ---------------------------------------------------------------------------
# WSL / Client multiplexer
# ---------------------------------------------------------------------------


def find_win_python(explicit: Optional[str] = None) -> str:
    """Locate a Windows python.exe executable callable from WSL (or local host)."""
    if explicit:
        if os.path.isfile(explicit) or shutil.which(explicit):
            return explicit
        raise FileNotFoundError(f"Specified Windows Python not found: {explicit}")

    if os.name == "nt":
        return sys.executable

    found = shutil.which("python.exe")
    if found:
        return found

    candidates = [
        "/mnt/c/Python313/python.exe",
        "/mnt/c/Python312/python.exe",
        "/mnt/c/Python311/python.exe",
        "/mnt/c/Python310/python.exe",
        *sorted(
            glob.glob("/mnt/c/Users/*/AppData/Local/Programs/Python/Python3*/python.exe"),
            reverse=True,
        ),
        "/mnt/c/Windows/py.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Could not locate Windows python.exe. Pass --win-python PATH explicitly."
    )


def to_win_path(path: str | Path) -> str:
    """Translate a WSL Linux path to a Windows path."""
    raw = str(Path(path).resolve())
    if os.name == "nt":
        return raw
    try:
        proc = subprocess.run(
            ["wslpath", "-w", raw],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        out = proc.stdout.strip()
        if proc.returncode == 0 and out:
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    m = _MNT_PATH_RE.match(raw)
    if m:
        drive, rest = m.group(1).upper(), m.group(2).replace("/", "\\")
        return f"{drive}:\\{rest}"
    return raw


def build_worker_cmd(
    target_port: int,
    win_python: Optional[str] = None,
    script_path: Optional[str | Path] = None,
) -> list[str]:
    _validate_port(target_port, "target_port")
    exe = find_win_python(win_python)
    script = to_win_path(script_path or __file__)
    cmd = [exe]
    if os.path.basename(exe).lower() == "py.exe":
        cmd.append("-3")
    cmd.extend(["-u", script, "--win-stdio", "--target-port", str(target_port)])
    return cmd


class _ClientChannel:
    """Single multiplexed stream on the client side."""

    def __init__(self, chan_id: int, mux: MuxClient):
        self.chan_id = chan_id
        self.mux = mux
        self.opened = threading.Event()
        self.open_ok = False
        self.open_error = ""
        self._cond = threading.Condition()
        self._items: deque = deque()
        self._buffered = 0
        self._remote_done = False
        self._closed = False
        self._eof_sent = False

    def set_open_ok(self) -> None:
        self.open_ok = True
        self.opened.set()

    def set_open_err(self, message: str) -> None:
        self.open_error = message or "Connection refused"
        self._closed = True
        self.opened.set()
        with self._cond:
            self._remote_done = True
            self._items.append(_SENTINEL_CLOSE)
            self._cond.notify_all()

    def push_data(self, data: bytes) -> bool:
        with self._cond:
            if self._closed or self._remote_done:
                return False
            if self._buffered + len(data) > MAX_CHAN_BUFFER:
                self._closed = True
                self._remote_done = True
                self._items.clear()
                self._buffered = 0
                self._items.append(_SENTINEL_CLOSE)
                self._cond.notify_all()
                return False
            self._items.append(data)
            self._buffered += len(data)
            self._cond.notify()
            return True

    def push_eof(self) -> None:
        with self._cond:
            if self._remote_done:
                return
            self._remote_done = True
            self._items.append(_SENTINEL_EOF)
            self._cond.notify_all()

    def push_close(self, error: str = "") -> None:
        with self._cond:
            if not self.opened.is_set():
                self.open_error = error or "Bridge worker closed"
                self.opened.set()
            if self._closed:
                return
            self._closed = True
            self._remote_done = True
            self._items.append(_SENTINEL_CLOSE)
            self._cond.notify_all()

    def pop_item(self):
        with self._cond:
            while not self._items:
                self._cond.wait()
            item = self._items.popleft()
            if isinstance(item, bytes):
                self._buffered -= len(item)
            return item

    def recv(self, timeout: Optional[float] = None) -> Optional[bytes]:
        """Read next chunk; returns ``b''`` on EOF/close, ``None`` on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._items:
                if deadline is None:
                    self._cond.wait()
                else:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return None
                    self._cond.wait(rem)
            item = self._items.popleft()
            if isinstance(item, bytes):
                self._buffered -= len(item)
                return item
            return b""

    def send(self, data: bytes) -> bool:
        if not data:
            return True
        return self.mux._send_frame(self.chan_id, MSG_DATA, data)

    def send_eof(self) -> None:
        if not self._eof_sent:
            self._eof_sent = True
            self.mux._send_frame(self.chan_id, MSG_EOF)

    def close(self, notify: bool = True) -> None:
        with self._cond:
            already = self._closed
            self._closed = True
            self._remote_done = True
            self._items.append(_SENTINEL_CLOSE)
            self._cond.notify_all()
        self.mux._remove_channel(self.chan_id)
        if notify and not already:
            self.mux._send_frame(self.chan_id, MSG_CLOSE)


class MuxClient:
    """Persistent multiplexed stdio client with automatic worker restart."""

    def __init__(self, worker_cmd: list[str], stderr_log: Optional[list[str]] = None):
        self.worker_cmd = list(worker_cmd)
        self._stderr_log = stderr_log if stderr_log is not None else []
        self._lifecycle_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._writer: Optional[FrameWriter] = None
        self._channels: dict[int, _ClientChannel] = {}
        self._pings: dict[bytes, threading.Event] = {}
        self._next_id = 1
        self._stopping = False
        self._restart_count = 0

    @property
    def alive(self) -> bool:
        with self._lifecycle_lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def restart_count(self) -> int:
        with self._lifecycle_lock:
            return self._restart_count

    def ensure_started(self) -> None:
        with self._lifecycle_lock:
            if self._stopping:
                raise ConnectionError("Bridge is shutting down")
            if self._proc is not None and self._proc.poll() is None and self._writer is not None:
                return
            self._cleanup_proc_locked()
            kwargs: dict = {
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "bufsize": 0,
            }
            if os.name == "nt":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(self.worker_cmd, **kwargs)
            writer = FrameWriter(proc.stdin)
            self._proc = proc
            self._writer = writer
            self._restart_count += 1
            threading.Thread(
                target=self._reader_loop, args=(proc, writer), daemon=True
            ).start()
            threading.Thread(
                target=self._stderr_loop, args=(proc,), daemon=True
            ).start()

    def _cleanup_proc_locked(self) -> None:
        writer = self._writer
        proc = self._proc
        self._writer = None
        self._proc = None
        if writer is not None:
            writer.close()
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except (OSError, subprocess.TimeoutExpired):
                        pass

    def _fail_all_channels(self, reason: str) -> None:
        with self._state_lock:
            chans = list(self._channels.values())
            self._channels.clear()
            pings = list(self._pings.values())
            self._pings.clear()
        for ch in chans:
            ch.push_close(reason)
        for ev in pings:
            ev.set()

    def _stderr_loop(self, proc: subprocess.Popen) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        try:
            for line in stderr:
                msg = line.decode("utf-8", "replace").strip()[:500]
                if msg:
                    self._stderr_log.append(msg)
                    if len(self._stderr_log) > 100:
                        del self._stderr_log[: len(self._stderr_log) - 100]
        except (OSError, ValueError):
            pass
        finally:
            try:
                stderr.close()
            except OSError:
                pass

    def _reader_loop(self, proc: subprocess.Popen, writer: FrameWriter) -> None:
        stdout = proc.stdout
        try:
            while stdout is not None:
                frame = _read_frame(stdout)
                if frame is None:
                    break
                chan_id, msg_type, payload = frame
                if msg_type == MSG_PONG:
                    with self._state_lock:
                        ev = self._pings.pop(payload, None)
                    if ev is not None:
                        ev.set()
                    continue
                with self._state_lock:
                    ch = self._channels.get(chan_id)
                if ch is None:
                    continue
                if msg_type == MSG_OPEN_OK:
                    ch.set_open_ok()
                elif msg_type == MSG_OPEN_ERR:
                    ch.set_open_err(payload.decode("utf-8", "replace"))
                    self._remove_channel(chan_id)
                elif msg_type == MSG_DATA:
                    if not ch.push_data(payload):
                        self._remove_channel(chan_id)
                        writer.send(chan_id, MSG_CLOSE)
                elif msg_type == MSG_EOF:
                    ch.push_eof()
                elif msg_type == MSG_CLOSE:
                    ch.push_close()
                    self._remove_channel(chan_id)
        except (ValueError, OSError):
            pass
        finally:
            with self._lifecycle_lock:
                if self._writer is writer:
                    self._writer = None
            writer.close()
            self._fail_all_channels("Bridge worker exited")

    def _send_frame(self, chan_id: int, msg_type: int, payload: bytes = b"") -> bool:
        with self._lifecycle_lock:
            writer = self._writer
        if writer is None:
            return False
        return writer.send(chan_id, msg_type, payload)

    def _alloc_chan_id(self) -> int:
        with self._state_lock:
            while True:
                cid = self._next_id
                self._next_id = 1 if self._next_id >= 0xFFFFFFFF else self._next_id + 1
                if cid not in self._channels:
                    return cid

    def _remove_channel(self, chan_id: int) -> None:
        with self._state_lock:
            self._channels.pop(chan_id, None)

    def open_channel(self, timeout: float = 15.0) -> _ClientChannel:
        self.ensure_started()
        chan_id = self._alloc_chan_id()
        ch = _ClientChannel(chan_id, self)
        with self._state_lock:
            self._channels[chan_id] = ch
        if not self._send_frame(chan_id, MSG_OPEN):
            self._remove_channel(chan_id)
            # Retry once if the persistent worker just exited.
            self.ensure_started()
            chan_id = self._alloc_chan_id()
            ch = _ClientChannel(chan_id, self)
            with self._state_lock:
                self._channels[chan_id] = ch
            if not self._send_frame(chan_id, MSG_OPEN):
                self._remove_channel(chan_id)
                raise ConnectionError("Failed to send MSG_OPEN to bridge worker")
        if not ch.opened.wait(timeout):
            ch.close(notify=True)
            raise TimeoutError("Timed out waiting for Windows worker to open loopback socket")
        if not ch.open_ok:
            self._remove_channel(chan_id)
            raise ConnectionError(ch.open_error or "Windows target connection refused")
        return ch

    def ping(self, timeout: float = 10.0) -> float:
        self.ensure_started()
        nonce = os.urandom(8)
        ev = threading.Event()
        with self._state_lock:
            self._pings[nonce] = ev
        t0 = time.perf_counter()
        if not self._send_frame(0, MSG_PING, nonce):
            with self._state_lock:
                self._pings.pop(nonce, None)
            raise ConnectionError("Failed to send ping to bridge worker")
        if not ev.wait(timeout):
            with self._state_lock:
                self._pings.pop(nonce, None)
            raise TimeoutError("Timed out waiting for bridge worker pong")
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        with self._lifecycle_lock:
            self._stopping = True
            self._cleanup_proc_locked()
        self._fail_all_channels("Bridge closed")


# ---------------------------------------------------------------------------
# Loopback TCP relay server
# ---------------------------------------------------------------------------


class _BridgeHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock = self.request
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        try:
            ch = self.server.mux.open_channel(timeout=15.0)
        except (ConnectionError, TimeoutError, OSError) as exc:
            print(f"[wsl_bridge] upstream connect failed: {exc}", file=sys.stderr, flush=True)
            _safe_close(sock)
            return

        down_done = threading.Event()

        def pump_down() -> None:
            try:
                while True:
                    item = ch.pop_item()
                    if item is _SENTINEL_EOF:
                        _safe_shutdown_wr(sock)
                        return
                    if item is _SENTINEL_CLOSE:
                        _safe_close(sock)
                        return
                    sock.sendall(item)
            except OSError:
                ch.close(notify=True)
            finally:
                down_done.set()

        t_down = threading.Thread(target=pump_down, daemon=True)
        t_down.start()

        aborted = False
        try:
            while True:
                data = sock.recv(CHUNK_SIZE)
                if not data:
                    ch.send_eof()
                    break
                if not ch.send(data):
                    aborted = True
                    break
        except OSError:
            aborted = True
            ch.close(notify=True)
        finally:
            if not aborted:
                t_down.join(timeout=30.0)
            ch.close(notify=True)
            _safe_close(sock)
            down_done.wait(timeout=1.0)


class BridgeServer(socketserver.ThreadingTCPServer):
    """Loopback-only TCP server forwarding connections through ``MuxClient``."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        listen_port: int = 8787,
        target_port: Optional[int] = None,
        *,
        win_python: Optional[str] = None,
        worker_cmd: Optional[list[str]] = None,
    ):
        if listen_port != 0:
            _validate_port(listen_port, "listen_port")
        tgt = listen_port if target_port is None else target_port
        _validate_port(tgt, "target_port")
        cmd = (
            list(worker_cmd)
            if worker_cmd is not None
            else build_worker_cmd(tgt, win_python=win_python)
        )
        self.target_port = tgt
        self.mux = MuxClient(cmd)
        super().__init__((LOOPBACK, listen_port), _BridgeHandler)
        self.listen_port = self.server_address[1]

    def close(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass
        try:
            self.server_close()
        except Exception:
            pass
        self.mux.close()


# ---------------------------------------------------------------------------
# Diagnostics (--check and --self-test)
# ---------------------------------------------------------------------------


def _http_get_over_channel(ch: _ClientChannel, target_port: int, path: str) -> tuple[int, bytes]:
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {LOOPBACK}:{target_port}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    if not ch.send(req):
        raise ConnectionError("Failed to send HTTP probe")
    ch.send_eof()
    chunks = []
    while True:
        data = ch.recv(timeout=10.0)
        if data is None:
            raise TimeoutError("Timed out reading HTTP probe response")
        if not data:
            break
        chunks.append(data)
    raw = b"".join(chunks)
    if b"\r\n\r\n" not in raw:
        raise ConnectionError(f"Malformed HTTP response: {raw[:120]!r}")
    head, body = raw.split(b"\r\n\r\n", 1)
    status_line = head.split(b"\r\n", 1)[0].decode("latin1", "replace")
    parts = status_line.split(" ", 2)
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return status, body


def run_check(target_port: int, win_python: Optional[str] = None) -> int:
    _validate_port(target_port, "target_port")
    result: dict = {
        "ok": False,
        "target": f"{LOOPBACK}:{target_port}",
    }
    mux: Optional[MuxClient] = None
    try:
        exe = find_win_python(win_python)
        script = to_win_path(__file__)
        result["win_python"] = exe
        result["win_script"] = script
        cmd = build_worker_cmd(target_port, win_python=exe)
        mux = MuxClient(cmd)
        result["ping_ms"] = round(mux.ping(timeout=10.0), 3)
        ch = mux.open_channel(timeout=10.0)
        try:
            status, body = _http_get_over_channel(ch, target_port, "/health")
        finally:
            ch.close(notify=True)
        result["status"] = status
        try:
            result["health"] = json.loads(body.decode("utf-8"))
        except Exception:
            result["body"] = body.decode("utf-8", "replace")[:500]
        result["ok"] = status == 200
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        if mux is not None:
            mux.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def run_self_test() -> int:
    import http.server

    hang_disconnected = threading.Event()
    hang_started = threading.Event()

    class TestHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                data = json.dumps({"ok": True, "host": self.headers.get("Host")}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for i in range(5):
                    chunk = f'data: {json.dumps({"i": i, "msg": "হ্যালো"}, ensure_ascii=False)}\n\n'.encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    time.sleep(0.03)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            elif self.path == "/hang":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                hang_started.set()
                try:
                    for i in range(200):
                        self.wfile.write(f"data: {i}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.02)
                except OSError:
                    hang_disconnected.set()
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/echo":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_error(404)

    class QuietServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    upstream = QuietServer((LOOPBACK, 0), TestHandler)
    target_port = upstream.server_address[1]
    t_up = threading.Thread(target=upstream.serve_forever, daemon=True)
    t_up.start()

    # Reserve and immediately release a closed port for connection-refused test.
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe_sock.bind((LOOPBACK, 0))
    closed_port = probe_sock.getsockname()[1]
    probe_sock.close()

    worker_cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--win-stdio", "--target-port", str(target_port)]
    bridge = BridgeServer(0, target_port, worker_cmd=worker_cmd)
    t_br = threading.Thread(target=bridge.serve_forever, daemon=True)
    t_br.start()

    errors: list[str] = []
    try:
        # 1. Ping/pong
        rtt = bridge.mux.ping(timeout=5.0)
        assert rtt >= 0

        # 2. Concurrent GET /health + POST /echo (Bengali UTF-8) + chunked SSE
        def check_health():
            conn = http.client.HTTPConnection(LOOPBACK, bridge.listen_port, timeout=10)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                if resp.status != 200 or not body.get("ok"):
                    errors.append(f"health bad response: {resp.status} {body}")
                if body.get("host") != f"{LOOPBACK}:{bridge.listen_port}":
                    errors.append(f"Host not preserved: {body.get('host')}")
            except Exception as exc:
                errors.append(f"health failed: {exc}")
            finally:
                conn.close()

        def check_echo():
            payload = json.dumps({"text": "বাংলা UTF-8 পরীক্ষা 🚀", "n": 42}, ensure_ascii=False).encode("utf-8")
            conn = http.client.HTTPConnection(LOOPBACK, bridge.listen_port, timeout=10)
            try:
                conn.request("POST", "/echo", body=payload, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = resp.read()
                if resp.status != 200 or body != payload:
                    errors.append(f"echo mismatch: {resp.status} {body!r}")
            except Exception as exc:
                errors.append(f"echo failed: {exc}")
            finally:
                conn.close()

        def check_sse():
            conn = http.client.HTTPConnection(LOOPBACK, bridge.listen_port, timeout=10)
            try:
                conn.request("GET", "/sse")
                resp = conn.getresponse()
                if resp.status != 200:
                    errors.append(f"sse status {resp.status}")
                    return
                events = []
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    text = line.decode("utf-8").strip()
                    if text.startswith("data: "):
                        events.append(text[6:])
                if len(events) != 6 or events[-1] != "[DONE]":
                    errors.append(f"sse events mismatch: {events!r}")
                elif json.loads(events[0])["msg"] != "হ্যালো":
                    errors.append(f"sse UTF-8 mismatch: {events[0]!r}")
            except Exception as exc:
                errors.append(f"sse failed: {exc}")
            finally:
                conn.close()

        threads = [
            threading.Thread(target=check_health),
            threading.Thread(target=check_echo),
            threading.Thread(target=check_sse),
            threading.Thread(target=check_health),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=15)

        # 3. Abrupt disconnect propagation
        raw_sock = socket.create_connection((LOOPBACK, bridge.listen_port), timeout=5)
        raw_sock.sendall(
            f"GET /hang HTTP/1.1\r\nHost: {LOOPBACK}:{bridge.listen_port}\r\n\r\n".encode("ascii")
        )
        if not hang_started.wait(timeout=5):
            errors.append("hang endpoint never started")
        raw_sock.recv(1024)
        raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        raw_sock.close()
        if not hang_disconnected.wait(timeout=5):
            errors.append("upstream did not observe client disconnect within 5s")

        # 4. Connection refused error handling without killing persistent worker
        refused_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--win-stdio",
            "--target-port",
            str(closed_port),
        ]
        refused_mux = MuxClient(refused_cmd)
        try:
            try:
                refused_mux.open_channel(timeout=5.0)
                errors.append("expected connection refused for closed port")
            except ConnectionError:
                pass
            # Worker must remain alive and responsive to ping after open error
            refused_mux.ping(timeout=5.0)
        finally:
            refused_mux.close()

        # 5. Subsequent request on main bridge succeeds immediately
        check_health()
    finally:
        bridge.close()
        upstream.shutdown()
        upstream.server_close()

    if errors:
        print(json.dumps({"ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "ping_ms": round(rtt, 3),
                "checks": ["ping", "concurrent_health_echo_sse", "disconnect_propagation", "connection_refused", "post_error_recovery"],
            },
            indent=2,
        )
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WSL2 <-> Windows 10/11 loopback multiplexed bridge over stdio"
    )
    parser.add_argument("--port", type=int, default=8787, help="Local listen port on 127.0.0.1")
    parser.add_argument(
        "--target-port",
        type=int,
        default=None,
        help="Windows loopback target port on 127.0.0.1 (defaults to --port)",
    )
    parser.add_argument("--win-python", default=None, help="Explicit Windows python.exe path")
    parser.add_argument("--win-stdio", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--check", action="store_true", help="Probe Windows worker & GET /health")
    parser.add_argument("--self-test", action="store_true", help="Run offline loopback self-test")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    target_port = args.port if args.target_port is None else args.target_port
    if args.win_stdio:
        return run_win_stdio(target_port)

    if args.check:
        return run_check(target_port, win_python=args.win_python)

    bridge = BridgeServer(args.port, target_port, win_python=args.win_python)
    stop_event = threading.Event()

    def _handle_stop(_signum, _frame):
        stop_event.set()
        threading.Thread(target=bridge.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_stop)
        except (OSError, ValueError):
            pass

    print(
        f"[wsl_bridge] listening on {LOOPBACK}:{bridge.listen_port} -> Windows {LOOPBACK}:{bridge.target_port}",
        file=sys.stderr,
        flush=True,
    )
    try:
        bridge.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
