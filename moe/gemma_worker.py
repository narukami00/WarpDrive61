"""Isolated Gemma 4 E4B worker adapter backed by pascal.exe (zero Qwen4 cache impact)."""

from __future__ import annotations

import codecs
from collections import deque
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

import chat

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PASCAL_EXE = REPO_ROOT / "pascal" / "target" / "release" / "pascal.exe"
DEFAULT_GEMMA_MODEL = Path(
    r"F:\AI Models\llmfan46\gemma-4-E4B-it-ultra-uncensored-heretic-GGUF"
    r"\gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf"
)
DEFAULT_GEMMA_CTX = 16384
DEFAULT_GEMMA_MAX_TOKENS = 8192

# Exact stderr summary line emitted by pascal/src/main.rs after each turn:
#   prompt 17 in 0.123s (138.21 tok/s) | decode 42 in 1.050s (40.00 tok/s) | position 59
STATS_RE = re.compile(
    r"prompt\s+(\d+)\s+in\s+([0-9.]+)s\s+\([0-9.]+\s+tok/s\)\s*\|\s*"
    r"decode\s+(\d+)\s+in\s+([0-9.]+)s\s+\(([0-9.]+)\s+tok/s\)\s*\|\s*"
    r"position\s+(\d+)"
)
OVERFLOW_RE = re.compile(
    r"This message needs\s+(\d+)\s+tokens,\s+with\s+(\d+)\s+positions left"
)

PROMPT_SENTINEL = "You> "
FILE_PROMPT_SENTINEL = "Question or instruction for this file (Enter to use file alone)> "
REPLY_PREFIX = "Gemma> "

_THOUGHT_OPENERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("<think>", ("</think>",)),
    ("<|thought|>", ("<|/thought|>", "<|thought|>")),
    ("<|channel>thought\n", ("<channel|>",)),
    ("<|channel>thought", ("<channel|>",)),
)


def default_pascal_path() -> Path:
    """Return path to the compiled pascal.exe binary relative to repo root."""
    override = os.getenv("WARP_PASCAL_EXE")
    if override:
        return Path(override)
    return DEFAULT_PASCAL_EXE


def default_model_path() -> Path:
    """Return default Gemma 4 E4B GGUF path (honors WARP_GEMMA_MODEL override)."""
    override = os.getenv("WARP_GEMMA_MODEL")
    if override:
        return Path(override)
    if DEFAULT_GEMMA_MODEL.is_file():
        return DEFAULT_GEMMA_MODEL
    alt = (
        Path(os.environ.get("USERPROFILE") or Path.home())
        / ".lmstudio"
        / "models"
        / "llmfan46"
        / "gemma-4-E4B-it-ultra-uncensored-heretic-GGUF"
        / "gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf"
    )
    return alt


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _normalize_message_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if not isinstance(item, dict) or item.get("type") != "text":
                raise ValueError("Gemma 4 light mode supports text input only")
            parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    raise TypeError("Expected message content to be text")


def _extract_messages(body: dict) -> list[tuple[str, str]]:
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("messages must be a nonempty list")
    out: list[tuple[str, str]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            raise TypeError("Each message must be an object")
        role = str(m.get("role") or "").strip().lower()
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Unsupported message role: {role}")
        text = _normalize_message_text(m.get("content"))
        if role == "developer":
            role = "system"
        out.append((role, text.strip()))
    return out


def _tool_instructions(tools: dict, body: dict) -> str:
    if not tools:
        return ""
    lines = "\n".join(
        chat.compact({"type": "function", "function": f}) for f in tools.values()
    )
    text = (
        "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
        + lines
        + "\n</tools>\n\nTo call a function output exactly this format:\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_name>\n"
        "value\n</parameter>\n</function>\n</tool_call>\n"
        "Do not invent tool results. Wait for the response. When done, answer directly."
    )
    if body.get("tool_choice") not in ("auto", None):
        text += " You must call a listed function now."
    return text


def _format_full_prompt(
    messages: list[tuple[str, str]],
    tools: dict | None = None,
    body: dict | None = None,
) -> str:
    """Flatten a conversation into a clean single-user-turn prompt for pascal.exe."""
    system_parts: list[str] = []
    convo: list[tuple[str, str]] = []
    for role, text in messages:
        if role == "system":
            if text:
                system_parts.append(text)
        elif text:
            convo.append((role, text))
    tool_txt = _tool_instructions(tools or {}, body or {})
    if tool_txt:
        system_parts.append(tool_txt)

    if not convo:
        return "\n\n".join(system_parts)

    if len(convo) == 1 and convo[0][0] == "user":
        if not system_parts:
            return convo[0][1]
        return "\n\n".join(system_parts) + "\n\n" + convo[0][1]

    blocks: list[str] = []
    if system_parts:
        blocks.append("System:\n" + "\n\n".join(system_parts))
    for role, text in convo:
        label = {"user": "User", "assistant": "Assistant", "tool": "Tool Result"}.get(
            role, role.title()
        )
        blocks.append(f"{label}:\n{text}")
    return "\n\n".join(blocks)


def _match_prefix_len(text: str, needles: tuple[str, ...]) -> int:
    """Return length of longest suffix of `text` that is a strict prefix of any needle."""
    best = 0
    max_check = min(len(text), max(len(n) for n in needles) - 1) if needles else 0
    for n in needles:
        upper = min(max_check, len(n) - 1)
        for k in range(upper, best, -1):
            if text.endswith(n[:k]):
                best = k
                break
    return best


class _ThoughtSplitter:
    """Streaming splitter routing Gemma/think tags to reasoning_content."""

    def __init__(self, emit):
        self.emit = emit
        self.buf = ""
        self.active_closes: tuple[str, ...] | None = None
        self.thought = ""
        self.answer = ""
        self._open_tags = tuple(o for o, _ in _THOUGHT_OPENERS)
        self._close_map = dict(_THOUGHT_OPENERS)

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        self.buf += chunk
        self._drain(final=False)

    def finish(self) -> tuple[str, str]:
        self._drain(final=True)
        return self.thought, self.answer

    def _emit_thought(self, text: str) -> None:
        if text:
            self.thought += text
            self.emit({"reasoning_content": text})

    def _emit_answer(self, text: str) -> None:
        if text:
            self.answer += text
            self.emit({"content": text})

    def _drain(self, final: bool) -> None:
        while self.buf:
            if self.active_closes is not None:
                best_idx = -1
                best_close = ""
                for close_tag in self.active_closes:
                    idx = self.buf.find(close_tag)
                    if idx != -1 and (best_idx == -1 or idx < best_idx):
                        best_idx = idx
                        best_close = close_tag
                if best_idx != -1:
                    self._emit_thought(self.buf[:best_idx])
                    self.buf = self.buf[best_idx + len(best_close) :]
                    self.active_closes = None
                    continue
                if final:
                    self._emit_thought(self.buf)
                    self.buf = ""
                    break
                hold = _match_prefix_len(self.buf, self.active_closes)
                if hold:
                    safe = self.buf[:-hold]
                    self.buf = self.buf[-hold:]
                    self._emit_thought(safe)
                else:
                    self._emit_thought(self.buf)
                    self.buf = ""
                break

            # Searching for any opening thought tag
            best_idx = -1
            best_open = ""
            for opener in self._open_tags:
                idx = self.buf.find(opener)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx = idx
                    best_open = opener
            if best_idx != -1:
                self._emit_answer(self.buf[:best_idx])
                self.buf = self.buf[best_idx + len(best_open) :]
                self.active_closes = self._close_map[best_open]
                continue
            if final:
                self._emit_answer(self.buf)
                self.buf = ""
                break
            hold = _match_prefix_len(self.buf, self._open_tags)
            if hold:
                safe = self.buf[:-hold]
                self.buf = self.buf[-hold:]
                self._emit_answer(safe)
            else:
                self._emit_answer(self.buf)
                self.buf = ""
            break


class _HoldbackStream:
    """Delays only the longest tail matching a stop/marker prefix so tokens stream live.

    - `stops` truncate output (stop sequence hit).
    - `hold_markers` (e.g. `<tool_call>`) stop emitting content to the client while
      still accumulating the full text in `raw` for structured tool-call parsing.
    """

    def __init__(self, stops: list[str], emit_fn, hold_markers: list[str] | None = None):
        self.stops = tuple(s for s in stops if s)
        self.hold_markers = tuple(m for m in (hold_markers or []) if m)
        self.emit_fn = emit_fn
        self.buf = ""
        self.stopped = False
        self.holding_marker = False
        self.raw = ""

    def feed(self, text: str) -> bool:
        if not text or self.stopped:
            return self.stopped
        if self.holding_marker:
            # Already saw a tool-call marker; still honor user stop sequences.
            self.raw += text
            hit = min((self.raw.index(s) for s in self.stops if s in self.raw), default=None)
            if hit is not None:
                self.raw = self.raw[:hit]
                self.stopped = True
            return self.stopped
        self.buf += text
        # Check complete stop occurrence first.
        hit = min((self.buf.index(s) for s in self.stops if s in self.buf), default=None)
        if hit is not None:
            piece = self.buf[:hit]
            self.buf = ""
            self.stopped = True
            if piece:
                self.raw += piece
                self.emit_fn(piece)
            return True
        # Check complete hold marker (e.g. <tool_call>).
        m_hit = min(
            (self.buf.index(m) for m in self.hold_markers if m in self.buf), default=None
        )
        if m_hit is not None:
            before = self.buf[:m_hit]
            rest = self.buf[m_hit:]
            self.buf = ""
            self.holding_marker = True
            if before:
                self.raw += before
                self.emit_fn(before)
            self.raw += rest
            return False
        needles = self.stops + self.hold_markers
        hold = _match_prefix_len(self.buf, needles)
        if hold:
            safe = self.buf[:-hold]
            self.buf = self.buf[-hold:]
        else:
            safe = self.buf
            self.buf = ""
        if safe:
            self.raw += safe
            self.emit_fn(safe)
        return False

    def flush(self) -> None:
        if self.stopped or not self.buf:
            return
        self.raw += self.buf
        if not self.holding_marker:
            self.emit_fn(self.buf)
        self.buf = ""


def _resolve_startup_max_tokens(ctx: int) -> int:
    raw = os.getenv("WARP_GEMMA_MAX_TOKENS")
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return min(val, max(1, ctx - 1))
        except ValueError:
            pass
    return min(DEFAULT_GEMMA_MAX_TOKENS, max(256, ctx // 2))


def _strip_prompt_tail(text: str) -> str:
    """Trim the blank line emitted by pascal.exe right before '\\nYou> '."""
    if text.endswith("\r\n\r\n"):
        return text[:-4]
    if text.endswith("\n\n"):
        return text[:-2]
    if text.endswith("\r\n"):
        return text[:-2]
    if text.endswith("\n"):
        return text[:-1]
    return text


class GemmaWorker:
    """Duck-typed Worker driving pascal.exe interactive REPL over stdin/stdout."""

    qwen4 = False
    gemma4 = True
    native_vision = False

    def __init__(self, args):
        self.lock = threading.Lock()
        self._queue_guard = threading.Lock()
        self._queued = 0
        self.status = "loading"
        self.ctx = int(getattr(args, "ctx", None) or DEFAULT_GEMMA_CTX)
        self.max_gen = _resolve_startup_max_tokens(self.ctx)
        self.model_path = Path(getattr(args, "model", None) or default_model_path())
        self.pascal_exe = Path(getattr(args, "pascal_exe", None) or default_pascal_path())
        self.log = getattr(args, "log", None)
        if self.log is None:
            self.log = deque(maxlen=200)
        self.encoding = None
        self.last: dict = {}
        self.prior: dict = {}
        self.live_thought = ""
        self.thought_run = None
        self._cancel_event = threading.Event()
        self._closed = False
        self._session_messages: list[tuple[str, str]] = []
        self._session_pos = 0
        self._session_tools_sig = ""
        self._stdout_q: queue.Queue[bytes | None] = queue.Queue()
        self._stderr_stats: queue.Queue[dict] = queue.Queue()
        self._stderr_overflow: queue.Queue[tuple[int, int]] = queue.Queue()
        self._carry = bytearray()

        cmd = [
            str(self.pascal_exe),
            "--model",
            str(self.model_path),
            "--ctx",
            str(self.ctx),
            "-n",
            str(self.max_gen),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=creationflags,
        )
        threading.Thread(target=self._read_stderr, daemon=True).start()
        threading.Thread(target=self._read_stdout_bytes, daemon=True).start()
        threading.Thread(target=self._wait_ready, daemon=True).start()

    def _read_stderr(self) -> None:
        stream = self.proc.stderr
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                msg = raw_line.decode("utf-8", "replace").strip()[:500]
                if not msg:
                    continue
                self.log.append(msg)
                m_stats = STATS_RE.search(msg)
                if m_stats:
                    self._stderr_stats.put(
                        {
                            "prompt": int(m_stats.group(1)),
                            "prefill_s": float(m_stats.group(2)),
                            "completion": int(m_stats.group(3)),
                            "decode_s": float(m_stats.group(4)),
                            "tok_s": float(m_stats.group(5)),
                            "position": int(m_stats.group(6)),
                        }
                    )
                m_ov = OVERFLOW_RE.search(msg)
                if m_ov:
                    self._stderr_overflow.put((int(m_ov.group(1)), int(m_ov.group(2))))
                print(msg, file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass

    def _read_stdout_bytes(self) -> None:
        stream = self.proc.stdout
        if stream is None:
            self._stdout_q.put(None)
            return
        try:
            while True:
                # read1 returns available bytes immediately without blocking for a full buffer.
                if hasattr(stream, "read1"):
                    chunk = stream.read1(4096)
                else:
                    chunk = os.read(stream.fileno(), 4096)
                if not chunk:
                    break
                self._stdout_q.put(chunk)
        except (OSError, ValueError):
            pass
        finally:
            self._stdout_q.put(None)

    def _read_chunk(self, timeout: float = 0.25) -> bytes | None:
        if self._carry:
            data = bytes(self._carry)
            self._carry.clear()
            return data
        return self._stdout_q.get(timeout=timeout)

    def _wait_ready(self) -> None:
        """Consume startup banner until the first interactive 'You> ' prompt."""
        buf = bytearray()
        sentinel = PROMPT_SENTINEL.encode("ascii")
        try:
            while not self._closed:
                try:
                    chunk = self._read_chunk(timeout=0.5)
                except queue.Empty:
                    if self.proc.poll() is not None:
                        break
                    continue
                if chunk is None:
                    break
                buf.extend(chunk)
                idx = buf.find(sentinel)
                if idx != -1:
                    after = bytes(buf[idx + len(sentinel) :])
                    if after:
                        self._carry.extend(after)
                    if not self._closed and self.proc.poll() is None:
                        self.status = "ready"
                        print("Gemma 4 E4B ready", flush=True)
                    return
        except Exception as exc:
            self.log.append(f"Gemma startup error: {exc}")
        if self.status == "loading":
            self.status = "offline"

    def _write_line(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def _drain_queues(self) -> None:
        for q in (self._stderr_stats, self._stderr_overflow):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def _wait_for_sentinel(
        self,
        sentinel: str,
        *,
        timeout: float = 30.0,
        cancel: threading.Event | None = None,
        tick=None,
    ) -> str:
        buf = bytearray()
        needle = sentinel.encode("utf-8")
        deadline = time.monotonic() + timeout
        last_tick = time.monotonic()
        while time.monotonic() < deadline:
            if (cancel is not None and cancel.is_set()) or self._cancel_event.is_set():
                raise ConnectionAbortedError("Cancelled")
            try:
                chunk = self._read_chunk(timeout=0.1)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError("Gemma worker exited")
                if tick is not None and time.monotonic() - last_tick >= 1.5:
                    tick()
                    last_tick = time.monotonic()
                continue
            if chunk is None:
                raise RuntimeError("Gemma worker exited")
            buf.extend(chunk)
            idx = buf.find(needle)
            if idx != -1:
                after = bytes(buf[idx + len(needle) :])
                if after:
                    self._carry.extend(after)
                return bytes(buf[:idx]).decode("utf-8", "replace")
        raise RuntimeError(f"Timed out waiting for pascal prompt ({sentinel!r})")

    def _send_turn_input(
        self,
        text: str,
        *,
        cancel: threading.Event | None = None,
        tick=None,
    ) -> Path | None:
        """Send turn text verbatim, using /file for multi-line or slash-prefixed payloads."""
        needs_file = ("\n" in text) or ("\r" in text) or text.lstrip().startswith("/")
        if not needs_file:
            self._write_line(text)
            return None
        fd, tmp_name = tempfile.mkstemp(prefix="warp_gemma_turn_", suffix=".txt")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            self._write_line(f"/file {tmp_path}")
            self._wait_for_sentinel(
                FILE_PROMPT_SENTINEL, timeout=30.0, cancel=cancel, tick=tick
            )
            self._write_line("")
            return tmp_path
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _reset_session(self, cancel: threading.Event | None = None, tick=None) -> None:
        self._write_line("/reset")
        self._wait_for_sentinel(PROMPT_SENTINEL, timeout=15.0, cancel=cancel, tick=tick)
        self._session_messages = []
        self._session_pos = 0
        self._session_tools_sig = ""

    def count(self, body: dict) -> int:
        messages = _extract_messages(body)
        tools = chat.tools_for(body)
        rendered = _format_full_prompt(messages, tools, body)
        return _estimate_tokens(rendered)

    def cancel(self) -> None:
        """Request immediate cancellation of the active generation turn."""
        self._cancel_event.set()

    def abort(self) -> None:
        """Alias for cancel()."""
        self.cancel()

    def stop(self) -> None:
        self._closed = True
        self._cancel_event.set()
        proc = getattr(self, "proc", None)
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        try:
                            proc.stdin.write(b"/quit\n")
                            proc.stdin.flush()
                        except OSError:
                            pass
                    proc.terminate()
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=4)
                except OSError:
                    pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        self.status = "offline"

    def run(self, body: dict, tools: dict, emit, tick):
        if self.proc.poll() is not None:
            self.status = "offline"
            raise RuntimeError("Gemma worker exited")
        self._cancel_event.clear()
        cancel = body.get("_work_cancel")

        messages = _extract_messages(body)
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or any(
            not isinstance(s, str) or not s for s in stops
        ):
            raise ValueError("Invalid stop sequences")

        tools_sig = chat.compact(sorted((tools or {}).keys()))
        # Reuse live KV cache strictly when the new request extends the exact previous turn.
        can_continue = (
            bool(self._session_messages)
            and self._session_pos > 0
            and tools_sig == self._session_tools_sig
            and len(messages) == len(self._session_messages) + 1
            and messages[:-1] == self._session_messages
            and messages[-1][0] == "user"
            and bool(messages[-1][1])
        )

        if can_continue:
            payload_text = messages[-1][1]
            cached_est = self._session_pos
        else:
            payload_text = _format_full_prompt(messages, tools, body)
            cached_est = 0

        if not payload_text.strip():
            raise ValueError("Prompt text is empty")

        est_prompt = _estimate_tokens(payload_text)
        self.status = "generating"
        self._drain_queues()

        t_start = time.monotonic()
        t_first_tok: float | None = None
        tmp_path: Path | None = None
        full_answer = ""
        full_thought = ""
        aborted = False
        overflow_info: tuple[int, int] | None = None
        turn_stats: dict | None = None

        marker = "<tool_call>"

        def _on_content(piece: str) -> None:
            emit({"content": piece})

        holdback = _HoldbackStream(stops, _on_content, hold_markers=[marker] if tools else [])

        def _route_emit(delta: dict) -> None:
            if "reasoning_content" in delta:
                piece = delta["reasoning_content"]
                if body.get("_harness"):
                    self.live_thought = (self.live_thought + piece)[-8000:]
                else:
                    emit(delta)
            elif "content" in delta:
                holdback.feed(delta["content"])

        splitter = _ThoughtSplitter(_route_emit)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        self.live_thought = ""
        self.thought_run = body.get("_run_id")
        self.last = {
            "prompt": cached_est + est_prompt,
            "cached": cached_est,
            "processed": cached_est + est_prompt,
            "budget": 0,
            "available": max(0, self.ctx - cached_est - est_prompt),
            "generated": 0,
            "reasoning": 0,
            "tok_s": 0.0,
        }
        if body.get("warp_progress"):
            emit({"warp_progress": dict(self.last)})

        try:
            if not can_continue and self._session_pos > 0:
                self._reset_session(cancel=cancel, tick=tick)

            tmp_path = self._send_turn_input(payload_text, cancel=cancel, tick=tick)

            # Read streamed stdout until pascal emits the next '\nYou> ' prompt.
            saw_reply_prefix = False
            pending = ""
            end_needle = PROMPT_SENTINEL
            prefix_needle = REPLY_PREFIX
            last_tick = time.monotonic()
            gen_chars = 0

            while True:
                if (cancel is not None and cancel.is_set()) or self._cancel_event.is_set():
                    aborted = True
                    raise ConnectionAbortedError("Stopped Gemma generation")
                try:
                    raw_chunk = self._read_chunk(timeout=0.1)
                except queue.Empty:
                    if self.proc.poll() is not None:
                        raise RuntimeError("Gemma worker exited")
                    if time.monotonic() - last_tick >= 1.5:
                        tick()
                        last_tick = time.monotonic()
                    continue

                if raw_chunk is None:
                    raise RuntimeError("Gemma worker exited")

                text_chunk = decoder.decode(raw_chunk)
                if not text_chunk:
                    continue
                pending += text_chunk

                if not saw_reply_prefix:
                    p_idx = pending.find(prefix_needle)
                    if p_idx != -1:
                        saw_reply_prefix = True
                        pending = pending[p_idx + len(prefix_needle) :]
                        t_first_tok = time.monotonic()
                    else:
                        # Check for overflow / direct return to 'You> ' without 'Gemma> '
                        e_idx = pending.find(end_needle)
                        if e_idx != -1:
                            after = pending[e_idx + len(end_needle) :]
                            if after:
                                self._carry.extend(after.encode("utf-8"))
                            try:
                                overflow_info = self._stderr_overflow.get(timeout=0.25)
                            except queue.Empty:
                                overflow_info = None
                            break
                        continue

                # Once inside 'Gemma> ' reply stream, watch for next 'You> ' sentinel.
                e_idx = pending.find(end_needle)
                if e_idx != -1:
                    tail = _strip_prompt_tail(pending[:e_idx])
                    after = pending[e_idx + len(end_needle) :]
                    if after:
                        self._carry.extend(after.encode("utf-8"))
                    if tail:
                        if t_first_tok is None:
                            t_first_tok = time.monotonic()
                        gen_chars += len(tail)
                        splitter.feed(tail)
                    break

                # Hold back only any partial suffix that could start 'You> ' (or '\n\nYou> ').
                hold = _match_prefix_len(
                    pending,
                    (
                        "\r\n\r\n" + end_needle,
                        "\n\n" + end_needle,
                        "\r\n" + end_needle,
                        "\n" + end_needle,
                        end_needle,
                    ),
                )
                if hold:
                    safe = pending[:-hold]
                    pending = pending[-hold:]
                else:
                    safe = pending
                    pending = ""
                if safe:
                    if t_first_tok is None:
                        t_first_tok = time.monotonic()
                    gen_chars += len(safe)
                    splitter.feed(safe)
                    now = time.monotonic()
                    elapsed = max(0.05, now - t_first_tok)
                    est_gen = max(1, (gen_chars + 3) // 4)
                    self.last["generated"] = est_gen
                    self.last["tok_s"] = round(est_gen / elapsed, 2)
                    if now - last_tick >= 1.5:
                        tick()
                        last_tick = now

            if overflow_info is not None:
                need, left = overflow_info
                raise ValueError(
                    f"Prompt uses {need} tokens, which exceeds remaining context of {left} (window {self.ctx})"
                )

            # Flush incremental decoder, thought splitter, and stop-guard holdback.
            rem = decoder.decode(b"", final=True)
            if rem:
                splitter.feed(rem)
            full_thought, _ = splitter.finish()
            holdback.flush()
            full_answer = holdback.raw

            # Pull exact timing/token counts from pascal stderr line (brief bounded wait).
            try:
                turn_stats = self._stderr_stats.get(timeout=0.35)
            except queue.Empty:
                turn_stats = None

            t_end = time.monotonic()
            if turn_stats is not None:
                prompt_tok = turn_stats["prompt"]
                comp_tok = turn_stats["completion"]
                pre_s = turn_stats["prefill_s"]
                dec_s = turn_stats["decode_s"]
                tok_s = round(turn_stats["tok_s"], 2)
                new_pos = turn_stats["position"]
            else:
                prompt_tok = est_prompt
                comp_tok = max(0, (len(full_answer) + len(full_thought) + 3) // 4)
                pre_s = round(max(0.001, (t_first_tok or t_end) - t_start), 3)
                dec_s = round(max(0.001, t_end - (t_first_tok or t_end)), 3)
                tok_s = round(comp_tok / dec_s, 2) if comp_tok else 0.0
                new_pos = (self._session_pos if can_continue else 0) + prompt_tok + comp_tok

            total_prompt = (self._session_pos if can_continue else 0) + prompt_tok
            cached_tok = self._session_pos if can_continue else 0

            # Parse tool calls if requested and emitted.
            reason = "stop"
            calls = []
            if tools and marker in full_answer and not holdback.stopped:
                calls = chat.parse_calls(full_answer, tools)
                if not calls or full_answer.count(marker) != len(calls):
                    raise ValueError("Incomplete model tool call")
                reason = "tool_calls"
                emit({"tool_calls": [dict(index=i, **c) for i, c in enumerate(calls)]})
            elif body.get("tool_choice") not in (None, "none", "auto"):
                raise ValueError("Model failed to produce the requested tool call")

            self.last.update(
                prompt=total_prompt,
                cached=cached_tok,
                processed=total_prompt,
                generated=comp_tok,
                completion=comp_tok,
                reasoning=max(0, (len(full_thought) + 3) // 4) if full_thought else 0,
                prefill_s=pre_s,
                decode_s=dec_s,
                tok_s=tok_s,
                calls=[c["function"]["name"] for c in calls],
                position=new_pos,
            )
            if full_thought:
                self.last["thought"] = full_thought[:6000]

            # Track exact KV session state so the next follow-up turn reuses KV instantly.
            if not calls and not holdback.stopped:
                self._session_messages = list(messages) + [
                    ("assistant", full_answer.strip())
                ]
                self._session_pos = new_pos
                self._session_tools_sig = tools_sig
            else:
                self._session_messages = []
                self._session_pos = new_pos
                self._session_tools_sig = ""

            usage = {
                "prompt_tokens": total_prompt,
                "completion_tokens": comp_tok,
                "reasoning_budget": 0,
                "reasoning_capped": False,
                "completion_tokens_details": {
                    "reasoning_tokens": self.last["reasoning"]
                },
                "total_tokens": total_prompt + comp_tok,
                "prompt_tokens_details": {"cached_tokens": cached_tok},
            }
            print(
                chat.compact({k: v for k, v in self.last.items() if k != "thought"}),
                flush=True,
            )
            return reason, usage
        except Exception:
            if aborted:
                # pascal.exe cannot interrupt an in-flight decode turn over stdin;
                # stop it cleanly so VRAM is freed immediately and state stays accurate.
                self.stop()
            raise
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if not self._closed:
                self.status = "ready" if self.proc.poll() is None else "offline"
