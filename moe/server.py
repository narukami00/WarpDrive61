"""Single-GPU loopback server. Python 3.10+, no pip dependencies."""

from collections import OrderedDict
from contextlib import contextmanager
import argparse
import codecs
import json
import os
import queue
import re
import secrets
import struct
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import adaptive_reason
import brand_icon
import chat
import projects
import preview_html
import responses
import runtime
import prefix_resume
from workbench import Workbench

FAVICON_SVG = brand_icon.FAVICON_SVG
PREVIEW_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".cjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".tsv": "text/tab-separated-values; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".mp4": "video/mp4", ".webm": "video/webm", ".ogv": "video/ogg",
    ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".wav": "audio/wav",
    ".m4a": "audio/mp4", ".flac": "audio/flac", ".vtt": "text/vtt",
    ".glb": "model/gltf-binary", ".gltf": "model/gltf+json",
    ".bin": "application/octet-stream", ".stl": "model/stl",
    ".pdf": "application/pdf", ".woff": "font/woff", ".woff2": "font/woff2",
    ".ttf": "font/ttf", ".otf": "font/otf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".drawio": "application/xml; charset=utf-8",
}
PREVIEW_CSP = (
    "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'; "
    "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob: data:; font-src 'self' data:; worker-src 'none'"
)

ROOT = Path(__file__).resolve().parent


def ui_bundle(folder, extension="js"):
    # Private application files only. Project paths never select parent scripts.
    pieces = [p.read_text(encoding="utf8") for p in sorted((ROOT / "ui" / folder).glob("*." + extension))]
    return ("\n;\n" if extension == "js" else "\n").join(pieces)


_QUEUE_INIT_LOCK = threading.Lock()


class QueueBusyError(Exception):
    def __init__(self, message, retry_after=5):
        super().__init__(message)
        self.message = str(message)
        self.retry_after = int(retry_after)


DEFAULT_MAX_TOKENS = 16384


def default_max_tokens():
    try:
        val = int(os.getenv("WARP_DEFAULT_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)))
        return val if 1 <= val <= 131072 else DEFAULT_MAX_TOKENS
    except ValueError:
        return DEFAULT_MAX_TOKENS


def max_queue_size():
    try:
        return max(0, int(os.getenv("WARP_MAX_QUEUE", "6")))
    except ValueError:
        return 6


def queue_timeout_s():
    try:
        val = float(os.getenv("WARP_QUEUE_TIMEOUT_S", "0"))
        return val if val > 0 else 0.0
    except ValueError:
        return 0.0


def _queue_state(worker):
    guard = getattr(worker, "_queue_guard", None)
    if guard is None:
        with _QUEUE_INIT_LOCK:
            guard = getattr(worker, "_queue_guard", None)
            if guard is None:
                guard = threading.Lock()
                worker._queue_guard = guard
                if not hasattr(worker, "_queued"):
                    worker._queued = 0
    return guard


def _single_call_only(body):
    fn = getattr(chat, "single_call_only", None)
    if fn is not None:
        return fn(body)
    val = body.get("parallel_tool_calls")
    if val is None:
        return False
    if not isinstance(val, bool):
        raise ValueError("parallel_tool_calls must be a boolean")
    return val is False


_REASONING_EFFORT_MAP = {
    "none": (False, 0),
    "off": (False, 0),
    "disabled": (False, 0),
    "minimal": (True, 256),
    "low": (True, 512),
    "medium": (True, 1024),
    "high": (True, 2048),
    "xhigh": (True, 4096),
    "max": (True, 4096),
    "ultra": (True, 4096),
    "auto": (True, "auto"),
    "adaptive": (True, "adaptive"),
}


def _apply_reasoning_effort(body):
    if "reasoning_effort" not in body:
        return
    raw = body["reasoning_effort"]
    if raw is None:
        return
    if isinstance(raw, bool):
        if raw is False:
            key = "none"
        else:
            raise ValueError("Invalid reasoning_effort")
    elif isinstance(raw, str):
        key = raw.strip().lower()
        if not key:
            return
    else:
        raise ValueError("Invalid reasoning_effort")
    spec = _REASONING_EFFORT_MAP.get(key)
    if spec is None:
        raise ValueError("Invalid reasoning_effort")
    body["enable_thinking"], body["reasoning_budget"] = spec


def _response_format_instruction(rf):
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise ValueError("Invalid response_format")
    rf_type = rf.get("type", "text")
    if not isinstance(rf_type, str) or rf_type not in (
        "text",
        "json_object",
        "json_schema",
    ):
        raise ValueError(
            "Unsupported response_format type; expected text, json_object, or json_schema"
        )
    if rf_type == "text":
        return None
    if rf_type == "json_object":
        return (
            "Respond with a single valid JSON object only. "
            "Do not include markdown code fences, prose, or extra text."
        )
    spec = rf.get("json_schema")
    if spec is not None and not isinstance(spec, dict):
        raise ValueError("Invalid response_format.json_schema")
    spec = spec or {}
    parts = [
        "Respond with a single valid JSON value matching the required schema only. "
        "Do not include markdown code fences, prose, or extra text."
    ]
    name = spec.get("name")
    if isinstance(name, str) and name.strip():
        parts.append(f"Schema name: {name.strip()}")
    schema = spec.get("schema")
    if schema is not None:
        if not isinstance(schema, dict):
            raise ValueError("Invalid response_format.json_schema.schema")
        if schema:
            schema_text = chat.compact(schema)
            if len(schema_text) > 4000:
                schema_text = schema_text[:4000] + "..."
            parts.append(f"JSON Schema: {schema_text}")
    return "\n".join(parts)


def _apply_response_format(body):
    if body.get("_rf_applied"):
        return body
    instruction = _response_format_instruction(body.get("response_format"))
    if not instruction:
        return body
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        return body
    first = raw_msgs[0]
    if (
        isinstance(first, dict)
        and first.get("role") in ("system", "developer")
        and (
            first.get("content") is None
            or isinstance(first.get("content"), (str, list))
        )
    ):
        first_copy = dict(first)
        cur = first_copy.get("content")
        if isinstance(cur, list):
            first_copy["content"] = [*cur, {"type": "text", "text": instruction}]
        elif isinstance(cur, str) and cur:
            first_copy["content"] = cur + "\n\n" + instruction
        else:
            first_copy["content"] = instruction
        msgs = [first_copy, *raw_msgs[1:]]
    else:
        msgs = [{"role": "system", "content": instruction}, *raw_msgs]
    updated = dict(body)
    updated["messages"] = msgs
    updated["_rf_applied"] = True
    updated["_orig_msg_count"] = len(raw_msgs)
    return updated


@contextmanager
def model_turn(server, worker, studio_review, *, no_wait=False, max_queue=None, queue_timeout=None):
    # A user-triggered one-shot review must never wait in the inference queue
    # behind a Build, Goal or Chat. Check again once the worker lock is ours.
    if studio_review:
        if not worker.lock.acquire(blocking=False):
            yield False
            return
        try:
            yield not (server.work.active or getattr(server.work, "goal_active", None)
                       or getattr(worker, "encoding", None))
        finally:
            worker.lock.release()
        return

    if worker.lock.acquire(blocking=False):
        try:
            yield True
        finally:
            worker.lock.release()
        return

    if no_wait:
        raise QueueBusyError("Model is busy processing another request.", retry_after=5)

    limit = max_queue_size() if max_queue is None else max(0, int(max_queue))
    timeout = queue_timeout_s() if queue_timeout is None else float(queue_timeout)
    guard = _queue_state(worker)
    with guard:
        queued = int(getattr(worker, "_queued", 0))
        if queued >= limit:
            raise QueueBusyError(
                f"Server busy: {queued} requests already queued.", retry_after=5
            )
        worker._queued = queued + 1
    acquired = False
    try:
        if timeout > 0:
            acquired = worker.lock.acquire(timeout=timeout)
        else:
            acquired = worker.lock.acquire()
    finally:
        with guard:
            worker._queued = max(0, int(getattr(worker, "_queued", 0)) - 1)
    if not acquired:
        raise QueueBusyError(
            "Timed out waiting for active model request to finish.", retry_after=5
        )
    try:
        yield True
    finally:
        worker.lock.release()


MODEL = "cyber-tiel"
KEY = os.getenv("WARP_API_KEY", "")
LIMIT = 24 << 20


class HarnessHistory:
    """Bounded exact continuations when a CLI omits thinking on text turns."""

    def __init__(self, qwen4=False):
        self.think = chat.Q4_THINK if qwen4 else chat.THINK
        self.assistant = chat.Q4_ASSISTANT if qwen4 else chat.ASSISTANT
        self.entries = OrderedDict()

    def extend(self, prompt):
        match = max((k for k in self.entries if prompt.startswith(k)), key=len, default=None)
        if match:
            self.entries.move_to_end(match)
            return self.entries[match] + prompt[len(match) :]
        return prompt

    def remember(self, visible, native, thought, answer):
        # Prefix includes all tool definitions and messages. A final message
        # boundary prevents a partial or edited answer from matching.
        key = (
            visible.removesuffix(self.think) + self.assistant + answer + chat.END
        )
        value = native + thought + "\x01F" + answer + chat.END
        # A new answer with the same visible prefix can have different
        # reasoning. Descendants of that old branch are no longer valid.
        if key in self.entries and self.entries[key] != value:
            for k in list(self.entries):
                if k.startswith(key):
                    del self.entries[k]
        self.entries[key] = value
        self.entries.move_to_end(key)
        while len(self.entries) > 24 or sum(
            sys.getsizeof(k) + sys.getsizeof(v) for k, v in self.entries.items()
        ) > 32 << 20:
            self.entries.popitem(last=False)


class Worker:
    qwen4 = False
    native_vision = False

    def __init__(self, args):
        self.lock = threading.Lock()
        self._queue_guard = threading.Lock()
        self._queued = 0
        self.prefetch_enabled = False
        self.last_prefetch = {}
        self.status = "loading"
        self.ctx = args.ctx
        self.prior = {}
        self.qwen4 = bool(getattr(args, "qwen4", None))
        self.native_vision = False
        self._mmproj_path = None
        self.uploaded_images = OrderedDict()
        self._vision_encoder = None
        if self.qwen4 and os.getenv("WARP_Q4_NO_VISION") != "1":
            try:
                import qwen4_vision
                mp = qwen4_vision.default_mmproj_path()
                if mp is not None:
                    self._mmproj_path = mp
                    self.native_vision = True
            except Exception:
                self.native_vision = False
        self.history = HarnessHistory(self.qwen4)
        self.resume = prefix_resume.Resume(args) if self.qwen4 else None
        if self.resume:
            self.resume.load(self.history.entries, self.prior)
        self.last = {}
        self.encoding = None
        self.live_thought = ""
        self.thought_run = None
        self.seq = 0
        self.lines = queue.Queue()
        exe = "warp-qwen4.exe" if self.qwen4 else "warp-moe.exe"
        cmd = [ROOT / "target/release" / exe, "--worker", *runtime.flags(args)]
        env = dict(os.environ)
        if self._mmproj_path is not None:
            try:
                env["WARP_Q4_MMPROJ"] = str(Path(self._mmproj_path).resolve())
            except OSError:
                env["WARP_Q4_MMPROJ"] = str(self._mmproj_path)
        self.proc = subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        threading.Thread(target=self.diagnostics, args=(args.log,), daemon=True).start()
        threading.Thread(target=self.read, daemon=True).start()
        if self.native_vision:
            threading.Thread(target=self._preload_vision, daemon=True).start()

    def _preload_vision(self):
        try:
            self._get_vision_encoder()
        except Exception as exc:
            print(f"Native vision preload skipped: {exc}", file=sys.stderr, flush=True)
            self.native_vision = False

    def _get_vision_encoder(self):
        if self._vision_encoder is None:
            import qwen4_vision
            enc = qwen4_vision.get_encoder()
            if enc is None:
                raise RuntimeError("Qwen4 mmproj-F16.gguf unavailable")
            self._vision_encoder = enc
            print(f"Native Qwen4 vision ready ({enc.path.name})", flush=True)
        return self._vision_encoder

    def _encode_image(self, url):
        enc = self._get_vision_encoder()
        max_tok = max(64, min(1024, int(os.getenv("WARP_Q4_IMAGE_MAX_TOKENS", "512"))))
        return enc.encode_data_url(url, max_tokens=max_tok)

    def diagnostics(self, log):
        for line in self.proc.stderr:
            msg = line.decode("utf8", "replace").strip()[:500]
            if "prefetch-v1" in msg and self.qwen4 and os.getenv("WARP_Q4_PREFETCH") != "0":
                self.prefetch_enabled = True
            log.append(msg)
            print(msg, file=sys.stderr, flush=True)

    def prefetch(self, session):
        # Never queue speculative work behind a real turn. The worker
        # handles I/O asynchronously and joins a matching incoming request.
        if not self.prefetch_enabled or not self.lock.acquire(blocking=False):
            return {"state": "skipped"}
        try:
            if self._queued or self.status != "ready" or self.proc.poll() is not None:
                return {"state": "busy"}
            value = self.resume.prediction(session, self.history.entries)
            data = value.removesuffix(chat.END).encode() if value else b""
            if len(data) > 4 << 20:
                data = b""
            if not data and self.last_prefetch.get("state") != "loading":
                return {"state": "unknown"}
            self.seq += 1
            ticket = {"seq": self.seq, "state": "loading"}
            self.last_prefetch = ticket
            self.send(f"{self.seq} 0 {len(data)} 0 0 1\n".encode() + data)
            return ticket
        except (OSError, ValueError):
            return {"state": "offline"}
        finally:
            self.lock.release()

    def stop(self):
        # Runtime.change marks the previous worker offline before handing
        # it to the replacement thread. Idle Qwen workers can flush on EOF.
        if (self.qwen4 and self.status in ("ready", "offline")
                and self.proc.poll() is None and self.lock.acquire(timeout=0.1)):
            try:
                if self.status != "generating":
                    self.status = "offline"
                    self.proc.stdin.close()
                    self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass  # Interrupted flush leaves the last published snapshot valid.
            finally:
                self.lock.release()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.status = "offline"

    def read(self):
        for line in self.proc.stdout:
            if line.startswith(b"prefetch "):
                _, seq, state, tokens, elapsed = line.decode().split()
                if self.last_prefetch.get("seq") == int(seq):
                    self.last_prefetch = dict(seq=int(seq), state=state, tokens=int(tokens), seconds=float(elapsed))
                print("Project", line.decode().strip(), flush=True)
            elif line.startswith(b"ready "):
                self.status = "ready"
                print("Model ready", flush=True)
            else:
                self.lines.put(line.decode().strip().split())
        self.status = "offline"
        self.lines.put(["offline"])

    def send(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def count(self, body):
        enc = self._encode_image if self.native_vision else None
        prompt, _ = chat.prompt_mm(
            body, chat.tools_for(body), self.prior, qwen4=self.qwen4, image_encoder=enc
        )
        return self.count_bytes(prompt.encode())

    def count_bytes(self, data):
        self.seq += 1
        self.send(f"{self.seq} 0 {len(data)} 0\n".encode() + data)
        event, *args = self.lines.get()
        if event != "count":
            raise RuntimeError("Tokenizer unavailable")
        return int(args[0])

    def _count_request_images(self, body):
        total = 0
        for m in body.get("messages") or ():
            if not isinstance(m, dict) or m.get("role") not in ("user", "tool"):
                continue
            val = m.get("content")
            if isinstance(val, list):
                for p in val:
                    if isinstance(p, dict) and p.get("type") in ("image_url", "image"):
                        total += 1
        return total

    def run(self, body, tools, emit, tick):
        body = _apply_response_format(body)
        cancel = body.get("_work_cancel")
        n_images = self._count_request_images(body) if self.native_vision else 0
        enc = None
        if self.native_vision:
            encoded_done = 0

            def enc(url):
                nonlocal encoded_done
                if cancel is not None and cancel.is_set():
                    raise ConnectionAbortedError("Stopped Work request")
                res = self._encode_image(url)
                encoded_done += 1
                if n_images:
                    self.encoding = {"done": encoded_done, "total": n_images}
                    if body.get("warp_progress"):
                        emit({"warp_progress": {"encoding": dict(self.encoding)}})
                    tick()
                return res

        if n_images:
            self.status = "generating"
            self.encoding = {"done": 0, "total": n_images}
        try:
            if n_images:
                if body.get("warp_progress"):
                    emit({"warp_progress": {"encoding": dict(self.encoding)}})
                tick()
            visible, blobs = chat.prompt_mm(
                body, tools, self.prior, qwen4=self.qwen4, image_encoder=enc
            )
        except Exception:
            self.encoding = None
            if n_images:
                proc = getattr(self, "proc", None)
                self.status = "ready" if (proc is None or proc.poll() is None) else "offline"
            raise
        self.encoding = None
        try:
            think_mode = chat.thinking(body)
            orig_msg_count = body.get("_orig_msg_count")
            msg_count = (
                orig_msg_count
                if isinstance(orig_msg_count, int)
                else len(body.get("messages") or ())
            )
            is_aux_oneshot = (
                not think_mode
                and not body.get("_harness")
                and msg_count <= 2
            )
            history = getattr(self, "history", None)
            native = (
                history.extend(visible)
                if (think_mode and not is_aux_oneshot and history is not None)
                else visible
            )
            data = native.encode()
            n = int(
                body.get("max_completion_tokens")
                or body.get("max_tokens")
                or default_max_tokens()
            )
            if n < 1 or n > 131072:
                raise ValueError("Invalid token limit")
            stops = body.get("stop") or []
            if isinstance(stops, str):
                stops = [stops]
            if not isinstance(stops, list) or any(
                not isinstance(s, str) or not s for s in stops
            ):
                raise ValueError("Invalid stop sequences")
            thinking = think_mode
            budget = body.get("reasoning_budget", "auto") if thinking else 0
            if budget == "adaptive":
                dec_info = adaptive_reason.choose_budget(body)
                budget = dec_info["budget"]
                body["_adaptive_decision"] = dec_info
            elif budget == "auto":
                budget = 2**64 - 1
            elif type(budget) is not int or not int(thinking) <= budget <= 131072:
                raise ValueError("Use auto, adaptive, or a positive reasoning budget")
            # The worker caps the requested output to available space. Keep
            # the warm prefix unless it would leave too little usable reply.
            reserve = max(64, min(n, 512)) if body.get("_harness") else min(n, 512)
            if native != visible and self.count_bytes(data) + reserve > self.ctx:
                native = visible
                data = native.encode()
            if thinking and n < 4:
                if body.get("_harness"):
                    # Pi's clampMaxTokensToContext uses a 4096-token heuristic margin
                    # and can send max_completion_tokens=1 even when real tokens still
                    # fit in self.ctx. Check real room: report a Pi-recognized overflow
                    # if genuinely full, otherwise expand n to available room.
                    prompt_tok = self.count_bytes(data)
                    room = self.ctx - prompt_tok
                    if room < 4:
                        raise ValueError(
                            f"Prompt uses {prompt_tok} tokens, which exceeds the context window of {self.ctx}"
                        )
                    n = min(default_max_tokens(), room)
                else:
                    raise ValueError("Reasoning needs at least four reply tokens")
            self.seq += 1
            if cancel is not None and cancel.is_set():
                raise ConnectionAbortedError("Stopped Work request")
            self.status = "generating"
        except Exception:
            if n_images:
                proc = getattr(self, "proc", None)
                self.status = "ready" if (proc is None or proc.poll() is None) else "offline"
            raise
        to_send = []
        seen_new = set()
        for sha, nx, ny, emb in blobs:
            if sha in self.uploaded_images:
                self.uploaded_images.move_to_end(sha)
            elif sha not in seen_new:
                seen_new.add(sha)
                to_send.append((sha, nx, ny, emb))
                self.uploaded_images[sha] = True
                while len(self.uploaded_images) > 64:
                    self.uploaded_images.popitem(last=False)
        if to_send:
            parts = [f"{self.seq} {n} {len(data)} {budget} {len(to_send)}\n".encode(), data]
            for sha, nx, ny, emb in to_send:
                parts.append(struct.pack("<II", nx, ny) + sha.encode("ascii"))
                parts.append(emb.astype("<f4", copy=False).tobytes())
            self.send(b"".join(parts))
        else:
            self.send(f"{self.seq} {n} {len(data)} {budget}\n".encode() + data)
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        forced = False
        thought = ""
        thought_tokens = 0
        raw = ""
        sent = 0
        done = stopped = False
        retry_body = None
        marker = "<tool_call>"
        guards = stops + ([marker] if tools else [])
        calls_key = getattr(chat, "calls_key", chat.compact)
        try:
            while True:
                try:
                    if cancel is not None and cancel.is_set():
                        raise ConnectionAbortedError("Stopped Work request")
                    event, *args = self.lines.get(
                        timeout=0.1 if cancel is not None else 2
                    )
                except queue.Empty:
                    if cancel is None:
                        tick()
                    continue
                if event == "offline":
                    done = True
                    raise RuntimeError("Worker exited")
                if event == "overflow":
                    done = True
                    raise ValueError(
                        f"Prompt uses {args[0]} tokens, which exceeds the context window of {self.ctx}"
                    )
                if event == "begin":
                    total, cached, cap, available = map(int, args)
                    self.live_thought = ""
                    self.thought_run = body.get("_run_id")
                    self.paint_stream = None
                    self.last = {
                        "prompt": total,
                        "cached": cached,
                        "processed": cached,
                        "budget": cap,
                        "available": available,
                        "generated": 0,
                        "reasoning": 0,
                        "adaptive": body.get("_adaptive_decision"),
                    }
                    if body.get("warp_progress"):
                        emit({"warp_progress": dict(self.last)})
                    print(
                        f"Prompt {total}, reused {cached}, tools {list(tools)}",
                        flush=True,
                    )
                elif event == "progress":
                    self.last["processed"] = int(args[0])
                    if body.get("warp_progress"):
                        emit({"warp_progress": dict(self.last)})
                    tick()
                elif event == "forced":
                    forced = True
                elif event == "token" and not stopped:
                    self.last["generated"] += 1
                    piece = dec.decode(bytes.fromhex(args[0]))
                    if thinking:
                        thought_tokens += 1
                        self.last["reasoning"] = thought_tokens
                        if piece == "</think>":
                            thinking = False
                        elif piece:
                            thought += piece
                            if body.get("_harness"):
                                self.live_thought = (self.live_thought + piece)[-8000:]
                            else:
                                emit({"reasoning_content": piece})
                        continue
                    raw += piece
                    if body.get("_harness") and self.thought_run and "\n" in piece and "canvas " in raw:
                        self.paint_stream = (self.thought_run, raw[-48000:])
                    stop = min((raw.index(s) for s in stops if s in raw), default=None)
                    if stop is not None:
                        raw = raw[:stop]
                        stopped = True
                        self.send(f"{self.seq}\n".encode())
                    end = raw.find(marker) if tools and marker in raw else len(raw)
                    for guard in guards:
                        for i in range(1, min(len(guard), len(raw) + 1)):
                            if raw.endswith(guard[:i]):
                                end = min(end, len(raw) - i)
                    if end > sent:
                        emit({"content": raw[sent:end]})
                        sent = end
                elif event == "end":
                    done = True
                    steps, length = map(int, args[:2])
                    pre, decode = map(float, args[2:])
                    break
            self.last.update(
                completion=steps,
                reasoning_capped=forced,
                prefill_s=pre,
                decode_s=decode,
                tok_s=round(steps / max(decode, 0.001), 2),
                calls=[],
            )
            if thought:
                self.last["thought"] = thought[:6000]
            reason = "length" if length and not stopped else "stop"
            calls = []
            if tools and marker in raw and not length and not stopped:
                try:
                    calls = chat.parse_calls(raw, tools)
                    if not calls or raw.count(marker) != len(calls):
                        raise ValueError("Incomplete model tool call")
                except (ValueError, TypeError, KeyError):
                    self.last["tool_error"] = True
                    # A redirected Windows console may use a legacy code page.
                    # Log metrics only and keep the original tool error intact.
                    print(json.dumps({k: v for k, v in self.last.items() if k != "thought"}), flush=True)
                    raise
            single_only = _single_call_only(body)
            if calls and single_only and len(calls) > 1:
                if sent == 0 and not body.get("_single_call_retry"):
                    retry_body = dict(body)
                    retry_body["_single_call_retry"] = True
                    retry_body["_single_call_strict"] = True
                    self.last["single_call_retry"] = True
                    self.last["calls"] = [c["function"]["name"] for c in calls]
                    print(
                        chat.compact(
                            {k: v for k, v in self.last.items() if k != "thought"}
                        ),
                        flush=True,
                    )
                else:
                    self.last["tool_error"] = True
                    self.last["calls"] = [c["function"]["name"] for c in calls]
                    print(
                        json.dumps(
                            {k: v for k, v in self.last.items() if k != "thought"}
                        ),
                        flush=True,
                    )
                    raise ValueError(
                        f"Model emitted {len(calls)} tool calls while parallel_tool_calls is false. No calls ran."
                    )
            else:
                if calls:
                    reason = "tool_calls"
                    self.prior[calls_key(calls)] = (
                        thought,
                        raw.replace(marker, "\x01C").replace("</tool_call>", "\x01D"),
                    )
                    # Retain the exact serialized tool history across long Pi
                    # sessions. Bound both entry count and aggregate text.
                    while (
                        len(self.prior) > 256
                        or sum(
                            len(k) + len(v[0]) + len(v[1]) for k, v in self.prior.items()
                        )
                        > 8 * LIMIT
                    ):
                        self.prior.pop(next(iter(self.prior)))
                    emit({"tool_calls": [dict(index=i, **c) for i, c in enumerate(calls)]})
                elif body.get("tool_choice") not in (None, "none", "auto"):
                    raise ValueError("Model failed to produce the requested tool call")
                elif sent < len(raw):
                    emit({"content": raw[sent:]})
                usage = {
                    "prompt_tokens": total,
                    "completion_tokens": steps,
                    "reasoning_budget": cap,
                    "reasoning_capped": forced,
                    "completion_tokens_details": {"reasoning_tokens": thought_tokens},
                    "total_tokens": total + steps,
                    "prompt_tokens_details": {"cached_tokens": cached},
                }
                remembered = bool(
                    not is_aux_oneshot
                    and think_mode
                    and history is not None
                    and reason == "stop"
                    and not stopped
                    and raw
                    and thought_tokens
                )
                if remembered:
                    history.remember(visible, native, thought, raw)
                if not is_aux_oneshot and getattr(self, "resume", None):
                    key = calls_key(calls) if calls else None
                    if key or remembered:
                        self.resume.save(
                            history.entries if history is not None else {},
                            self.prior,
                            key,
                        )
                if (remembered and history.entries and body.get("_work_session")
                        and getattr(self, "prefetch_enabled", False) and self.resume):
                    self.resume.remember_thread(body["_work_session"], next(reversed(history.entries.values())))
                self.last["calls"] = [c["function"]["name"] for c in calls]
                log_last = {k: v for k, v in self.last.items() if k != "thought"}
                print(chat.compact(log_last), flush=True)
                return reason, usage
        finally:
            if not done and self.proc.poll() is None:
                self.send(f"{self.seq}\n".encode())
                while self.lines.get()[0] not in ("end", "overflow", "offline"):
                    pass
            self.encoding = None
            self.status = "ready" if self.proc.poll() is None else "offline"
        if retry_body is not None:
            return self.run(retry_body, tools, emit, tick)


def memory_snapshot():
    """Machine totals, sampled only while the local inspector is open."""
    import ctypes
    import shutil

    result = {}
    if os.name == "nt":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in
                ("total", "available", "page", "free_page", "virtual", "free_virtual", "extended")
            ]
        status = Memory()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            result["ram"] = [(status.total - status.available) >> 20, status.total >> 20]
    # Do not search the working directory for executables.
    tool = (os.path.join(os.environ["SystemRoot"], "System32", "nvidia-smi.exe")
            if os.name == "nt" else shutil.which("nvidia-smi"))
    if tool and os.path.isfile(tool):
        try:
            info = subprocess.check_output(
                [tool, "-i", "0", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                timeout=2, stderr=subprocess.DEVNULL, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            used, total = map(int, info.strip().split(","))
            result["vram"] = [used, total]
        except (ValueError, OSError, subprocess.SubprocessError):
            pass
    return result


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if (
            self.path
            not in (
                "/health",
                "/performance",
                "/control/state",
                "/control/engine",
                "/favicon.ico",
                "/internal/ipc/steer",
            )
            or code != 200
        ):
            super().log_request(code, size)

    def allowed(self):
        port = self.server.server_port
        hosts = [f"{h}:{port}" for h in ("localhost", "127.0.0.1")]
        origin = self.headers.get("Origin")
        valid_origins = [None, *("http://" + h for h in hosts)]
        if self.command == "GET" and self.path.startswith(("/preview/", "/studio-assets/")):
            valid_origins.append("null")
        if self.headers.get("Host") not in hosts or origin not in valid_origins:
            self.send_error(403)
            return False
        if (
            KEY
            and self.path not in ("/", "/favicon.ico")
            and not self.path.startswith(("/preview/", "/studio-assets/"))
            and self.headers.get("Authorization") != "Bearer " + KEY
        ):
            self.error(401, "API key required")
            return False
        return True

    def reply(self, data, code=200, kind="application/json", csp=None, cors=False, *, gz=False, byte_range=None, extra_headers=None):
        if not isinstance(data, bytes):
            data = chat.compact(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        if gz:
            self.send_header("Content-Encoding", "gzip")
        if byte_range:
            start,stop,size = byte_range
            self.send_header("Accept-Ranges", "bytes")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{stop-1}/{size}")
            if code == 416:
                self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if cors:
            self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header(
            "Content-Security-Policy",
            csp
            or "default-src 'none'; connect-src 'self'; frame-src 'self' blob:; img-src 'self' data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(str(k), str(v))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass  # A fast file switch can abandon an in-flight asset.

    def error(self, code, message, extra_headers=None):
        self.reply(
            {
                "error": {
                    "message": str(message),
                    "type": "invalid_request_error" if code < 500 else "server_error",
                    "code": code,
                }
            },
            code,
            extra_headers=extra_headers,
        )

    def do_GET(self):
        if not self.allowed():
            return
        worker = self.server.worker
        model = {
            "id": MODEL,
            "object": "model",
            "created": 0,
            "owned_by": "local",
            "context_length": worker.ctx,
        }
        if self.path == "/performance":
            return self.reply(memory_snapshot())
        if self.path == "/favicon.ico":
            return self.reply(FAVICON_SVG, kind="image/svg+xml")
        if self.path.startswith("/preview/"):
            return self.serve_preview()
        if self.path.startswith("/control/chat_lab_file/"):
            raw_path = urlsplit(self.path).path
            m_lab = re.fullmatch(r"/control/chat_lab_file/([a-f0-9]{12,32})/([^/]+)", raw_path)
            if not m_lab:
                return self.error(404, "Unknown lab artifact")
            import chat_lab
            try:
                data, mime = chat_lab.read_artifact(m_lab.group(1), unquote(m_lab.group(2)))
            except (ValueError, FileNotFoundError) as exc:
                return self.error(404, str(exc))
            return self.reply(
                data,
                kind=mime,
                csp="default-src 'none'; sandbox; frame-ancestors 'none'",
            )
        if self.path == "/studio-assets/viewer.js":
            return self.reply(ui_bundle("viewer").encode(), kind="text/javascript; charset=utf-8", cors=True)
        if re.fullmatch(r"/studio-assets/(terminal|three|mermaid|graph)\.js", self.path):
            asset = ROOT / "ui" / "assets" / (self.path.split("/")[-1] + ".gz")
            return self.reply(asset.read_bytes(), kind="text/javascript; charset=utf-8", cors=True, gz=True)
        if urlsplit(self.path).path == "/":
            html = (ROOT / "ui" / "index.html").read_text(encoding="utf8")
            html = html.replace("__MODEL_ID__", MODEL)
            if MODEL == "gemma4":
                html = (
                    html.replace(
                        "const modelId=isQwen4?'qwen4':'cyber-tiel'",
                        "const modelId='gemma4'",
                        1,
                    )
                    .replace(
                        "const modelName=isQwen4?'Qwen4':'Cyber-Tiel'",
                        "const modelName='Gemma 4 E4B'",
                        1,
                    )
                    .replace(
                        "const chatStore=isQwen4?'warpChatsQwen4':'warpChats'",
                        "const chatStore='warpChatsGemma4'",
                        1,
                    )
                    .replace(
                        "const checkpointKey=isQwen4?'warpCheckpointQwen4':'warpCheckpoint'",
                        "const checkpointKey='warpCheckpointGemma4'",
                        1,
                    )
                    .replace(
                        "$('model').textContent=isQwen4?'Qwen4':'Cyber-Tiel Coder'",
                        "$('model').textContent='Gemma 4 E4B'",
                        1,
                    )
                    .replace(
                        "isQwen4?' · UD-Q4_K_S':' · Q4_K_XL'",
                        "' · Q4_K_M'",
                    )
                    .replace(
                        '<span class="tag">35B · A3B</span>',
                        '<span class="tag">E4B · Dense</span>',
                        1,
                    )
                )
            panel = (ROOT / "ui" / "work.html").read_text(encoding="utf8")
            css = (ROOT / "ui" / "work.css").read_text(encoding="utf8")
            js = (
                (ROOT / "ui" / "work.js")
                .read_text(encoding="utf8")
                .replace("__CONTROL__", self.server.control)
            )
            js += "\n;\n" + (ROOT / "ui" / "workspace.js").read_text(encoding="utf8")
            js += "\n;\n" + ui_bundle("studio")
            css += "\n" + ui_bundle("studio", "css")
            for ext_name in ("annotator", "chat_ext", "chat_visuals", "work_queue_snaps", "power_tools", "project_hub", "work_skills", "dialogs_ux", "shot_inspector", "brand_signature", "ui_polish"):
                ext_css = ROOT / "ui" / f"{ext_name}.css"
                ext_js = ROOT / "ui" / f"{ext_name}.js"
                if ext_css.is_file():
                    css += "\n" + ext_css.read_text(encoding="utf8")
                if ext_js.is_file():
                    js += "\n;\n" + ext_js.read_text(encoding="utf8")
            css += "\n" + (ROOT/"ui/assets/terminal.css").read_text(encoding="utf8")
            html = html.replace("</head>", "<style>" + css + "</style></head>", 1)
            html = html.replace(
                "</script></body></html>",
                "</script>" + panel + "<script>" + js + "</script></body></html>",
            )
            self.reply(html.encode(), kind="text/html; charset=utf-8", csp=(
                "default-src 'none'; connect-src 'self'; frame-src 'self' blob:; "
                "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self'; "
                f"script-src 'unsafe-inline' http://{self.headers['Host']}/studio-assets/terminal.js http://{self.headers['Host']}/studio-assets/mermaid.js http://{self.headers['Host']}/studio-assets/graph.js; "
                "style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
            ))
        elif self.path == "/health":
            self.reply(
                {
                    "status": worker.status,
                    "model": MODEL,
                    "context": worker.ctx,
                    "nativeVision": bool(getattr(worker, "native_vision", False)),
                    "encoding": getattr(worker, "encoding", None),
                    "last": worker.last,
                    "changing": self.server.runtime.transition,
                    "working": bool(self.server.work.active),
                    "goalActive": bool(getattr(self.server.work, "goal_active", None)),
                    "queued": int(getattr(worker, "_queued", 0)),
                }
            )
        elif re.fullmatch(r"(?:/reason/(?:adaptive|auto|off|[0-9]{1,6}))?/v1/models", self.path):
            self.reply({"object": "list", "data": [model]})
        elif re.fullmatch(
            r"(?:/reason/(?:adaptive|auto|off|[0-9]{1,6}))?/v1/models/" + MODEL, self.path
        ):
            self.reply(model)
        else:
            self.error(404, "Unknown route")

    def serve_preview(self):
        raw_path = urlsplit(self.path).path
        m = re.fullmatch(r"/preview/([a-f0-9]{32})/(.+)", raw_path)
        if not m:
            return self.error(404, "Unknown preview path")
        sid, rel = m.group(1), unquote(m.group(2))
        work = getattr(self.server, "work", None)
        p = work.projects.get(sid) if work and hasattr(work, "projects") else None
        if not p:
            return self.error(404, "Unknown session")
        if rel == ".viewer.html":
            host = "http://" + self.headers["Host"]
            base = host + "/preview/" + sid + "/"
            policy = (
                "default-src 'none'; sandbox allow-scripts; base-uri 'none'; form-action 'none'; frame-ancestors 'self'; "
                f"script-src {base}.bridge.js {host}/studio-assets/ 'wasm-unsafe-eval'; "
                f"connect-src {base} blob: data:; img-src {base} blob: data:; style-src 'unsafe-inline'; worker-src 'none'"
            )
            return self.reply((ROOT / "ui" / "viewer.html").read_bytes(), kind="text/html; charset=utf-8", csp=policy)
        if rel == ".bridge.js":
            return self.reply(
                (ROOT / "ui" / "preview-bridge.js").read_bytes() + b"\n;\n" + ui_bundle("frame").encode(),
                kind="text/javascript; charset=utf-8",
                cors=True,
            )
        if rel == ".extension.js":
            from webcheck import CHROME_MOCK_SCRIPT
            mock = CHROME_MOCK_SCRIPT + """
            ;(()=>{
              const src = new URL(document.currentScript.src)
              const base = new URL('./', src)
              const root = src.searchParams.get('root')
              if(root)base.pathname += root.split('/').map(encodeURIComponent).join('/')+'/'
              chrome.runtime.getURL = path=>new URL(String(path).replace(/^\\/+/,''),base).href
              window.__warpExtension = true
              addEventListener('DOMContentLoaded',()=>window.__warpFrame?.emit('extension',true))
            })()
            """
            return self.reply(mock.encode(), kind="text/javascript; charset=utf-8", cors=True)
        shot_match = re.fullmatch(r"\.shot/([A-Za-z0-9][A-Za-z0-9._-]{0,120}\.png)", rel)
        if shot_match:
            if ".." in shot_match.group(1):
                return self.error(403, "Invalid screenshot")
            shot_file = p.shots / shot_match.group(1)
            if not shot_file.is_file():
                return self.error(404, "Screenshot not found")
            return self.reply(
                shot_file.read_bytes(),
                kind="image/png",
                csp="default-src 'none'; img-src 'self'; frame-ancestors 'self'",
            )
        if Path(rel).suffix.lower()[1:] in projects.DATABASE_TYPES:
            return self.error(403, "Use the read-only table browser.")
        try:
            data = projects.read(p.draft, rel)
        except ValueError:
            return self.error(403, "Blocked preview asset")
        if data is None:
            return self.error(404, "Draft file not found")
        ext = Path(rel).suffix.lower()
        ctype = PREVIEW_TYPES.get(ext, "text/plain; charset=utf-8")
        policy = PREVIEW_CSP
        if ext == ".css" and self.headers.get("Sec-Fetch-Dest") == "style":
            data = preview_html.render_css(data,sid)
        if ext in (".htm", ".html", ".svg"):
            # Keep even direct navigation to a draft in an opaque origin.
            policy += "; sandbox allow-scripts"
        if ext in (".htm", ".html") and self.headers.get("Sec-Fetch-Dest") == "iframe":
            # Instrument rendered frames only. Keep fetches and downloads original.
            data = preview_html.render(data, sid)
            from studio_files import mock_extension
            base = mock_extension(p, rel)
            if base is not None:
                from urllib.parse import quote
                bridge = f'<script src="/preview/{sid}/.bridge.js"></script>'.encode()
                mock = f'<script src="/preview/{sid}/.extension.js?root={quote(base if base != "." else "",safe="")}"></script>'.encode()
                data = data.replace(bridge, bridge + mock, 1)
        if ext[1:] in projects.MEDIA_TYPES:
            from studio_files import media_range
            status,start,stop = media_range(len(data),self.headers.get("Range"))
            return self.reply(data[start:stop],code=status,kind=ctype,csp=policy,cors=True,
                              byte_range=(start,stop,len(data)))
        self.reply(data, kind=ctype, csp=policy, cors=True)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path.startswith("/control/"):
            return self.control()
        if self.path.startswith("/internal/ipc/"):
            return self.internal_ipc()
        if (
            self.path == "/shutdown"
            and self.headers.get("X-Warp-Control") == "shutdown"
        ):
            if (
                self.server.worker.status == "generating"
                or self.server.work.active
                or self.server.runtime.transition
            ):
                return self.error(409, "Stop generation first")
            self.reply({"status": "stopping"})
            self.server.shutdown()
            return
        route = re.fullmatch(
            r"/reason/(adaptive|auto|off|[0-9]{1,6})(?:/run/([0-9a-f]{32}))?(/v1/.*)", self.path
        )
        if route:
            self.path = route[3]
        is_responses = self.path == "/v1/responses"
        if not is_responses and self.path not in (
            "/v1/chat/completions",
            "/v1/token-count",
        ):
            return self.error(404, "Use /v1/chat/completions")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Expected application/json")
        worker = self.server.worker
        started = False

        def sse(obj):
            payload = obj if isinstance(obj, str) else chat.compact(obj)
            self.wfile.write(("data: " + payload + "\n\n").encode())
            self.wfile.flush()

        def tick():
            if started:
                self.wfile.write(b": processing\n\n")
                self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                return self.error(413, f"Expected 1 byte to {LIMIT >> 20} MiB")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise TypeError("Expected a JSON object")
            if is_responses:
                body, custom = responses.as_chat(body)
            body["_harness"] = bool(route)
            body["_run_id"] = route[2] if route and route[2] else None
            # A client-supplied project identifier must never train the predictor.
            body["_work_session"] = (self.server.work.session_for(route[2])
                                     if route and route[2] and hasattr(self.server.work, "session_for") else None)
            body["_work_cancel"] = (
                self.server.work.cancellation(route[2]) if route and route[2] else None
            )
            if route:
                eff_r = route[1]
                ov = (
                    self.server.work.live_budget_for(route[2])
                    if route[2] and body.get("stream", False) and hasattr(self.server.work, "live_budget_for")
                    else None
                )
                if ov:
                    eff_r = ov["budget"]
                    if ov.get("tokens"):
                        for tk_key in ("max_completion_tokens", "max_tokens"):
                            if tk_key in body and isinstance(body[tk_key], int):
                                body[tk_key] = ov["tokens"]
                body["enable_thinking"] = eff_r != "off"
                if eff_r == "adaptive":
                    dec = (
                        self.server.work.resolve_adaptive_budget(route[2], body)
                        if hasattr(self.server.work, "resolve_adaptive_budget")
                        else adaptive_reason.choose_work_budget(body.get("messages") or [])
                    )
                    body["reasoning_budget"] = dec["budget"]
                    body["_adaptive_decision"] = dec
                else:
                    body["reasoning_budget"] = (
                        int(eff_r) if eff_r.isdigit() else "auto"
                    )
            else:
                _apply_reasoning_effort(body)
                if body.get("reasoning_budget") == "adaptive" and body.get("enable_thinking") is True:
                    dec = adaptive_reason.choose_chat_budget(body.get("messages") or [])
                    body["reasoning_budget"] = dec["budget"]
                    body["_adaptive_decision"] = dec
            if self.path == "/v1/token-count":
                with worker.lock:
                    if (
                        self.server.runtime.transition
                        or worker is not self.server.worker
                        or worker.status != "ready"
                    ):
                        return self.error(503, "Model unavailable")
                    return self.reply(
                        {"tokens": worker.count(body), "context": worker.ctx}
                    )
            if body.get("model", MODEL) != MODEL:
                return self.error(404, "Use model " + MODEL)
            if body.get("n", 1) != 1:
                raise ValueError("Only one response supported")
            body = _apply_response_format(body)
            tools = chat.tools_for(body)
            _single_call_only(body)
            if MODEL != "gemma4":
                chat.prompt_mm(
                    body,
                    tools,
                    qwen4=MODEL == "qwen4",
                    image_encoder=(
                        (lambda _u: (None, 1, 1, "0000000000000000"))
                        if getattr(worker, "native_vision", False)
                        else None
                    ),
                )
            else:
                # Validate basic message structure for Gemma 4 light mode without Qwen4 formatting.
                raw_msgs = body.get("messages")
                if not isinstance(raw_msgs, list) or not raw_msgs:
                    raise ValueError("messages must be a nonempty list")
            stream = body.get("stream", False)
            if not stream or route or is_responses:
                body["warp_progress"] = False
            if not isinstance(stream, bool) or not isinstance(
                body.get("stream_options") or {}, dict
            ):
                raise TypeError("Invalid streaming options")
            base = {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "model": MODEL,
                "object": "chat.completion.chunk" if stream else "chat.completion",
            }
            message = {"role": "assistant", "content": ""}

            def chunk(delta, reason=None):
                sse(
                    dict(
                        **base,
                        choices=[{"index": 0, "delta": delta, "finish_reason": reason}],
                    )
                )

            def emit(delta):
                if stream:
                    chunk(delta)
                elif "reasoning_content" in delta:
                    message["reasoning_content"] = (
                        message.get("reasoning_content", "")
                        + delta["reasoning_content"]
                    )
                elif "tool_calls" in delta:
                    message["tool_calls"] = [
                        {k: v for k, v in c.items() if k != "index"}
                        for c in delta["tool_calls"]
                    ]
                    message["content"] = message["content"] or None
                else:
                    message["content"] += delta["content"]

            if worker.status in ("loading", "offline"):
                return self.error(503, "Model " + worker.status)
            review = self.headers.get("X-Warp-Preview") == "vision-review"
            no_wait = self.headers.get("X-Warp-No-Wait") == "1"
            try:
                with model_turn(self.server, worker, review, no_wait=no_wait) as acquired:
                    if not acquired:
                        return self.error(409, "Model is busy. Try visual review when Pi is idle.")
                    if (
                        self.server.runtime.transition
                        or worker is not self.server.worker
                        or worker.status != "ready"
                    ):
                        return self.error(503, "Model unavailable")
                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        started = True
                    if is_responses:
                        response = responses.Response(
                            MODEL, custom, sse if stream else None
                        )
                        response.event("created", response=response.data)
                        reason, usage = worker.run(body, tools, response.emit, tick)
                        result = response.finish(reason, usage)
                        if not stream:
                            self.reply(result)
                        return
                    if stream:
                        chunk({"role": "assistant", "content": ""})
                    reason, usage = worker.run(body, tools, emit, tick)
                    if stream:
                        chunk({}, reason)
                        if (body.get("stream_options") or {}).get("include_usage"):
                            sse(dict(**base, choices=[], usage=usage))
                        sse("[DONE]")
                    else:
                        self.reply(
                            dict(
                                **base,
                                choices=[
                                    {
                                        "index": 0,
                                        "message": message,
                                        "finish_reason": reason,
                                    }
                                ],
                                usage=usage,
                            )
                        )
            except QueueBusyError as exc:
                return self.error(
                    503, exc.message, extra_headers={"Retry-After": str(exc.retry_after)}
                )
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ) as exc:
            err_type = (
                "server_error"
                if isinstance(exc, RuntimeError)
                else "invalid_request_error"
            )
            if started:
                try:
                    if is_responses:
                        sse(
                            {
                                "type": "error",
                                "code": "server_error"
                                if isinstance(exc, RuntimeError)
                                else "invalid_request",
                                "message": str(exc),
                            }
                        )
                        return
                    sse(
                        {
                            "error": {
                                "message": str(exc),
                                "type": err_type,
                                "stats": worker.last,
                            }
                        }
                    )
                    sse("[DONE]")
                except (TimeoutError, ConnectionError):
                    pass
            else:
                self.error(500 if isinstance(exc, RuntimeError) else 400, exc)
        except (TimeoutError, ConnectionError):
            pass

    def control(self):
        if self.headers.get("Origin") != "http://" + self.headers[
            "Host"
        ] or not secrets.compare_digest(
            self.headers.get("X-Warp-Session", "").encode(),
            self.server.control.encode(),
        ):
            return self.error(403, "Reload the local page to open a control session.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            size_limit = (
                36_000_000
                if self.path == "/control/import_files"
                else 3_500_000
                if self.path in (
                    "/control/run",
                    "/control/studio_history",
                    "/control/steer",
                    "/control/chat_to_project",
                    "/control/chat_python",
                    "/control/create_file",
                    "/control/project_memory_set",
                    "/control/skill_save",
                )
                else 100_000
            )
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < size <= size_limit
            ):
                return self.error(400, "Expected a small JSON object")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise TypeError("Expected JSON object")
            if self.path == "/control/restart_server":
                if (
                    self.server.worker.status == "generating"
                    or self.server.work.active
                    or getattr(self.server.work, "goal_active", None)
                    or self.server.runtime.transition
                ):
                    return self.error(409, "Stop active generation or Pi tasks before restarting the server.")
                launch = list(getattr(self.server, "launch_argv", None) or [sys.executable, *sys.argv])
                if "--no-browser" not in launch:
                    launch.append("--no-browser")
                helper = (
                    "import os, subprocess, sys, time; "
                    "time.sleep(1.3); "
                    f"subprocess.Popen({launch!r}, cwd={str(ROOT)!r}, "
                    "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
                    "creationflags=(getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)))"
                )
                subprocess.Popen(
                    [sys.executable, "-c", helper],
                    cwd=str(ROOT),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=(
                        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                        | getattr(subprocess, "DETACHED_PROCESS", 0)
                    ),
                )
                self.reply({"restarting": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path == "/control/chat_python":
                import chat_lab
                result = chat_lab.run_python_snippet(
                    body.get("code", ""),
                    files=body.get("files"),
                    timeout_s=int(body.get("timeout_s", 20) or 20),
                )
            elif self.path.startswith("/control/studio_"):
                import studio_service
                result = studio_service.handle(self.server, self.path[len("/control/studio_"):], body)
            else:
                result = self.server.work.request(self.path[9:], body)
            self.reply(result)
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            self.error(400, str(exc))

    def internal_ipc(self):
        ipc_token = self.headers.get("X-Warp-IPC", "")
        if not ipc_token:
            return self.error(403, "IPC token required")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < size <= 65536
            ):
                return self.error(400, "Expected a small JSON object")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise TypeError("Expected JSON object")
            action = self.path[len("/internal/ipc/") :]
            if action == "cmd-approve":
                result = self.server.work.request_command_approval(ipc_token, body)
            elif action == "ask-user":
                result = self.server.work.request_user_question(ipc_token, body)
            elif action == "steer":
                result = self.server.work.pop_steering(ipc_token)
            elif action in ("goal-map", "goal-note"):
                result = self.server.work.handle_goal_ipc(ipc_token, action, body)
            elif action == "thread-read":
                result = self.server.work.handle_thread_read_ipc(ipc_token, body)
            else:
                return self.error(404, "Unknown IPC action")
            self.reply(result)
        except PermissionError as exc:
            self.error(403, str(exc))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.error(400, str(exc))


if __name__ == "__main__":
    if os.name == "nt":
        try:
            import ctypes

            _k32 = ctypes.windll.kernel32
            _hin = _k32.GetStdHandle(-10)  # STD_INPUT_HANDLE
            _mode = ctypes.c_uint32()
            if _hin not in (0, -1) and _k32.GetConsoleMode(_hin, ctypes.byref(_mode)):
                # Disable ENABLE_QUICK_EDIT_MODE (0x0040) with ENABLE_EXTENDED_FLAGS (0x0080)
                # so clicking inside the cmd window never pauses stdout/stderr and stalls inference.
                _k32.SetConsoleMode(_hin, (_mode.value & ~0x0040) | 0x0080)
        except Exception:
            pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--model")
    parser.add_argument(
        "--qwen4", metavar="TABLE", help="Qwen4 PLE shard, paired with --model BODY"
    )
    parser.add_argument(
        "--gemma4",
        action="store_true",
        help="Run Gemma 4 E4B via pascal.exe (light mode, isolated from Qwen4)",
    )
    parser.add_argument("--expert-cache", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    worker_factory = Worker
    if args.gemma4 and args.qwen4:
        parser.error("Choose either --gemma4 or --qwen4, not both")
    if args.qwen4:
        if not args.model or not all(
            Path(p).is_file() for p in (args.model, args.qwen4)
        ):
            parser.error("Qwen4 needs both --model BODY and --qwen4 TABLE")
        if args.expert_cache:
            parser.error("--expert-cache is for Cyber-Tiel only")
        MODEL = "qwen4"
    elif args.gemma4:
        if args.expert_cache:
            parser.error("--expert-cache is for Cyber-Tiel only")
        import gemma_worker

        pascal_bin = gemma_worker.default_pascal_path()
        if not pascal_bin.is_file():
            parser.error(f"pascal.exe not found: {pascal_bin}")
        model_path = Path(args.model) if args.model else gemma_worker.default_model_path()
        if not model_path.is_file():
            parser.error(f"Gemma 4 model not found: {model_path}")
        args.model = str(model_path)
        MODEL = "gemma4"
        worker_factory = gemma_worker.GemmaWorker
    if args.ctx is not None and not 1024 <= args.ctx <= 131072:
        parser.error("Choose --ctx between 1024 and 131072")
    ThreadingHTTPServer.allow_reuse_address = False
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3)
        conn.request("GET", "/health", headers={"Authorization": "Bearer " + KEY})
        info = json.load(conn.getresponse())
        if info.get("model") != MODEL:
            raise
        print("Server already running with context", info["context"])
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")
        raise SystemExit(0)
    with httpd as server:
        server.model_id = MODEL
        server.launch_argv = [sys.executable, *sys.argv]
        server.control = secrets.token_hex(32)
        server.work = Workbench(server)
        server.runtime = runtime.Runtime(server, args, worker_factory)
        url = f"http://127.0.0.1:{args.port}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.work.stop()
            if hasattr(server,"studio"):
                server.studio.close()
            server.work.vision.close()
            server.runtime.close()
