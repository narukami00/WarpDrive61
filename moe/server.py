"""Single-GPU loopback server. Python 3.10+, no pip dependencies."""

from collections import OrderedDict
import argparse
import codecs
import json
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chat
import responses
import runtime
import prefix_resume
from workbench import Workbench

ROOT = Path(__file__).resolve().parent
MODEL = "cyber-tiel"
KEY = os.getenv("WARP_API_KEY", "")
LIMIT = 4 << 20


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

    def __init__(self, args):
        self.lock = threading.Lock()
        self.status = "loading"
        self.ctx = args.ctx
        self.prior = {}
        self.qwen4 = bool(getattr(args, "qwen4", None))
        self.history = HarnessHistory(self.qwen4)
        self.resume = prefix_resume.Resume(args) if self.qwen4 else None
        if self.resume:
            self.resume.load(self.history.entries, self.prior)
        self.last = {}
        self.seq = 0
        self.lines = queue.Queue()
        exe = "warp-qwen4.exe" if self.qwen4 else "warp-moe.exe"
        cmd = [ROOT / "target/release" / exe, "--worker", *runtime.flags(args)]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        threading.Thread(target=self.diagnostics, args=(args.log,), daemon=True).start()
        threading.Thread(target=self.read, daemon=True).start()

    def diagnostics(self, log):
        for line in self.proc.stderr:
            msg = line.decode("utf8", "replace").strip()[:500]
            log.append(msg)
            print(msg, file=sys.stderr, flush=True)

    def stop(self):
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
            if line.startswith(b"ready "):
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
        prompt = chat.prompt(body, chat.tools_for(body), self.prior, qwen4=self.qwen4)
        return self.count_bytes(prompt.encode())

    def count_bytes(self, data):
        self.seq += 1
        self.send(f"{self.seq} 0 {len(data)} 0\n".encode() + data)
        event, *args = self.lines.get()
        if event != "count":
            raise RuntimeError("Tokenizer unavailable")
        return int(args[0])

    def run(self, body, tools, emit, tick):
        visible = chat.prompt(body, tools, self.prior, qwen4=self.qwen4)
        harness = body.get("_harness") and chat.thinking(body)
        native = self.history.extend(visible) if harness else visible
        data = native.encode()
        n = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        if n < 1 or n > 131072:
            raise ValueError("Invalid token limit")
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or any(
            not isinstance(s, str) or not s for s in stops
        ):
            raise ValueError("Invalid stop sequences")
        thinking = chat.thinking(body)
        budget = body.get("reasoning_budget", "auto") if thinking else 0
        if budget == "auto":
            budget = 2**64 - 1
        elif type(budget) is not int or not int(thinking) <= budget <= 131072:
            raise ValueError("Use auto or a positive reasoning budget")
        if thinking and n < 4:
            raise ValueError("Reasoning needs at least four reply tokens")
        # The worker caps the requested output to available space. Keep
        # the warm prefix unless it would leave too little usable reply.
        reserve = min(n, 512)
        if native != visible and self.count_bytes(data) + reserve > self.ctx:
            native = visible
            data = native.encode()
        self.seq += 1
        cancel = body.get("_work_cancel")
        if cancel is not None and cancel.is_set():
            raise ConnectionAbortedError("Stopped Work request")
        self.status = "generating"
        self.send(f"{self.seq} {n} {len(data)} {budget}\n".encode() + data)
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        forced = False
        thought = ""
        thought_tokens = 0
        raw = ""
        sent = 0
        done = stopped = False
        marker = "<tool_call>"
        guards = stops + ([marker] if tools else [])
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
                        f"Prompt uses {args[0]} tokens, context is {self.ctx}"
                    )
                if event == "begin":
                    total, cached, cap, available = map(int, args)
                    self.last = {
                        "prompt": total,
                        "cached": cached,
                        "processed": cached,
                        "budget": cap,
                        "available": available,
                        "generated": 0,
                        "reasoning": 0,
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
                            if not body.get("_harness"):
                                emit({"reasoning_content": piece})
                        continue
                    raw += piece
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
            if calls:
                reason = "tool_calls"
                self.prior[chat.compact(calls)] = (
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
            if harness and reason == "stop" and not stopped and raw and thought_tokens:
                self.history.remember(visible, native, thought, raw)
            if body.get("_harness") and getattr(self, "resume", None):
                key = chat.compact(calls) if calls else None
                if key or (harness and reason == "stop" and not stopped and raw and thought_tokens):
                    self.resume.save(self.history.entries, self.prior, key)
            self.last["calls"] = [c["function"]["name"] for c in calls]
            print(chat.compact(self.last), flush=True)
            return reason, usage
        finally:
            if not done and self.proc.poll() is None:
                self.send(f"{self.seq}\n".encode())
                while self.lines.get()[0] not in ("end", "overflow", "offline"):
                    pass
            self.status = "ready" if self.proc.poll() is None else "offline"


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if (
            self.path not in ("/health", "/control/state", "/control/engine")
            or code != 200
        ):
            super().log_request(code, size)

    def allowed(self):
        port = self.server.server_port
        hosts = [f"{h}:{port}" for h in ("localhost", "127.0.0.1")]
        if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in [
            None,
            *("http://" + h for h in hosts),
        ]:
            self.send_error(403)
            return False
        if (
            KEY
            and self.path != "/"
            and self.headers.get("Authorization") != "Bearer " + KEY
        ):
            self.error(401, "API key required")
            return False
        return True

    def reply(self, data, code=200, kind="application/json"):
        if not isinstance(data, bytes):
            data = chat.compact(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; frame-src 'self' blob:; img-src data: blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(
            {
                "error": {
                    "message": str(message),
                    "type": "invalid_request_error" if code < 500 else "server_error",
                    "code": code,
                }
            },
            code,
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
        if self.path == "/":
            html = (ROOT / "ui" / "index.html").read_text(encoding="utf8")
            html = html.replace("__MODEL_ID__", MODEL)
            panel = (ROOT / "ui" / "work.html").read_text(encoding="utf8")
            css = (ROOT / "ui" / "work.css").read_text(encoding="utf8")
            js = (
                (ROOT / "ui" / "work.js")
                .read_text(encoding="utf8")
                .replace("__CONTROL__", self.server.control)
            )
            html = html.replace("</head>", "<style>" + css + "</style></head>", 1)
            html = html.replace(
                "</script></body></html>",
                "</script>" + panel + "<script>" + js + "</script></body></html>",
            )
            self.reply(html.encode(), kind="text/html; charset=utf-8")
        elif self.path == "/health":
            self.reply(
                {
                    "status": worker.status,
                    "model": MODEL,
                    "context": worker.ctx,
                    "last": worker.last,
                    "changing": self.server.runtime.transition,
                    "working": bool(self.server.work.active),
                }
            )
        elif re.fullmatch(r"(?:/reason/(?:auto|off|[0-9]{1,6}))?/v1/models", self.path):
            self.reply({"object": "list", "data": [model]})
        elif re.fullmatch(
            r"(?:/reason/(?:auto|off|[0-9]{1,6}))?/v1/models/" + MODEL, self.path
        ):
            self.reply(model)
        else:
            self.error(404, "Unknown route")

    def do_POST(self):
        if not self.allowed():
            return
        if self.path.startswith("/control/"):
            return self.control()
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
            r"/reason/(auto|off|[0-9]{1,6})(?:/run/([0-9a-f]{32}))?(/v1/.*)", self.path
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

        def tick():
            if started:
                self.wfile.write(b": processing\n\n")

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                return self.error(413, "Expected 1 byte to 4 MiB")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise TypeError("Expected a JSON object")
            if is_responses:
                body, custom = responses.as_chat(body)
            body["_harness"] = bool(route)
            body["_work_cancel"] = (
                self.server.work.cancellation(route[2]) if route and route[2] else None
            )
            if route:
                body["enable_thinking"] = route[1] != "off"
                body["reasoning_budget"] = (
                    int(route[1]) if route[1].isdigit() else "auto"
                )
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
            if (
                body.get("n", 1) != 1
                or body.get("response_format", {}).get("type", "text") != "text"
            ):
                raise ValueError("Only one text response supported")
            tools = chat.tools_for(body)
            chat.prompt(body, tools, qwen4=MODEL == "qwen4")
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
            with worker.lock:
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
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            RuntimeError,
            OverflowError,
        ) as exc:
            if started:
                if is_responses:
                    sse(
                        {
                            "type": "error",
                            "code": "invalid_request",
                            "message": str(exc),
                        }
                    )
                    return
                sse({"error": {"message": str(exc)}})
                sse("[DONE]")
            else:
                self.error(400, exc)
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
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < size <= 100000
            ):
                return self.error(400, "Expected a small JSON object")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise TypeError("Expected JSON object")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--model")
    parser.add_argument(
        "--qwen4", metavar="TABLE", help="Qwen4 PLE shard, paired with --model BODY"
    )
    parser.add_argument("--expert-cache", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.qwen4:
        if not args.model or not all(
            Path(p).is_file() for p in (args.model, args.qwen4)
        ):
            parser.error("Qwen4 needs both --model BODY and --qwen4 TABLE")
        if args.expert_cache:
            parser.error("--expert-cache is for Cyber-Tiel only")
        MODEL = "qwen4"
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
        server.control = secrets.token_hex(32)
        server.work = Workbench(server)
        server.runtime = runtime.Runtime(server, args, Worker)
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
            server.runtime.close()
