"""Offline HTTP/SSE protocol & integration test suite for WarpDrive61 x Hermes.

Uses a real ``ThreadingHTTPServer`` + ``server.Handler`` backed by a scripted
mock ``server.Worker`` (zero GPU, zero network, zero third-party packages).
"""

from __future__ import annotations

import array
import base64
from collections import OrderedDict
import http.client
import json
import os
from pathlib import Path
import queue
import secrets
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

import chat
import server
import wsl_bridge

LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_ticket",
        "description": "Return the verification code for a ticket",
        "parameters": {
            "type": "object",
            "properties": {"ticket": {"type": "string"}},
            "required": ["ticket"],
        },
    },
}

ECHO_TOOL = {
    "type": "function",
    "function": {
        "name": "echo_note",
        "description": "Echo a note",
        "parameters": {
            "type": "object",
            "properties": {"note": {"type": "string"}, "tag": {"type": "string"}},
            "required": ["note"],
        },
    },
}


class _FakeEmbedding:
    """Stdlib-only stand-in for a numpy float32 vision embedding tensor."""

    def __init__(self, values):
        self._bytes = array.array("f", values).tobytes()

    def astype(self, _dtype, copy=False):
        return self

    def tobytes(self):
        return self._bytes


def _tiny_png_data_url() -> str:
    """Build a valid 1x1 RGB PNG data URL using stdlib only."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = b"\x00\x11\x22\x33"
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _tok_hex(piece: str | bytes) -> tuple[str, str]:
    raw = piece if isinstance(piece, bytes) else piece.encode("utf-8")
    return ("token", raw.hex())


def _split_utf8_mid_char(text: str) -> list[bytes]:
    """Split a UTF-8 string into byte slices that deliberately cut multibyte chars."""
    raw = text.encode("utf-8")
    # Alternate 1-byte and 2-byte cuts so Bengali 3-byte codepoints split mid-character.
    out = []
    i = 0
    step = 1
    while i < len(raw):
        out.append(raw[i : i + step])
        i += step
        step = 2 if step == 1 else 1
    return out


class _FakeProc:
    def poll(self):
        return None


class ScriptedWorker(server.Worker):
    """Real ``server.Worker`` wired to a scripted in-memory stdin/stdout pipe."""

    def __init__(self, *, qwen4: bool = True, ctx: int = 32768, native_vision: bool = False):
        self.lock = threading.Lock()
        self.status = "ready"
        self.ctx = ctx
        self.prior = {}
        self.qwen4 = qwen4
        self.native_vision = native_vision
        self.uploaded_images = OrderedDict()
        self._vision_encoder = None
        self._mmproj_path = None
        self.history = server.HarnessHistory(qwen4)
        self.resume = None
        self.last = {}
        self.encoding = None
        self.live_thought = ""
        self.thought_run = None
        self.seq = 0
        self.lines = queue.Queue()
        self.proc = _FakeProc()

        self.script: list = []
        self.requests: list[dict] = []
        self.cancels: list[int] = []
        self.cancel_event = threading.Event()
        self._active_cancel_end = False

    def queue_turn(self, fn_or_events):
        self.script.append(fn_or_events)

    def send(self, data: bytes):
        nl = data.index(b"\n")
        header = data[:nl].decode("ascii").split()
        rest = data[nl + 1 :]
        if len(header) == 1:
            seq = int(header[0])
            self.cancels.append(seq)
            self.cancel_event.set()
            if self._active_cancel_end:
                self._active_cancel_end = False
                self.lines.put(("end", "1", "0", "0.01", "0.01"))
            return
        seq, n_out, byte_len, budget = map(int, header[:4])
        n_imgs = int(header[4]) if len(header) >= 5 else 0
        prompt_bytes = rest[:byte_len]
        extra = rest[byte_len:]
        if n_out == 0:
            # Token-count request.
            toks = max(1, (len(prompt_bytes) + 3) // 4)
            self.lines.put(("count", str(toks)))
            return
        prompt_text = prompt_bytes.decode("utf-8")
        req = {
            "seq": seq,
            "max_tokens": n_out,
            "budget": budget,
            "n_images": n_imgs,
            "prompt": prompt_text,
            "extra": extra,
        }
        self.requests.append(req)
        if not self.script:
            raise AssertionError("ScriptedWorker received an unexpected generation request")
        handler = self.script.pop(0)
        if callable(handler):
            handler(req, self)
        else:
            for ev in handler:
                self.lines.put(ev)


def _standard_turn(
    pieces: list[str | bytes],
    *,
    prompt_toks: int = 120,
    cached: int = 40,
    cap: int = 4096,
    avail: int = 8192,
    steps: int | None = None,
    length: int = 0,
    forced: bool = False,
):
    evs: list[tuple[str, ...]] = [("begin", str(prompt_toks), str(cached), str(cap), str(avail))]
    if forced:
        evs.append(("forced",))
    for p in pieces:
        evs.append(_tok_hex(p))
    if steps is None:
        steps = max(1, len(pieces))
    evs.append(("end", str(steps), str(length), "0.05", "0.10"))
    return evs


class _TestServer(server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _BaseHermesHTTPTest(unittest.TestCase):
    model_id = "qwen4"
    api_key = ""
    native_vision = False

    def setUp(self):
        self._orig_model = server.MODEL
        self._orig_key = server.KEY
        server.MODEL = self.model_id
        server.KEY = self.api_key
        self.worker = ScriptedWorker(qwen4=(self.model_id == "qwen4"), native_vision=self.native_vision)
        self.httpd = _TestServer(("127.0.0.1", 0), server.Handler)
        self.port = self.httpd.server_address[1]
        self.httpd.worker = self.worker
        self.httpd.model_id = self.model_id
        self.httpd.control = "test-control"
        self.httpd.runtime = SimpleNamespace(transition=False)
        self.httpd.work = SimpleNamespace(
            active=False,
            goal_active=None,
            cancellation=lambda _run_id: None,
            live_budget_for=lambda _run_id: None,
        )
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)
        server.MODEL = self._orig_model
        server.KEY = self._orig_key

    def _headers(self, extra: dict | None = None) -> dict:
        hdrs = {"Content-Type": "application/json"}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _post_json(self, path: str, body: dict, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request("POST", path, json.dumps(body).encode("utf-8"), self._headers(headers))
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def _get_json(self, path: str, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            hdrs = {}
            if self.api_key:
                hdrs["Authorization"] = f"Bearer {self.api_key}"
            if headers:
                hdrs.update(headers)
            conn.request("GET", path, headers=hdrs)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def _post_sse(self, path: str, body: dict, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request("POST", path, json.dumps(body).encode("utf-8"), self._headers(headers))
            resp = conn.getresponse()
            status = resp.status
            resp_headers = dict(resp.getheaders())
            events = []
            raw_lines = []
            while True:
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8")
                raw_lines.append(text)
                if text.startswith("data: "):
                    payload = text[6:].strip()
                    if payload == "[DONE]":
                        events.append("[DONE]")
                    else:
                        events.append(json.loads(payload))
            return status, resp_headers, events
        finally:
            conn.close()


def _accumulate_sse(events: list):
    """Reassemble OpenAI SSE chunks like Hermes's ``_ToolCallAccumulator``."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason = None
    usage = None
    done = False
    error = None
    for ev in events:
        if ev == "[DONE]":
            done = True
            continue
        if isinstance(ev, dict) and "error" in ev:
            error = ev["error"]
            continue
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("content"):
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc["index"]
                cur = tool_calls.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    cur["id"] = tc["id"]
                if tc.get("type"):
                    cur["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]
    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "usage": usage,
        "done": done,
        "error": error,
    }


class TestHermesNonceRoundTrip(_BaseHermesHTTPTest):
    def test_non_streaming_lookup_ticket_round_trip(self):
        msgs = [
            {"role": "system", "content": "Call lookup_ticket exactly once, then answer with only its verification code."},
            {"role": "user", "content": "What is the verification code for ticket R61?"},
        ]
        body = {"model": "qwen4", "messages": msgs, "tools": [LOOKUP_TOOL], "stream": False, "max_tokens": 1024}

        status, _, count = self._post_json("/v1/token-count", body)
        self.assertEqual(status, 200)
        self.assertGreater(count["tokens"], 0)
        self.assertLess(count["tokens"] + 1024, count["context"])

        call_xml = "<tool_call>\n<function=lookup_ticket>\n<parameter=ticket>\nR61\n</parameter>\n</function>\n</tool_call>"
        self.worker.queue_turn(_standard_turn([call_xml]))
        status, _, data = self._post_json("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        choice = data["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        (call,) = choice["message"]["tool_calls"]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "lookup_ticket")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"ticket": "R61"})

        nonce = secrets.token_hex(5)
        msgs.extend([choice["message"], {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"code": nonce})}])
        self.worker.queue_turn(_standard_turn([nonce], prompt_toks=180, cached=120))
        status, _, data2 = self._post_json("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        choice2 = data2["choices"][0]
        self.assertEqual(choice2["finish_reason"], "stop")
        self.assertFalse(choice2["message"].get("tool_calls"))
        self.assertEqual(choice2["message"]["content"].strip(), nonce)
        self.assertEqual(data2["usage"]["prompt_tokens_details"]["cached_tokens"], 120)

    def test_streaming_lookup_ticket_round_trip_with_usage(self):
        msgs = [
            {"role": "system", "content": "Call lookup_ticket once."},
            {"role": "user", "content": "Ticket R61?"},
        ]
        body = {
            "model": "qwen4",
            "messages": msgs,
            "tools": [LOOKUP_TOOL],
            "stream": True,
            "enable_thinking": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 512,
        }
        call_xml = "<tool_call>\n<function=lookup_ticket>\n<parameter=ticket>\nR61\n</parameter>\n</function>\n</tool_call>"
        self.worker.queue_turn(_standard_turn(["plan", "</think>", call_xml], prompt_toks=140, cached=10, steps=3))
        status, hdrs, events = self._post_sse("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertIsNone(acc["error"])
        self.assertEqual(acc["finish_reason"], "tool_calls")
        self.assertEqual(acc["reasoning_content"], "plan")
        self.assertEqual(len(acc["tool_calls"]), 1)
        call = acc["tool_calls"][0]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(json.loads(call["function"]["arguments"]), {"ticket": "R61"})
        self.assertEqual(acc["usage"]["prompt_tokens"], 140)
        self.assertEqual(acc["usage"]["completion_tokens"], 3)
        self.assertEqual(acc["usage"]["prompt_tokens_details"]["cached_tokens"], 10)
        self.assertEqual(acc["usage"]["completion_tokens_details"]["reasoning_tokens"], 2)

        nonce = secrets.token_hex(5)
        assistant_msg = {"role": "assistant", "content": None, "tool_calls": acc["tool_calls"]}
        msgs.extend([assistant_msg, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"code": nonce})}])
        self.worker.queue_turn(_standard_turn(["done", "</think>", nonce], prompt_toks=200, cached=140, steps=3))
        status, _, events2 = self._post_sse("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        acc2 = _accumulate_sse(events2)
        self.assertTrue(acc2["done"])
        self.assertEqual(acc2["finish_reason"], "stop")
        self.assertEqual(acc2["content"], nonce)
        self.assertEqual(acc2["usage"]["prompt_tokens_details"]["cached_tokens"], 140)


class TestToolIdentityAndPrior(_BaseHermesHTTPTest):
    def test_reversed_same_name_tool_results_reordered_to_call_order(self):
        call1 = {"id": "call_aaa", "type": "function", "function": {"name": "lookup_ticket", "arguments": '{"ticket":"FIRST"}'}}
        call2 = {"id": "call_bbb", "type": "function", "function": {"name": "lookup_ticket", "arguments": '{"ticket":"SECOND"}'}}
        body = {
            "model": "qwen4",
            "messages": [
                {"role": "user", "content": "Lookup both."},
                {"role": "assistant", "content": None, "tool_calls": [call1, call2]},
                {"role": "tool", "tool_call_id": "call_bbb", "content": "RESULT_FOR_SECOND"},
                {"role": "tool", "tool_call_id": "call_aaa", "content": "RESULT_FOR_FIRST"},
            ],
            "tools": [LOOKUP_TOOL],
            "stream": False,
        }
        self.worker.queue_turn(_standard_turn(["ok"]))
        status, _, data = self._post_json("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        sent_prompt = self.worker.requests[-1]["prompt"]
        idx_first = sent_prompt.index("RESULT_FOR_FIRST")
        idx_second = sent_prompt.index("RESULT_FOR_SECOND")
        self.assertLess(idx_first, idx_second)

    def test_unknown_duplicate_and_missing_tool_call_id_rejected(self):
        call1 = {"id": "call_1", "type": "function", "function": {"name": "lookup_ticket", "arguments": '{"ticket":"A"}'}}
        call2 = {"id": "call_2", "type": "function", "function": {"name": "lookup_ticket", "arguments": '{"ticket":"B"}'}}
        cases = [
            (
                "unknown",
                [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "tool_calls": [call1, call2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "call_NOPE", "content": "r2"},
                ],
                "Unknown tool_call_id",
            ),
            (
                "duplicate",
                [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "tool_calls": [call1, call2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r2"},
                ],
                "Duplicate tool_call_id",
            ),
            (
                "missing",
                [
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "tool_calls": [call1, call2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                ],
                "Missing tool result",
            ),
        ]
        for label, msgs, expected in cases:
            with self.subTest(label=label):
                status, _, err = self._post_json(
                    "/v1/chat/completions",
                    {"model": "qwen4", "messages": msgs, "tools": [LOOKUP_TOOL], "stream": False},
                )
                self.assertEqual(status, 400)
                self.assertIn(expected, err["error"]["message"])

    def test_reserialized_tool_calls_with_extra_index_and_reordered_keys_hit_prior(self):
        call_xml = (
            "<tool_call>\n<function=echo_note>\n"
            "<parameter=note>\nhello\n</parameter>\n"
            "<parameter=tag>\nt1\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        msgs = [{"role": "user", "content": "Echo."}]
        self.worker.queue_turn(_standard_turn(["secret thought", "</think>", call_xml]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs, "tools": [ECHO_TOOL], "enable_thinking": True, "stream": False},
        )
        self.assertEqual(status, 200)
        emitted = data["choices"][0]["message"]["tool_calls"][0]
        # Client re-serializes with extra "index": 0 and reversed JSON argument key order.
        orig_args = json.loads(emitted["function"]["arguments"])
        reordered_args = json.dumps({"tag": orig_args["tag"], "note": orig_args["note"]})
        reserialized_call = {
            "index": 0,
            "id": emitted["id"],
            "type": "function",
            "function": {"name": "echo_note", "arguments": reordered_args},
        }
        msgs2 = [
            {"role": "user", "content": "Echo."},
            {"role": "assistant", "content": None, "tool_calls": [reserialized_call]},
            {"role": "tool", "tool_call_id": emitted["id"], "content": "done"},
        ]
        self.worker.queue_turn(_standard_turn(["final"]))
        status, _, data2 = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs2, "tools": [ECHO_TOOL], "stream": False},
        )
        self.assertEqual(status, 200)
        prompt2 = self.worker.requests[-1]["prompt"]
        self.assertIn("\x01Tsecret thought\x01F", prompt2)


class TestParallelToolCallsPolicy(_BaseHermesHTTPTest):
    def _two_calls_xml(self) -> str:
        return (
            "<tool_call><function=lookup_ticket><parameter=ticket>A</parameter></function></tool_call>\n"
            "<tool_call><function=lookup_ticket><parameter=ticket>B</parameter></function></tool_call>"
        )

    def _one_call_xml(self) -> str:
        return "<tool_call><function=lookup_ticket><parameter=ticket>A</parameter></function></tool_call>"

    def test_parallel_batch_allowed_when_true_or_omitted(self):
        for extra in ({}, {"parallel_tool_calls": True}):
            with self.subTest(extra=extra):
                self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
                body = {"model": "qwen4", "messages": [{"role": "user", "content": "both"}], "tools": [LOOKUP_TOOL], **extra}
                status, _, data = self._post_json("/v1/chat/completions", body)
                self.assertEqual(status, 200)
                choice = data["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual(len(choice["message"]["tool_calls"]), 2)

    def test_non_bool_parallel_tool_calls_returns_400_before_streaming(self):
        status, hdrs, err = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [LOOKUP_TOOL],
                "parallel_tool_calls": "false",
                "stream": True,
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("application/json", hdrs.get("Content-Type", ""))
        self.assertIn("parallel_tool_calls", err["error"]["message"])

    def test_single_call_retry_succeeds_without_leaking_batch(self):
        self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
        self.worker.queue_turn(_standard_turn([self._one_call_xml()]))
        status, _, events = self._post_sse(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "one"}],
                "tools": [LOOKUP_TOOL],
                "parallel_tool_calls": False,
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertIsNone(acc["error"])
        self.assertEqual(acc["finish_reason"], "tool_calls")
        self.assertEqual(len(acc["tool_calls"]), 1)
        self.assertEqual(json.loads(acc["tool_calls"][0]["function"]["arguments"]), {"ticket": "A"})
        self.assertEqual(len(self.worker.requests), 2)
        self.assertIn("STRICT: Output exactly ONE <tool_call>", self.worker.requests[1]["prompt"])

    def test_single_call_retry_still_multiple_fails_cleanly_and_releases_lock(self):
        # Case A: non-streaming -> HTTP 400
        self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
        self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
        status, _, err = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "one"}],
                "tools": [LOOKUP_TOOL],
                "parallel_tool_calls": False,
                "stream": False,
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("parallel_tool_calls is false", err["error"]["message"])
        self.assertFalse(self.worker.lock.locked())

        # Case B: streaming -> SSE error + [DONE], zero tool calls emitted, lock released
        self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
        self.worker.queue_turn(_standard_turn([self._two_calls_xml()]))
        status, _, events = self._post_sse(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "one"}],
                "tools": [LOOKUP_TOOL],
                "parallel_tool_calls": False,
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertIsNotNone(acc["error"])
        self.assertEqual(acc["tool_calls"], [])
        self.assertFalse(self.worker.lock.locked())

        # Subsequent valid request succeeds immediately.
        self.worker.queue_turn(_standard_turn(["recovered"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "ok"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "recovered")


class TestStreamingParityAndResilience(_BaseHermesHTTPTest):
    def test_bengali_utf8_split_mid_character_in_prose_and_tool_args(self):
        prose = "হ্যালো ওয়ার্প ড্রাইভ! "
        xml = "<tool_call><function=echo_note><parameter=note>বাংলা বার্তা পরীক্ষা ✅</parameter></function></tool_call>"
        slices = _split_utf8_mid_char(prose + xml)
        self.worker.queue_turn(_standard_turn(slices))
        status, _, events = self._post_sse(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "বাংলায় বলো"}],
                "tools": [ECHO_TOOL],
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertEqual(acc["content"], prose)
        self.assertEqual(acc["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(acc["tool_calls"][0]["function"]["arguments"]), {"note": "বাংলা বার্তা পরীক্ষা ✅"})

    def test_midstream_offline_and_malformed_tool_emit_sse_error_and_release_lock(self):
        # 1. Worker goes offline mid-stream.
        self.worker.queue_turn([("begin", "10", "0", "100", "1000"), _tok_hex("partial "), ("offline",)])
        status, _, events = self._post_sse(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        self.assertEqual(status, 200)
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertIn("Worker exited", acc["error"]["message"])
        self.assertFalse(self.worker.lock.locked())

        # Restore worker ready status & verify malformed tool_call error recovery.
        self.worker.status = "ready"
        self.worker.queue_turn(_standard_turn(["<tool_call><function=lookup_ticket>bad</tool_call>"]))
        status, _, events = self._post_sse(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "bad"}],
                "tools": [LOOKUP_TOOL],
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        acc = _accumulate_sse(events)
        self.assertTrue(acc["done"])
        self.assertIsNotNone(acc["error"])
        self.assertFalse(self.worker.lock.locked())

        # Subsequent request succeeds immediately.
        self.worker.queue_turn(_standard_turn(["healthy"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "ping"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "healthy")

    def test_client_abrupt_disconnect_cancels_worker_and_releases_lock(self):
        started = threading.Event()
        stop_feed = threading.Event()

        def stream_forever(_req, worker):
            worker._active_cancel_end = True
            worker.lines.put(("begin", "20", "0", "100", "1000"))

            def feed():
                started.set()
                while not stop_feed.is_set() and not worker.cancel_event.is_set():
                    worker.lines.put(_tok_hex("chunk "))
                    time.sleep(0.02)

            threading.Thread(target=feed, daemon=True).start()

        self.worker.queue_turn(stream_forever)
        body = json.dumps(
            {"model": "qwen4", "messages": [{"role": "user", "content": "stream"}], "stream": True}
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        sock.sendall(
            (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode("ascii")
            + body
        )
        self.assertTrue(started.wait(timeout=5))
        sock.recv(1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()

        self.assertTrue(self.worker.cancel_event.wait(timeout=5), "server did not cancel worker on disconnect")
        stop_feed.set()

        # Wait briefly for lock release after cancel completes.
        deadline = time.monotonic() + 3.0
        while self.worker.lock.locked() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(self.worker.lock.locked())

        self.worker.queue_turn(_standard_turn(["after-cancel"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "next"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "after-cancel")


class TestHarnessHistoryPlainV1(_BaseHermesHTTPTest):
    def test_plain_v1_reuses_turn1_thought_when_turn2_omits_reasoning_content(self):
        self.worker.queue_turn(_standard_turn(["deep internal plan", "</think>", "Answer 1"]))
        msgs = [{"role": "user", "content": "First question"}]
        status, _, data1 = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs, "enable_thinking": True, "stream": False},
        )
        self.assertEqual(status, 200)
        msg1 = data1["choices"][0]["message"]
        self.assertEqual(msg1["reasoning_content"], "deep internal plan")
        self.assertEqual(msg1["content"], "Answer 1")

        # Turn 2 omits reasoning_content (just like Hermes without reasoning_echo).
        msgs.extend(
            [
                {"role": "assistant", "content": "Answer 1"},
                {"role": "user", "content": "Follow up"},
            ]
        )
        self.worker.queue_turn(_standard_turn(["follow up thought", "</think>", "Answer 2"]))
        status, _, data2 = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs, "enable_thinking": True, "stream": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data2["choices"][0]["message"]["content"], "Answer 2")
        prompt2 = self.worker.requests[1]["prompt"]
        self.assertIn("\x01Tdeep internal plan\x01FAnswer 1\x01E\n", prompt2)

    def test_aux_oneshot_no_thinking_does_not_pollute_resume_or_history(self):
        saves: list[tuple[dict, dict, str | None]] = []

        class _SpyResume:
            def save(self, entries, prior, key):
                saves.append((dict(entries), dict(prior), key))

        self.worker.resume = _SpyResume()

        # 1. Normal thinking turn seeds HarnessHistory and persists via resume.save.
        self.worker.queue_turn(_standard_turn(["primary plan", "</think>", "Primary reply"]))
        msgs = [{"role": "user", "content": "Start main task"}]
        status, _, data1 = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs, "enable_thinking": True, "stream": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data1["choices"][0]["message"]["content"], "Primary reply")
        self.assertEqual(len(self.worker.history.entries), 1)
        self.assertEqual(len(saves), 1)
        snapshot_entries = list(self.worker.history.entries.items())

        # 2. One-shot auxiliary call (no thinking, <= 2 messages, non-harness, JSON mode)
        # must not touch resume.save or alter history.entries.
        self.worker.queue_turn(_standard_turn(['{"title":"Short title"}']))
        status, _, aux1 = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "Generate a concise title."},
                    {"role": "user", "content": "Conversation excerpt"},
                ],
                "enable_thinking": False,
                "response_format": {"type": "json_object"},
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(aux1["choices"][0]["message"]["content"], '{"title":"Short title"}')
        self.assertEqual(list(self.worker.history.entries.items()), snapshot_entries)
        self.assertEqual(len(saves), 1)

        # 3. Even if a one-shot auxiliary call emits a tool call, resume.save must stay skipped.
        call_xml = "<tool_call><function=lookup_ticket><parameter=ticket>AUX1</parameter></function></tool_call>"
        self.worker.queue_turn(_standard_turn([call_xml]))
        status, _, aux2 = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "Classify."},
                    {"role": "user", "content": "Ticket AUX1"},
                ],
                "tools": [LOOKUP_TOOL],
                "enable_thinking": False,
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(aux2["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(list(self.worker.history.entries.items()), snapshot_entries)
        self.assertEqual(len(saves), 1)

        # 4. Subsequent multi-turn thinking turn still reuses turn 1 history and triggers resume.save.
        msgs.extend(
            [
                {"role": "assistant", "content": "Primary reply"},
                {"role": "user", "content": "Continue main task"},
            ]
        )
        self.worker.queue_turn(_standard_turn(["second plan", "</think>", "Second reply"]))
        status, _, data2 = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": msgs, "enable_thinking": True, "stream": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data2["choices"][0]["message"]["content"], "Second reply")
        self.assertIn("\x01Tprimary plan\x01FPrimary reply\x01E\n", self.worker.requests[-1]["prompt"])
        self.assertEqual(len(self.worker.history.entries), 2)
        self.assertEqual(len(saves), 2)


class TestBudgetErrorsAuthSecurity(_BaseHermesHTTPTest):
    def test_max_tokens_and_max_completion_tokens_and_response_format(self):
        self.worker.queue_turn(_standard_turn(["a"]))
        status, _, _ = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "1"}], "max_tokens": 333, "response_format": None},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.worker.requests[-1]["max_tokens"], 333)

        self.worker.queue_turn(_standard_turn(["b"]))
        status, _, _ = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "2"}], "max_completion_tokens": 444},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.worker.requests[-1]["max_tokens"], 444)

        self.worker.queue_turn(_standard_turn(['{"ok":true}']))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "3"}],
                "response_format": {"type": "json_object"},
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], '{"ok":true}')
        json_prompt = self.worker.requests[-1]["prompt"]
        self.assertIn("single valid JSON object only", json_prompt)

        self.worker.queue_turn(_standard_turn(['{"pass":true}']))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": "You are a strict judge."},
                    {"role": "user", "content": "Grade this."},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "verdict",
                        "schema": {
                            "type": "object",
                            "properties": {"pass": {"type": "boolean"}},
                            "required": ["pass"],
                        },
                    },
                },
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], '{"pass":true}')
        schema_prompt = self.worker.requests[-1]["prompt"]
        self.assertIn("You are a strict judge.", schema_prompt)
        self.assertIn("Schema name: verdict", schema_prompt)
        self.assertIn('"required":["pass"]', schema_prompt)

        # Gemma 4 light mode receives the injected instruction cleanly without mutating caller messages.
        import gemma_worker

        orig_body = {
            "model": "gemma4",
            "messages": [{"role": "user", "content": "Return JSON"}],
            "response_format": {"type": "json_object"},
        }
        orig_snapshot = json.loads(json.dumps(orig_body))
        applied = server._apply_response_format(orig_body)
        self.assertEqual(orig_body, orig_snapshot)
        gemma_prompt = gemma_worker._format_full_prompt(gemma_worker._extract_messages(applied))
        self.assertIn("single valid JSON object only", gemma_prompt)
        self.assertIn("Return JSON", gemma_prompt)

        status, _, err = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "4"}],
                "response_format": {"type": "xml"},
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("response_format", err["error"]["message"])

        status, _, err = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "5"}],
                "n": 2,
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("Only one response", err["error"]["message"])

    def test_omitted_max_tokens_defaults_above_4096_and_honors_env(self):
        # Hermes intentionally omits max_tokens on compression summary calls
        # and rejects finish_reason="length". Default must not silently cap at 4096.
        self.worker.queue_turn(_standard_turn(["summary ok"]))
        status, _, _ = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "summarize"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.worker.requests[-1]["max_tokens"], server.DEFAULT_MAX_TOKENS)
        self.assertGreaterEqual(self.worker.requests[-1]["max_tokens"], 16384)

        old = os.environ.get("WARP_DEFAULT_MAX_TOKENS")
        try:
            os.environ["WARP_DEFAULT_MAX_TOKENS"] = "12000"
            self.worker.queue_turn(_standard_turn(["custom default"]))
            status, _, _ = self._post_json(
                "/v1/chat/completions",
                {"model": "qwen4", "messages": [{"role": "user", "content": "summarize 2"}]},
            )
            self.assertEqual(status, 200)
            self.assertEqual(self.worker.requests[-1]["max_tokens"], 12000)
        finally:
            if old is None:
                os.environ.pop("WARP_DEFAULT_MAX_TOKENS", None)
            else:
                os.environ["WARP_DEFAULT_MAX_TOKENS"] = old

    def test_payload_over_24_mib_returns_413(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str((24 << 20) + 1))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(resp.status, 413)
            self.assertIn("24 MiB", body["error"]["message"])
        finally:
            conn.close()

    def test_overflow_and_reasoning_capped_reported(self):
        self.worker.queue_turn([("overflow", "40000")])
        status, _, err = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "huge"}]},
        )
        self.assertEqual(status, 400)
        self.assertIn("40000 tokens", err["error"]["message"])

        self.worker.queue_turn(_standard_turn(["thought", "</think>", "ans"], forced=True))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {"model": "qwen4", "messages": [{"role": "user", "content": "cap"}], "enable_thinking": True},
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["usage"]["reasoning_capped"])

    def test_wrong_model_404_and_bad_host_origin_403(self):
        status, _, _ = self._post_json(
            "/v1/chat/completions",
            {"model": "gpt-99", "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 404)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", "/health", headers={"Host": "evil.example:8787"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
        finally:
            conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", "/health", headers={"Origin": "https://evil.example"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
        finally:
            conn.close()


class TestAuthEnforcement(_BaseHermesHTTPTest):
    api_key = "secret-test-key-123"

    def test_bearer_key_required_when_configured(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 401)
        finally:
            conn.close()

        status, _, data = self._get_json("/health", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(status, 401)

        status, _, data = self._get_json("/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["model"], "qwen4")


class TestMultimodalVision(_BaseHermesHTTPTest):
    native_vision = True

    def test_image_url_emits_vision_markers_and_float32_blob_header(self):
        sha = "abcdef0123456789"
        emb = _FakeEmbedding([1.0, 2.5, -3.0, 4.25])
        self.worker._encode_image = lambda _url: (emb, 2, 2, sha)
        self.worker.queue_turn(_standard_turn(["I see a pixel"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Read code:"},
                            {"type": "image_url", "image_url": {"url": _tiny_png_data_url()}},
                        ],
                    }
                ],
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "I see a pixel")
        req = self.worker.requests[-1]
        self.assertIn(f"\x01V\x01I{sha},2,2;\x01W", req["prompt"])
        self.assertEqual(req["n_images"], 1)
        nx, ny = struct.unpack("<II", req["extra"][:8])
        self.assertEqual((nx, ny), (2, 2))
        self.assertEqual(req["extra"][8:24], sha.encode("ascii"))
        self.assertEqual(req["extra"][24:], emb.tobytes())

    def test_hermes_tool_role_multimodal_image_envelope(self):
        sha = "0123456789abcdef"
        emb = _FakeEmbedding([0.5, -1.25, 3.0, 2.75])
        self.worker._encode_image = lambda _url: (emb, 2, 2, sha)
        vision_tool = {
            "type": "function",
            "function": {
                "name": "vision_analyze",
                "description": "Attach a screenshot for visual inspection",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
        self.worker.queue_turn(_standard_turn(["Button is clipped on the right"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {"role": "user", "content": "Check the screenshot layout."},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_vis1",
                                "type": "function",
                                "function": {"name": "vision_analyze", "arguments": '{"path":"shot.png"}'},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_vis1",
                        "content": [
                            {"type": "text", "text": "Captured shot.png:"},
                            {"type": "image_url", "image_url": {"url": _tiny_png_data_url()}},
                        ],
                    },
                ],
                "tools": [vision_tool],
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "Button is clipped on the right")
        req = self.worker.requests[-1]
        marker = f"\x01V\x01I{sha},2,2;\x01W"
        tool_block = req["prompt"][req["prompt"].index(chat.START + "tool\n") :]
        self.assertIn("Captured shot.png:", tool_block)
        self.assertIn(marker, tool_block)
        self.assertLess(tool_block.index(marker), tool_block.index(chat.END))
        self.assertEqual(req["n_images"], 1)
        nx, ny = struct.unpack("<II", req["extra"][:8])
        self.assertEqual((nx, ny), (2, 2))
        self.assertEqual(req["extra"][8:24], sha.encode("ascii"))
        self.assertEqual(req["extra"][24:], emb.tobytes())

    def test_plain_v1_adaptive_budget_on_short_chat_and_multimodal_image(self):
        # Short chat -> adaptive_reason.choose_chat_budget picks 512.
        self.worker.queue_turn(_standard_turn(["quick", "</think>", "Tokyo"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "Capital of Japan?"}],
                "enable_thinking": True,
                "reasoning_budget": "adaptive",
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["reasoning_content"], "quick")
        self.assertEqual(data["choices"][0]["message"]["content"], "Tokyo")
        self.assertEqual(self.worker.requests[-1]["budget"], 512)
        self.assertEqual(self.worker.last["adaptive"]["budget"], 512)

        # Multimodal image -> adaptive_reason.choose_chat_budget picks 2048.
        sha = "fedcba9876543210"
        emb = _FakeEmbedding([1.0, 0.0, -1.0, 2.0])
        self.worker._encode_image = lambda _url: (emb, 2, 2, sha)
        self.worker.queue_turn(_standard_turn(["look", "</think>", "Cat"]))
        status, _, data = self._post_json(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is this?"},
                            {"type": "image_url", "image_url": {"url": _tiny_png_data_url()}},
                        ],
                    }
                ],
                "enable_thinking": True,
                "reasoning_budget": "adaptive",
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["reasoning_content"], "look")
        self.assertEqual(data["choices"][0]["message"]["content"], "Cat")
        self.assertEqual(self.worker.requests[-1]["budget"], 2048)
        self.assertEqual(self.worker.last["adaptive"]["budget"], 2048)
        self.assertIn(f"\x01V\x01I{sha},2,2;\x01W", self.worker.requests[-1]["prompt"])


class TestReasoningEffort(_BaseHermesHTTPTest):
    def test_reasoning_effort_mapping_matrix(self):
        cases = [
            ("none", 0),
            ("off", 0),
            ("disabled", 0),
            (False, 0),
            ("minimal", 256),
            ("low", 512),
            ("medium", 1024),
            ("high", 2048),
            ("  HIGH  ", 2048),
            ("xhigh", 4096),
            ("max", 4096),
            ("ultra", 4096),
            ("auto", (1 << 64) - 1),
        ]
        for effort, expected_budget in cases:
            with self.subTest(effort=effort):
                pieces = ["ok"] if expected_budget == 0 else ["plan", "</think>", "ok"]
                self.worker.queue_turn(_standard_turn(pieces))
                body = {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "reasoning_effort": effort,
                    # Confirm "none"/"off"/"disabled"/False overrides extra_body thinking on,
                    # and active efforts override extra_body thinking off.
                    "enable_thinking": (expected_budget == 0),
                    "reasoning_budget": "adaptive" if expected_budget == 0 else 0,
                    "stream": False,
                }
                status, _, data = self._post_json("/v1/chat/completions", body)
                self.assertEqual(status, 200)
                msg = data["choices"][0]["message"]
                self.assertEqual(msg["content"], "ok")
                if expected_budget == 0:
                    self.assertNotIn("reasoning_content", msg)
                else:
                    self.assertEqual(msg["reasoning_content"], "plan")
                self.assertEqual(self.worker.requests[-1]["budget"], expected_budget)

    def test_reasoning_effort_adaptive_calls_choose_chat_budget(self):
        fake_dec = {"budget": 1536, "reason": "mocked-adaptive"}
        with patch.object(server.adaptive_reason, "choose_chat_budget", return_value=fake_dec) as mock_choose:
            self.worker.queue_turn(_standard_turn(["planned", "</think>", "done"]))
            status, _, data = self._post_json(
                "/v1/chat/completions",
                {
                    "model": "qwen4",
                    "messages": [{"role": "user", "content": "Explain briefly."}],
                    "reasoning_effort": "adaptive",
                    "stream": False,
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(data["choices"][0]["message"]["content"], "done")
        self.assertEqual(self.worker.requests[-1]["budget"], 1536)
        mock_choose.assert_called_once()

    def test_reasoning_effort_empty_and_none_ignored_preserving_existing_settings(self):
        for ignored in ("", "   ", None):
            with self.subTest(ignored=ignored):
                self.worker.queue_turn(_standard_turn(["ok"]))
                status, _, _ = self._post_json(
                    "/v1/chat/completions",
                    {
                        "model": "qwen4",
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": ignored,
                        "enable_thinking": True,
                        "reasoning_budget": 777,
                        "stream": False,
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(self.worker.requests[-1]["budget"], 777)

        # Absent reasoning_effort + adaptive with enable_thinking False or omitted keeps thinking off.
        for extra in ({"enable_thinking": False}, {}):
            with self.subTest(extra=extra):
                with patch.object(server.adaptive_reason, "choose_chat_budget") as mock_choose:
                    self.worker.queue_turn(_standard_turn(["off"]))
                    status, _, _ = self._post_json(
                        "/v1/chat/completions",
                        {
                            "model": "qwen4",
                            "messages": [{"role": "user", "content": "hi"}],
                            "reasoning_budget": "adaptive",
                            "stream": False,
                            **extra,
                        },
                    )
                self.assertEqual(status, 200)
                self.assertEqual(self.worker.requests[-1]["budget"], 0)
                mock_choose.assert_not_called()

    def test_invalid_reasoning_effort_returns_400_before_streaming(self):
        for bad in ("bogus", True, 123, ["high"]):
            with self.subTest(bad=bad):
                status, hdrs, err = self._post_json(
                    "/v1/chat/completions",
                    {
                        "model": "qwen4",
                        "messages": [{"role": "user", "content": "hi"}],
                        "reasoning_effort": bad,
                        "stream": True,
                    },
                )
                self.assertEqual(status, 400)
                self.assertIn("application/json", hdrs.get("Content-Type", ""))
                self.assertIn("reasoning_effort", err["error"]["message"])
        self.assertEqual(len(self.worker.requests), 0)

        status, _, err = self._post_json(
            "/v1/token-count",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "bogus",
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("reasoning_effort", err["error"]["message"])


class TestContentionAndBackpressure(_BaseHermesHTTPTest):
    def test_no_wait_and_max_queue_zero_return_503_with_retry_after(self):
        hold_started = threading.Event()
        release_hold = threading.Event()

        def blocking_turn(_req, worker):
            worker.lines.put(("begin", "10", "0", "100", "1000"))
            hold_started.set()
            release_hold.wait(timeout=10)
            worker.lines.put(_tok_hex("finished"))
            worker.lines.put(("end", "1", "0", "0.01", "0.05"))

        self.worker.queue_turn(blocking_turn)
        first_result = {}

        def run_first():
            first_result["res"] = self._post_json(
                "/v1/chat/completions",
                {"model": "qwen4", "messages": [{"role": "user", "content": "hold"}]},
            )

        t1 = threading.Thread(target=run_first, daemon=True)
        t1.start()
        self.assertTrue(hold_started.wait(timeout=5))

        try:
            # /health stays responsive and reports "queued".
            status, _, health = self._get_json("/health")
            self.assertEqual(status, 200)
            self.assertIn("queued", health)
            self.assertIsInstance(health["queued"], int)

            # X-Warp-No-Wait: 1 immediately returns 503 + Retry-After.
            status, hdrs, err = self._post_json(
                "/v1/chat/completions",
                {"model": "qwen4", "messages": [{"role": "user", "content": "fast"}]},
                headers={"X-Warp-No-Wait": "1"},
            )
            self.assertEqual(status, 503)
            self.assertIn("Retry-After", hdrs)

            # WARP_MAX_QUEUE=0 also immediately returns 503 + Retry-After.
            with patch.dict(os.environ, {"WARP_MAX_QUEUE": "0"}):
                status2, hdrs2, _ = self._post_json(
                    "/v1/chat/completions",
                    {"model": "qwen4", "messages": [{"role": "user", "content": "queued"}]},
                )
            self.assertEqual(status2, 503)
            self.assertIn("Retry-After", hdrs2)
        finally:
            release_hold.set()
            t1.join(timeout=10)

        status1, _, data1 = first_result["res"]
        self.assertEqual(status1, 200)
        self.assertEqual(data1["choices"][0]["message"]["content"], "finished")


class TestWslBridge(_BaseHermesHTTPTest):
    def test_bridge_relays_concurrent_get_sse_disconnect_and_refused(self):
        bridge_script = str(Path(wsl_bridge.__file__).resolve())
        worker_cmd = [sys.executable, "-u", bridge_script, "--win-stdio", "--target-port", str(self.port)]
        bridge = wsl_bridge.BridgeServer(0, self.port, worker_cmd=worker_cmd)
        bt = threading.Thread(target=bridge.serve_forever, daemon=True)
        bt.start()
        try:
            # 1. Ping/pong & Host mismatch check (bridge preserves Host: 127.0.0.1:<port>)
            rtt = bridge.mux.ping(timeout=5.0)
            self.assertGreaterEqual(rtt, 0.0)

            # 2. Concurrent /health requests using exact server Host header
            errors = []

            def hit_health():
                conn = http.client.HTTPConnection("127.0.0.1", bridge.listen_port, timeout=10)
                try:
                    conn.request("GET", "/health", headers={"Host": f"127.0.0.1:{self.port}"})
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    if resp.status != 200 or data.get("model") != "qwen4":
                        errors.append(f"bad health: {resp.status} {data}")
                except Exception as exc:
                    errors.append(str(exc))
                finally:
                    conn.close()

            threads = [threading.Thread(target=hit_health) for _ in range(3)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10)
            self.assertEqual(errors, [])

            # 3. SSE streaming through the bridge
            self.worker.queue_turn(_standard_turn(["হ্যালো", " ", "ব্রিজ"]))
            conn = http.client.HTTPConnection("127.0.0.1", bridge.listen_port, timeout=10)
            try:
                payload = json.dumps(
                    {"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "stream": True}
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    payload,
                    {"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                events = []
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    txt = line.decode("utf-8").strip()
                    if txt.startswith("data: "):
                        val = txt[6:]
                        events.append("[DONE]" if val == "[DONE]" else json.loads(val))
                acc = _accumulate_sse(events)
                self.assertTrue(acc["done"])
                self.assertEqual(acc["content"], "হ্যালো ব্রিজ")
            finally:
                conn.close()

            # 4. Connection refused on closed port keeps persistent worker healthy
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            probe.bind(("127.0.0.1", 0))
            closed_port = probe.getsockname()[1]
            probe.close()
            bad_cmd = [sys.executable, "-u", bridge_script, "--win-stdio", "--target-port", str(closed_port)]
            bad_mux = wsl_bridge.MuxClient(bad_cmd)
            try:
                with self.assertRaises(ConnectionError):
                    bad_mux.open_channel(timeout=5.0)
                bad_mux.ping(timeout=5.0)
            finally:
                bad_mux.close()

            # 5. Client disconnect propagation through bridge cancels worker
            started = threading.Event()
            stop_feed = threading.Event()

            def stream_forever(_req, worker):
                worker.cancel_event.clear()
                worker._active_cancel_end = True
                worker.lines.put(("begin", "20", "0", "100", "1000"))

                def feed():
                    started.set()
                    while not stop_feed.is_set() and not worker.cancel_event.is_set():
                        worker.lines.put(_tok_hex("tick "))
                        time.sleep(0.02)

                threading.Thread(target=feed, daemon=True).start()

            self.worker.queue_turn(stream_forever)
            body = json.dumps(
                {"model": "qwen4", "messages": [{"role": "user", "content": "hang"}], "stream": True}
            ).encode("utf-8")
            raw = socket.create_connection(("127.0.0.1", bridge.listen_port), timeout=5)
            raw.sendall(
                (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n\r\n"
                ).encode("ascii")
                + body
            )
            self.assertTrue(started.wait(timeout=5))
            raw.recv(1024)
            raw.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            raw.close()
            self.assertTrue(self.worker.cancel_event.wait(timeout=5))
            stop_feed.set()
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
