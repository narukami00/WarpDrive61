"""Offline unit tests for GemmaWorker, runtime isolation, and server.py --gemma4 wiring.

Strictly zero GPU: uses a tiny Python subprocess REPL matching pascal/src/main.rs's
exact stdin/stdout/stderr protocol.
"""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

MOE_DIR = Path(__file__).resolve().parent
if str(MOE_DIR) not in sys.path:
    sys.path.insert(0, str(MOE_DIR))

import chat
import gemma_worker as gw
import runtime
import server


FAKE_PASCAL_REPL = r'''
import json
import sys
import time

ctx = 16384
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--ctx" and i + 1 < len(args):
        ctx = int(args[i + 1])

# Record protocol events to a log path passed via env? Better: emit compact metadata
# inside the reply if requested with special markers.
sys.stderr.write("Loaded in 0.12s\n")
sys.stderr.flush()
sys.stdout.write(f"Gemma 4 E4B  |  {ctx} tokens  |  /file PATH   /context   /reset   /quit\n")
sys.stdout.flush()

pos = 0
turns = 0
resets = 0

while True:
    sys.stdout.write("\nYou> ")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        break
    cmd = line.strip()
    if cmd == "/quit":
        break
    if cmd == "/reset":
        pos = 0
        resets += 1
        continue
    if not cmd:
        continue
    if cmd == "/context":
        sys.stdout.write(f"Used {pos} of {ctx} positions. {ctx - pos} remain for input and output.\n")
        sys.stdout.flush()
        continue
    if cmd.startswith("/file "):
        path = cmd[6:].strip().strip('"')
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        sys.stdout.write("Question or instruction for this file (Enter to use file alone)> ")
        sys.stdout.flush()
        q = sys.stdin.readline()
        if not q:
            break
        if q.strip():
            text = text + "\n\n" + q.strip()
    else:
        text = cmd

    if "OVERFLOW_TEST" in text:
        sys.stderr.write(f"This message needs 20000 tokens, with {ctx - pos} positions left for input and output. Use /reset or a larger --ctx.\n")
        sys.stderr.flush()
        continue

    turns += 1
    sys.stdout.write("Gemma> ")
    if "THINK_TEST" in text:
        chunks = [b"<|chan", b"nel>thought\nstep ", b"1<channel|>", b"Final answer."]
    elif "UTF8_TEST" in text:
        raw = "Hello বাংলা!".encode("utf-8")
        # Split strictly inside a 3-byte UTF-8 sequence.
        chunks = [raw[:7], raw[7:9], raw[9:]]
    elif "TOOL_TEST" in text:
        chunks = [
            b"Sure! ",
            b"<tool_",
            b"call>\n<function=add>\n<parameter=a>\n2\n</parameter>\n<parameter=b>\n3\n</parameter>\n</function>\n</tool_call>",
        ]
    else:
        reply = f"reply#{turns} pos={pos} resets={resets} msg={text}"
        chunks = [reply[:10].encode("utf-8"), reply[10:].encode("utf-8")]

    out_bytes = 0
    for ch in chunks:
        sys.stdout.buffer.write(ch)
        sys.stdout.buffer.flush()
        out_bytes += len(ch)
        time.sleep(0.01)
    sys.stdout.write("\n")
    sys.stdout.flush()

    p_tok = max(1, len(text) // 4)
    d_tok = max(1, out_bytes // 4)
    pos += p_tok + d_tok
    sys.stderr.write(
        f"prompt {p_tok} in 0.050s ({p_tok/0.05:.2f} tok/s) | "
        f"decode {d_tok} in 0.040s (40.25 tok/s) | position {pos}\n"
    )
    sys.stderr.flush()
'''


def _spawn_fake_worker(ctx: int = 16384) -> tuple[gw.GemmaWorker, list[list[str]]]:
    real_popen = subprocess.Popen
    captured_cmds: list[list[str]] = []

    def fake_popen(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        # Swap pascal.exe binary for our fake Python REPL while preserving kwargs.
        return real_popen(
            [sys.executable, "-u", "-c", FAKE_PASCAL_REPL, *cmd[1:]],
            **kwargs,
        )

    args = SimpleNamespace(ctx=ctx, model="fake-gemma.gguf", pascal_exe="fake-pascal.exe")
    with mock.patch.object(gw.subprocess, "Popen", side_effect=fake_popen):
        worker = gw.GemmaWorker(args)
    return worker, captured_cmds


def _wait_ready(worker: gw.GemmaWorker, timeout: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while worker.status == "loading" and time.monotonic() < deadline:
        time.sleep(0.02)


class TestSplittersAndHoldback(unittest.TestCase):
    def test_thought_splitter_all_delimiters(self):
        cases = [
            (["plain ", "x < 5", " ok"], "", "plain x < 5 ok"),
            (["<thi", "nk>plan", "ning</th", "ink>Answer"], "planning", "Answer"),
            (["<|thought|>hmm<|/thought|>Done"], "hmm", "Done"),
            (["<|thought|>hmm<|thought|>Done"], "hmm", "Done"),
            (["<|channel>thought\nreason", "<channel|>Result"], "reason", "Result"),
        ]
        for chunks, exp_thought, exp_answer in cases:
            with self.subTest(chunks=chunks):
                thoughts: list[str] = []
                answers: list[str] = []

                def emit(d):
                    if "reasoning_content" in d:
                        thoughts.append(d["reasoning_content"])
                    if "content" in d:
                        answers.append(d["content"])

                sp = gw._ThoughtSplitter(emit)
                for c in chunks:
                    sp.feed(c)
                t, a = sp.finish()
                self.assertEqual("".join(thoughts), exp_thought)
                self.assertEqual("".join(answers), exp_answer)
                self.assertEqual(t, exp_thought)
                self.assertEqual(a, exp_answer)

    def test_holdback_preserves_tool_call_and_honors_stop(self):
        emitted: list[str] = []
        hb = gw._HoldbackStream(["STOP"], emitted.append, hold_markers=["<tool_call>"])
        hb.feed("Hello <tool_")
        hb.feed("call><function=f></function></tool_call>")
        hb.flush()
        self.assertEqual("".join(emitted), "Hello ")
        self.assertIn("<tool_call><function=f></function></tool_call>", hb.raw)

        emitted2: list[str] = []
        hb2 = gw._HoldbackStream(["END"], emitted2.append)
        hb2.feed("abc E")
        hb2.feed("ND ignored")
        hb2.flush()
        self.assertEqual("".join(emitted2), "abc ")
        self.assertEqual(hb2.raw, "abc ")
        self.assertTrue(hb2.stopped)


class TestRuntimeIsolation(unittest.TestCase):
    def test_config_file_isolated_from_qwen4_and_default(self):
        self.assertEqual(runtime.config_file(False, False).name, "engine.json")
        self.assertEqual(runtime.config_file(True, False).name, "engine-qwen4.json")
        self.assertEqual(runtime.config_file(False, True).name, "engine-gemma4.json")

    def test_initial_defaults_gemma4_ctx_16384_and_honors_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_store = Path(tmp) / "engine.json"
            with mock.patch.object(runtime, "STORE", fake_store):
                # Write a Qwen4 config that MUST NOT leak into Gemma 4.
                runtime.config_file(True).write_text(
                    json.dumps(
                        {
                            "ctx": 81920,
                            "threads": 8,
                            "batch": 0,
                            "gpu": -1,
                            "expert_cache": False,
                            "lazy": False,
                        }
                    ),
                    encoding="utf8",
                )
                g_args = SimpleNamespace(ctx=None, qwen4=None, gemma4=True, expert_cache=False)
                self.assertEqual(runtime.initial(g_args)["ctx"], 16384)
                g_override = SimpleNamespace(ctx=65536, qwen4=None, gemma4=True, expert_cache=False)
                self.assertEqual(runtime.initial(g_override)["ctx"], 65536)
                with self.assertRaises(ValueError):
                    runtime.validate(
                        {
                            "ctx": 16384,
                            "threads": 4,
                            "batch": 0,
                            "gpu": -1,
                            "expert_cache": True,
                            "lazy": False,
                        },
                        gemma4=True,
                    )


class TestGemmaWorkerREPL(unittest.TestCase):
    def setUp(self):
        self.worker, self.cmds = _spawn_fake_worker(ctx=16384)
        _wait_ready(self.worker)
        self.assertEqual(self.worker.status, "ready")

    def tearDown(self):
        self.worker.stop()

    def test_startup_flags_and_live_utf8_streaming(self):
        self.assertIn("--model", self.cmds[0])
        self.assertIn("--ctx", self.cmds[0])
        self.assertIn("16384", self.cmds[0])
        self.assertIn("-n", self.cmds[0])
        self.assertFalse(self.worker.native_vision)
        self.assertIsNone(self.worker.encoding)

        events: list[dict] = []
        reason, usage = self.worker.run(
            {"messages": [{"role": "user", "content": "UTF8_TEST"}]},
            {},
            events.append,
            lambda: None,
        )
        self.assertEqual(reason, "stop")
        combined = "".join(e.get("content", "") for e in events)
        self.assertEqual(combined, "Hello বাংলা!")
        self.assertEqual(self.worker.last["tok_s"], 40.25)
        self.assertGreater(self.worker.last["generated"], 0)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(self.worker.status, "ready")

    def test_multiturn_kv_continuation_and_reset_on_divergence(self):
        e1: list[dict] = []
        m1 = [{"role": "user", "content": "first message"}]
        self.worker.run({"messages": m1}, {}, e1.append, lambda: None)
        out1 = "".join(e.get("content", "") for e in e1)
        self.assertIn("pos=0 resets=0", out1)

        # Strict extension reuses KV without /reset!
        e2: list[dict] = []
        m2 = m1 + [
            {"role": "assistant", "content": out1},
            {"role": "user", "content": "follow up"},
        ]
        _, u2 = self.worker.run({"messages": m2}, {}, e2.append, lambda: None)
        out2 = "".join(e.get("content", "") for e in e2)
        self.assertIn("resets=0", out2)
        self.assertNotIn("pos=0", out2)
        self.assertGreater(u2["prompt_tokens_details"]["cached_tokens"], 0)

        # New conversation triggers /reset and drops cached_tokens to 0.
        e3: list[dict] = []
        _, u3 = self.worker.run(
            {"messages": [{"role": "user", "content": "brand new chat"}]},
            {},
            e3.append,
            lambda: None,
        )
        out3 = "".join(e.get("content", "") for e in e3)
        self.assertIn("pos=0 resets=1", out3)
        self.assertEqual(u3["prompt_tokens_details"]["cached_tokens"], 0)

    def test_multiline_and_slash_prefixed_use_file_transport(self):
        events: list[dict] = []
        msg = "/reset\nline two\nline three"
        self.worker.run(
            {"messages": [{"role": "user", "content": msg}]},
            {},
            events.append,
            lambda: None,
        )
        out = "".join(e.get("content", "") for e in events)
        self.assertIn("resets=0", out)
        self.assertIn("line two\nline three", out)

    def test_thought_tags_split_to_reasoning_content(self):
        events: list[dict] = []
        self.worker.run(
            {"messages": [{"role": "user", "content": "THINK_TEST"}]},
            {},
            events.append,
            lambda: None,
        )
        reasoning = "".join(e.get("reasoning_content", "") for e in events)
        answer = "".join(e.get("content", "") for e in events)
        self.assertEqual(reasoning, "step 1")
        self.assertEqual(answer, "Final answer.")

    def test_overflow_raises_value_error_and_stays_ready(self):
        with self.assertRaises(ValueError) as ctx:
            self.worker.run(
                {"messages": [{"role": "user", "content": "OVERFLOW_TEST"}]},
                {},
                lambda _d: None,
                lambda: None,
            )
        self.assertIn("20000", str(ctx.exception))
        self.assertEqual(self.worker.status, "ready")

    def test_tool_call_parsing_and_stop(self):
        body = {
            "messages": [{"role": "user", "content": "TOOL_TEST"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "integer"},
                                "b": {"type": "integer"},
                            },
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
        }
        tools = chat.tools_for(body)
        events: list[dict] = []
        reason, _ = self.worker.run(body, tools, events.append, lambda: None)
        self.assertEqual(reason, "tool_calls")
        tc = [e["tool_calls"] for e in events if "tool_calls" in e]
        self.assertEqual(len(tc), 1)
        self.assertEqual(tc[0][0]["function"]["name"], "add")
        self.assertEqual(json.loads(tc[0][0]["function"]["arguments"]), {"a": 2, "b": 3})

        self.worker.stop()
        self.assertEqual(self.worker.status, "offline")
        self.assertIsNotNone(self.worker.proc.poll())


class TestServerGemma4Integration(unittest.TestCase):
    def setUp(self):
        self.old_model = server.MODEL
        server.MODEL = "gemma4"
        self.worker, _ = _spawn_fake_worker(ctx=16384)
        _wait_ready(self.worker)
        self.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.httpd.worker = self.worker
        self.httpd.control = "a" * 64
        self.httpd.model_id = "gemma4"
        self.httpd.runtime = SimpleNamespace(transition=False)
        self.httpd.work = SimpleNamespace(
            active=False,
            goal_active=None,
            cancellation=lambda _rid: None,
        )
        self.port = self.httpd.server_port
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.worker.stop()
        server.MODEL = self.old_model

    def _req(self, method: str, path: str, body: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(payload))
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return resp.status, raw

    def test_health_ui_token_count_and_chat_completions(self):
        status, raw = self._req("GET", "/health")
        self.assertEqual(status, 200)
        info = json.loads(raw)
        self.assertEqual(info["model"], "gemma4")
        self.assertEqual(info["context"], 16384)
        self.assertFalse(info["nativeVision"])

        status, html = self._req("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("const modelId='gemma4'", html)
        self.assertIn("const modelName='Gemma 4 E4B'", html)
        self.assertIn("const chatStore='warpChatsGemma4'", html)

        status, raw = self._req(
            "POST",
            "/v1/token-count",
            {"messages": [{"role": "user", "content": "hello world"}]},
        )
        self.assertEqual(status, 200)
        self.assertGreater(json.loads(raw)["tokens"], 0)

        # Non-streaming chat completion
        status, raw = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4",
                "messages": [{"role": "user", "content": "hi there"}],
                "stream": False,
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw)
        self.assertEqual(data["model"], "gemma4")
        self.assertIn("hi there", data["choices"][0]["message"]["content"])

        # Streaming SSE chat completion
        status, sse_body = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gemma4",
                "messages": [{"role": "user", "content": "stream test"}],
                "stream": True,
            },
        )
        self.assertEqual(status, 200)
        self.assertIn("data: [DONE]", sse_body)
        self.assertIn("stream test", sse_body)


if __name__ == "__main__":
    unittest.main()
