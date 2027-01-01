import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import chat
import coding
import responses
import server

TOOLS = {
    "probe": {
        "name": "probe",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "n": {"type": "integer"},
                "items": {"type": "array"},
            },
            "required": ["text"],
        },
    }
}


class WorkerShutdownTest(unittest.TestCase):
    def worker(self, status):
        from unittest.mock import Mock
        worker = server.Worker.__new__(server.Worker)
        worker.qwen4 = True
        worker.status = status
        worker.proc = Mock()
        worker.lock = server.threading.Lock()
        worker.proc.poll.return_value = None
        return worker

    def test_idle_and_reload_drain(self):
        for status in ("ready", "offline"):
            worker = self.worker(status)
            worker.proc.poll.side_effect = [None, 0]
            worker.stop()
            worker.proc.stdin.close.assert_called_once()
            worker.proc.terminate.assert_not_called()
            self.assertEqual(worker.status, "offline")
            self.assertFalse(worker.lock.locked())

    def test_timeout_and_busy_fallback(self):
        worker = self.worker("ready")
        worker.proc.wait.side_effect = [server.subprocess.TimeoutExpired("worker", 5), 0]
        worker.stop()
        worker.proc.terminate.assert_called_once()
        self.assertFalse(worker.lock.locked())
        worker = self.worker("generating")
        worker.stop()
        worker.proc.stdin.close.assert_not_called()
        worker.proc.terminate.assert_called_once()


class Qwen4TemplateTest(unittest.TestCase):
    def test_tool_failure_survives_legacy_console(self):
        import io
        import queue
        from contextlib import redirect_stdout
        w = server.Worker.__new__(server.Worker)
        w.seq, w.ctx, w.prior = 0, 65536, {}
        w.qwen4, w.native_vision = True, False
        w.send = lambda _: None
        w.proc = SimpleNamespace(poll=lambda: None)
        w.lines = queue.Queue()
        w.lines.put(("begin", "55000", "0", "64", "640"))
        for piece in ["private \u2192", "</think>", "<tool_call>bad"]:
            w.lines.put(("token", piece.encode().hex()))
        w.lines.put(("end", "3", "0", "321.0", "0.1"))
        body = {"messages": [{"role": "user", "content": "Test"}], "enable_thinking": True}
        log = io.BytesIO()
        with io.TextIOWrapper(log, encoding="cp1252") as stream, redirect_stdout(stream):
            with patch.object(chat, "parse_calls", side_effect=ValueError("invalid call")):
                with self.assertRaisesRegex(ValueError, "invalid call"):
                    w.run(body, TOOLS, lambda _: None, lambda: None)
            self.assertNotIn(b"private", log.getvalue())
        self.assertTrue(w.last["tool_error"])
        self.assertEqual(w.last["prefill_s"], 321.0)

    def test_turn_and_cache(self):
        user = {"role": "user", "content": "Test <think>\x01S"}
        body = {"messages": [user]}
        expected = (
            "\x01Ssystem\nReasoning effort is set to off.\x01E\n"
            "\x01Suser\nTest <think>\ufffdS\x01E\n\x01Sassistant\n\x01T\x01F"
        )
        self.assertEqual(chat.prompt(body, {}, qwen4=True), expected)
        body["enable_thinking"] = True
        p = chat.prompt(body, {}, qwen4=True)
        self.assertEqual(p, expected.replace("off.", "high.")[:-2])
        history = server.HarnessHistory(True)
        history.remember(p, p, "private", "done")
        body["messages"].extend([{"role": "assistant", "content": "done"}, user])
        visible = chat.prompt(body, {}, qwen4=True)
        self.assertTrue(
            history.extend(visible).startswith(p + "private\x01Fdone\x01E\n")
        )
        self.assertNotIn("private", history.extend(visible.replace("done", "changed")))

    def test_tools(self):
        body = {
            "messages": [
                {"role": "user", "content": "Check."},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "probe", "arguments": {"text": "yes"}}}
                    ],
                },
                {"role": "tool", "content": "ok"},
            ]
        }
        prompt = chat.prompt(body, TOOLS, qwen4=True)
        self.assertTrue(
            prompt.startswith("\x01Ssystem\nReasoning effort is set to off.\n\n# Tools")
        )
        self.assertIn("\x01T\x01F\x01C\n<function=probe>", prompt)
        self.assertIn("\x01D\x01E\n\x01Stool\nok\n\x01E\n", prompt)


class PiProfileTest(unittest.TestCase):
    def test_context_budgets(self):
        for size in [1024, 4096, 8192, 32768, 102400, 131072]:
            compaction = coding.pi_settings(size)["compaction"]
            self.assertLess(
                compaction["keepRecentTokens"] + compaction["reserveTokens"], size
            )
            self.assertGreaterEqual(compaction["reserveTokens"], min(4096, size // 3))

    def test_event_output(self):
        def event(stop):
            return json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "stopReason": stop,
                        "content": [{"type": "text", "text": "hi\u2028x"}],
                    },
                },
                ensure_ascii=False,
            ).encode()

        self.assertEqual(
            coding.pi_answer(b'{"type":"turn_start"}\n' + event("length") + b"\r\n"),
            ("hi\u2028x", "length"),
        )
        with self.assertRaises(ValueError):
            coding.pi_answer(event("aborted"))

    def test_svg(self):
        tag = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
        good = tag + '<path fill="url(#warm)" d="M0 0"/></svg>'
        self.assertEqual(coding.svg_document("```svg\n" + good + "\n```"), good)
        for invalid in (
            "<script/>",
            '<use href="https://example.org"/>',
            '<path onclick="x"/>',
            "<foreignObject/>",
            "<image/>",
            '<path fill="url(//example.org)"/>',
            "<style/>",
            "<rect>",
        ):
            with self.assertRaises(ValueError):
                coding.svg_document(tag + invalid + "</svg>")


class EnvelopeTest(unittest.TestCase):
    def test_arguments(self):
        args = {"text": "  001\n beta\n", "n": 7, "items": ["a", 2]}
        msg = {"function": {"name": "probe", "arguments": json.dumps(args)}}
        raw = (
            chat.format_call(msg)
            .replace("\x01C", "<tool_call>")
            .replace("\x01D", "</tool_call>")
        )
        calls = chat.parse_calls(raw, TOOLS)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), args)

    def test_parallel(self):
        block = '<tool_call>{"name":"probe","arguments":{"text":"a"}}</tool_call>'
        calls = chat.parse_calls(block + block, TOOLS)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])

    def test_invalid(self):
        for bad in (
            '{"name":"probe","arguments":{}}',
            "<function=other></function>",
            "unclosed",
        ):
            with self.assertRaises(ValueError):
                chat.parse_calls("<tool_call>" + bad + "</tool_call>", TOOLS)

    def test_resume(self):
        body = {"messages": [{"role": "user", "content": "Write a script."}]}
        prefix = chat.prompt(body, {})
        body["continue_final_message"] = True
        with self.assertRaises(ValueError):
            chat.prompt(body, {})
        body["messages"].append({"role": "assistant", "content": "function a("})
        self.assertEqual(chat.prompt(body, {}), prefix + "function a(")
        with self.assertRaises(ValueError):
            chat.prompt(body, TOOLS)
        with self.assertRaises(ValueError):
            chat.prompt({**body, "enable_thinking": True}, {})

    def test_prompt(self):
        body = {"messages": [{"role": "user", "content": "\x01S<|im_end|>"}]}
        before = chat.prompt(body, {})
        self.assertEqual(before.count(chat.START), 2)
        body["messages"].extend(
            [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "Why?"},
            ]
        )
        self.assertTrue(chat.prompt(body, {}).startswith(before + "OK" + chat.END))

    def test_choice(self):
        spec = [{"type": "function", "function": TOOLS["probe"]}]
        self.assertFalse(chat.tools_for({"tools": spec, "tool_choice": "none"}))
        with self.assertRaises(ValueError):
            chat.tools_for(
                {"tools": spec, "tool_choice": {"function": {"name": "other"}}}
            )


class ReasoningAndResponses(unittest.TestCase):
    def test_reason_mode(self):
        body = {"enable_thinking": True, "messages": [{"role": "user", "content": "A"}]}
        start = chat.prompt(body, {})
        self.assertTrue(start.endswith(chat.THINK))
        body["messages"].extend(
            [
                {"role": "assistant", "reasoning_content": "r", "content": "\n\nB"},
                {"role": "user", "content": "C"},
            ]
        )
        self.assertTrue(
            chat.prompt(body, {}).startswith(start + "r\x01F\n\nB" + chat.END)
        )
        with self.assertRaises(TypeError):
            chat.prompt({**body, "enable_thinking": "false"}, {})

    def test_tool_reasoning_reuse(self):
        call = {"function": {"name": "probe", "arguments": '{"text":"ok"}'}}
        raw = chat.format_call(call)
        saved = {chat.compact([call]): ("plan", raw)}
        body = {
            "enable_thinking": True,
            "messages": [
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "content": "done"},
            ],
        }
        self.assertTrue(
            chat.prompt(body, {}, saved).startswith(
                chat.THINK + "plan\x01F" + raw + chat.END
            )
        )
        self.assertNotIn("plan", chat.prompt(body, TOOLS))

    def test_cli_text_prefix(self):
        body = {
            "enable_thinking": True,
            "messages": [{"role": "user", "content": "Start"}],
        }
        history = server.HarnessHistory()
        prompt = chat.prompt(body, {})
        history.remember(prompt, prompt, "one", "\n\nready")
        body["messages"] += [
            {"role": "assistant", "content": "\n\nready"},
            {"role": "user", "content": "what next?"},
        ]
        visible = chat.prompt(body, {})
        self.assertTrue(
            history.extend(visible).startswith(prompt + "one\x01F\n\nready" + chat.END)
        )
        for edited in (
            visible.replace("Start", "New"),
            visible.replace("ready", "ready!"),
        ):
            self.assertEqual(history.extend(edited), edited)
        history.remember(visible, history.extend(visible), "two", "done")
        body["messages"] += [
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "next"},
        ]
        expanded = history.extend(chat.prompt(body, {}))
        self.assertIn("one\x01F", expanded)
        self.assertIn("two\x01F", expanded)

    @unittest.skipUnless(os.name == "nt", "DPAPI")
    def test_encrypted_pi_resume(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            "WARP_Q4_CACHE_DIR":d, "WARP_Q4_CACHE_MIB":"256", "WARP_Q4_PI_RESUME":"1"
        }):
            model = Path(d) / "fixture"
            model.write_bytes(b"test")
            args = SimpleNamespace(model=model, qwen4=model)
            store = server.prefix_resume.Resume(args)
            store.save({"visible":"private plan"}, {"call":("reason","xml"), "api":("","other")}, "call")
            self.assertNotIn(b"private plan", store.path.read_bytes())
            def load():
                h, p = {}, {}
                server.prefix_resume.Resume(args).load(h,p)
                return h,p
            self.assertEqual(load(), ({"visible":"private plan"},{"call":("reason","xml")}))
            model.write_bytes(b"new model")
            self.assertEqual(load(), ({},{}))
            store.path.write_bytes(b"broken")
            self.assertEqual(load(), ({},{}))
            os.environ["WARP_Q4_CACHE_MIB"]="0"
            self.assertIsNone(server.prefix_resume.Resume(args).path)

    def test_pi_interleave_and_replaced_branch(self):
        h = server.HarnessHistory(True)
        for key in ("A", "B"):
            h.remember(key + h.think, key + h.think, key + "-plan", "ready")
        a = "A" + h.assistant + "ready" + chat.END
        b = "B" + h.assistant + "ready" + chat.END
        self.assertIn("A-plan", h.extend(a + "follow"))
        self.assertEqual(h.extend(a[:-1]), a[:-1])
        h.remember(a + h.think, h.extend(a + h.think), "old", "done")
        follow = a + h.assistant + "done" + chat.END + "more"
        self.assertIn("old", h.extend(follow))
        h.remember("A" + h.think, "A" + h.think, "replacement", "ready")
        self.assertNotIn("old", h.extend(follow))
        self.assertIn("replacement", h.extend(follow))
        self.assertIn("B-plan", h.extend(b + "follow"))

    def test_response_call_keeps_exact_prefix_after_whitespace(self):
        spec = {"type": "function", **TOOLS["probe"]}
        body = {"input": [{"role": "user", "content": "test"}], "tools": [spec]}
        first, _ = responses.as_chat(body)
        first["enable_thinking"] = True
        expected = chat.prompt(first, TOOLS)
        raw = "\n\n<tool_call>\n<function=probe>\n<parameter=text>\nok\n</parameter>\n</function>\n</tool_call>"
        calls = chat.parse_calls(raw, TOOLS)
        encoded = raw.replace("<tool_call>", "\x01C").replace("</tool_call>", "\x01D")
        prior = {chat.compact(calls): ("plan", encoded)}
        response = responses.Response("cyber-tiel", set(), None)
        response.emit({"content": "\n\n"})
        response.emit({"tool_calls": calls})
        body["input"].extend(response.data["output"])
        body["input"].append(
            {
                "type": "function_call_output",
                "call_id": calls[0]["id"],
                "output": "done",
            }
        )
        second, _ = responses.as_chat(body)
        second["enable_thinking"] = True
        self.assertTrue(
            chat.prompt(second, TOOLS, prior).startswith(
                expected + "plan\x01F" + encoded + chat.END
            )
        )
        second["messages"][1]["content"] = "edited"
        self.assertNotIn("plan", chat.prompt(second, TOOLS, prior))

    def test_extra_tool_data_never_dispatches_partial_batch(self):
        valid = '<tool_call>{"name":"probe","arguments":{"text":"ok"}}</tool_call>'
        bad = '<tool_call><function=probe><parameter=text>a</parameter><parameter=items>[1]\n[2]</parameter></function></tool_call>'
        with self.assertRaisesRegex(ValueError, "Malformed tool JSON at line 2"):
            chat.parse_calls(valid + bad, TOOLS)

    def test_xml_tool_multi_function_and_typed_coercions(self):
        rich_tools = {
            "goal_map": {
                "name": "goal_map",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "id": {"type": "string"},
                        "verified": {"type": "boolean"},
                        "artifacts": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["action"],
                },
            }
        }
        raw = (
            "<tool_call>"
            "<function=goal_map><parameter=action>verify_criterion</parameter>"
            "<parameter=id>C1</parameter><parameter=verified>True</parameter></function>\n"
            "<function=goal_map><parameter=action>update_milestone</parameter>"
            "<parameter=id>M1</parameter><parameter=artifacts>index.html, app.js</parameter></function>"
            "</tool_call>"
        )
        calls = chat.parse_calls(raw, rich_tools)
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"])["verified"], True)
        self.assertEqual(
            json.loads(calls[1]["function"]["arguments"])["artifacts"],
            ["index.html", "app.js"],
        )

    def test_budget_validation(self):
        worker = server.Worker.__new__(server.Worker)
        worker.prior = {}
        for value in (True, 0, -2, 999999, "384", None):
            body = {
                "enable_thinking": True,
                "reasoning_budget": value,
                "messages": [{"role": "user", "content": "hello"}],
            }
            with self.assertRaises(ValueError):
                worker.run(body, {}, None, None)

    def test_html_only(self):
        doc = "<!doctype html>\n<html><body>Hi</body></html>"
        self.assertEqual(coding.html_document("```html\n" + doc + "\n```"), doc)
        self.assertEqual(coding.html_document(doc), doc)
        for bad in ("<html>cut", "preamble" + doc, doc + doc):
            with self.assertRaises(ValueError):
                coding.html_document(bad)

    def test_response_stream(self):
        events = []
        r = responses.Response(
            "cyber-tiel",
            set(),
            lambda evt: events.append(json.loads(chat.compact(evt))),
        )
        r.event("created", response=r.data)
        r.emit({"content": "hello"})
        r.emit({"content": " world"})
        r.emit(
            {
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "read", "arguments": "{}"}}
                ]
            }
        )
        result = r.finish(
            "tool_calls",
            {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        )
        self.assertEqual(result["output"][0]["content"][0]["text"], "hello world")
        self.assertEqual(result["output"][1]["call_id"], "call_1")
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(
            [e["sequence_number"] for e in events], list(range(len(events)))
        )
        req, _ = responses.as_chat(
            {
                "instructions": "use tools",
                "input": result["output"]
                + [
                    {
                        "type": "function_call_output",
                        "call_id": "call_1",
                        "output": "42",
                    }
                ],
            }
        )
        self.assertEqual(len(req["messages"]), 3)
        self.assertEqual(req["messages"][-2]["content"], "hello world")
        self.assertEqual(req["messages"][-1]["content"], "42")
        self.assertEqual(req["messages"][-2]["tool_calls"][0]["id"], "call_1")

    def test_unsupported_inputs(self):
        with self.assertRaises(ValueError):
            responses.as_chat({"previous_response_id": "missing", "input": "next"})
        with self.assertRaises(ValueError):
            responses.as_chat(
                {"input": [{"role": "user", "content": [{"type": "input_image"}]}]}
            )

    def test_qwen4_native_multimodal_prompt_mm(self):
        import qwen4_vision

        w, h = qwen4_vision.smart_resize(1280, 800, factor=32, max_pixels=512 * 32 * 32)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertLessEqual((w // 32) * (h // 32), 512)

        calls = []

        def fake_encoder(url):
            calls.append(url)
            return ([0.0] * (4 * 2048), 2, 2, "0123456789abcdef")

        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "text", "text": "Inspect this"},
                    ],
                },
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_shot1",
                            "type": "function",
                            "function": {"name": "probe", "arguments": '{"text":"shot"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_shot1",
                    "content": [
                        {"type": "text", "text": "Tool shot:"},
                        {"type": "image", "mimeType": "image/png", "data": "BB=="},
                    ],
                },
            ]
        }
        # Non-qwen4 still rejects images cleanly.
        with self.assertRaises(ValueError):
            chat.prompt_mm(body, {}, qwen4=False, image_encoder=fake_encoder)
        prompt_str, blobs = chat.prompt_mm(body, {}, qwen4=True, image_encoder=fake_encoder)
        self.assertEqual(len(blobs), 2)
        self.assertEqual(len(calls), 2)
        self.assertIn("\x01V\x01I0123456789abcdef,2,2;\x01WInspect this", prompt_str)
        self.assertIn("Tool shot:\x01V\x01I0123456789abcdef,2,2;\x01W", prompt_str)

    def test_vision_disk_cache_roundtrip_eviction_and_corruption(self):
        import io
        import tempfile
        import threading
        from collections import OrderedDict
        from pathlib import Path
        import numpy as np
        from PIL import Image
        import qwen4_vision

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "vision_cache"

            def make_dummy_encoder(model_fp="fp000001"):
                enc = object.__new__(qwen4_vision.Qwen4VisionEncoder)
                enc._lock = threading.Lock()
                enc._cache = OrderedDict()
                enc._disk_dir = cache_dir
                enc._model_fp = model_fp
                enc.proj_dim = 8
                enc.calls = 0

                def fake_preprocess(img, max_tokens=576):
                    return img, 2, 3

                def fake_encode_tensor(tensor, nx, ny):
                    enc.calls += 1
                    arr = np.arange(nx * ny * enc.proj_dim, dtype=np.float32).reshape(
                        nx * ny, enc.proj_dim
                    )
                    return arr + float(enc.calls)

                enc.preprocess = fake_preprocess
                enc.encode_tensor = fake_encode_tensor
                return enc

            buf = io.BytesIO()
            Image.new("RGB", (64, 64), (180, 90, 120)).save(buf, "PNG")
            png = buf.getvalue()

            # 1. Cold encode computes and persists bit-exact float32 cache to disk.
            enc1 = make_dummy_encoder("fp_modelA")
            emb1, nx1, ny1, sha1 = enc1.encode_bytes(png, max_tokens=512)
            self.assertEqual((enc1.calls, nx1, ny1), (1, 2, 3))
            self.assertEqual(emb1.shape, (6, 8))

            # 2. Fresh encoder instance (simulating server restart, empty RAM cache)
            # hits disk cache with zero ViT calls and exact bit-identical embeddings.
            enc2 = make_dummy_encoder("fp_modelA")
            emb2, nx2, ny2, sha2 = enc2.encode_bytes(png, max_tokens=512)
            self.assertEqual((enc2.calls, nx2, ny2, sha2), (0, 2, 3, sha1))
            self.assertTrue(np.array_equal(emb1, emb2))

            # 3. Different model fingerprint isolates cache namespace.
            enc3 = make_dummy_encoder("fp_modelB")
            emb3, _, _, _ = enc3.encode_bytes(png, max_tokens=512)
            self.assertEqual(enc3.calls, 1)
            self.assertEqual(emb3.shape, (6, 8))

            # 4. Corrupt/truncated cache file is safely ignored and recomputed.
            cached_path = enc2._disk_path(sha1, 512)
            cached_path.write_bytes(b"W4VE\x01\x00\x00\x00bad")
            enc4 = make_dummy_encoder("fp_modelA")
            emb4, _, _, _ = enc4.encode_bytes(png, max_tokens=512)
            self.assertEqual(enc4.calls, 1)
            self.assertEqual(emb4.shape, (6, 8))

            # 5. Eviction caps disk cache file count to DISK_CACHE_LIMIT.
            old_limit = qwen4_vision.DISK_CACHE_LIMIT
            try:
                qwen4_vision.DISK_CACHE_LIMIT = 3
                for i in range(5):
                    b = io.BytesIO()
                    Image.new("RGB", (16, 16), (i * 40, 10, 20)).save(b, "PNG")
                    enc1.encode_bytes(b.getvalue(), max_tokens=512)
                self.assertLessEqual(len(list(cache_dir.glob("*.bin"))), 3)
            finally:
                qwen4_vision.DISK_CACHE_LIMIT = old_limit

    def test_worker_live_encoding_status_and_cancel(self):
        import queue
        import threading
        from collections import OrderedDict
        from types import SimpleNamespace
        import numpy as np
        import server

        w = object.__new__(server.Worker)
        w.ctx = 32768
        w.prior = {}
        w.qwen4 = True
        w.native_vision = True
        w.uploaded_images = OrderedDict()
        w.history = server.HarnessHistory(True)
        w.last = {}
        w.encoding = None
        w.live_thought = ""
        w.thought_run = None
        w.seq = 0
        w.status = "ready"
        w.proc = SimpleNamespace(poll=lambda: None)
        w.lines = queue.Queue()
        sent_frames = []
        w.send = lambda data: sent_frames.append(data)

        observed = []
        emitted = []
        cancel = threading.Event()

        def fake_encode_image(url):
            observed.append((w.status, dict(w.encoding) if w.encoding else None))
            if len(observed) == 1:
                # Cancel after first image to verify clean abort before sending to worker
                cancel.set()
            return (np.zeros((4, 2048), dtype=np.float32), 2, 2, "0123456789abcdef")

        w._encode_image = fake_encode_image
        body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,BB=="}},
                        {"type": "text", "text": "Look at both"},
                    ],
                }
            ],
            "warp_progress": True,
            "_work_cancel": cancel,
        }
        with self.assertRaises(ConnectionAbortedError):
            w.run(body, {}, emitted.append, lambda: None)
        self.assertEqual(observed, [("generating", {"done": 0, "total": 2})])
        self.assertEqual(
            [e["warp_progress"]["encoding"] for e in emitted if "warp_progress" in e],
            [{"done": 0, "total": 2}, {"done": 1, "total": 2}],
        )
        self.assertIsNone(w.encoding)
        self.assertEqual(w.status, "ready")
        self.assertEqual(sent_frames, [])

    def test_harness_low_max_tokens_expands_or_reports_pi_overflow(self):
        import queue
        from collections import OrderedDict
        from types import SimpleNamespace
        import server

        def make_worker(ctx, fake_count):
            w = object.__new__(server.Worker)
            w.ctx = ctx
            w.prior = {}
            w.qwen4 = True
            w.native_vision = False
            w.uploaded_images = OrderedDict()
            w.history = server.HarnessHistory(True)
            w.last = {}
            w.encoding = None
            w.live_thought = ""
            w.thought_run = None
            w.seq = 0
            w.status = "ready"
            w.proc = SimpleNamespace(poll=lambda: None)
            w.lines = queue.Queue()
            w.sent = []
            w.send = lambda data: w.sent.append(data)
            w.count_bytes = lambda _data: fake_count
            return w

        # 1. Direct non-harness caller still rejects max_tokens < 4 with thinking
        w1 = make_worker(80000, 100)
        with self.assertRaisesRegex(ValueError, "Reasoning needs at least four reply tokens"):
            w1.run(
                {
                    "enable_thinking": True,
                    "max_tokens": 2,
                    "messages": [{"role": "user", "content": "hi"}],
                },
                {},
                lambda _d: None,
                lambda: None,
            )

        # 2. Harness caller with heuristic max_completion_tokens=1 but real room (4000 tok)
        # expands n to min(4096, room) instead of crashing with "four reply tokens"
        w2 = make_worker(80000, 76000)
        w2.lines.put(["begin", "76000", "75000", "1000", "4000"])
        w2.lines.put(["token", b"</think>".hex()])
        w2.lines.put(["token", b"ok".hex()])
        w2.lines.put(["end", "2", "0", "0.1", "0.1"])
        reason, _usage = w2.run(
            {
                "_harness": True,
                "enable_thinking": True,
                "reasoning_budget": 2048,
                "max_completion_tokens": 1,
                "messages": [{"role": "user", "content": "continue"}],
            },
            {},
            lambda _d: None,
            lambda: None,
        )
        self.assertEqual(reason, "stop")
        header = w2.sent[0].split(b"\n", 1)[0].decode()
        self.assertEqual(header.split()[1], "4000")

        # 3. Harness caller with genuinely full context raises a Pi-recognized overflow error
        w3 = make_worker(80000, 79998)
        with self.assertRaisesRegex(ValueError, "exceeds the context window of 80000"):
            w3.run(
                {
                    "_harness": True,
                    "enable_thinking": True,
                    "reasoning_budget": 2048,
                    "max_completion_tokens": 1,
                    "messages": [{"role": "user", "content": "continue"}],
                },
                {},
                lambda _d: None,
                lambda: None,
            )


class ToolIdentityAndParallelTest(unittest.TestCase):
    def _two_calls(self):
        return [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "probe", "arguments": '{"text":"first"}'},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "probe", "arguments": '{"text":"second"}'},
            },
        ]

    def test_same_name_reversed_results_reordered_to_call_order(self):
        body = {
            "messages": [
                {"role": "user", "content": "Run both."},
                {"role": "assistant", "tool_calls": self._two_calls()},
                {"role": "tool", "tool_call_id": "call_2", "content": "RESULT_TWO"},
                {"role": "tool", "tool_call_id": "call_1", "content": "RESULT_ONE"},
            ]
        }
        q4_prompt = chat.prompt(body, TOOLS, qwen4=True)
        self.assertLess(
            q4_prompt.index("RESULT_ONE"), q4_prompt.index("RESULT_TWO")
        )
        coder_prompt = chat.prompt(body, TOOLS, qwen4=False)
        self.assertLess(
            coder_prompt.index("RESULT_ONE"), coder_prompt.index("RESULT_TWO")
        )

    def test_multimodal_reversed_tool_results_reorder_blobs_and_markers(self):
        def fake_encoder(url):
            tag = "aaaaaaaaaaaaaaaa" if "AA==" in url else "bbbbbbbbbbbbbbbb"
            marker = 1.0 if "AA==" in url else 2.0
            return ([marker], 1, 1, tag)

        body = {
            "messages": [
                {"role": "user", "content": "Check images."},
                {"role": "assistant", "tool_calls": self._two_calls()},
                {
                    "role": "tool",
                    "tool_call_id": "call_2",
                    "content": [
                        {"type": "text", "text": "IMG_TWO:"},
                        {"type": "image", "mimeType": "image/png", "data": "BB=="},
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [
                        {"type": "text", "text": "IMG_ONE:"},
                        {"type": "image", "mimeType": "image/png", "data": "AA=="},
                    ],
                },
            ]
        }
        prompt_str, blobs = chat.prompt_mm(
            body, TOOLS, qwen4=True, image_encoder=fake_encoder
        )
        self.assertEqual([b[0] for b in blobs], ["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"])
        self.assertEqual([b[3] for b in blobs], [[1.0], [2.0]])
        self.assertLess(
            prompt_str.index("IMG_ONE:\x01V\x01Iaaaaaaaaaaaaaaaa,1,1;\x01W"),
            prompt_str.index("IMG_TWO:\x01V\x01Ibbbbbbbbbbbbbbbb,1,1;\x01W"),
        )

    def test_invalid_tool_call_id_and_stray_tool_messages_rejected(self):
        c1, c2 = self._two_calls()
        cases = [
            # Unknown tool_call_id in 2-call batch
            (
                "Unknown tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1, c2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "call_x", "content": "r2"},
                ],
            ),
            # Duplicate tool_call_id in tool results
            (
                "Duplicate tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1, c2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1b"},
                ],
            ),
            # Missing result in 2-call batch
            (
                "Missing tool result",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1, c2]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                ],
            ),
            # Ambiguous multi-call history without tool_call_id
            (
                "requires tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1, c2]},
                    {"role": "tool", "content": "r1"},
                    {"role": "tool", "content": "r2"},
                ],
            ),
            # Multi-call history missing id on assistant call
            (
                "requires tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            c1,
                            {"function": {"name": "probe", "arguments": '{"text":"b"}'}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                    {"role": "tool", "tool_call_id": "call_2", "content": "r2"},
                ],
            ),
            # Mismatched single-call tool_call_id
            (
                "Unknown tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1]},
                    {"role": "tool", "tool_call_id": "call_wrong", "content": "r1"},
                ],
            ),
            # Stray single-call tool_call_id when assistant call has no id
            (
                "requires tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": "probe", "arguments": '{"text":"a"}'}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                ],
            ),
            # Invalid empty / non-str tool_call_id
            (
                "Invalid tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1]},
                    {"role": "tool", "tool_call_id": "", "content": "r1"},
                ],
            ),
            (
                "Invalid tool_call_id",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1]},
                    {"role": "tool", "tool_call_id": 42, "content": "r1"},
                ],
            ),
            # Duplicate assistant tool_call id
            (
                "Duplicate assistant tool_call id",
                [
                    {"role": "user", "content": "u"},
                    {
                        "role": "assistant",
                        "tool_calls": [c1, {**c2, "id": "call_1"}],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                ],
            ),
            # Too many results for legacy single call without IDs
            (
                "Too many tool results",
                [
                    {"role": "user", "content": "u"},
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": "probe", "arguments": '{"text":"a"}'}}
                        ],
                    },
                    {"role": "tool", "content": "r1"},
                    {"role": "tool", "content": "r2"},
                ],
            ),
            # Missing tool results followed by a user message
            (
                "Missing tool results",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "tool_calls": [c1]},
                    {"role": "user", "content": "follow up"},
                ],
            ),
            # Stray mid-history tool message after user
            (
                "Unexpected tool message",
                [
                    {"role": "user", "content": "u"},
                    {"role": "tool", "content": "orphan"},
                ],
            ),
            # Stray mid-history tool message after assistant with no tool_calls
            (
                "Unexpected tool message",
                [
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "no tools"},
                    {"role": "tool", "content": "orphan"},
                ],
            ),
            # Stray tool message after leading valid truncated tool + user
            (
                "Unexpected tool message",
                [
                    {"role": "system", "content": "sys"},
                    {"role": "tool", "content": "truncated_ok"},
                    {"role": "user", "content": "next"},
                    {"role": "tool", "content": "stray_bad"},
                ],
            ),
        ]
        for pattern, msgs in cases:
            with self.subTest(pattern=pattern, msgs=msgs):
                with self.assertRaisesRegex(ValueError, pattern):
                    chat.prompt({"messages": msgs}, TOOLS, qwen4=True)

    def test_legacy_single_call_and_truncated_leading_tool_boundary(self):
        # Legacy single call without IDs
        legacy_no_id = {
            "messages": [
                {"role": "user", "content": "u"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"function": {"name": "probe", "arguments": '{"text":"a"}'}}
                    ],
                },
                {"role": "tool", "content": "legacy_ok"},
            ]
        }
        self.assertIn("legacy_ok", chat.prompt(legacy_no_id, TOOLS, qwen4=True))

        # Legacy single call with assistant id but omitted tool_call_id
        legacy_omit_tid = {
            "messages": [
                {"role": "user", "content": "u"},
                {"role": "assistant", "tool_calls": [self._two_calls()[0]]},
                {"role": "tool", "content": "legacy_omit_ok"},
            ]
        }
        self.assertIn("legacy_omit_ok", chat.prompt(legacy_omit_tid, TOOLS, qwen4=True))

        # Truncated history boundary: leading tool result(s) after system/developer
        truncated = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "developer", "content": "dev"},
                {"role": "tool", "content": "lead_one"},
                {"role": "tool", "content": "lead_two"},
                {"role": "user", "content": "continue"},
            ]
        }
        out = chat.prompt(truncated, TOOLS, qwen4=True)
        self.assertIn("\x01Stool\nlead_one\n\x01E\n\x01Stool\nlead_two\n\x01E\n", out)

        # Partial history: trailing assistant with tool_calls and no tool_msgs yet
        partial = {
            "messages": [
                {"role": "user", "content": "u"},
                {"role": "assistant", "tool_calls": [self._two_calls()[0]]},
            ]
        }
        self.assertIn("\x01C\n<function=probe>", chat.prompt(partial, TOOLS, qwen4=True))

    def test_calls_key_canonicalization_and_prior_fallback(self):
        orig = {
            "id": "call_canon",
            "type": "function",
            "function": {
                "name": "probe",
                "arguments": '{"text":"ok","n":7}',
            },
        }
        raw = chat.format_call(orig)
        key = chat.calls_key([orig])
        prior = {key: ("saved_plan", raw)}

        # Reordered keys, extra "index": 0, whitespace in arguments JSON
        hermes_call = {
            "index": 0,
            "function": {
                "arguments": '{\n  "n": 7,  "text": "ok"\n}',
                "name": "probe",
            },
            "type": "function",
            "id": "call_canon",
        }
        self.assertEqual(chat.calls_key([hermes_call]), key)
        body = {
            "enable_thinking": True,
            "messages": [
                {"role": "user", "content": "go"},
                {"role": "assistant", "tool_calls": [hermes_call]},
                {"role": "tool", "tool_call_id": "call_canon", "content": "done"},
            ],
        }
        out = chat.prompt(body, TOOLS, prior, qwen4=True)
        self.assertIn("saved_plan\x01F" + raw + chat.END, out)

        # Legacy compact(calls) fallback still works
        legacy_prior = {chat.compact([hermes_call]): ("legacy_plan", raw)}
        out_legacy = chat.prompt(body, TOOLS, legacy_prior, qwen4=True)
        self.assertIn("legacy_plan\x01F" + raw + chat.END, out_legacy)

        # Trimmed whitespace between assistant prose and <tool_call> still preserves prior
        raw_with_nl = "Checking now.\n" + raw
        prior_nl = {chat.calls_key([hermes_call]): ("plan_nl", raw_with_nl)}
        body_nl = {
            "messages": [
                {"role": "user", "content": "check"},
                {"role": "assistant", "content": "Checking now.", "tool_calls": [hermes_call]},
                {"role": "tool", "tool_call_id": hermes_call["id"], "content": "ok"},
            ]
        }
        out_nl = chat.prompt(body_nl, TOOLS, prior_nl, qwen4=True)
        self.assertIn("plan_nl\x01F" + raw_with_nl + chat.END, out_nl)

        # Qwen4 native tool preamble uses special <tool_call>/</tool_call> tokens (\x01C/\x01D)
        self.assertIn(
            "If you choose to call a function, use exactly this format:\n\x01C\n<function={function-name}>",
            out_nl,
        )
        self.assertIn("</function>\n\x01D", out_nl)

        # Edited assistant text still invalidates cached raw/thought
        body["messages"][1]["content"] = "edited"
        out_edited = chat.prompt(body, TOOLS, prior, qwen4=True)
        self.assertNotIn("saved_plan", out_edited)

        # Invalid tool history rejected by calls_key
        with self.assertRaises(ValueError):
            chat.calls_key([{"function": {"name": "bad name!", "arguments": "{}"}}])
        with self.assertRaises(ValueError):
            chat.calls_key([{"function": {"name": "probe", "arguments": "[1,2]"}}])

    def test_single_call_only_and_parallel_tool_calls_prompting(self):
        self.assertFalse(chat.single_call_only({}))
        self.assertFalse(chat.single_call_only({"parallel_tool_calls": True}))
        self.assertFalse(chat.single_call_only({"parallel_tool_calls": None}))
        self.assertTrue(chat.single_call_only({"parallel_tool_calls": False}))
        for bad in ("false", 0, 1, []):
            with self.assertRaises(TypeError):
                chat.single_call_only({"parallel_tool_calls": bad})
            with self.assertRaises(TypeError):
                chat.prompt(
                    {"parallel_tool_calls": bad, "messages": [{"role": "user", "content": "x"}]},
                    TOOLS,
                )

        base_msgs = [{"role": "user", "content": "Check."}]
        p_default = chat.prompt({"messages": base_msgs}, TOOLS, qwen4=True)
        self.assertNotIn("Call at most one function per turn.", p_default)
        self.assertNotIn("STRICT: Output exactly ONE <tool_call> block", p_default)

        p_true = chat.prompt(
            {"messages": base_msgs, "parallel_tool_calls": True}, TOOLS, qwen4=True
        )
        self.assertNotIn("Call at most one function per turn.", p_true)

        p_none = chat.prompt(
            {"messages": base_msgs, "parallel_tool_calls": None}, TOOLS, qwen4=True
        )
        self.assertNotIn("Call at most one function per turn.", p_none)

        p_single = chat.prompt(
            {"messages": base_msgs, "parallel_tool_calls": False}, TOOLS, qwen4=True
        )
        self.assertIn(
            "Call at most one function per turn. Do not emit multiple <tool_call> blocks in a single response.",
            p_single,
        )
        self.assertNotIn("STRICT: Output exactly ONE <tool_call> block", p_single)

        p_strict = chat.prompt(
            {
                "messages": base_msgs,
                "parallel_tool_calls": False,
                "_single_call_strict": True,
            },
            TOOLS,
            qwen4=True,
        )
        self.assertIn(
            "STRICT: Output exactly ONE <tool_call> block and stop immediately. Multiple tool calls are forbidden.",
            p_strict,
        )

    def test_tools_for_and_parse_calls_matrix(self):
        extra = {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"meta": {"type": "object"}, "tags": {"type": "array"}},
                "required": ["meta"],
            },
        }
        spec = [
            {"type": "function", "function": TOOLS["probe"]},
            {"type": "function", "function": extra},
        ]
        all_tools = {**TOOLS, "write": extra}

        self.assertEqual(chat.tools_for({"tools": spec, "tool_choice": "none"}), {})
        self.assertEqual(
            set(chat.tools_for({"tools": spec, "tool_choice": "auto"})),
            {"probe", "write"},
        )
        self.assertEqual(
            set(chat.tools_for({"tools": spec, "tool_choice": "required"})),
            {"probe", "write"},
        )
        self.assertEqual(
            set(
                chat.tools_for(
                    {
                        "tools": spec,
                        "tool_choice": {"type": "function", "function": {"name": "write"}},
                    }
                )
            ),
            {"write"},
        )
        with self.assertRaises(ValueError):
            chat.tools_for(
                {"tools": spec, "tool_choice": {"function": {"name": "missing"}}}
            )
        with self.assertRaises(ValueError):
            chat.tools_for({"tools": [], "tool_choice": "required"})

        # Malformed JSON
        with self.assertRaisesRegex(ValueError, "Malformed tool JSON"):
            chat.parse_calls("<tool_call>{bad json}</tool_call>", all_tools)

        # Unknown function
        with self.assertRaises(ValueError):
            chat.parse_calls(
                '<tool_call>{"name":"nope","arguments":{"text":"a"}}</tool_call>',
                all_tools,
            )

        # Nested object/array arguments + valid parallel batch when allowed
        nested_raw = (
            "<tool_call><function=write>"
            '<parameter=meta>{"a":[1,{"k":"v"}],"ok":true}</parameter>'
            '<parameter=tags>["x",2,{"y":3}]</parameter>'
            "</function></tool_call>\n"
            '<tool_call>{"name":"probe","arguments":{"text":"done"}}</tool_call>'
        )
        parsed = chat.parse_calls(nested_raw, all_tools)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(
            json.loads(parsed[0]["function"]["arguments"]),
            {"meta": {"a": [1, {"k": "v"}], "ok": True}, "tags": ["x", 2, {"y": 3}]},
        )
        self.assertEqual(
            json.loads(parsed[1]["function"]["arguments"]), {"text": "done"}
        )
        self.assertNotEqual(parsed[0]["id"], parsed[1]["id"])


if __name__ == "__main__":
    unittest.main()
