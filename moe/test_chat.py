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


if __name__ == "__main__":
    unittest.main()
