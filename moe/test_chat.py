import json
import unittest

import chat
import responses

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
