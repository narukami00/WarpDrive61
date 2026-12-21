import json
import unittest

import chat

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


if __name__ == "__main__":
    unittest.main()
