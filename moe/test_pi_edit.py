"""Drive installed Pi through the Warp parser and a scripted local SSE endpoint."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest

import chat
import workbench


ORIGINAL = b'class Game {\r\n  constructor() {\r\n  }\r\n}\r\n'
UPDATED = ORIGINAL.replace(b'() {', b'() {\r\n    this.showTitle("Play");')
WRITE = """<tool_call><function=write><parameter=path>other.js</parameter>
<parameter=content>const x=1;</parameter></function></tool_call>"""
BAD = """<tool_call><function=edit><parameter=path>Game.js</parameter>
<parameter=edits>[{"oldText":"foo","newText":"this.x="hello";"}]</parameter>
</function></tool_call>"""
FLAT = """<tool_call>
<function=edit>
<parameter=path>Game.js</parameter>
<parameter=oldText>
  constructor() {
  }
</parameter>
<parameter=newText>
  constructor() {
    this.showTitle("Play");
  }
</parameter>
</function>
</tool_call>"""


class Scripted(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tools = chat.tools_for(body)
        n = len(self.server.requests)
        self.server.requests.append(body)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def chunk(delta, reason=None):
            data = dict(id="chatcmpl-t", object="chat.completion.chunk", created=1,
                        model="qwen4", choices=[dict(index=0, delta=delta, finish_reason=reason)])
            self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())

        chunk({"role": "assistant", "content": ""})
        if n < len(self.server.script):
            calls = chat.parse_calls(self.server.script[n], tools)
            chunk({"tool_calls": [dict(index=i, **c) for i, c in enumerate(calls)]})
            chunk({}, "tool_calls")
        else:
            chunk({"content": "Done."})
            chunk({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


@unittest.skipUnless(workbench.pi_install(), "Requires Pi CLI")
class PiEdit(unittest.TestCase):
    def replay(self, script, steps=12, mode="build"):
        with tempfile.TemporaryDirectory() as d, ThreadingHTTPServer(("127.0.0.1", 0), Scripted) as s:
            root = Path(d).resolve() / "project"
            root.mkdir()
            (root / "Game.js").write_bytes(ORIGINAL)
            w = workbench.Workbench(SimpleNamespace(), root.parent / "private")
            project = w.add(root)
            opt = dict(mode=mode, tokens=1024, budget="256", allowed=[], requirements=[])
            s.requests, s.script = [], script
            threading.Thread(target=s.serve_forever, daemon=True).start()
            try:
                args, env = workbench.command(project, opt, "Check Game.js", s.server_port,
                                              32768, steps, model="qwen4")
                res = subprocess.run(args, cwd=project.draft, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
            finally:
                s.shutdown()
            self.assertEqual((root / "Game.js").read_bytes(), ORIGINAL)
            self.assertFalse((project.draft / "other.js").exists())
            self.assertTrue(s.requests, res.stderr)
            schema = chat.tools_for(s.requests[0])["edit"]["parameters"]["properties"]
            self.assertEqual(set(schema), {"path", "oldText", "newText"})
            return s.requests, (project.draft / "Game.js").read_bytes(), res

    def test_bad_batch_retries_in_process(self):
        requests, result, proc = self.replay([WRITE + BAD, FLAT])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(requests), 3)
        for m in requests[1]["messages"][-2:]:
            self.assertIn("literal code", m["content"])
            self.assertNotIn("Received arguments", m["content"])
        self.assertEqual(result, UPDATED)

    def test_bad_edits_respect_budget(self):
        requests, result, proc = self.replay([BAD, BAD, FLAT], steps=2)
        self.assertEqual(len(requests), 2, proc.stderr)
        self.assertIn(b"Tool budget reached", proc.stderr)
        self.assertEqual(result, ORIGINAL)

    def test_old_session_can_still_send_valid_batch(self):
        edits = json.dumps([{"oldText": "  constructor() {\n  }",
                             "newText": '  constructor() {\n    this.showTitle("Play");\n  }'}])
        legacy = BAD.split("<parameter=edits>")[0] + "<parameter=edits>" + edits + "</parameter></function></tool_call>"
        requests, result, _ = self.replay([legacy])
        self.assertEqual(len(requests), 2)
        self.assertEqual(result, UPDATED)

    def test_no_silent_fallback_for_mixed_invalid_and_flat_edit(self):
        mixed = FLAT.replace("</function>", "<parameter=edits>[malformed</parameter></function>")
        requests, result, _ = self.replay([mixed])
        self.assertIn("Edit rejected", requests[1]["messages"][-1]["content"])
        self.assertEqual(result, ORIGINAL)

    def test_plan_remains_read_only(self):
        requests, result, _ = self.replay([FLAT], mode="plan")
        self.assertIn("PLAN", requests[1]["messages"][-1]["content"])
        self.assertEqual(result, ORIGINAL)


if __name__ == "__main__":
    unittest.main()
