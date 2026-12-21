"""Offline browser integration using real Pi, a temporary project and scripted model replies.
The native chooser is replaced with a test path. Chrome executes only the fixed test fixture.
"""

import json
import secrets
import tempfile
import threading
import time
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import server
import workbench


class Scripted(server.Handler):
    def do_POST(self):
        if not self.path.startswith("/reason/"):
            return super().do_POST()
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        scenario = self.server.scenario
        n = self.server.calls
        self.server.calls += 1
        self.server.inputs.append(b)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def sse(delta, reason=None):
            packet = {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "cyber-tiel",
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            }
            self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())

        sse({"role": "assistant", "content": ""})
        if scenario == "stop":
            time.sleep(8)
            return
        if scenario == "long" and n < 25:
            func = {
                "name": "read",
                "arguments": json.dumps(
                    {"path": "model.py" if n % 2 else "index.html"}
                ),
            }
            sse(
                {
                    "tool_calls": [
                        {
                            "type": "function",
                            "index": 0,
                            "id": "call_" + str(n),
                            "function": func,
                        }
                    ]
                }
            )
            sse({}, "tool_calls")
        elif scenario == "web" and n in (0, 1, 3):
            if n == 1:
                func = {"name": "browser_check", "arguments": "{}"}
            else:
                code = "throw Error('broken key')" if n == 0 else "document.title='ok'"
                func = {
                    "name": "write",
                    "arguments": json.dumps({"path": "app.js", "content": code}),
                }
            sse(
                {
                    "tool_calls": [
                        {
                            "type": "function",
                            "index": 0,
                            "id": "call_" + str(n),
                            "function": func,
                        }
                    ]
                }
            )
            sse({}, "tool_calls")
        elif scenario == "build" and n in (0, 2):
            text = "if :" if n == 0 else "def value():\n    return 42\n"
            func = {
                "name": "write",
                "arguments": json.dumps({"path": "model.py", "content": text}),
            }
            sse(
                {
                    "tool_calls": [
                        {
                            "type": "function",
                            "index": 0,
                            "id": "call_" + str(n),
                            "function": func,
                        }
                    ]
                }
            )
            sse({}, "tool_calls")
        else:
            sse({"content": 'Done. <b id="badMarkup">Text only</b>'})
            sse({}, "stop")
        self.wfile.write(b"data: [DONE]\n\n")


def exercise(httpd, root):
    origin = f"http://127.0.0.1:{httpd.server_port}"
    for headers in [
        {},
        {"Origin": origin},
        {"Origin": "http://other.invalid", "X-Warp-Session": httpd.control},
    ]:
        conn = HTTPConnection("127.0.0.1", httpd.server_port, timeout=4)
        conn.request(
            "POST",
            "/control/state",
            b"",
            {"Content-Type": "application/json", **headers},
        )
        assert conn.getresponse().status == 403
        conn.close()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        p = browser.new_page(viewport={"width": 1330, "height": 850})
        p.set_default_timeout(6000)
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("dialog", lambda e: e.accept())
        p.goto(origin)

        def click(name):
            p.click("#" + name)

        def wait_end():
            p.wait_for_selector("#workTurns .live", state="detached", timeout=40000)

        click("workMode")
        click("pickStart")
        p.wait_for_selector("#workSession")
        assert p.inner_text("#projectRoot") == str(root)
        click("inspectFiles")
        assert "secret" not in p.inner_text("#fileItems")
        p.fill("#fileQuery", "html")
        p.click("#fileItems button")
        click("previewFile")
        assert p.is_visible("#studio")
        click("closeStudio")
        p.select_option("#workKind", "build")
        click("taskSettings")
        click("addRule")
        p.fill("#piRules input:first-child", "model.py")
        p.fill("#piRules input:nth-child(2)", "return 42")
        p.fill("#piAllowed", "model.py")
        p.click("#piForm .primary")
        p.fill("#workPrompt", "Update model.py")
        click("workSend")
        p.wait_for_selector("#workTurns .live")
        p.reload()
        p.wait_for_selector("#workTurns .byline")
        wait_end()
        if not p.is_visible("#inspector"):
            click("inspectFiles")
        p.wait_for_selector("#fileText")
        assert "return 42" in p.inner_text("#fileText")
        assert "1 text check passed" in p.inner_text("#checks")
        assert httpd.calls == 4
        assert "Check syntax" in str(httpd.inputs[1]["messages"])
        assert "verification feedback" in p.locator("#workTurns").text_content()
        assert not p.locator("#badMarkup").count()
        source = root / "model.py"
        assert source.read_text() == "old"
        click("applyChanges")
        p.wait_for_selector("#inspector", state="hidden")
        assert not p.is_visible("#reviewNotice")
        assert "return 42" in source.read_text()
        click("sessionMenu")
        click("undoApply")
        p.wait_for_selector("#workTurns article", state="detached")
        assert source.read_text() == "old"
        httpd.scenario = "web"
        httpd.calls = 0
        p.select_option("#workKind", "build")
        click("taskSettings")
        p.fill("#webEntry", "index.html")
        p.fill("#piAllowed", "app.js")
        p.locator("#piRules button").first.click()
        p.click("#piForm .primary")
        p.fill("#workPrompt", "Update app.js and check in Chrome")
        click("workSend")
        p.wait_for_selector("#workTurns .live")
        wait_end()
        log = p.locator("#workTurns").text_content()
        assert "Verified · Chrome smoke" in log and "broken key" in log, log
        assert "browser_check" in str(httpd.inputs[-1]["tools"])
        assert "broken key" in str(httpd.inputs[-3]["messages"])
        assert not (root / "app.js").exists()
        if p.is_visible("#inspector"):
            click("closeInspector")
        p.set_viewport_size({"width": 390, "height": 844})
        p.reload()
        p.wait_for_selector("#workSession")
        assert p.evaluate("document.documentElement.scrollWidth") == 390
        p.select_option("#workKind", "plan")
        httpd.scenario = "plan"
        p.fill("#workPrompt", "Inspect the files")
        click("workSend")
        p.wait_for_selector("#workTurns .live")
        wait_end()
        tools = [t["function"]["name"] for t in httpd.inputs[-1]["tools"]]
        assert (
            "browser_check" not in tools
            and "write" not in tools
            and "edit" not in tools
        )
        assert "PLAN mode" in str(httpd.inputs[-1]["messages"])
        p.get_by_text("Switch to Build", exact=True).last.click()
        assert p.input_value("#workKind") == "build"
        assert p.input_value("#workPrompt") == "Inspect the files"
        p.select_option("#workKind", "plan")
        httpd.scenario = "long"
        httpd.calls = 0
        p.fill("#workPrompt", "Inspect multiple files")
        click("workSend")
        p.wait_for_selector("#workTurns .live")
        wait_end()
        assert httpd.calls == 26
        assert "25/48 calls" in p.inner_text("#workTurns")
        assert "No more calls" not in str(httpd.inputs[-1]["messages"][-1])
        httpd.scenario = "stop"
        p.fill("#workPrompt", "Wait")
        click("workSend")
        p.wait_for_selector("#workTurns .live")
        p.wait_for_timeout(1300)
        click("workSend")
        wait_end()
        assert "stopped" in p.inner_text("#workTurns")
        click("sessionMenu")
        click("forkSession")
        p.wait_for_selector("#workTurns article", state="detached")
        assert len(httpd.work.projects) == 2
        click("chatMode")
        assert p.is_visible("#prompt")
        assert not errors, errors
        browser.close()


def main():
    with (
        tempfile.TemporaryDirectory() as t,
        patch.object(server, "KEY", ""),
        ThreadingHTTPServer(("127.0.0.1", 0), Scripted) as s,
    ):
        d = Path(t).resolve()
        root = d / "demo"
        root.mkdir()
        (root / "model.py").write_text("old")
        (root / "secret.txt").write_text("sensitive")
        (root / "index.html").write_text(
            '<h1>Example</h1><script type="module" src="./app.js"></script>'
        )
        s.work = workbench.Workbench(s, d / "work")
        s.control = secrets.token_hex(32)
        s.runtime = SimpleNamespace(transition=False)
        s.worker = SimpleNamespace(ctx=32768, last={}, status="ready")
        s.calls = 0
        s.inputs = []
        s.scenario = "build"
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            with patch.object(workbench, "pick", return_value=root):
                exercise(s, root)
        finally:
            s.work.stop()
            s.shutdown()
    print("Work browser integration passed")


if __name__ == "__main__":
    main()
