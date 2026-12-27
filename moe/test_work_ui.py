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
                func = {"name": "browser_check", "arguments": json.dumps({
                    "actions": [{"type": "screenshot", "selector": "h1", "label": "Heading crop"}]
                })}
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
        elif scenario == "goal" and n in (0, 1, 2, 4, 5, 6):
            if n == 0:
                func = {
                    "name": "goal_map",
                    "arguments": json.dumps(
                        {
                            "action": "set_plan",
                            "milestones": [
                                {"id": "M1", "title": "Research architecture"},
                                {"id": "M2", "title": "Verify & finish", "dependsOn": ["M1"]},
                            ],
                            "criteria": ["All checks verified"],
                        }
                    ),
                }
            elif n == 1:
                func = {
                    "name": "goal_note",
                    "arguments": json.dumps(
                        {
                            "action": "add",
                            "topic": "Key Finding",
                            "summary": "Autonomous loop persists notes across cycles.",
                            "source": "internal-test",
                        }
                    ),
                }
            elif n == 2:
                func = {
                    "name": "goal_map",
                    "arguments": json.dumps(
                        {"action": "update_milestone", "id": "M1", "status": "done", "notes": "Mapped cleanly"}
                    ),
                }
            elif n == 4:
                func = {
                    "name": "goal_map",
                    "arguments": json.dumps(
                        {"action": "update_milestone", "id": "M2", "status": "done", "artifacts": ["model.py"]}
                    ),
                }
            elif n == 5:
                func = {
                    "name": "goal_map",
                    "arguments": json.dumps(
                        {"action": "verify_criterion", "id": "C1", "verified": True, "evidence": "Verified in Cycle 2"}
                    ),
                }
            else:
                func = {
                    "name": "goal_map",
                    "arguments": json.dumps(
                        {"action": "finish_goal", "summary": "Autonomous 2-cycle goal achieved."}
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
        elif scenario == "goal" and n == 8:
            sse({"tool_calls": [{"type":"function", "index":0, "id":"review_read",
                 "function":{"name":"read","arguments":json.dumps({"path":"model.py"})}}]})
            sse({}, "tool_calls")
        elif scenario == "goal" and n == 9:
            sse({"content": json.dumps({"C1": "PASS"})})
            sse({}, "stop")
        elif scenario == "cmd" and n in (0, 1, 2, 3):
            if n == 0:
                func = {
                    "name": "run_command",
                    "arguments": json.dumps(
                        {"command": "node -e \"console.log('cmd-one-ok')\"", "reason": "First check"}
                    ),
                }
            elif n == 1:
                func = {
                    "name": "run_command",
                    "arguments": json.dumps(
                        {"command": "node -e \"console.log('cmd-two-auto')\"", "reason": "Second check"}
                    ),
                }
            elif n == 2:
                func = {
                    "name": "write",
                    "arguments": json.dumps({"path": "extra1.py", "content": "a = 1\n"}),
                }
            else:
                func = {
                    "name": "write",
                    "arguments": json.dumps({"path": "extra2.py", "content": "b = 2\n"}),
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

        # Real authenticated /control/search route with deterministic provider and model.
        requests = []
        def reply(route):
            requests.append(route.request.post_data_json)
            route.fulfill(content_type="text/event-stream",
                body='data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')
        p.route("**/v1/chat/completions",reply)
        p.route("**/v1/token-count",lambda route:route.fulfill(json={"tokens":40}))
        click("chatToolsBtn")
        click("chatWeb")
        assert p.get_attribute("#chatWeb","aria-pressed")=="true"
        click("chatToolsBtn")
        p.fill("#prompt","Find documentation")
        with patch.object(workbench.websearch, "search",return_value={"results":[]}) as provider:
            click("send")
            p.wait_for_function("!busy")
            provider.assert_called_once_with("Find documentation",5,"auto")
            assert not requests and p.input_value("#prompt")=="Find documentation"
        with patch.object(workbench.websearch,"search",return_value={"results":[
            {"title":"Demo","url":"https://example.org/","snippet":"Evidence fixture"}]}):
            click("send")
            p.wait_for_selector(".chatSources a")
            p.wait_for_function("!busy")
        assert "Evidence fixture" in requests[0]["messages"][-1]["content"]
        assert p.inner_text(".chatSources a")=="Demo"
        assert "Evidence fixture" not in p.inner_text(".user")
        click("chatToolsBtn")
        click("chatWeb")
        assert p.get_attribute("#chatWeb","aria-pressed")=="false"
        click("chatToolsBtn")
        click("newChat")
        p.unroute("**/v1/chat/completions")
        p.unroute("**/v1/token-count")
        click("workMode")
        click("railToggle")
        assert p.is_visible("#railWork") and not p.is_visible("#toggle")
        click("railToggle")
        click("paletteButton")
        p.click('[data-theme-choice="paper"]')
        assert p.evaluate("document.documentElement.dataset.theme") == "paper"
        assert p.evaluate("localStorage.warpTheme") == "paper"
        assert p.is_visible("#paletteDialog")
        p.keyboard.press("Escape")
        p.reload()
        assert p.evaluate("document.documentElement.dataset.theme") == "paper"
        click("workMode")
        click("pickStart")
        p.wait_for_selector("#workSession")
        assert p.inner_text("#projectRoot") == str(root)
        for width, height in ((1330, 850), (390, 740)):
            p.set_viewport_size({"width": width, "height": height})
            assert p.is_visible("#taskSettings")
            assert not p.is_visible("#toggleWeb")
            click("workToolsButton")
            for name in ("toggleDirector", "toggleWeb", "toggleTest", "toggleCmd"):
                assert p.is_visible("#" + name)
            before = p.get_attribute("#toggleWeb", "aria-pressed")
            click("toggleWeb")
            assert p.get_attribute("#toggleWeb", "aria-pressed") != before
            click("toggleWeb")
            assert p.get_attribute("#toggleWeb", "aria-pressed") == before
            p.keyboard.press("Escape")
            assert not p.is_visible("#toggleWeb")
        p.set_viewport_size({"width": 1330, "height": 850})
        click("inspectFiles")
        assert "secret" not in p.inner_text("#fileItems")
        p.fill("#fileQuery", "html")
        p.click("#fileItems button")
        click("previewFile")
        assert p.is_visible("#studio")
        click("closeStudio")
        p.locator("#sessionList .pin").first.click()
        assert p.locator("#sessionList .pin").first.get_attribute("aria-pressed")=="true"
        p.fill("#projectQuery", "no-such-unique-name")
        assert not p.is_visible("#sessionList .projectLine")
        assert p.is_visible("#projectNone")
        p.fill("#projectQuery", "")
        p.select_option("#workKind", "build")
        for w in (390,1330):
            p.set_viewport_size({"width":w,"height":850})
            assert p.locator("#workComposer").bounding_box()["height"] < 130
            p.fill("#workPrompt","Line one\nLine two\nLine three")
            assert p.locator("#workPrompt").bounding_box()["height"] >= 70
            p.fill("#workPrompt","")
        click("taskSettings")
        assert p.input_value("#piBudget") == "512"
        assert p.input_value("#piTokens") == "15512"
        p.keyboard.press("Escape")
        for level,n in (("Low",512),("Medium",2048),("High",4096),("Max",8192)):
            click("workLevel")
            p.click(f'#workLevelMenu [data-level="{level}"]')
            assert p.inner_text("#workLevel") == level
            click("taskSettings")
            assert p.input_value("#piBudget") == str(n)
            assert p.input_value("#piTokens") == str(15000+n)
            p.keyboard.press("Escape")
        click("taskSettings")
        assert p.input_value("#piGuided") == "auto"
        assert p.input_value("#piPolish") == "1"
        p.select_option("#piBudget", "4096")
        assert p.input_value("#piBudget") == "4096"
        p.select_option("#piBudget", "256")
        p.fill("#piTokens", "3072")
        p.click("#piForm .primary")
        assert p.inner_text("#workLevel") == "Custom"
        assert "3,072 max" in p.get_attribute("#taskSettings", "title")
        click("taskSettings")
        assert p.input_value("#piTokens") == "3072"
        click("addRule")
        p.fill("#piRules input:first-child", "model.py")
        p.fill("#piRules input:nth-child(2)", "return 42")
        p.fill("#piAllowed", "model.py")
        p.click("#piForm .primary")
        click("workLevel")
        p.click('#workLevelMenu [data-level="Max"]')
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
        first = httpd.inputs[0]
        assert first.get("max_tokens", first.get("max_completion_tokens")) == 23192, (first.get("max_tokens"),first.get("max_completion_tokens"))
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
        # Verify screenshot card renders and opens lightbox, and Undo prompt rewinds cleanly
        p.locator(".shotCard").first.wait_for()
        assert p.locator(".shotCard").count() >= 2
        # Simulate the full twelve-capture window on a narrow side panel.
        strip = p.locator(".piShots").first
        p.set_viewport_size({"width": 390, "height": 740})
        assert strip.evaluate("""box => {
          const original = [...box.children]
          while (box.children.length < 12) box.append(original[0].cloneNode(true))
          const fits = box.offsetHeight <= 120 && box.scrollWidth > box.clientWidth &&
              box.getBoundingClientRect().right <= innerWidth
          box.replaceChildren(...original)
          return fits
        }""")
        p.locator(".piGallery summary").first.click()
        assert not strip.is_visible()
        p.locator(".piGallery summary").first.click()
        p.set_viewport_size({"width": 1330, "height": 850})
        p.locator(".shotCard", has_text="Heading crop").first.click()
        assert p.is_visible("#shotDialog")
        assert p.locator("#captureStrip button").count() >= 2
        p.locator("#captureStrip button").first.click()
        assert p.locator("#captureStrip button").first.get_attribute("aria-pressed")=="true"
        p.keyboard.press("ArrowRight")
        assert p.input_value("#shotAfter") == "1"
        assert p.is_visible("#shotSplit")
        p.locator("#shotDialog [data-dismiss]").first.click()
        # Verify user-bubble prompt actions sit inside .userWrap (under the user's message)
        assert p.locator(".userWrap .userActions .undoPrompt").count() >= 1
        p.locator(".userWrap .userActions .undoPrompt").last.click()
        p.wait_for_selector("#workTurns article", state="detached")
        assert p.input_value("#workPrompt") == "Update app.js and check in Chrome"
        # Verify @file mention autocomplete menu
        p.fill("#workPrompt", "Inspect @mod")
        p.wait_for_selector("#mentionMenu:not([hidden])")
        p.keyboard.press("Enter")
        assert "model.py" in p.input_value("#workPrompt")
        p.fill("#workPrompt", "")
        # Verify approval-gated run_command (prefix auto-allow) + selective Apply + per-file revert
        httpd.scenario = "cmd"
        httpd.calls = 0
        p.select_option("#workKind", "build")
        click("taskSettings")
        p.fill("#webEntry", "")
        p.fill("#piAllowed", "")
        p.select_option("#piCmdPolicy", "ask")
        p.click("#piForm .primary")
        p.fill("#workPrompt", "Run commands and create two files")
        click("workSend")
        p.wait_for_selector("#approvalBanner:not([hidden])", timeout=15000)
        assert 'Always allow "node"' in p.inner_text("#approvePrefix")
        click("approvePrefix")
        wait_end()
        assert httpd.calls == 5, httpd.calls
        last_msgs = str(httpd.inputs[-1]["messages"])
        assert "cmd-one-ok" in last_msgs, last_msgs
        assert "cmd-two-auto" in last_msgs, last_msgs
        # Controls dialog shows remembered prefix chip
        click("taskSettings")
        assert "node" in p.inner_text("#prefixChips")
        p.locator("#piOptions [data-dismiss]").first.click()
        # Selective Apply: uncheck extra2.py, apply only extra1.py, then revert extra2.py
        if not p.is_visible("#inspector"):
            click("inspectFiles")
        p.wait_for_selector(".changeRow input[type='checkbox']")
        p.locator(".changeRow", has_text="extra2.py").locator("input[type='checkbox']").uncheck()
        assert "Apply 1 of 2" in p.inner_text("#applyChanges")
        click("applyChanges")
        p.locator("#changeList", has_text="Changes · 1").wait_for()
        assert (root / "extra1.py").exists()
        assert not (root / "extra2.py").exists()
        p.locator(".changeRow", has_text="extra2.py").locator(".revertBtn").click()
        p.locator("#changeList", has_text="Changes · 0").wait_for()
        assert not (root / "extra2.py").exists()
        if p.is_visible("#inspector"):
            click("closeInspector")
        # Verify Autonomous Goal & Milestone Map 2-cycle loop in Mission Control UI
        httpd.scenario = "goal"
        httpd.calls = 0
        click("goalOpen")
        p.wait_for_selector("#goalPanel:not([hidden])")
        p.fill("#goalTitleInput", "Autonomous Test Mission")
        p.fill("#goalObjectiveInput", "Plan milestones, record a research note, and complete across 2 cycles.")
        p.fill("#goalMaxCycles", "4")
        p.fill("#goalCooldown", "0")
        p.fill("#goalFreshEvery", "1")
        p.check("#goalCritic")
        assert p.is_disabled("#goalAutoApply") and not p.is_checked("#goalAutoApply")
        click("goalStartBtn")
        p.locator("#goalStatusPill", has_text="completed").wait_for(timeout=45000)
        assert httpd.calls == 10
        critic = httpd.inputs[-1]
        assert "independent read-only" in str(critic["messages"])
        tools = {item["function"]["name"] for item in critic["tools"]}
        assert "read" in tools and not tools.intersection({"write","edit","goal_map","run_command","browser_check"}), tools
        assert p.locator(".msCard.done").count() == 2
        assert p.locator(".critRow.ok").count() == 1
        assert "Autonomous 2-cycle goal achieved." in p.inner_text("#goalSummaryBox")
        click("goalTabNotesBtn")
        assert "Key Finding" in p.inner_text("#goalNotesList")
        click("goalTabJournalBtn")
        assert "Cycle 2" in p.inner_text("#goalJournalList")
        click("goalExportBtn")
        p.wait_for_timeout(300)
        assert (httpd.work.projects[next(iter(httpd.work.projects))].draft / "GOAL_REPORT.md").exists()
        click("goalClearBtn")
        click("closeGoal")
        # Clean up exported GOAL_REPORT.md from draft before mobile & remaining checks
        click("inspectFiles")
        p.locator(".changeRow", has_text="GOAL_REPORT.md").locator(".revertBtn").click()
        p.locator("#changeList", has_text="Changes · 0").wait_for()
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
        # Switching Build -> Plan keeps the same tool schema & system prompt prefix
        # for KV cache reuse while declaring PLAN mode and blocking write tools at runtime.
        tools = [t["function"]["name"] for t in httpd.inputs[-1]["tools"]]
        assert "read" in tools
        assert "PLAN mode" in str(httpd.inputs[-1]["messages"][-1])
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
        s.worker = SimpleNamespace(ctx=40960, last={}, status="ready")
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
