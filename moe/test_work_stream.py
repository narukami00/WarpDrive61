"""Exercise the live Pi transcript in Chromium without accessing a model or project."""

import threading
import time
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

from playwright.sync_api import sync_playwright

import server


class Snapshots:
    active = "one"

    def __init__(self):
        self.turn = {
            "state": "running",
            "answer": "",
            "started": time.time() - 5,
            "tools": 1,
            "attempt": 1,
            "settings": {"mode": "build", "steps": 20},
            "prompt": "Check the demo project.",
            "events": ["read  main.js"],
        }
        self.meta = {
            "id": "one",
            "name": "Sample",
            "root": "C:/Sample",
            "revision": 2,
            "skipped": 0,
            "changes": [],
            "files": ["one.js", "two.js"],
            "turns": [self.turn],
        }
        self.hints = []
        self.view_entered = threading.Event()
        self.view_release = threading.Event()
        self.switch_entered = threading.Event()
        self.switch_release = threading.Event()

    def request(self, action, body):
        if action == "prefetch":
            self.hints.append(body.get("id"))
            return {"state": "skipped"}
        if action == "view":
            if body["path"] == "one.js":
                self.view_entered.set()
                self.view_release.wait(6)
            return {"text": body["path"], "diff": ""}
        assert action == "state", action
        other = dict(self.meta, id="two", name="Example", turns=[])
        switch = body.get("id") == "two"
        if switch:
            self.switch_entered.set()
            self.switch_release.wait(6)
        return {
            "active": self.active,
            "pi": "test",
            "project": other if switch else self.meta,
            "projects": [self.meta, other],
        }


def exercise(s):
    data = s.work
    turn = data.turn
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", headless=True, args=["--disable-gpu"]
        )
        page = browser.new_page(
            viewport={"width": 1280, "height": 800}, reduced_motion="no-preference"
        )
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{s.server_port}")

        s.worker.status = "generating"
        s.worker.last = {
            "prompt": 512,
            "processed": 128,
            "cached": 64,
            "generated": 0,
            "budget": 128,
            "reasoning": 0,
            "available": 1000,
        }
        page.locator('#status.tracking[title^="Agent reading"]').wait_for()
        assert not page.is_visible("#runInfo")
        page.click("#status")
        assert "Agent reading" in page.inner_text("#runInfo")
        s.worker.last.update(processed=512, generated=20, reasoning=20)
        page.get_by_text("Agent thinking", exact=True).first.wait_for()
        page.keyboard.press("Escape")
        s.worker.last["generated"] = 40
        page.locator('#status[title^="Agent generating"]').wait_for()
        assert not page.is_visible("#runInfo")
        page.click("#status")
        page.click("#status")
        assert not page.is_visible("#runInfo")
        s.worker.status = "ready"
        s.worker.last = {}

        def click(selector):
            page.click(selector)

        def update(text, finished=False):
            turn["events"].append("update " + str(len(turn["events"])))
            turn["answer"] = text
            if finished:
                turn["state"] = "done"
                turn["seconds"] = 16
                data.active = None
                data.meta["revision"] += 1
            # Ask for the same state as the timer. No JavaScript eval in the page.
            click("#workMode")
            page.locator(
                "summary", has_text=f"Activity · {len(turn['events'])}"
            ).first.wait_for()

        def shown():
            return page.text_content("#workTurns .result")

        click("#workMode")
        page.wait_for_selector("#workTurns details[open]")
        click("#workTurns summary")
        page.wait_for_timeout(100)
        turn["answer"] = "<think>Hidden. <b>markup"
        turn["events"].append("edit  main.js")
        page.locator("#workTurns summary", has_text="Activity · 2").wait_for()
        assert not page.is_visible("#workTurns details pre")
        assert shown() == ""
        page.reload()
        page.wait_for_selector("#workTurns summary")
        assert not page.is_visible("#workTurns details pre")
        prefix = (
            "<think>Hidden. <b>markup</b></think>Use v3.14 and "
            + chr(96)
            + "main.js"
            + chr(96)
        )
        update(prefix + ". Next sent")
        assert shown() == "Use v3.14 and main.js."
        first = page.query_selector(".piSentence")
        assert first.evaluate("s=>getComputedStyle(s).animationName") == "piReveal"
        update(prefix + ". Next sentence (nested. still writing")
        assert first.evaluate("s=>s.isConnected")
        assert "Next" not in shown()
        update(prefix + ". Next sentence (nested. fine).\nStaging")
        assert first.evaluate("s=>s.isConnected")
        assert "fine)." in shown() and "Staging" not in shown()
        assert not page.is_visible("#workTurns details pre")
        click("#workTurns summary")
        fence = chr(96) * 3
        code = (
            prefix
            + ". Next sentence (nested. fine).\n"
            + fence
            + "js\nfunction draw(x) {\n  const s = '}'; // }"
        )
        update(code)
        assert not page.locator(".result .block").count()
        code += "\n  return (x + 1);\n}\n"
        update(code + "const next = (")
        assert "return (x + 1)" in shown() and "next" not in shown()
        assert page.is_disabled(".result .block .copyCode")
        pre = page.query_selector(".result .block pre")
        update(code + "const next = (3);\n" + fence + "\nMore")
        assert pre.evaluate("s=>s.isConnected")
        assert page.is_enabled(".result .block .copyCode")
        assert "More" not in shown()
        assert page.is_visible("#workTurns details pre")
        assert not page.locator("#workTurns b").count()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        page.set_viewport_size({"width": 1280, "height": 800})
        click(".result .block .preview")
        assert "const next = (3);" in page.input_value("#source")
        click("#closeStudio")
        click("#workTurns summary")
        page.emulate_media(reduced_motion="reduce")
        update(
            "Revised response. No more code.\n"
            + fence
            + "python\nif True:\n    print('literal <think>')\n"
        )
        assert not page.locator(".result .block").count()
        assert not page.locator("#workTurns").evaluate(
            "n=>n.getAnimations({subtree:true}).filter(a=>a.animationName==='piReveal').length"
        )
        update(
            "Revised response. No more code.\n"
            + fence
            + "python\nif True:\n    print('literal <think>')\n"
            + fence
            + "\n<tool_call>unexecuted. </tool_call>\nTail"
        )
        assert (
            "literal <think>" in shown()
            and "unexecuted" not in shown()
            and "Tail" not in shown()
        )
        lines = "".join(f"First item {i}.\n" for i in range(90))
        update(lines)
        page.locator("#workFeed").evaluate("n=>n.scrollTop=55")
        update(lines + "Additional sentence. Pending")
        assert page.locator("#workFeed").evaluate("n=>n.scrollTop") < 100
        click("#workLatest")
        assert page.locator("#workFeed").evaluate("n=>n.scrollTop") > 100
        update(lines + "Additional sentence. Pending", True)
        assert shown().endswith("Pending")
        assert not page.is_visible("#workTurns details pre")
        click("#inspectFiles")
        click("#fileItems button:first-child")
        assert data.view_entered.wait(2)
        click("#fileItems button:last-child")
        page.locator("#fileText", has_text="two.js").wait_for()
        data.view_release.set()
        page.wait_for_timeout(250)
        assert page.inner_text("#fileText") == "two.js"
        click("#sessionList .projectLine:first-child button:first-child")
        assert data.switch_entered.wait(2)
        assert page.inner_text("#projectName") == "Sample"
        # A more recent selection wins even if the earlier response arrives last.
        click("#sessionList .projectLine:last-child button:first-child")
        data.switch_release.set()
        page.wait_for_timeout(500)
        assert page.inner_text("#projectName") == "Sample"
        # A new turn must not inherit the last one's folded activity state.
        stopped = dict(
            turn,
            started=time.time(),
            answer=fence + "js\nconst pending = (",
            state="running",
        )
        data.meta["turns"].append(stopped)
        data.meta["revision"] += 1
        data.active = "one"
        click("#workMode")
        last = page.locator("#workTurns article").last
        last.locator("details.piActivity[open]").wait_for()
        assert last.locator(".result").text_content() == ""
        stopped["state"] = "stopped"
        data.active = None
        data.meta["revision"] += 1
        click("#workMode")
        last.locator(".workError").wait_for()
        assert "Unclosed code block" in last.inner_text()
        assert "const pending = (" in last.inner_text()
        assert set(data.hints) <= {"", "one", "two"}, data.hints
        assert not errors, errors
        browser.close()


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
        httpd.work = Snapshots()
        httpd.control = "test"
        httpd.worker = SimpleNamespace(ctx=32768, status="ready", last={})
        httpd.runtime = SimpleNamespace(transition=False)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            exercise(httpd)
        finally:
            httpd.shutdown()
    print(
        "Pi streaming, disclosure, reduced motion, scroll and request ordering passed"
    )


if __name__ == "__main__":
    main()
