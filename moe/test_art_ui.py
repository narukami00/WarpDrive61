"""Temporary Work session and real Chromium. No local inference calls."""

import secrets
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import server
import workbench


def run():
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(server, "KEY", ""),
        ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as s,
        sync_playwright() as pw,
    ):
        folder = Path(tmp).resolve()
        s.work = workbench.Workbench(s, folder / "private")
        s.control = secrets.token_hex(32)
        s.worker = SimpleNamespace(ctx=49152, last={}, status="ready")
        s.runtime = SimpleNamespace(transition=False)
        root = folder / "canvas"
        root.mkdir()
        p = s.work.add(root)
        opts = workbench.options(
            p,
            dict(
                mode="build",
                prompt="Draw study.svg",
                steps=36,
                tokens=10000,
                budget="1024",
                minutes=24,
                guidedMode="always",
                visionReview=True,
                polishPasses=1,
            ),
        )
        p.meta["turns"] = [
            dict(
                id="a" * 16,
                prompt="Draw study.svg",
                answer="Complete.",
                tools=4,
                attempt=2,
                state="done",
                events=["Art selection · Saved"],
                seconds=37,
                started=time.time(),
                settings=opts,
                shots=[],
                thoughts=[],
                searches=[],
                artContest={
                    "stages": [
                        dict(
                            stage="studies",
                            consensus=True,
                            selected=1,
                            votes=[
                                dict(order=[0, 1], choice=1, reason="WINNER B\n<svg id='unsafe_vote'>"),
                                dict(order=[1, 0], choice=1, reason="WINNER A\nClear composition"),
                            ],
                        ),
                        dict(stage="pass-1", consensus=False, selected=0, votes=[]),
                    ]
                },
            )
        ]
        p.meta["turns"][0]["paintStudio"] = True
        p.meta["turns"][0]["thoughts"] = [dict(text="Inspecting values", tokens=20, step=1)]
        p.save()
        threading.Thread(target=s.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_default_timeout(12000)
            page.goto(f"http://127.0.0.1:{s.server_port}/#work/" + p.meta["id"])
            box = page.locator(".piArtVotes").first
            box.wait_for()
            page.locator("#paintDock").wait_for()
            assert "Inspecting values" in page.locator("#paintThought").inner_text()
            page.locator("#closePainter").click()
            page.locator("#openPainter").click()
            page.locator("#paintDock").wait_for()
            page.locator("#closePainter").click()
            assert "Earlier version kept" in box.inner_text()
            box.locator("summary").click()
            assert "Study 2" in box.inner_text() and "No consensus" in box.inner_text()
            assert not page.locator("#unsafe_vote").count()
            for width in (1320, 390):
                page.set_viewport_size({"width": width, "height": 800})
                assert box.evaluate("el=>el.scrollWidth <= el.clientWidth+1")
            page.locator("#taskSettings").click()
            page.locator(".piArtHelp summary").click()
            assert "15 minutes" in page.locator(".piArtHelp").inner_text()
            page.keyboard.press("Escape")
            s.work.active = p.meta["id"]
            s.work.run_id = "painter-test"
            s.worker.thought_run = "painter-test"
            s.worker.live_thought = "Local studio stream"
            s.worker.paint_stream = (
                "painter-test",
                "<tool_call>\n<function=write>\n<parameter=content>\ncanvas 320 220 #92c0ea\nlayer study\nform #aa5511 160 110 70 70 -1 -1\n",
            )
            p.meta["turns"][-1]["state"] = "running"
            page.set_viewport_size({"width": 1400, "height": 900})
            page.reload()
            if not page.locator("#paintDock").is_visible():
                page.locator("#openPainter").click()
            page.locator("#paintImage").wait_for(state="visible", timeout=20000)
            assert page.locator("#paintImage").evaluate("i=>i.naturalWidth===320")
            assert "Local studio stream" in page.locator("#paintThought").inner_text()
            assert "1 mark" in page.locator("#paintCaption").inner_text()
            page.screenshot(path=folder / "paint-test.png")
            s.work.active = None
            assert not errors, errors
        finally:
            browser.close()
            s.work.stop()
            s.shutdown()
    print("Art selection Work UI passed")


if __name__ == "__main__":
    run()
