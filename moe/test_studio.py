"""End-to-end Studio checks on an ephemeral server, without the inference GPU."""

import base64
import io
import secrets
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import expect, sync_playwright

import server
import workbench
from test_preview import CSS, PAGE
from test_work_ui import Scripted


class Silent(Scripted):
    def log_request(self, *args):
        pass


def sample(root):
    (root / "index.html").write_text(PAGE.replace("/trail%20guide/", ""), encoding="utf8")
    (root / "site.css").write_text(CSS)
    (root / "site.mjs").write_text("document.body.dataset.loaded='yes'")
    (root / "art.svg").write_text(
        '<svg viewBox="0 0 100 100"><rect width="100" height="100" fill="orange"/></svg>'
    )
    Image.new("RGB", (400, 200), "#ffee77").save(root / "sun.png")


@contextmanager
def studio(
    fixture=sample,
    *,
    width=1440,
    height=900,
    handler=Silent,
    vision=True,
    gpu=False,
    extra_args=(),
    expected_errors=(),
):
    Path("target").mkdir(exist_ok=True)
    with (
        tempfile.TemporaryDirectory() as t,
        patch.object(server, "KEY", ""),
        ThreadingHTTPServer(("127.0.0.1", 0), handler) as s,
    ):
        root = Path(t).resolve() / "Studio demo"
        root.mkdir()
        fixture(root)
        s.work = workbench.Workbench(s, root.parent / "work")
        s.control = secrets.token_hex(32)
        s.runtime = SimpleNamespace(transition=False)
        s.worker = SimpleNamespace(ctx=32768, last={}, status="ready", native_vision=vision)
        s.model_id = "qwen4"
        s.calls, s.inputs, s.scenario = 0, [], "reference"
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            with patch.object(workbench, "pick", return_value=root), sync_playwright() as pw:
                args = (
                    ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
                    if gpu
                    else ["--disable-gpu"]
                )
                b = pw.chromium.launch(channel="chrome", headless=True, args=args + list(extra_args))
                p = b.new_page(viewport={"width": width, "height": height})
                p.set_default_timeout(8000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.on("console", lambda m: print(m.text[:230]) if m.type == "error" else None)
                p.goto(f"http://127.0.0.1:{s.server_port}")
                try:
                    p.click("#workMode")
                    p.click("#pickStart")
                    p.wait_for_selector("#workSession")
                    project = next(iter(s.work.projects.values()))
                    yield p, s, project
                    assert errors == list(expected_errors), errors
                except Exception:
                    print("JS errors", errors)
                    print("Preview", p.locator("#studio").inner_text()[-500:])
                    p.screenshot(path="target/studio-failed.png")
                    raise
                finally:
                    b.close()
        finally:
            s.work.stop()
            if hasattr(s, "studio"):
                s.studio.close()
            s.shutdown()


def open_view(p, path="index.html"):
    p.click("#livePreview")
    p.wait_for_selector("#artifactPicker")
    if path and p.input_value("#artifactPicker") != path:
        p.select_option("#artifactPicker", path)
        expect(p.locator("#artifactPicker")).to_have_value(path)
    return p.frame_locator("#stage iframe")


def tool(p, mode):
    p.click("#studioTools")
    p.click("#studio-" + mode)


def drag(p, element, a, b):
    rect = p.locator(element).bounding_box()

    def xy(pt):
        return (rect["x"] + pt[0] * rect["width"], rect["y"] + pt[1] * rect["height"])

    p.mouse.move(*xy(a))
    p.mouse.down()
    p.mouse.move(*xy(b), steps=9)
    p.mouse.up()


class StudioTests(unittest.TestCase):
    def test_region(self):
        with studio() as (p, s, project):
            p.select_option("#workKind", "build")
            p.click("#taskSettings")
            p.select_option("#piGuided", "off")
            p.click("#piForm .primary")
            p.fill("#workPrompt", "Keep the colors.")
            frame = open_view(p)
            frame.locator("body[data-loaded]").wait_for()
            p.select_option("#screenSize", "390x844")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.18, 0.24), (0.82, 0.52))
            p.fill("#markNote", "Give this sun a second ring.")
            p.wait_for_selector("#notice", state="hidden")
            p.screenshot(path="target/studio-region.png")
            p.click("#addMarkup")
            expect(p.locator("#workRefs img")).to_have_count(2)
            assert not s.calls
            prompt = p.input_value("#workPrompt")
            assert (
                prompt.startswith("Keep the colors.")
                and "Give this sun" in prompt
                and "390 × 844" in prompt
            ), prompt
            assert ".sun" in prompt, prompt
            urls = p.locator("#workRefs img").evaluate_all("imgs=>imgs.map(i=>i.src)")
            decoded = []
            for url in urls:
                with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as im:
                    decoded.append(im.size)
                    assert im.getextrema()[0][1] - im.getextrema()[0][0] > 120
            assert decoded[0] == (390, 844) and 240 < decoded[1][0] < 300, decoded
            p.click("#closeStudio")
            p.click("#workSend")
            p.wait_for_selector(".refNames", timeout=15000)
            p.wait_for_selector("#workTurns .live", state="detached", timeout=30000)
            images = [
                part
                for m in s.inputs[0]["messages"]
                if isinstance(m.get("content"), list)
                for part in m["content"]
                if part["type"] == "image_url"
            ]
            assert len(images) == 2
            assert (project.root / "index.html").read_text(encoding="utf8") == PAGE.replace(
                "/trail%20guide/", ""
            )

    def test_markup_tools(self):
        with studio() as (p, _, _):
            open_view(p, "sun.png")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            for i, kind in enumerate(["box", "lasso", "brush", "arrow", "pin"]):
                p.click('[data-mark="' + kind + '"]')
                drag(p, "#markupImage", (0.1 + i * 0.15, 0.1), (0.28 + i * 0.15, 0.74))
                p.fill("#markNote", kind + " change")
            p.click('[aria-label="Undo last mark"]')
            p.click("#addMarkup")
            expect(p.locator("#workRefs img")).to_have_count(2)
            assert "arrow change" in p.input_value("#workPrompt") and "pin change" not in p.input_value(
                "#workPrompt"
            )
            p.select_option("#artifactPicker", "art.svg")
            p.wait_for_selector("img[alt='SVG preview']")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            p.keyboard.press("Escape")
            assert p.is_hidden("#studioDock") and p.is_visible("#studio")

    def test_text_only(self):
        with studio(width=390, height=844, vision=False) as (p, _, _):
            open_view(p, "sun.png")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.3, 0.2), (0.5, 0.5))
            assert p.is_disabled("#addMarkup")
            assert p.locator("#studio").evaluate("n=>n.clientWidth>=n.scrollWidth")
            p.get_by_role("button", name="Text only", exact=True).click()
            assert p.is_hidden("#studio") and "sun.png" in p.input_value("#workPrompt")


if __name__ == "__main__":
    unittest.main()
