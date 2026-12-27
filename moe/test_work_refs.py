"""Headless Work reference delivery through actual Pi and a scripted model."""
import io
import json
import secrets
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import sync_playwright
from test_work_ui import Scripted
import server
import workbench


def main():
    with tempfile.TemporaryDirectory() as t, patch.object(server, "KEY", ""), ThreadingHTTPServer(("127.0.0.1", 0), Scripted) as s:
        root = Path(t).resolve() / "demo"
        root.mkdir()
        (root / "index.html").write_text("<h1>Hello</h1>")
        s.work = workbench.Workbench(s, root.parent / "work")
        s.control = secrets.token_hex(32)
        s.runtime = SimpleNamespace(transition=False)
        s.worker = SimpleNamespace(ctx=32768, last={}, status="ready", native_vision=True)
        s.model_id = "qwen4"
        s.calls, s.inputs, s.scenario = 0, [], "reference"
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            with patch.object(workbench, "pick", return_value=root), sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
                p = browser.new_page(viewport={"width": 1440, "height": 900})
                p.set_default_timeout(9000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.goto(f"http://127.0.0.1:{s.server_port}")
                p.click("#workMode")
                p.click("#pickStart")
                p.wait_for_selector("#workSession")
                p.click("#railToggle")
                assert p.is_visible("#railNav")
                p.click("#railToggle")
                p.click("#zenButton")
                assert p.is_visible("#zenExit") and not p.is_visible("aside")
                p.click("#zenExit")
                p.select_option("#workKind", "build")
                p.click("#taskSettings")
                p.select_option("#piGuided", "off")
                p.click("#piForm .primary")
                buf = io.BytesIO()
                Image.new("RGB", (64, 64), "orange").save(buf, "PNG")
                p.set_input_files("#workFile", [
                    {"name":"orange.png","mimeType":"image/png","buffer":buf.getvalue()},
                    {"name":"spec.md","mimeType":"text/markdown","buffer":b"warp-reference-621"},
                ])
                p.wait_for_selector("#workRefs img")
                for action in ("paste", "drop"):
                    p.evaluate("""action=>{
                      const d=new DataTransfer()
                      d.items.add(new File(['test'], 'remove.txt',{type:'text/plain'}))
                      document.querySelector('#workPrompt').dispatchEvent(action==='paste'?
                        new ClipboardEvent('paste',{clipboardData:d,bubbles:true}):
                        new DragEvent('drop',{dataTransfer:d,bubbles:true}))
                    }""",action)
                    p.click('#workRefs [aria-label="Remove remove.txt"]')
                p.fill("#workPrompt", "Describe both attached references.")
                p.set_viewport_size({"width":390,"height":844})
                p.wait_for_selector("#workAttach")
                assert p.locator("#workAttach").bounding_box()["y"] - p.locator("#workSend").bounding_box()["y"] > -12
                assert p.locator("#workComposer").evaluate("e=>e.scrollWidth<=e.clientWidth")
                p.set_viewport_size({"width":1440,"height":900})
                p.click("#workSend")
                p.wait_for_selector(".refNames")
                p.wait_for_selector("#workTurns .live",state="detached",timeout=30000)
                sent = json.dumps(s.inputs)
                assert "warp-reference-621" in sent and "image_url" in sent and "data:image/" in sent, (sent[-300:],p.inner_text("#workTurns")[-500:])
                assert list(root.iterdir()) == [root / "index.html"]
                p.click("#livePreview")
                p.wait_for_selector("#followDraft")
                size = p.locator("#studio").bounding_box()["width"]
                p.press("#canvasGrip", "ArrowLeft")
                assert p.locator("#studio").bounding_box()["width"] > size
                p.click("#editSrc")
                p.fill("#source", "local edits")
                p.wait_for_timeout(900)
                assert p.input_value("#source") == "local edits"
                p.click("#closeStudio")
                p.keyboard.press("Control+k")
                p.fill("#commandSearch","Performance")
                p.click("#commandResults button")
                p.wait_for_selector("#perfPanel")
                p.locator("#perfPanel").get_by_text("GiB").first.wait_for()
                assert not errors, errors
                browser.close()
        finally:
            s.work.stop()
            s.shutdown()
    print("Work attachments, Pi image/text payload, canvas and telemetry passed")


if __name__ == "__main__":
    main()
