"""Isolated Chrome check of the production draft server, canvas and prompt handoff."""
import re
import secrets
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from playwright.sync_api import expect, sync_playwright
import server
import webcheck
import workbench


PAGE = """<!doctype html>
<meta name="viewport" content="width=device-width">
<link rel="stylesheet" href="/trail%20guide/site.css">
<script type="module" src="site.mjs"></script>
<body><small>FIELD GUIDE &nbsp; / &nbsp; No. 01</small>
<main><div class="sun"></div><h1>Afterlight</h1>
<p>A field guide to the last light of day.</p>
<button id="explore" onclick="this.textContent='Clicked'">Explore trails →</button></main>
<footer>34° 21′ N &nbsp; · &nbsp; 5:28 PM</footer></body>"""
CSS = """
body{margin:0;color:#ffedd4;font:16px system-ui;background:#19282f;height:100vh;display:grid;
grid-template-rows:auto 1fr auto;text-align:center}
small,footer{padding:32px;font:12px monospace;letter-spacing:2px}
main{align-self:center}
.sun{margin:auto;width:min(45vw,28vh);aspect-ratio:1;border-radius:50%;
background:repeating-linear-gradient(transparent 0 13px,#19282f 13px 15px),linear-gradient(#ffcd79,#e46b59)}
h1{font:italic clamp(42px,13vw,110px) Georgia;letter-spacing:-.05em;margin:14px auto 0}
p{opacity:.8}button{border:0;border-radius:30px;background:#ffcd79;padding:14px 24px;margin:15px}
"""
ENTRY = "trail guide/Discover.HTM"


def main():
    with tempfile.TemporaryDirectory() as t, patch.object(server, "KEY", ""), ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as s:
        root = Path(t).resolve() / "Field Guide"
        sub = root / "trail guide"
        sub.mkdir(parents=True)
        raw = PAGE.replace("\n", "\r\n").encode()
        (root / ENTRY).write_bytes(raw)
        (sub / "site.css").write_text(CSS)
        (sub / "site.mjs").write_text("import {v} from './v.js'; document.body.dataset.loaded=v;")
        (sub / "v.js").write_text("export const v='ready'")
        (root / "art.svg").write_text('<svg viewBox="0 0 120 120"><circle cx="60" cy="60" r="53"/></svg>')
        (root / "data.csv").write_text("time,temp\nnoon,33")
        (root / "notes.md").write_text("# Design notes")
        (root / "config.json").write_text('{"theme":"night"}')
        Image.new("RGB", (128, 96), "coral").save(root / "photo.png")
        assert webcheck.resolve_entry(root)[0] == ENTRY
        s.work = workbench.Workbench(s, root.parent / "work")
        s.control = secrets.token_hex(32)
        s.runtime = SimpleNamespace(transition=False)
        s.worker = SimpleNamespace(ctx=32768, last={}, status="ready", native_vision=True)
        s.model_id = "qwen4"
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            with patch.object(workbench, "pick", return_value=root), sync_playwright() as pw:
                b = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
                p = b.new_page(viewport={"width": 1440, "height": 900})
                p.set_default_timeout(6000)
                errors = []
                p.on("pageerror", lambda e: errors.append(str(e)))
                p.on("console", lambda m: print(m.text[:250]) if m.type=="error" else None)
                url = f"http://127.0.0.1:{s.server_port}"
                p.goto(url)
                p.click("#workMode")
                p.click("#pickStart")
                p.wait_for_selector("#workSession")
                project = next(iter(s.work.projects.values()))
                sid = project.meta["id"]
                p.fill("#workPrompt", "Keep the colors.")
                p.click("#livePreview")
                p.wait_for_selector("#artifactPicker")
                assert p.input_value("#artifactPicker") == ENTRY
                frame = p.frame_locator("#stage iframe")
                frame.locator('body[data-loaded="ready"]').wait_for()
                assert frame.locator("body").evaluate("e=>getComputedStyle(e).backgroundColor")=="rgb(25, 40, 47)"
                assert frame.locator("body").evaluate("()=>[origin,document.compatMode]")==["null","CSS1Compat"]
                assert p.request.get(url+f"/preview/{sid}/"+ENTRY).body()==raw
                p.select_option("#screenSize","390x844")
                assert frame.locator("body").evaluate("()=>[innerWidth,innerHeight]")==[390,844]
                p.click("#turnScreen")
                assert frame.locator("body").evaluate("()=>[innerWidth,innerHeight]")==[844,390]
                p.select_option("#screenSize","1440x900")
                assert frame.locator("body").evaluate("()=>innerWidth")==1440
                p.select_option("#screenSize","390x844")
                p.wait_for_selector("#notice",state="hidden")
                p.click("#pointAt")
                # Playwright's nested bounding_box omits the outer frame transform.
                rect = p.locator("#stage iframe").bounding_box()
                x,y = frame.locator("#explore").evaluate("""e=>{
                    const b=e.getBoundingClientRect()
                    return [(b.x+b.width/2)/innerWidth,(b.y+b.height/2)/innerHeight]
                }""")
                p.mouse.click(rect["x"]+rect["width"]*x,rect["y"]+rect["height"]*y)
                expect(p.locator("#workPrompt")).to_have_value(re.compile("#explore"))
                prompt = p.input_value("#workPrompt")
                assert prompt.startswith("Keep the colors.") and ENTRY in prompt and "390 × 844" in prompt
                p.screenshot(path="target/preview-phone.png")
                assert frame.locator("#explore").inner_text()=="Explore trails →"
                p.mouse.click(rect["x"]+rect["width"]*x,rect["y"]+rect["height"]*y)
                assert frame.locator("#explore").inner_text()=="Clicked"
                p.select_option("#screenSize","")
                p.screenshot(path="target/preview-fit.png")
                for path,selector in [("art.svg","img"),("notes.md","h1"),("data.csv","table"),("config.json","pre"),("photo.png","img")]:
                    p.select_option("#artifactPicker",path)
                    p.wait_for_selector("#stage "+selector)
                expect(p.locator("#stage img")).to_have_js_property("naturalWidth",128)
                with p.expect_download() as d:
                    p.click("#saveSrc")
                assert d.value.path().read_bytes()==(root/"photo.png").read_bytes()
                p.click("#pointAt")
                p.click("#previewTarget")
                assert "Image point 50%" in p.input_value("#workPrompt")
                p.click("#closeStudio")
                p.click("#livePreview")
                p.wait_for_selector("#stage img")
                assert p.input_value("#artifactPicker")=="photo.png"
                p.select_option("#artifactPicker",ENTRY)
                frame.locator('body[data-loaded="ready"]').wait_for()
                assert not errors,errors
                # Exercise in-flight file discovery and linked-only refresh.
                (project.draft/"broken.html").write_text('<img src="missing.png"><script src="https://example.invalid/lib.js"></script><script>console.error("diagnostic <b>text</b>")</script>')
                (project.draft/"trail guide/v.js").write_text("export const v='updated'")
                s.work.active=sid
                project.meta["turns"].append({
                    "id":"b"*32,"state":"running","draftUpdates":1,"settings":{"mode":"build","steps":10},
                    "events":[],"prompt":"Check the second page.","answer":"","started":time.time(),
                    "tools":1,"attempt":1,"seconds":0,
                })
                p.reload()
                p.click("#livePreview")
                frame.locator('body[data-loaded="updated"]').wait_for()
                frame.locator("#explore").click()
                project.meta["revision"]+=1
                p.wait_for_timeout(1800)
                assert frame.locator("#explore").inner_text()=="Clicked"
                (project.draft/"trail guide/v.js").write_text("export const v='again'")
                project.meta["turns"][-1]["draftUpdates"]=2
                frame.locator('body[data-loaded="again"]').wait_for()
                p.select_option("#artifactPicker","broken.html")
                p.wait_for_selector("#issueCount")
                p.click("#issueCount")
                expect(p.locator("#previewIssues")).to_contain_text("Blocked by sandbox")
                assert "missing.png" in p.inner_text("#previewIssues")
                assert not p.locator("#previewIssues li b").count()
                assert not p.is_visible("#notice"),p.inner_text("#notice")
                p.screenshot(path="target/preview-diagnostics.png")
                p.click("#includeIssues")
                assert "diagnostic" in p.input_value("#workPrompt")
                p.set_viewport_size({"width":390,"height":844})
                assert p.locator("#studio").evaluate("e=>e.scrollWidth<=e.clientWidth")
                p.click("#askPreview")
                assert p.is_hidden("#studio") and p.is_visible("#workPrompt")
                s.work.active=None
                project.shots.mkdir(exist_ok=True)
                name="shot-123456-abcdef.png"
                (project.shots/name).write_bytes((root/"photo.png").read_bytes())
                turn=project.meta["turns"][-1]
                turn.update(state="done",shots=[{"url":f"/preview/{sid}/.shot/{name}","entry":"sample.html","viewport":[128,96]}])
                project.meta["revision"]+=1
                p.set_viewport_size({"width":1440,"height":900})
                p.reload()
                p.locator(".shotCard").first.wait_for(state="attached")
                p.locator(".shotCard").first.evaluate("e=>e.closest('details').open=true")
                p.locator(".shotCard").first.click()
                p.click("#attachCapture")
                p.wait_for_selector("#workRefs img")
                assert "sample.html-128x96.png" in p.inner_text("#workRefs")
                assert "Keep the colors." in p.input_value("#workPrompt")
                assert not errors,errors
                assert (root/ENTRY).read_bytes()==raw and not (root/"broken.html").exists()
                b.close()
        finally:
            s.work.active=None
            s.work.stop()
            s.shutdown()
    print("Draft preview, assets, viewports, feedback, diagnostics and live reload passed")


if __name__ == "__main__":
    main()
