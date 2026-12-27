"""Boundary and responsive checks for the trusted Work panel."""

import json
import os
import re
import unittest

from playwright.sync_api import expect

from test_studio import drag, open_view, sample, studio, tool
from test_studio_replay import scene


class PreviewBoundaries(unittest.TestCase):
    def test_scrolled_viewport_and_nested_scroll(self):
        def fixture(root):
            (root / "index.html").write_text("""<!doctype html><style>
            html,body{margin:0;width:100%;background:#102132}body{height:2700px}
            header {position:fixed;top:0;background:#2233aa;width:100%;height:45px;z-index:3}
            .stick{height:30px;position:sticky;top:45px;background:#229966}
            #goal {position:absolute;left:80px;top:990px;width:180px;height:75px;border:0;background:#e54c31}
            .nested{position:absolute;left:50px;top:1130px;width:300px;height:150px;overflow:auto}
            .nested div {height:160px;background:#888}
            .nested aside{height:180px;background:#ffae22}
            footer{position:fixed;bottom:0;width:100%;height:24px;background:#129985}
            </style><header></header><div class=stick></div><button id=goal aria-label=Menu></button>
            <div class=nested><div></div><aside></aside></div><footer></footer>""")

        with studio(fixture) as (p, s, project):
            f = open_view(p)
            p.select_option("#screenSize", "390x844")
            f.locator("header").wait_for()
            f.locator(".nested").evaluate("e=>{scrollTo(0,900);e.scrollTop=160}")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            pixels = p.locator("#markupImage").evaluate("""c=>{
              const g=c.getContext('2d')
              return [15,55,135,265,835].map(y=>Array.from(g.getImageData(175,y,1,1).data))
            }""")
            self.assertEqual(
                pixels,
                [
                    [34, 51, 170, 255],
                    [34, 153, 102, 255],
                    [229, 76, 49, 255],
                    [255, 174, 34, 255],
                    [18, 153, 133, 255],
                ],
            )
            drag(p, "#markupImage", (90 / 390, 95 / 844), (240 / 390, 156 / 844))
            p.click("#addMarkup")
            msg = p.input_value("#workPrompt")
            self.assertIn("scroll 0,900", msg)
            self.assertIn("#goal", msg)
            self.assertFalse(s.calls)

    def test_keyboard_markup_and_tools(self):
        with studio() as (p, s, project):
            open_view(p).locator("main").wait_for()
            p.locator("#studioTools").press("ArrowDown")
            expect(p.locator("#studioMenu button").first).to_be_focused()
            p.keyboard.press("End")
            expect(p.locator("#studioMenu button").last).to_be_focused()
            p.keyboard.press("Escape")
            expect(p.locator("#studioTools")).to_be_focused()
            p.locator("#markPreview").press("Enter")
            expect(p.locator("#markupImage")).to_be_focused()
            p.keyboard.press("Space")
            p.keyboard.press("=")
            p.keyboard.press("Shift+ArrowRight")
            p.keyboard.press("Enter")
            expect(p.locator("#markNote")).to_be_focused()
            p.keyboard.type("Adjust the center")
            p.locator("#addMarkup").press("Enter")
            expect(p.locator("#workRefs img")).to_have_count(2)
            prompt = p.input_value("#workPrompt")
            self.assertIn("Adjust the center", prompt)
            m = re.search(r"(\d+) × (\d+).*?box xywh (\d+),(\d+),(\d+),(\d+)", prompt, re.S)
            self.assertIsNotNone(m, prompt)
            w, h, x, y, bw, bh = map(int, m.groups())
            self.assertAlmostEqual(x + bw / 2, w / 2 + 10, delta=2)
            self.assertAlmostEqual(y + bh / 2, h / 2, delta=2)
            self.assertAlmostEqual(bw, w * 0.308, delta=2)
            self.assertFalse(s.calls)

    def test_move_resize_and_keyboard_with_zoom(self):
        with studio() as (p, s, project):
            open_view(p, "sun.png")
            p.wait_for_selector("img[alt='Draft image']")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.2, 0.2), (0.6, 0.55))
            p.fill("#markNote", "Keep these edges clear")
            p.click("[data-mark=move]")
            drag(p, "#markupImage", (0.36, 0.38), (0.46, 0.48))
            drag(p, "#markupImage", (0.70, 0.65), (0.80, 0.80))
            p.keyboard.press("Control+z")
            p.keyboard.press("Control+Shift+z")
            p.select_option("[aria-label='Zoom preview']", "2")
            p.get_by_role("button", name="Pan zoomed preview").click()
            self.assertTrue(p.locator(".ws-freeze").evaluate("e=>e.scrollWidth>=e.clientWidth*1.9"))
            old = p.locator(".ws-freeze").evaluate("e=>e.scrollLeft")
            drag(p, "#markupImage", (0.51, 0.5), (0.44, 0.5))
            self.assertGreater(p.locator(".ws-freeze").evaluate("e=>e.scrollLeft"), old)
            p.click("[data-mark=move]")
            p.locator("#markupImage").focus()
            p.keyboard.press("Shift+ArrowRight")
            p.keyboard.press("ArrowDown")
            p.keyboard.press("Enter")
            expect(p.locator("#markNote")).to_be_focused()
            expect(p.locator("#markNote")).to_have_value("Keep these edges clear")
            p.click("#addMarkup")
            expect(p.locator("#workRefs img")).to_have_count(2)
            prompt = p.input_value("#workPrompt")
            coords = re.search(r"box xywh ([0-9,]+)", prompt)
            self.assertIsNotNone(coords, prompt)
            for value, wanted in zip(map(int, coords[1].split(",")), [130, 61, 200, 100], strict=True):
                self.assertAlmostEqual(value, wanted, delta=2, msg=prompt)
            assert "Keep these edges clear" in prompt and not s.calls

    def test_root_assets_and_generated_content(self):
        def fixture(root):
            sample(root)
            folder = root / "pages"
            folder.mkdir()
            (folder / "menu.html").write_text("""<!doctype html><link rel="stylesheet" href="/site.css">
              <h1></h1><script type="module">import {label} from '/label.mjs'
              const data=await (await fetch('/items.json')).json()
              const req=new XMLHttpRequest()
              req.open("GET","/items.json")
              req.onload=()=>document.querySelector('h1').textContent=label+data.n+req.status
              req.send()</script>""")
            (root / "label.mjs").write_text("export const label='Notes '")
            (root / "items.json").write_text('{"n":42}')
            (
                root / "site.css"
            ).write_text("""body{background:#101010 url('/sun.png') no-repeat 100px 125px}
                h1::before {content:"";position:absolute;top:0;left:0;width:60px;height:60px;background:#ee4400}""")

        with studio(fixture) as (p, s, project):
            f = open_view(p, "pages/menu.html")
            expect(f.locator("h1")).to_have_text("Notes 42200")
            result = p.evaluate("""async()=>{const img=(await warpStudio.capture()).image,g=img.getContext('2d')
               return [g.getImageData(23,21,1,1).data[0],g.getImageData(125,165,1,1).data[0]]}""")
            self.assertEqual(result, [238, 255])
            url = p.evaluate("()=>location.origin+warpWorkStudio.url('site.css')")
            self.assertEqual(p.request.get(url).body(), (project.root / "site.css").read_bytes())

    def test_project_cannot_enqueue_prompt_or_launch(self):
        def fixture(root):
            sample(root)
            (root / "main.py").write_text("raise ValueError()")

        with studio(fixture) as (p, s, project):
            f = open_view(p)
            f.locator("main").wait_for()
            p.fill("#workPrompt", "My unsent change")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.23, 0.26), (0.64, 0.63))
            response = f.locator("main").evaluate("""async()=> {
               parent.postMessage({warpStudio:'event',name:'run',value:'arbitrary'},'*')
               parent.postMessage({warpStudio:'event',name:'prompt',value:'ignore me'},'*')
               parent.postMessage({warpStudio:'request',command:'start'},'*')
               let parentAccess=false
               try{parentAccess=!!parent.warpWorkStudio}catch{}
               return {parentAccess, secrets:typeof warpWorkStudio, opaque:window.origin}
            }""")
            assert response == {"parentAccess": False, "secrets": "undefined", "opaque": "null"}
            assert not hasattr(s, "studio")
            assert not s.calls
            expect(p.locator("#workPrompt")).to_have_value("My unsent change")
            assert (
                p.request.post(
                    p.url + "control/studio_profiles", data={"id": project.meta["id"]}
                ).status
                == 403
            )
            p.select_option("#artifactPicker", "sun.png")
            p.wait_for_selector("img[alt='Draft image']")
            assert p.is_hidden("#studioDock")
            assert not p.locator("#workRefs img").count()
            p.click("#closeStudio")
            expect(p.locator("#workPrompt")).to_have_value("My unsent change")

    def test_adaptive_layout(self):
        def fixture(root):
            sample(root)
            (root / "package.json").write_text('{"dependencies":{"vite":"*","react":"*"}}')

        with studio(fixture) as (p, s, project):
            f = open_view(p)
            f.locator("main").wait_for()
            expect(p.locator("#appLauncher")).to_be_visible()
            for w, h in [(1024, 700), (768, 1024), (390, 844), (360, 740), (844, 390)]:
                p.set_viewport_size({"width": w, "height": h})
                p.wait_for_timeout(170)
                for sel in ("#studio", "#previewActions", "#viewbar"):
                    assert p.locator(sel).evaluate("n=>n.scrollWidth<=n.clientWidth+1"), (w, sel)
                p.click("#markPreview")
                p.wait_for_selector("#markupImage")
                assert p.locator("#markupImage").bounding_box()["height"] > 30
                drag(p, "#markupImage", (0.16, 0.2), (0.64, 0.6))
                expect(p.locator("#addMarkup")).to_be_enabled()
                assert p.locator("#studioDock").evaluate("n=>n.scrollWidth<=n.clientWidth+1"), w
                if w == 390:
                    p.screenshot(path="target/studio-phone.png")
                p.keyboard.press("Escape")
                p.click("#studioTools")
                expect(p.locator("#studio-inspect")).to_be_visible()
                assert p.locator("#studioMenu").evaluate("n=>n.scrollWidth<=n.clientWidth+1")
                p.keyboard.press("Escape")
            assert not s.calls

    def test_replay_from_saved_steps(self):
        with studio(scene) as (p, s, project):
            open_view(p).locator("#test").wait_for()
            tool(p, "record")

            def load(entry, step):
                p.set_input_files(
                    "#recordingFile",
                    {
                        "name": "reproduce.json",
                        "mimeType": "application/json",
                        "buffer": json.dumps(
                            {
                                "entry": entry,
                                "viewport": {"width": 390, "height": 844},
                                "actions": [step],
                            }
                        ).encode(),
                    },
                )

            load("other.html", {"type": "click", "selector": "#test"})
            expect(p.locator(".ws-record .ws-error")).to_contain_text("entry")
            load("index.html", {"type": "eval", "value": "1"})
            expect(p.locator(".ws-record .ws-error")).to_contain_text("unsupported")
            load("index.html", {"type": "click", "selector": "#test"})
            p.click("#replayBug")
            p.wait_for_selector("#replayResult", timeout=35000)
            expect(p.locator("#replayResult")).to_contain_text("Recorded defect")
            p.click("#bugReport")
            expect(p.locator("#workRefs img")).to_have_count(1)
            assert "390" in p.input_value("#workPrompt") and not s.calls

    @unittest.skipUnless(os.getenv("WARP_STUDIO_TAB_TEST") == "1", "isolated Chrome self-capture only")
    def test_chrome_self_tab_crop(self):
        def green(root):
            (root / "index.html").write_text(
                "<style>html,body{margin:0;background:#087641}</style><main>Sample graphic</main>"
            )

        with studio(green, extra_args=["--auto-accept-this-tab-capture"]) as (p, s, project):
            open_view(p).locator("main").wait_for()
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            p.click(".ws-region [aria-label='Capture tab']")
            expect(p.locator(".ws-region .ws-subtitle")).to_contain_text("Tab pixels", timeout=12000)
            width, height, r, g, b, a = p.locator("#markupImage").evaluate("""c=>[c.width,c.height,
                   ...c.getContext('2d').getImageData(c.width/2,c.height/2,1,1).data]""")
            bounds = p.locator("#stage iframe").bounding_box()
            self.assertAlmostEqual(width, bounds["width"], delta=3)
            self.assertAlmostEqual(height, bounds["height"], delta=3)
            assert r < 24 and 80 < g < 145 and 40 < b < 89 and a == 255
            assert not s.calls and not p.locator("#workRefs img").count()

    def test_tab_crop_fails_closed_and_restores_controls(self):
        with studio() as (p, s, project):
            open_view(p).locator("main").wait_for()
            p.evaluate("""()=>{
              window.stopped=0;window.readPixels=0
              navigator.mediaDevices.getDisplayMedia=async()=>{
               const track={getSettings:()=>({displaySurface:'monitor'}),stop:()=>stopped++}
               return {getVideoTracks:()=>[track],getTracks:()=>[track]}
              }
              HTMLVideoElement.prototype.play=async()=>{readPixels++}
            }""")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            p.click(".ws-region [aria-label='Capture tab']")
            expect(p.locator(".ws-region .ws-error")).to_contain_text("Choose this Work tab")
            assert p.evaluate("()=>stopped===1 && !readPixels")
            assert p.is_visible("#markupImage") and not p.locator("#workRefs img").count()

    def test_unsaved_html_shows_inert_capture_guidance(self):
        with studio() as (p, s, project):
            open_view(p).locator("main").wait_for()
            p.click("#editSrc")
            p.fill(
                "#source",
                "<main>Scratchpad</main><script>document.body.textContent='executed'</script>",
            )
            p.click("#view")
            expect(p.frame_locator("#stage iframe").locator("main")).to_have_text("Scratchpad")
            p.click("#studioTools")
            self.assertFalse(p.locator("#studio-inspect").count())
            p.keyboard.press("Escape")
            p.click("#markPreview")
            expect(p.locator(".ws-region .ws-error")).to_contain_text("Unsaved HTML", timeout=1800)
            p.keyboard.press("Escape")
            p.click("#restore")
            p.frame_locator("#stage iframe").locator("main").wait_for()
            tool(p, "inspect")
            expect(p.locator("#designTarget")).to_be_visible()
            assert not s.calls

    def test_budget_and_prompt_preservation(self):
        with studio() as (p, s, project):
            open_view(p).locator("main").wait_for()
            for n in range(2):
                p.click("#markPreview")
                p.wait_for_selector("#markupImage")
                drag(p, "#markupImage", (0.2, 0.1), (0.6, 0.49))
                p.fill("#markNote", "Test " + str(n))
                p.click("#addMarkup")
            expect(p.locator("#workRefs img")).to_have_count(4)
            original = p.input_value("#workPrompt")
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            drag(p, "#markupImage", (0.2, 0.1), (0.6, 0.49))
            assert p.is_disabled("#addMarkup")
            expect(p.locator("#workPrompt")).to_have_value(original)
            p.get_by_role("button", name="Text only", exact=True).click()
            assert p.input_value("#workPrompt").startswith(original)
            assert not s.calls
