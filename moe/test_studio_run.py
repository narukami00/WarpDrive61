import re
import unittest

from test_studio import expect, open_view, studio, tool
from test_studio_process import APP


class RunUI(unittest.TestCase):
    def test_managed_phone_record_replay_and_detach(self):
        with studio(lambda root: (root / "main.py").write_text(APP)) as (p, s, project):
            open_view(p, "main.py")
            p.click("#appLauncher")
            p.click("#reviewRun")
            p.click("#approveRun")
            p.wait_for_selector("#openManaged", timeout=20000)
            p.click("#openManaged")
            p.select_option("[aria-label='App viewport']", "390x844")
            p.wait_for_function(
                "()=>document.querySelector('#managedView')?.naturalWidth===390", timeout=22000
            )
            tool(p, "record")
            p.click("#recordStart")
            p.wait_for_selector("#recordStop")
            b = p.evaluate("()=>warpStudio.bounds()")
            p.mouse.click(b["left"] + 25 * b["width"] / 390, b["top"] + 76 * b["height"] / 844)
            p.wait_for_function(
                "async()=> (await warpStudio.send('report')).text.includes('42')", timeout=8000
            )
            p.click("#recordStop")
            p.wait_for_selector("#replayBug")
            expect(p.locator(".ws-steps")).to_contain_text("click #add")
            p.once("dialog", lambda d: d.accept())
            p.click("#replayBug")
            p.wait_for_selector("#replayResult", timeout=16000)
            expect(p.locator("#replayResult")).to_contain_text("click #add")
            p.click("#bugReport")
            expect(p.locator("#workRefs img")).to_have_count(2)
            assert "390" in p.input_value("#workPrompt") and not s.calls
            run = s.studio.runs[project.meta["id"]]
            p.get_by_role("button", name="Back to file").click()
            p.wait_for_selector("#managedView", state="detached")
            for _ in range(60):
                if run.browser is None:
                    break
                p.wait_for_timeout(100)
            self.assertIsNone(run.browser)
            self.assertTrue(run.alive())
            p.click("#appLauncher")
            p.click("#stopManaged")
            p.wait_for_selector("#stopManaged", state="hidden")
            self.assertFalse(run.alive())

    def test_app(self):
        with studio(lambda root: (root / "main.py").write_text(APP)) as (p, s, project):
            open_view(p, "main.py")
            p.click("#appLauncher")
            p.click("#reviewRun")
            expect(p.locator(".ws-approve pre")).to_contain_text("uvicorn")
            assert not s.studio.runs
            p.click("#approveRun")
            p.wait_for_selector("#openManaged", timeout=20000)
            p.click("#appApi")
            p.select_option("select[aria-label=Method]", "POST")
            p.fill("#apiPath", "/echo")
            p.fill("#apiData", '{"hello":"Studio"}')
            p.once("dialog", lambda d: d.accept())
            p.get_by_text("Send request", exact=True).click()
            expect(p.locator("#apiResponse")).to_contain_text("Studio")
            p.click("#openManaged")
            p.wait_for_selector("#managedView")
            for _ in range(100):
                if p.locator("#managedView").evaluate("i=>i.naturalWidth"):
                    break
                p.wait_for_timeout(150)
            assert p.locator("#managedView").evaluate("i=>i.naturalWidth") > 0
            p.screenshot(path="target/studio-server.png")
            p.click("#pointAt")
            p.locator("#previewTarget").click(position={"x": 25, "y": 76})
            expect(p.locator("#workPrompt")).to_have_value(re.compile("#add"))
            p.click("#markPreview")
            p.wait_for_selector("#markupImage")
            p.keyboard.press("Escape")
            p.locator('[aria-label="Stop server"]').click()
            p.wait_for_selector("#managedView", state="detached")
            assert not s.studio.runs[project.meta["id"]].alive()

    def test_terminal(self):
        with studio() as (p, s, project):
            open_view(p)
            tool(p, "run")
            p.click("#reviewRun")
            p.click("#approveRun")
            p.wait_for_selector(".xterm-screen")
            p.locator(".xterm-screen").click()
            p.keyboard.type("echo $((487+169))")
            p.keyboard.press("Enter")
            for _ in range(100):
                if "656" in p.locator("#appLog").text_content():
                    break
                p.wait_for_timeout(100)
            assert "656" in p.locator("#appLog").text_content()
            p.screenshot(path="target/studio-terminal.png")
            p.click("#stopManaged")
            p.wait_for_selector("#stopManaged", state="hidden")
            assert not s.studio.runs[project.meta["id"]].alive()


if __name__ == "__main__":
    unittest.main()
