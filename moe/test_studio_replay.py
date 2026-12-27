import unittest

from studio_replay import normalize
from test_studio import expect, open_view, studio, tool


def scene(root):
    (root / "index.html").write_text("""<!doctype html>
<style>body{font:24px system-ui;background:#daeae8;padding:25px}input,button{display:block;padding:12px;margin:18px}</style>
<h1>Playground</h1>
<input type="password" id="password">
<input id="note">
<button id="test">Try it</button><p></p>
<script>
document.querySelector('#test').onclick=()=>{
    document.querySelector('p').textContent='Action completed'
    throw Error('Recorded defect')
}
</script>""")


class ReplayTests(unittest.TestCase):
    def test_private_values_omitted_in_steps_and_capture(self):
        with studio(scene) as (p, s, project):
            f = open_view(p)
            f.locator("#note").wait_for()
            tool(p, "record")
            p.click("#recordStart")
            p.wait_for_selector("#recordStop")
            f.locator("#note").fill("never share this")
            f.locator("#note").click()
            p.click("#recordStop")
            p.wait_for_selector("#replayBug")
            self.assertNotIn("never share", p.inner_text("#studioDock"))
            xy = f.locator("#note").evaluate(
                "n=>{const b=n.getBoundingClientRect();return [(b.x+b.width*.6)/innerWidth,(b.y+b.height*.5)/innerHeight]}"
            )
            p.click("#replayBug")
            p.wait_for_selector("#replayResult", timeout=35000)
            samples = p.locator(".ws-thumbs canvas").evaluate_all(
                """(cs,[x,y])=>cs.map(c=>Array.from(
               c.getContext('2d').getImageData(x*c.width,y*c.height,1,1).data))""",
                xy,
            )
            self.assertEqual(len(samples), 3, p.inner_text("#studioDock"))
            for pixel in samples:
                self.assertEqual(pixel, [119, 119, 119, 255], samples)
            p.click("#bugReport")
            self.assertNotIn("never share", p.input_value("#workPrompt"))
            self.assertFalse(s.calls)

    def test_reject_script(self):
        for a in [
            {"type": "eval", "expression": "bad"},
            {"type": "click", "selector": "x >> y"},
            {"type": "press", "key": "Control+T"},
            {"type": "click", "selector": "div", "x": 2},
        ]:
            with self.assertRaises(ValueError):
                normalize([a])

    def test_capture_and_rerun(self):
        with studio(scene, expected_errors=["Recorded defect"]) as (p, s, project):
            f = open_view(p)
            f.locator("#test").wait_for()
            tool(p, "record")
            p.get_by_label("Include text fields").check()
            p.click("#recordStart")
            p.wait_for_selector("#recordStop")
            f.locator("#password").fill("never-copy-this-string")
            f.locator("#note").fill("example")
            f.locator("#test").click()
            p.click("#recordStop")
            p.wait_for_selector("#replayBug")
            panel = p.inner_text("#studioDock")
            self.assertNotIn("never-copy", panel)
            self.assertIn("example", panel)
            self.assertIn("Recorded defect", panel)
            p.click("#replayBug")
            p.wait_for_selector("#replayResult", timeout=35000)
            self.assertIn("Recorded defect", p.inner_text("#replayResult"))
            self.assertIn("click #test: ok", p.inner_text("#replayResult"))
            p.screenshot(path="target/studio-replay.png")
            p.click("#bugReport")
            prompt = p.input_value("#workPrompt")
            self.assertIn("browser_check", prompt)
            self.assertNotIn("never-copy", prompt)
            expect(p.locator("#workRefs img")).to_have_count(2)
            self.assertFalse(s.calls)


if __name__ == "__main__":
    unittest.main()
