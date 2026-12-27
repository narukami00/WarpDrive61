import unittest

from playwright.sync_api import expect

from test_studio import CSS, drag, open_view, studio, tool


class DesignTests(unittest.TestCase):
    def test_css_trial(self):
        with studio() as (p, _, project):
            f = open_view(p)
            h = f.locator("h1")
            h.wait_for()
            tool(p, "inspect")
            p.wait_for_selector("#designTarget")
            r = h.bounding_box()
            p.mouse.click(r["x"] + r["width"] * 0.32, r["y"] + 12)
            expect(p.locator(".ws-selector")).to_contain_text("h1")

            def style(key, value):
                p.locator('[data-style="' + key + '"]').evaluate(
                    "(n,val)=>{n.value=val;n.dispatchEvent(new Event('input'))}", value
                )

            style("font-size", 58)
            expect(h).to_have_css("font-size", "58px")
            style("color", "#ffce92")
            expect(h).to_have_css("color", "rgb(255, 206, 146)")
            p.get_by_role("button", name="Undo", exact=True).click()
            expect(h).to_have_css("color", "rgb(255, 237, 212)")
            p.get_by_role("button", name="Move", exact=True).click()
            drag(p, "#designTarget", (0.2, 0.4), (0.24, 0.47))
            expect(p.locator("#cssChanges")).to_contain_text("translate")
            p.get_by_role("button", name="Reset CSS", exact=True).click()
            assert not h.get_attribute("style")
            style("font-size", 68)
            expect(h).to_have_css("font-size", "68px")
            style("color", "#ffce92")
            expect(p.locator("#cssChanges")).to_contain_text("#ffce92")
            p.wait_for_selector("#notice", state="hidden")
            dock = p.locator("#studioDock").bounding_box()
            assert dock["x"] >= p.locator("#studio").bounding_box()["x"]
            assert dock["x"] + dock["width"] <= p.locator("#stage").bounding_box()["x"] + 1
            p.screenshot(path="target/studio-design.png")
            p.get_by_role("button", name="Collapse panel").click()
            assert not p.is_visible("#useStyles")
            p.get_by_role("button", name="Expand panel").click()
            p.click("#useStyles")
            prompt = p.input_value("#workPrompt")
            assert "#ffce92" in prompt and "font-size: 68px" in prompt and "translate" not in prompt, (
                prompt
            )
            assert (project.root / "site.css").read_text() == CSS
