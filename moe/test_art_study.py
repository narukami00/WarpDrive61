import tempfile
import unittest
from pathlib import Path

from PIL import Image

import art_study
import director
import webcheck


class PiArt(unittest.TestCase):
    def test_medium(self):
        for prompt, hint in [
            ("Paint a watercolor landscape", "focal plane"),
            ("Design a flat SVG logo", "counterforms"),
            ("Illustration of a dancing fox", "gesture"),
            ("Make a brass compass", "shared origin"),
        ]:
            domain = "painting" if "watercolor" in prompt else "svg"
            self.assertEqual(director.classify_task(prompt), domain)
            self.assertIn(hint, director.blueprint_messages(prompt, domain)[1]["content"])
            polish = director.build_polish_prompt(prompt, "", domain, [])
            self.assertIn(hint, polish)
            self.assertNotIn("PBR", polish)
            self.assertNotIn("bevel", polish)
        self.assertEqual(director.classify_task("Build a painting game"), "game")
        self.assertEqual(director.classify_task("Paintover this sleeve"), "paintover")
        report = {"visual": {"svgs": [{"shapes": 8, "coveragePct": 100, "marginsPct": {"left": 0}}]}}
        self.assertFalse(director.audit_visual_report(report, "svg")["issues"])

    def test_registered_study(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            name = "shot-123-abc123.png"
            img = Image.new("RGB", (800, 400), "blue")
            img.paste("red", (100, 0, 500, 400))
            img.save(folder / name)
            r = {
                "entry": "art.svg",
                "screenshot": name,
                "visual": {"viewport": [400, 200], "svgs": [{"rect": [50, 0, 200, 200]}]},
            }
            result = art_study.proof(folder, r)
            with Image.open(result) as sheet:
                self.assertEqual(sheet.size, (672, 248))
                self.assertEqual(sheet.getpixel((150, 112)), (255, 0, 0))
                for x in (336, 560):
                    self.assertEqual(sheet.getpixel((x, 112)), (76, 76, 76))
            self.assertIsNone(art_study.try_proof(folder, dict(r, screenshot="../" + name)))

    def test_observe_act_verify(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "index.html").write_text("""<!doctype html><body>
              <section id="tools"><button disabled>Reset</button>
              <button aria-expanded="false" onclick="this.setAttribute('aria-expanded','true');this.innerText='Opened'">Open</button></section>
              <input type=password value="fixture-secret">
              <button style="position:absolute;top:1100px">Below</button>
              <button style="position:absolute;left:600px;top:60px">Covered</button>
              <div style="position:absolute;left:580px;top:55px;width:200px;height:80px"></div>
              </body>""")

            def inspect(actions):
                return webcheck.run(
                    root, "index.html", actions=actions, mode="quick", shot_dir=root / "shots"
                )

            first = inspect([])
            targets = first["visual"]["controls"]
            self.assertEqual(
                [x["state"] for x in targets],
                ["disabled", "ready", "private", "offscreen", "center covered"],
            )
            self.assertNotIn("fixture-secret", str(targets))
            self.assertNotIn("fixture-secret", webcheck.format_report(first))
            selector = targets[1]["selector"]
            self.assertIn(selector, webcheck.format_report(first))
            after = inspect([{"type": "click", "selector": selector}])
            self.assertEqual(after["visual"]["controls"][1]["expanded"], "true")
            self.assertIn("Opened", webcheck.format_report(after))
