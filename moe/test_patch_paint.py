import tempfile, unittest, json
from pathlib import Path
from PIL import Image
import paintover_tools, director


class BrushPatch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "source.png"
        self.image = Image.new("RGBA", (96, 80), (22, 77, 155, 151))
        self.image.putpixel((31, 31), (255, 255, 255, 0))
        self.image.save(self.src)
        self.spec = dict(canvas=[96, 80], rect=[18, 20, 48, 40], layers=[dict(file="local.paint.txt")])
        (self.root / "local.paint.txt").write_text("canvas 48 40 #00000000\noval #ff7744 20 20 16 15")

    def render(self):
        (self.root / "job.json").write_text(json.dumps(self.spec))
        return paintover_tools.run_paintover(
            self.root,
            dict(action="render", input="source.png", job="job.json"),
            shot_dir=self.root / "shots",
        )

    def test_lock(self):
        prior = self.src.read_bytes()
        out = self.render()
        self.assertEqual(prior, self.src.read_bytes())
        self.assertEqual(out["report"]["outsideRect"], 0)
        self.assertEqual(out["report"]["alphaChanges"], 0)
        self.assertGreater(out["report"]["changes"], 100)
        self.assertEqual(len(out["shots"]), 3)
        with Image.open(self.root / out["result_path"]) as result:
            self.assertEqual(result.getpixel((31, 31)), (255, 255, 255, 0))
            self.assertEqual(result.getpixel((38, 40)), (255, 119, 68, 151))

    def test_protection(self):
        (self.root / "mask.paint.txt").write_text("canvas 48 40 #00000000\noval #ffffff 20 20 6 6")
        self.spec.update(protect="mask.paint.txt")
        self.spec["layers"][0].update(mode="erase")
        out = self.render()
        with Image.open(self.root / out["result_path"]) as result:
            self.assertEqual(result.getpixel((38, 40)), self.image.getpixel((38, 40)))
            self.assertEqual(result.getpixel((48, 40))[-1], 0)

    def test_reject(self):
        self.spec["rect"][0] = 88
        with self.assertRaises(ValueError):
            self.render()
        self.spec["rect"][0] = 1
        (self.root / "local.paint.txt").write_text("canvas 48 40 #ffffff\noval #fff 15 15 12 12")
        with self.assertRaises(ValueError):
            self.render()
        self.spec["layers"][0]["file"] = "../evil.paint.txt"
        with self.assertRaises(ValueError):
            self.render()

    def test_hybrid(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="40" viewBox="18 20 48 40"><rect x="34" y="33" width="10" height="16" fill="red"/></svg>'
        (self.root / "base.svg").write_text(svg)
        (self.root / "protect.svg").write_text(svg.replace('width="10"', 'width="2"'))
        self.spec.update(protect="protect.svg")
        self.spec["layers"].insert(0, dict(file="base.svg"))
        self.spec["layers"][1]["opacity"] = 0.5
        out = self.render()
        self.assertEqual(out["report"]["outsideRect"], 0)
        self.assertEqual(out["report"]["alphaChanges"], 0)
        with Image.open(self.root / out["result_path"]) as result:
            self.assertEqual(result.getpixel((35, 40)), self.image.getpixel((35, 40)))
            self.assertEqual(result.getpixel((48, 40)), self.image.getpixel((48, 40)))
            self.assertEqual(result.getpixel((38, 40)), (255, 60, 34, 151))
        layer = self.root / "local.paint.txt"
        layer.write_text(layer.read_text().removeprefix("canvas "))
        again = self.render()
        self.assertEqual((self.root / out["result_path"]).read_bytes(),
                         (self.root / again["result_path"]).read_bytes())
        self.spec["layers"].reverse()
        with self.assertRaisesRegex(ValueError, "before brush"):
            self.render()

    def test_hybrid_route(self):
        guide = lambda text: director.domain_build_guidance("paintover", text)
        self.assertIn("finish.paint.txt", guide("Change the cuff"))
        self.assertIn("finish.paint.txt", guide("SVG with brush layers"))
        self.assertNotIn("finish.paint.txt", guide("SVG only"))
        self.assertNotIn("finish.paint.txt", guide("Use brush layers"))

    def test_route(self):
        self.assertIn("brush", director.domain_build_guidance("paintover", "Use brush layers"))
        self.assertIn("viewBox", director.domain_build_guidance("paintover", "Use SVG layers"))
