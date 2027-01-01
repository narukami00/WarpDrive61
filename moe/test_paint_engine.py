import tempfile
import unittest
from pathlib import Path

from PIL import Image

import director
import paint_engine as engine

SCORE = """canvas 96 64 #ffffff
layer field
wash #ffffff #808080
poly #111111 0 0 5 20 20 30
oval #f04030bb 40 40 12 5
layer tint 0.6 multiply
brush #00ffff 10 0 0 15 24 80 14
layer light 0.7 screen
dry #ffffff 15 8 16 90 10
scatter #bbbbbb 100 1 45 45 12 10
dabs #fff 15 8 4 36 32 32 20 10
line #fafafa 3 0 12 55 15
layer holes 1 erase
oval #ffffff 50 50 10 10
"""


class Paint(unittest.TestCase):
    def test_layers(self):
        image, layers, marks = engine.render(SCORE)
        self.assertEqual((layers, marks), (4, 9))
        self.assertEqual(image.getpixel((50, 50))[3], 0)
        self.assertEqual(image.getpixel((80, 35))[3], 255)
        self.assertEqual(image.tobytes(), engine.render(SCORE)[0].tobytes())
        for mode, expected in [("screen", 192), ("multiply", 64), ("normal", 128)]:
            fill = engine.render(f"canvas 32 32 #808080\nlayer tint 1 {mode}\nwash #808080 #808080")[0]
            self.assertAlmostEqual(fill.getpixel((12, 12))[0], expected, delta=1)

    def test_safety(self):
        for bad in [
            "canvas 4096 2048 #ffffff",
            "line #000000 inf 0 0 10 0",
            "eval x",
            "oval #ffffff nan 10 3 4",
            "poly #ff0000 1 2 3",
            "scatter #ffffff 30000 2 20 30 45 65",
            "layer x 1 bad",
        ]:
            with self.assertRaisesRegex(ValueError, "line 2"):
                engine.render("canvas 120 120 #ffffff\n" + bad)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / "art.paint.txt").write_text(SCORE)
            with self.assertRaises(ValueError):
                engine.paint(root, "../art.paint.txt")
            with self.assertRaises(ValueError):
                engine.paint(root, "art.paint.txt", allowed=["other.png"])
            output = root / "art.png"
            Image.new("RGB", (16, 16)).save(output)
            raw = output.read_bytes()
            with self.assertRaises(ValueError):
                engine.paint(root, "art.paint.txt")
            self.assertEqual(output.read_bytes(), raw)

    def test_clip(self):
        im = engine.render("canvas 128 64 #ffffff\nclip 0 0 64 0 64 64 0 64\nwash #000000 #000000")[0]
        self.assertEqual(im.getpixel((10, 32)), (0, 0, 0, 255))
        self.assertEqual(im.getpixel((100, 32)), (255, 255, 255, 255))

    def test_handoff(self):
        self.assertEqual(director.single_art_target("Create a.svg, a landscape","svg"),"a.svg")
        self.assertEqual(director.single_art_target("Paint foo.png","painting"),"foo.png")
        self.assertFalse(director.single_art_target("Create a.svg plus b.svg","svg"))
        self.assertFalse(director.single_art_target("Edit a.svg","svg",["a.svg"]))
        self.assertFalse(director.single_art_target("Make src/a.svg","svg"))

    def test_director(self):
        self.assertEqual(director.classify_task("Draw an SVG watercolor illustration"), "svg")
        self.assertEqual(director.classify_task("Paint a watercolor illustration as PNG"), "painting")
        self.assertEqual(director.classify_task("More brushwork", ["a.png", "a.paint.txt"]), "painting")
        self.assertEqual(director.classify_task("Design a watercolor game"), "game")

    def test_score_diagnostics(self):
        raw = "# note\ncanvas 64 64 #000\nlayer x opacity 0.5 screen\nline #fff 2 2 4 12 14 47\ndry #aaa 3 1 1 6 6 18"
        warnings = []
        im = engine.render(raw, warnings)[0]
        self.assertEqual(len(warnings), 2)
        self.assertIn("x=47", warnings[0])
        self.assertEqual(
            im.tobytes(), engine.render(raw.replace("14 47", "14").replace("6 18", "6"))[0].tobytes()
        )
        with self.assertRaises(ValueError) as e:
            engine.render("canvas 20 20 #000\npoly #fff 2 2 2 2 1\nbrush #fff 2 10\nfoo")
        for n in (2, 3, 4):
            self.assertIn(f"line {n}", str(e.exception))

    def test_soft_layers(self):
        score = "canvas 60 60 #00000000\nlayer ink\nsoft #f80 30 30 20 20\nblur 1\ngrain 0.2"
        im = engine.render(score)[0]
        self.assertGreater(im.getpixel((30, 30))[3], im.getpixel((45, 30))[3])
        self.assertEqual(im.getpixel((55, 55))[3], 0)
        self.assertEqual(im.tobytes(), engine.render(score)[0].tobytes())

    def test_revise(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            score = root / "test.paint.txt"
            score.write_text(SCORE)
            shots = root / "proof"
            result = engine.paint(root, score.name, shots)
            self.assertEqual(len(result["shots"]), 2)
            png = root / "test.png"
            first = png.read_bytes()
            score.write_text(SCORE.replace("15 24", "30 60"))
            engine.paint(root, score.name, shots)
            self.assertNotEqual(first, png.read_bytes())
            self.assertEqual((shots / result["shots"][0]["file"]).read_bytes(), first)
