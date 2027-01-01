import math
import unittest

import hand_pose
import figure
import paint_engine
import live_paint

SCENE = """canvas 360 300 #345678
layer base
shadow #1b2233bb 145 180 72 25 7
form #ac5f32 150 120 55 60 -1 -1
bristle #ddad89 14 20 210 110 184 305 110
wet #fafde5 21 30 70 80 50 135 160
layer detail
hand right 179 251 184 157 #ce805c pinch palm 23
"""


class Painter(unittest.TestCase):
    def test_scene(self):
        image, _, n = paint_engine.render(SCENE)
        self.assertEqual(n, 5)
        self.assertEqual(image.tobytes(), paint_engine.render(SCENE)[0].tobytes())
        self.assertEqual(live_paint.preview(SCENE)["marks"], 5)
        left = paint_engine.render("canvas 200 200 #ffffff\nform #995533 100 100 72 72 -1 0")[0]
        self.assertGreater(left.getpixel((54, 100))[0], left.getpixel((146, 100))[0])

    def test_patch(self):
        img = paint_engine.render(SCENE)[0]
        second = paint_engine.render(SCENE + "layer repair\nregion 100 120 70 40 5\nwash #aaa #bbb")[0]
        self.assertNotEqual(img.tobytes(), second.tobytes())
        self.assertEqual(img.crop((0, 0, 95, 300)).tobytes(), second.crop((0, 0, 95, 300)).tobytes())

    def test_stream(self):
        stream = "<tool_call>\n<function=write>\n<parameter=content>\n" + SCENE + "unfinished"
        self.assertEqual(live_paint.score_prefix(stream), SCENE.rstrip())
        self.assertEqual(live_paint.score_prefix(stream.replace("=write", "=read")), "")
        self.assertEqual(live_paint.score_prefix(stream + "<tool_call><function=read>"), "")

    def test_preview_with_comments(self):
        x=live_paint.score_prefix("<tool_call><function=write><parameter=content>// mood\n"+SCENE+"bad mark\n")
        self.assertEqual(live_paint.preview(x)["skipped"],1)
        with self.assertRaises(ValueError):paint_engine.render(x)

    def test_hands(self):
        base = None
        for g in hand_pose.GESTURES:
            p = hand_pose.skeleton(g)
            self.assertEqual(len(p), 21)
            lengths = [
                math.dist(p[k], p[j])
                for name in hand_pose.FINGERS
                for k, j in zip(hand_pose.digit_names(name), hand_pose.digit_names(name)[1:])
            ]
            if base is None:
                base = lengths
            for x, y in zip(base, lengths):
                self.assertAlmostEqual(x, y, places=6)
            if g == "pinch":
                self.assertLess(math.dist(p["Thumb"], p["Index"]), 0.15)
            for side in ("right", "left"):
                for angle in (-55, 0, 55):
                    self.assertEqual(
                        len(
                            figure.draw(f"hand {side} 120 250 120 156 #334455 {g} palm {angle}").chains
                        ),
                        5,
                    )

    def test_bad_input(self):
        for line in (
            "region 1 2 3 4 60",
            "shadow #123 1 1 20 30 -1",
            "form #123 2 3 4 5 nan 0",
            "hand left 1 1 4 25 #454545 grip back 90",
        ):
            with self.assertRaises(ValueError):
                paint_engine.render(SCENE + line)
