import math
import random
import unittest
import xml.etree.ElementTree as ET

from PIL import Image

import figure

PERSON = "person right 139 90 126 187 232 69 205 133 199 335 75 325 #ce815c #3d2823 #21908d #34425d"
DOG = "hound right 233 174 95 175 308 127 279 295 224 295 156 295 51 295 12 104 #b55424 #f6d8a6 #472e22"


class Geometry(unittest.TestCase):
    def test_reach(self):
        rng = random.Random(1204)
        for _ in range(500):
            x, y = rng.uniform(-50, 50), rng.uniform(-50, 50)
            a, b = rng.uniform(3, 30), rng.uniform(3, 30)
            p = complex(x, y)
            root = complex(y, x)
            joint, stretch = figure.bend(root, p, a, b, 1j)
            self.assertTrue(math.isfinite(abs(joint)))
            if abs(p - root) >= abs(a - b):
                self.assertAlmostEqual(abs(p - joint), b * (1 + stretch), places=5)
                self.assertAlmostEqual(abs(root - joint), a * (1 + stretch), places=5)

    def test_body(self):
        for line in (PERSON, DOG):
            rig = figure.draw(line)
            self.assertEqual(len(rig.chains), 4)
            self.assertEqual(len({c[-1] for c in rig.chains}), 4)
            self.assertTrue(all(p in rig.anchors for c in rig.chains for p in c))
            ET.fromstring("<svg>" + rig.svg() + "</svg>")
            im = Image.new("RGBA", (352, 380))
            rig.raster(im, 1)
            for c in rig.chains:
                for name in c:
                    p = rig.anchors[name]
                    # Extremity can be on the exact boundary.
                    self.assertIsNotNone(
                        im.crop(
                            (int(p.real) - 2, int(p.imag) - 2, int(p.real) + 3, int(p.imag) + 3)
                        ).getbbox(),
                        name,
                    )

    def test_mirror(self):
        for line in (PERSON, DOG):
            parts = line.split()
            parts[1] = "left"
            for i in range(2, 14 if parts[0] == "person" else 18, 2):
                parts[i] = str(350 - int(parts[i]))
            source = figure.draw(line)
            mirrored = figure.draw(" ".join(parts))
            for key, p in source.anchors.items():
                self.assertAlmostEqual(
                    abs(mirrored.anchors[key] - (350 - p.conjugate())), 0, places=5, msg=key
                )

    def test_invalid(self):
        for bad in (
            PERSON.replace("139", "inf"),
            DOG + " junk",
            DOG.replace("#472e22", "url(test)"),
            PERSON.replace("139 90", "126 187"),
            "person left",
            PERSON.replace("139", "nan"),
        ):
            with self.assertRaises(ValueError):
                figure.draw(bad)

    def test_hands(self):
        open_hand = figure.draw(PERSON)
        pose = figure.draw(PERSON + " grip point")
        for side in ("far", "near"):
            self.assertEqual(open_hand.anchors[side + "Wrist"], pose.anchors[side + "Wrist"])
            self.assertEqual(open_hand.anchors[side + "Hand"], pose.anchors[side + "Hand"])
            for name in ("Thumb", "Index", "Middle", "Ring", "Little"):
                self.assertIn(side + name, pose.anchors)
        self.assertLess(
            abs(pose.anchors["farIndex"] - pose.anchors["farHand"]),
            abs(open_hand.anchors["farIndex"] - open_hand.anchors["farHand"]),
        )
        self.assertTrue(
            figure.fit(PERSON + " grip point", (320, 360), (640, 720)).endswith(" grip point")
        )
        with self.assertRaises(ValueError):
            figure.draw(PERSON + " grip invalid")

    def test_fit(self):
        pose = figure.draw(figure.fit(PERSON, (320, 360), (640, 720)))
        self.assertEqual(pose.anchors["farHand"], complex(464, 138))


class Integration(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.doc = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 400"><g transform="translate(335 0)"><!--pose {PERSON}--></g></svg>'

    def test_svg_expansion(self):
        text, issues = figure.expand_svg(self.doc)
        self.assertTrue(figure.DEFS.search(text))
        self.assertTrue(figure.SLOT.search(text)[2])
        self.assertEqual(figure.expand_svg(text)[0], text)
        changed = figure.expand_svg(text.replace("139 90", "130 88"))[0]
        self.assertNotEqual(text, changed)
        self.assertEqual(changed.count("data-pi-poses="), 1)
        edited = changed.replace("<polygon ", '<polygon opacity=".6" ', 1)
        with self.assertRaises(ValueError):
            figure.expand_svg(edited)
        with self.assertRaises(ValueError):
            figure.expand_svg(self.doc.replace("#ce815c", "foo"))
        self.assertEqual(figure.expand_svg("<svg/>")[0], "<svg/>")

    def test_unresolved_slots(self):
        with self.assertRaises(ValueError):
            figure.check_slots(self.doc)
        expanded = figure.expand_svg(self.doc)[0]
        figure.check_slots(expanded)
        with self.assertRaises(ValueError):
            figure.check_slots(expanded.replace("139 90", "99 90"))
        with self.assertRaises(ValueError):
            figure.check_slots(self.doc.replace("139 90", "139\\n90").replace("\\n", "\n"))
        figure.check_slots("<svg><!-- pose sketches in blue --></svg>")

    def test_scope(self):
        file = self.root / "sample.svg"
        file.write_text(self.doc)
        with self.assertRaises(ValueError):
            figure.compile_svg(self.root, file.name, ["other.svg"])
        self.assertEqual(file.read_text(), self.doc)
        self.assertTrue(figure.compile_svg(self.root, file.name, [])["changed"])
        self.assertFalse(figure.compile_svg(self.root, file.name, [])["changed"])

    def test_chrome_projection(self):
        import pose_review
        import webcheck

        file = self.root / "scene.svg"
        text = figure.expand_svg(self.doc)[0]
        file.write_text(text)
        shots = self.root / "proof"
        report = webcheck.run(self.root, file.name, mode="quick", shot_dir=shots)
        self.assertFalse(report.get("errors"))
        stats = pose_review.sheet(
            text, shots / report["screenshot"], shots / "actor.png", report, detector=False
        )
        self.assertEqual(len(stats), 1)
        self.assertGreater(stats[0]["bounds"][0], 550)
        self.assertIn("visibility", stats[0], str(report.get("visual", {}).get("poseAuditSkipped")))
        self.assertGreater(stats[0]["visibility"]["contribution"]["head"], 0.35)
        self.assertGreater(stats[0]["visibility"]["contribution"]["nearHand"], 0.10)
        with Image.open(shots / "actor.png") as im:
            self.assertEqual(im.size, (696, 342))

    def test_real_chrome_occlusion(self):
        import pose_review
        import webcheck

        file = self.root / "scene.svg"
        text = figure.expand_svg(
            self.doc.replace(
                "</svg>", '<rect x="510" y="104" width="65" height="55" fill="#000"/></svg>'
            )
        )[0]
        file.write_text(text)
        shots = self.root / "proof"
        report = webcheck.run(self.root, file.name, mode="quick", shot_dir=shots)
        stats = pose_review.sheet(
            text, shots / report["screenshot"], shots / "actor.png", report, detector=False
        )
        self.assertIn("nearHand", stats[0]["visibility"]["low"])
        self.assertNotIn("head", stats[0]["visibility"]["low"])

    def test_paint_occlusion(self):
        import paint_engine
        import pose_review

        score = (
            "canvas 360 380 #eeeeee\n"
            + PERSON
            + "\nlayer cover\npoly #345678 176 110 240 110 240 150 176 150"
        )
        actual = paint_engine.render(score)[0]
        without = paint_engine.render(score, hide_poses=True)[0]
        info = pose_review.pose_visibility(score, actual, without)[0]
        self.assertIn("nearHand", info["low"])
        self.assertNotIn("farHand", info["low"])
        self.assertNotIn("head", info["low"])

    def test_paint_tool(self):
        import paint_engine
        import pose_review

        for line in (PERSON, DOG):
            score = "canvas 360 380 #eeeeee\nlayer actor\n" + line
            file = self.root / "scene.paint.txt"
            file.write_text(score)
            paint_engine.paint(self.root, file.name)
            stats = pose_review.sheet(
                score, self.root / "scene.png", self.root / "overlay.png", detector=False
            )
            self.assertEqual(len(stats), 1)
            self.assertEqual(len(stats[0]["chains"]), 4)
