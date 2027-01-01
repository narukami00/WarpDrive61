import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from art_contest import Contest, eligible, thumbnail, vote


class TestContest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.draft = self.root / "draft"
        self.draft.mkdir()
        self.project = SimpleNamespace(
            home=self.root, draft=self.draft, shots=self.root / "shots", meta={"id": "abc"}, save=Mock()
        )
        self.w = SimpleNamespace(
            cancel=threading.Event(), _turn_deadline_ms=time.time() * 1000 + 900000
        )
        self.t = dict(prompt="Sample", events=[], answer="")
        self.c = Contest(self.w, self.project, self.t, "scene.svg")
        self.file = self.draft / "scene.svg"
        self.frame = self.root / "render.png"

    def test_only_eligible(self):
        opt = dict(visionReview=True, guidedMode="always", minutes=15, polishPasses=1, steps=16)
        self.assertTrue(eligible(opt, "a.svg", True, ()))
        for k, v in dict(
            visionReview=False, guidedMode="auto", minutes=14, polishPasses=0, steps=15
        ).items():
            self.assertFalse(eligible({**opt, k: v}, "a.svg", True, ()))
        self.assertFalse(eligible(opt, "a.svg", True, ("user.png",)))
        self.assertFalse(eligible(opt, "a.svg", False, ()))
        self.assertFalse(eligible(opt, "", True, ()))
        self.assertFalse(eligible({**opt, "allowed": ["a.png"]}, "a.png", True, ()))
        self.assertTrue(eligible({**opt, "allowed": ["a.png", "a.paint.txt"]}, "a.png", True, ()))
        self.assertFalse(eligible({**opt, "allowed": ["main.svg"]}, "a.svg", True, ()))

    def test_votes(self):
        self.assertEqual(vote("WINNER B\nStronger silhouette."), "B")
        self.assertIsNone(vote("WINNER B\nWINNER A"))
        self.assertIsNone(vote("No choice"))
        self.assertEqual(vote("WINNER B\nWINNER B clearly depicts the figures."), "B")
        self.assertEqual(vote("WINNER A\nWINNER B is far too dark."), "A")
        self.c.ask = Mock(side_effect=["WINNER B", "WINNER A"])
        self.assertEqual(self.c.decide("pass-1", [b"ab", b"cd"]), 1)
        a, b = self.c.ask.call_args_list
        self.assertEqual(a.args[1][1], b.args[1][3])
        self.assertEqual(a.args[1][3], b.args[1][1])

    def test_studies(self):
        a = "canvas 100 100 #000000\n" + "oval #ffffff 50 35 10 10\n" * 4
        b = a.replace("50 35", "15 15")
        self.c.ask = Mock(side_effect=["invalid", a, b, "WINNER B", "WINNER A"])
        result = self.c.studies()
        self.assertEqual(result.name, "study-2.png")
        self.assertEqual(len(self.t["shots"]), 2)
        self.assertFalse(list(self.draft.iterdir()))
        for bad in ("canvas 900 300 #FFFFFF", "<svg/>", "canvas 80 80 #fff\nwash #fff #fff"):
            with self.assertRaises(ValueError):
                thumbnail(bad)

    def test_full_size_study_and_backdrop(self):
        from PIL import Image
        from io import BytesIO
        from art_contest import background, study_brief

        marks = "\npoly #234567 0 300 240 640 0 640\n" + "oval #ffffff 50 35 10 10\n" * 4
        self.assertEqual(background("poly #123abc 0 0 960 0 960 640 0 640"), "canvas 960 640 #123abc")
        self.assertIsNone(background("poly #123abc 0 0 960 640 0 640 960 0"))
        self.assertIsNone(background("poly #123abc 0 0 960 0 960 620 0 640"))
        canvas, frame = thumbnail("canvas 960 640 #123abc" + marks)
        self.assertEqual(Image.open(BytesIO(frame)).size, (512, 341))
        self.assertEqual(thumbnail("poly #123abc 0 0 960 0 960 640 0 640" + marks), (canvas, frame))
        self.assertTrue(canvas.startswith("canvas 960 640 #123abc"))
        self.assertEqual(
            study_brief("Paint 1024 × 800 fox.png resting in a field."), "Paint resting in a field."
        )
        with self.assertRaises(ValueError):
            thumbnail("canvas 2048 2048 #ffffff" + marks)

    def test_bounded_placement(self):
        from test_figure import PERSON

        self.c.pose_kind = "person"
        scene = "canvas 360 380 #123aaa\n" + "oval #ffffff 50 35 10 10\n" * 4
        score, frame = thumbnail(scene)
        self.c.ask = Mock(return_value=PERSON + "\npoly #ff0000 0 0 50 0 50 100\n")
        fixed, new = self.c.repair_actors(score, frame, scene, 1)
        self.assertEqual(fixed, score + "\n" + PERSON)
        self.assertNotEqual(new, frame)
        self.assertEqual(self.c.repair_actors(fixed, new, fixed, 2), (fixed, new))
        self.c.ask.assert_called_once()
        broken = PERSON.replace("232 69", "310 12")
        failed, png = thumbnail(scene + broken)
        self.c.ask = Mock(return_value=broken)
        self.assertEqual(self.c.repair_actors(failed, png, failed, 2), (failed, png))
        self.assertFalse(self.t["artContest"]["actorChecks"][-1]["accepted"])
        self.c.ask = Mock(return_value=PERSON)
        self.assertEqual(self.c.repair_actors(failed, png, failed, 2), (fixed, new))
        self.c.ask = Mock(return_value=PERSON)
        self.w.cancel.set()
        self.assertEqual(self.c.repair_actors(score, frame, scene, 1), (score, frame))
        self.c.ask.assert_not_called()

    def start(self):
        self.file.write_bytes(b"first")
        self.frame.write_bytes(b"first screenshot")
        self.c.begin(self.frame, 1)
        self.file.write_bytes(b"second")
        self.frame.write_bytes(b"second screenshot")

    def test_split_vote_retains_first(self):
        self.start()
        self.c.ask = Mock(side_effect=["WINNER A", "WINNER A"])
        self.assertFalse(self.c.finish(self.frame))
        self.assertEqual(self.file.read_bytes(), b"first")
        self.assertEqual((self.c.folder / "pass-1/revision/scene.svg").read_bytes(), b"second")

    def test_unanimous_change(self):
        self.start()
        self.c.ask = Mock(side_effect=["WINNER B", "WINNER A"])
        self.assertTrue(self.c.finish(self.frame))
        self.assertEqual(self.file.read_bytes(), b"second")

    def test_do_not_overwrite_external_change(self):
        self.start()

        def changed(*args):
            self.file.write_bytes(b"someone else")
            return "WINNER A"

        self.c.ask = changed
        self.c.finish(self.frame)
        self.assertEqual(self.file.read_bytes(), b"someone else")

    def test_cancel_preserves_draft(self):
        self.start()
        self.w.cancel.set()
        self.c.finish(self.frame)
        self.assertEqual(self.file.read_bytes(), b"second")

    def test_paired_restore(self):
        self.c = Contest(self.w, self.project, self.t, "scene.png")
        for key in self.c.keys:
            (self.draft / key).write_bytes(b"first")
        self.frame.write_bytes(b"picture")
        self.c.begin(self.frame, 1)
        for key in self.c.keys:
            (self.draft / key).write_bytes(b"revised")
        self.assertFalse(self.c.finish(None))
        for key in self.c.keys:
            self.assertEqual((self.draft / key).read_bytes(), b"first")


class WorkSelection(unittest.TestCase):
    def fixture(self, target):
        import workbench

        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        root = Path(root.name).resolve()
        workspace = root / "workspace"
        workspace.mkdir()
        server = SimpleNamespace(
            worker=SimpleNamespace(status="ready", ctx=49152, native_vision=True),
            model_id="qwen4",
            server_port=9999,
            runtime=SimpleNamespace(transition=False),
        )
        w = workbench.Workbench(server, root / "private")
        p = w.add(workspace)
        w.active = p.meta["id"]
        w.run_id = "test"
        w.cancel = threading.Event()
        prompt = (
            "Create an SVG illustration of a runner "
            if target.endswith(".svg")
            else "Paint a gouache runner illustration as "
        ) + target
        settings = workbench.options(
            p,
            dict(
                prompt=prompt,
                mode="build",
                steps=36,
                tokens=10000,
                minutes=20,
                budget="768",
                repair=True,
                dynamicTest=True,
                visionReview=True,
                guidedMode="always",
                polishPasses=1,
                askUser=False,
            ),
        )
        t = dict(
            id="b" * 16,
            prompt=prompt,
            settings=settings,
            state="running",
            events=[],
            thoughts=[],
            shots=[],
            searches=[],
            answer="",
            started=time.time(),
            seconds=0,
            tools=0,
            attempt=1,
        )
        p.meta["turns"] = [t]
        return w, p, t

    def exercise(self, domain, failure=False):
        import figure
        from test_figure import PERSON
        from unittest.mock import patch

        target = "output." + domain
        w, p, t = self.fixture(target)
        compose = (
            "canvas 350 380 #efefe6\noval #ffeeee 50 90 20 20\noval #eeeefa 50 50 10 15\nline #dddddd 2 0 0 200 150\n"
            + PERSON
        )
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 350 380"><!--pose '
            + PERSON
            + "--></svg>"
        )
        first = figure.expand_svg(svg)[0] if domain == "svg" else compose
        name = target if domain == "svg" else "output.paint.txt"
        calls = []

        def fake_attempt(p, t, prompt, ctx, **kwargs):
            calls.append((prompt, list(kwargs.get("references", []))))
            t["tools"] += 1
            t["draftUpdates"] = t["tools"]
            text = first if len(calls) == 1 else first.replace("#21908d", "#334455")
            if domain == "svg" and len(calls) > 1 and not failure:
                text = figure.expand_svg(svg.replace("#21908d", "#334455"))[0]
            if failure and domain == "png" and len(calls) > 1:
                text += "\ninvalid command"
            (p.draft / name).write_text(text, encoding="utf8")
            t["answer"] = "done"
            return ""

        with (
            patch.object(w, "attempt", side_effect=fake_attempt),
            patch("pose_review.estimate", return_value=None),
            patch("director.request_blueprint", return_value={"text": "plan", "seconds": 0.1}),
            patch("director.request_visual_critique", return_value={"text": "Observe torso."}),
            patch(
                "art_contest.Contest.ask",
                side_effect=[
                    compose,
                    compose.replace("139 90", "110 80"),
                    "WINNER B",
                    "WINNER A",
                    "WINNER A",
                    "WINNER B",
                ],
            ),
        ):
            w.run(p, t, 49152)
        if not failure:
            self.assertEqual(t["state"], "done", str(t["events"])[-700:])
        else:
            self.assertEqual(t["state"], "error")
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0][1][0].name == "study-2.png")
        self.assertIn("Winning pose", calls[0][0])
        self.assertIn("Observe torso", calls[1][0])
        self.assertTrue(any(f.name.startswith("pose-") for f in calls[1][1]))
        self.assertEqual(t["artContest"]["stages"][-1]["selected"], 0)
        if not failure:
            self.assertTrue(t["artContest"]["stages"][-1]["contactCrops"])
            self.assertEqual([r["phase"] for r in t["artContest"]["poses"]], ["initial", "revision"])
        self.assertEqual((p.draft / name).read_text(encoding="utf8"), first)
        self.assertFalse((p.root / target).exists())
        self.assertEqual(len(list(p.draft.iterdir())), 1 if domain == "svg" else 2)

    def test_paint_selection(self):
        self.exercise("png")

    def test_svg_selection(self):
        self.exercise("svg")

    def test_stale_svg_slot(self):
        self.exercise("svg", True)

    def test_bad_paint_source(self):
        self.exercise("png", True)
