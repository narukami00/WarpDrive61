"""Offline regression gates for the carousel and its paired results."""
import json
from pathlib import Path
import tempfile
import unittest

from bench import fixture, summarize
from compare import compare
from pi_session import validate


class CarouselTests(unittest.TestCase):
    def test_follow_up_appends(self):
        a, ext = fixture(len, "Alpha", 1500)
        b, _ = fixture(len, "Bravo", 1500)
        self.assertTrue(ext.startswith(a))
        self.assertIn(b"route_17 = 130;", a)
        self.assertNotEqual(a, b)

    def test_archived_pressure_pair(self):
        samples = Path(__file__).parent / "samples"
        result = compare(samples / "reference", samples / "candidate")
        self.assertEqual(result["matched"], 14)
        self.assertEqual(result["before"]["combined"]["replayed"], 2303)
        self.assertEqual(result["after"]["combined"]["replayed"], 72)

    def test_pi_checks_tool_failures_and_code(self):
        labels = ["seed", "grow16000", "switch16000", "return16000", "reopen", "away", "back"]
        fn = "def {}(): return (97, 6340)"
        edited = fn.format("lookup_route")
        code = ["VERSION = 1", fn.format("lookup"), "BUILD = 16000", edited,
                fn.format("find_route"), "CHECK = True", edited]
        rows = [dict(label=k, code=0, samples=[dict(first_visible=1)], content=v,
                     events=[["write", False]]) for k, v in zip(labels, code)]
        validate(rows, 16000)
        for index, change in [(0, dict(content="VERSION = 2")), (1, dict(events=[["write", True]])),
                              (2, dict(content="BUILD = 16001")), (3, dict(samples=[])),
                              (4, dict(content=fn.format("find_route").replace("97", "98"))),
                              (5, dict(content="CHECK = False")), (6, dict(code=1))]:
            broken = list(rows)
            broken[index] = dict(rows[index], **change)
            with self.assertRaises(ValueError):
                validate(broken, 16000)

    def run_dir(self, path):
        path.mkdir()
        meta = dict(schema=1, workload="carousel", ready_s=[1, 1], worker="worker",
                    harness="h", ctx=32768, model=["model"], depth=1500, mib=332,
                    rounds=1, batch=512, threads=8, gpu_layers=0)
        (path/"manifest.json").write_text(json.dumps(meta))
        labels = ["cold-A", "ram-A", "grow-A", "cold-B", "cold-C",
                  "switch-A-0", "switch-B-0", "switch-C-0", "restart-A", "restart-B", "restart-C"]
        rows = [dict(label=name, prompt_sha256=name, output_sha256="output", tokens=3,
                     cached=0 if name.startswith("cold") else 1492, prompt=1500,
                     replayed=1500 if name.startswith("cold") else 8, disk_bytes=100,
                     correct=True, same_output=True, ttft_s=0.3, wall_s=0.7) for name in labels]
        (path/"requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (path/"summary.json").write_text(json.dumps(summarize(rows)))
        return rows

    def test_comparison_rejects_truncation_drift_and_wrong_answers(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"reference", Path(d)/"candidate"
            self.run_dir(a)
            rows = self.run_dir(b)
            paired = compare(a, b)
            self.assertEqual(paired["before"]["combined"]["replayed"], 48)
            for change in (dict(output_sha256="different"), dict(prompt_sha256="new"),
                           dict(correct=False), dict(cached=1493), dict(ttft_s=-1),
                           dict(disk_bytes=333 << 20), dict(label="wrong")):
                mutated = [*rows[:-1], dict(rows[-1], **change)]
                (b/"requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in mutated))
                with self.assertRaises(ValueError):
                    compare(a, b)
            (b/"requests.jsonl").write_text("")
            with self.assertRaises(ValueError):
                compare(a, b)


if __name__ == "__main__":
    unittest.main()
