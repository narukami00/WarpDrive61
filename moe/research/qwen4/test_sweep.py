"""Offline checks of log analysis. No GPU or weights required."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import sweep


class SweepTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "test.log"

    def test_single_cold_pair(self):
        job = "0:span:1:4:512"
        self.log.write_text(f"job={job}\n" + "".join(
            f"trial=0 candidate={side} chunk={batch}\n"
            "Checked 10 prompt state words\n"
            f"batch={batch} CPU expert weight estimate=75.00 MiB/token\n"
            "ids=[1, 2, 3]\n"
            f"prompt 400 in {sec}.000s (x); decode 2 in 0.100s (x)\n"
            "Checked 20 prompt state words\n"
            for side, batch, sec in [("false", 256, 4), ("true", 512, 2)]
        ), encoding="utf8")
        stream = io.StringIO()
        with redirect_stdout(stream):
            sweep.report(self.log, ["mixed"], [job], False)
        self.assertIn("single pair, no warmup", stream.getvalue())
        self.assertIn("control PP 100.0", stream.getvalue())
        self.assertIn("candidate PP 200.0", stream.getvalue())

    def test_warm_pairs_only(self):
        job = "0:mv:3:32:128"
        text = f"job={job}\n"
        for i, sec in enumerate([90, 100, 1, 2, 2, 1]):
            pair, pos = divmod(i, 2)
            side = str(bool((pair + pos) % 2)).lower()
            text += (
                f"trial={pair} candidate={side} chunk=128\n"
                "Checked 10 prompt state words\n"
                "batch=128 CPU expert weight estimate=50.00 MiB/token\n"
                "ids=[1, 2, 3]\n"
                f"prompt 100 in {sec}.000s (x); decode 2 in {sec}.000s (x)\n"
                "Checked 20 prompt state words\n"
            )
        self.log.write_text(text, encoding="utf8")
        stream = io.StringIO()
        with redirect_stdout(stream):
            sweep.report(self.log, ["novel"], [job], False)
        self.assertIn("candidate wins PP 2 TG 2", stream.getvalue())
        self.assertIn("control PP 50.0 TG 1.0", stream.getvalue())
        self.assertIn("candidate PP 100.0 TG 2.0", stream.getvalue())
        for broken in [text.replace("ids=[1", "ids=[4", 1), text[:-32]]:
            self.log.write_text(broken, encoding="utf8")
            with self.assertRaises(AssertionError):
                sweep.report(self.log, ["novel"], [job], False)

    def test_branch_audit(self):
        text = (
            "end sweep\nprobe 8192: pp x, recall=true\n"
            "suffix replay 50 tokens: first 1/1, different logits 0, finite=true\n"
            "mv depth=8192 pair=0 tuned=false steps=96 time=2.9s\n"
            "mv depth=8192 pair=0 tuned=true steps=96 time=2.8s\n"
            "mv depth=8192 pair=1 tuned=true steps=96 time=3.0s\n"
            "mv depth=8192 pair=1 tuned=false steps=96 time=2.9s\n"
            "mv depth=8192 steps/side=96 split 33.10 tuned 32.00 tok/s, verified\n"
        )
        self.log.write_text(text, encoding="utf8")
        with redirect_stdout(io.StringIO()) as stream:
            sweep.probe_report(self.log, [8192], 1)
        self.assertIn("0/1 warm pairs improved", stream.getvalue())
        for bad in [
            text.replace("recall=true", "recall=false"),
            text.replace("tuned=true", "tuned=false"),
            text.replace("steps/side=96", "steps/side=192"),
            text.replace("finite=true", "finite=false"),
            text.replace("verified", "incomplete"),
        ]:
            self.log.write_text(bad, encoding="utf8")
            with self.assertRaises(AssertionError), redirect_stdout(io.StringIO()):
                sweep.probe_report(self.log, [8192], 1)


if __name__ == "__main__":
    unittest.main()
