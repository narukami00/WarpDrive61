"""Archive checks for the two-project exchange. No GPU required."""
import json
from pathlib import Path
import tempfile
import unittest

import restore

BASE = Path(__file__).parent / "samples" / "large" / "exchange"


class ExchangeResults(unittest.TestCase):
    def test_archive(self):
        for mode in ("normal", "greedy", "verify", "larger", "pilot", "pressure", "auto"):
            with self.subTest(mode=mode):
                path = BASE / mode
                meta = json.loads((path / "manifest.json").read_text())
                data = [json.loads(s) for s in (path / "requests.jsonl").read_text().splitlines()]
                self.assertEqual(meta["verify_resident"], mode == "verify")
                self.assertEqual(meta["mib"], 8192)
                if mode != "pilot":
                    self.assertEqual(meta["sha256"]["A"],
                                     "8e31f2e3d506a71cc43b37d4344d89d96b645d0a6102bdabe8ddaa0e5f2ef90b")
                self.assertEqual(len(data), len(meta["order"]) * (meta["rounds"] + 1) * 2)
                self.assertEqual(json.loads(json.dumps(restore.summarize(data))),
                                 json.loads((path / "summary.json").read_text()))
                for launch, variant in enumerate(meta["order"]):
                    rows = [r for r in data if r["launch"] == launch]
                    self.assertEqual(len(rows), (meta["rounds"] + 1) * 2)
                    self.assertTrue(all(r["mode"] == variant for r in rows))
                    self.assertFalse(any(r["resident"] for r in rows[:2]))
                    if variant == "B" and mode != "pressure":
                        self.assertTrue(all(r["resident"] for r in rows[2:]))
                    else:
                        self.assertFalse(any(r["resident"] for r in rows))
                    for r in rows:
                        if meta["greedy"]:
                            self.assertEqual(r["tokens"], meta["greedy"])
                        self.assertEqual(bool(r["resident_mib"]), r["resident"])

    def test_pi_returns(self):
        data = json.loads((BASE / "pi.json").read_text())
        turns = data["turns"]
        self.assertEqual(len(turns), 12)
        self.assertTrue(all(r["resident_mib"] == 0 for r in turns[:2]))
        self.assertTrue(all(r["resident_mib"] > 0 for r in turns[2:]))
        self.assertTrue(all(r["turn_s"] > r["first_visible_s"] > 0 for r in turns))
        self.assertTrue(all(r["fresh"] == r["prompt"] - r["cached"] == 103 for r in turns))
        self.assertTrue(all(r["pause_s"] in (None, 0) for r in turns))
        self.assertEqual(sum(r["pause_s"] == 0 for r in turns), 6)
        self.assertEqual(len({r["cached"] for r in turns}), 12)

    def test_diagnostic_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "worker.log"
            log.write_text("SSD prefix hit: 51000 tokens in 2.700s\n"
                           "Resident KV exchange: 101000 tokens, 1168 MiB host\n"
                           "SSD prefix hit: 101000 tokens in 0.388s\n")
            self.assertEqual(restore.read_hits(log), [(51000, 2.7), (101000, .388)])


if __name__ == "__main__":
    unittest.main()
