"""Offline sanity checks for timed project restoration."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from bench import digest
import restore


class RestoreTests(unittest.TestCase):
    def test_match_both_histories_and_reject_token_only_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "prefix-v1"
            directory.mkdir()
            (root / "pi-v1.dpapi").write_bytes(b"fixture")
            history = []
            for i in [1, 2]:
                prompt = "New Python registry data for the migration:" + str(i)
                history.append(["key", prompt + restore.chat.END])
                path = directory / f"slot-{i}.snap"
                raw = bytearray(128)
                raw[32:64] = bytes.fromhex(digest(prompt.encode()))
                struct.pack_into("<III", raw, 96, len(prompt), 0, 50000*i)
                path.write_bytes(raw)
            with patch.object(restore.prefix_resume, "protected", return_value=json.dumps(["tag", history, []])):
                cases = restore.continuations(root)
                self.assertEqual([n for n, _ in cases], [50000, 100000])
                self.assertNotEqual(cases[0][1], cases[1][1])
                struct.pack_into("<I", raw, 100, 100)
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    restore.continuations(root)

    def test_archived_large_runs(self):
        for variant in ("pipeline", "final"):
            root = Path(__file__).parent / "samples" / "large" / variant
            manifest = json.loads((root / "manifest.json").read_text())
            rows = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 32)
            self.assertEqual([r["mode"] for r in rows], [m for m in manifest["order"] for _ in range(8)])
            self.assertEqual(json.loads(json.dumps(restore.summarize(rows))),
                             json.loads((root / "summary.json").read_text()))

    def test_ignore_first_pass_but_check_all_outputs(self):
        rows = [dict(mode=mode, round=j, cached=50000, prompt_sha256="same",
                     prompt=50020, output_sha256="answer", tokens=3, count_s=.01,
                     restore_s=10 if j == 0 else .3, ttft_s=2, prefill_s=1)
                for mode in "AB" for j in range(3)]
        result = restore.summarize(rows)
        self.assertEqual(result[50000]["A"]["restore_s"], .3)
        self.assertEqual(result[50000]["B"]["n"], 2)
        rows[0]["output_sha256"] = "mismatch"
        with self.assertRaises(ValueError):
            restore.summarize(rows)


if __name__ == "__main__":
    unittest.main()
