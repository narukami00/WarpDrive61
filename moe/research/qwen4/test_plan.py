import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import plan


def u(n):
    return struct.pack("<I", n)


def q(n):
    return struct.pack("<Q", n)


def text(s):
    return q(len(s)) + s.encode()


def fixture(index):
    return (b"GGUF" + u(3) + q(1) + q(4)
            + text("general.architecture") + u(8) + text("qwen4exp")
            + text("split.no") + u(4) + u(index)
            + text("split.count") + u(4) + u(2)
            + text("tokenizer.ggml.tokens") + u(9) + u(8) + q(2) + text("a") + text("bb")
            + text("table" if index else "blk.0.ffn_gate_exps.weight")
            + u(3) + q(2048) + q(512) + q(256) + u(12) + q(0))


class Preflight(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(plan.QUANTS), 7)
        self.assertEqual(len({plan.shards(x)[1]["sha256"] for x in plan.QUANTS}), 1)
        for x in plan.QUANTS:
            for f in plan.shards(x):
                self.assertRegex(f["sha256"], "^[0-9a-f]{64}$")

    def test_no_tensor_read(self):
        data = fixture(0)
        f = io.BytesIO(data + b"weights")
        meta, ts = plan.header(f)
        self.assertEqual(f.tell(), len(data))
        self.assertEqual(meta["split.no"], 0)
        self.assertEqual(ts["blk.0.ffn_gate_exps.weight"], ((2048, 512, 256), 12))

    def test_shared_table(self):
        import json
        base = plan.shards("UD-Q4_K_S")
        for name in ["huihui", "swift"]:
            info = json.loads(Path(__file__).with_name(name + ".json").read_text())
            self.assertNotEqual(info["files"][0]["sha256"], base[0]["sha256"])
            self.assertEqual(info["files"][1]["sha256"], base[1]["sha256"])

    def test_speculation(self):
        import speculation
        self.assertEqual(speculation.evaluate([{1,2}, {2,3}], 2), 1.5)
        self.assertAlmostEqual(speculation.threshold(2, 1.5), 0.5)
        self.assertIsNone(speculation.threshold(3, 3))

    def test_prediction_inventory(self):
        meta = {"qwen4exp.nextn_predict_layers": 1, "qwen4exp.block_count": 41}
        tensors = {
            "blk.4.attn_k.weight": ((2048, 512), 13),
            "blk.40.ffn_gate_exps.weight": ((2048, 512, 256), 13),
            "blk.40.indexer.k_proj.weight": ((2048, 128), 30),
        }
        sizes = plan.prediction_blocks(meta, tensors)[40]
        self.assertEqual(sizes["tensors"], 2)
        self.assertEqual(sizes["routed"], 2048 * 512 * 176)
        self.assertEqual(sizes["other"], 2048 * 128 * 2)
        self.assertFalse(plan.prediction_blocks({}, tensors))

    def test_truncated(self):
        with self.assertRaises(ValueError):
            plan.header(io.BytesIO(fixture(0)[:-1]))

    def test_pair(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as out:
            specs = []
            for i in range(2):
                b = fixture(i)
                (Path(root) / str(i)).write_bytes(b)
                specs.append(dict(path=str(i), bytes=len(b), sha256=hashlib.sha256(b).hexdigest()))
            with patch.object(plan, "shards", return_value=specs):
                plan.inspect(Path(root), "test", True)
                self.assertIn("candidate for reuse", out.getvalue())
                specs[1]["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "checksum"):
                    plan.inspect(Path(root), "test", True)


if __name__ == "__main__":
    unittest.main()
