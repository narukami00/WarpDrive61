"""Private session and idle prefetch contracts. No model required."""
import io
import os
from pathlib import Path
from queue import Queue
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import chat
import prefix_resume
import server
import workbench


class Predictions(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows DPAPI")
    def test_links_survive_restart_without_bypassing_normal_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "WARP_Q4_CACHE_DIR": tmp, "WARP_Q4_CACHE_MIB": "8192", "WARP_Q4_PI_RESUME": "1"
        }):
            model = Path(tmp)/"weights"
            model.write_bytes(b"test")
            args = SimpleNamespace(model=model, qwen4=model)
            resume = prefix_resume.Resume(args)
            entries = {"a": "long conversation A", "b": "other conversation B"}
            resume.save(entries, {}, None)
            resume.remember_thread("project-A", entries["a"])
            resume.remember_thread("project-B", entries["b"])
            hints = Path(tmp)/"pi-hints-v1.dpapi"
            self.assertNotIn(b"project-A", hints.read_bytes())
            self.assertNotIn(b"conversation", hints.read_bytes())
            other = prefix_resume.Resume(args)
            saved = {}
            other.load(saved, {})
            self.assertEqual(other.prediction("project-A", saved), entries["a"])
            self.assertEqual(other.prediction("project-B", saved), entries["b"])
            self.assertIsNone(other.prediction("missing", saved))
            saved.pop("b")
            self.assertIsNone(other.prediction("project-B", saved))
            hints.write_bytes(b"damaged")
            cold = prefix_resume.Resume(args)
            saved.clear()
            cold.load(saved, {})
            self.assertEqual(saved, entries)
            self.assertIsNone(cold.prediction("project-A", saved))

    def test_thread_binding_and_busy_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker = Mock()
            w = workbench.Workbench(SimpleNamespace(worker=worker), Path(tmp))
            p = SimpleNamespace(meta={"activeThreadId": "two", "session": "pi-two"})
            w.projects["a"] = p
            data = {"id": "a", "threadId": "two", "session": "spoof"}
            self.assertEqual(w.request("prefetch", dict(data, threadId="one"))["state"], "stale")
            self.assertEqual(w.request("prefetch", dict(data, id="unknown"))["state"], "stale")
            w.active, w.run_id = "a", "scope"
            self.assertIsNone(w.session_for("expired"))
            self.assertEqual(w.session_for("scope"), "pi-two")
            p.meta["turns"] = [{"settings": {"critic": True}}]
            self.assertIsNone(w.session_for("scope"))
            p.meta["turns"].clear()
            self.assertEqual(w.request("prefetch", data)["state"], "skipped")
            worker.prefetch.assert_not_called()
            w.active = None
            w.request("prefetch", data)
            worker.prefetch.assert_called_once_with("pi-two")
            w.stop()

    def test_prefetch_does_not_interleave_with_user_work(self):
        agent = server.Worker.__new__(server.Worker)
        agent.prefetch_enabled = True
        agent.proc = Mock()
        agent.proc.poll.return_value = None
        agent.status = "ready"
        agent.lock = threading.Lock()
        agent._queued = 0
        agent.seq = 4
        agent.history = SimpleNamespace(entries={})
        agent.resume = Mock()
        agent.last_prefetch = {}
        with agent.lock:
            self.assertEqual(agent.prefetch("a")["state"], "skipped")
        agent._queued = 1
        self.assertEqual(agent.prefetch("a")["state"], "busy")
        agent._queued = 0
        agent.resume.prediction.return_value = None
        self.assertEqual(agent.prefetch("unknown")["state"], "unknown")
        agent.proc.stdin.write.assert_not_called()
        agent.resume.prediction.return_value = "abc" + chat.END
        self.assertEqual(agent.prefetch("a")["seq"], 5)
        agent.proc.stdin.write.assert_called_once_with(b"5 0 3 0 0 1\nabc")
        agent.resume.prediction.return_value = None
        self.assertEqual(agent.prefetch(None)["seq"], 6)
        agent.proc.stdin.write.assert_called_with(b"6 0 0 0 0 1\n")
        agent.proc.stdout = io.BytesIO(b"prefetch 5 ready 100000 0.7\nprefetch 6 cancelled 0 0.1\ncount 123\n")
        agent.lines = Queue()
        agent.read()
        self.assertEqual(agent.lines.get_nowait(), ["count", "123"])
        self.assertEqual(agent.last_prefetch["state"], "cancelled")


if __name__ == "__main__":
    unittest.main()
