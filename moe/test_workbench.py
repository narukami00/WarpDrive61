"""No GPU required. Unit tests for Work mode and worker lifecycle."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import runtime
from projects import safe
from workbench import Workbench, command, options


class ProjectChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "project"
        self.root.mkdir()
        self.source = self.root / "main.py"
        self.source.write_bytes(b"x = 1\r\n")
        self.w = Workbench(SimpleNamespace(), self.home / "private")
        self.p = self.w.add(self.root)

    def test_repair_changes_only_last_task_budget(self):
        opt = {
            "mode": "build",
            "tokens": 512,
            "budget": "256",
            "allowed": [],
            "requirements": [],
        }
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            first, _ = command(self.p, opt, "Fix", 8787, 32768, 36)
            retry, _ = command(self.p, opt, "Repair", 8787, 32768, 12)
        self.assertEqual(first[:-1], retry[:-1])
        self.assertIn("12 tool calls", retry[-1])

    def test_work_cancellation_is_scoped(self):
        self.w.active = self.p.meta["id"]
        self.w.run_id = "a" * 32
        old = self.w.cancellation(self.w.run_id)
        with self.assertRaises(ValueError):
            self.w.cancellation("b" * 32)
        self.w.stop()
        self.assertTrue(old.is_set())
        with self.assertRaises(ValueError):
            self.w.cancellation(self.w.run_id)
        self.w.cancel = threading.Event()
        self.w.run_id = "b" * 32
        self.assertFalse(self.w.cancellation(self.w.run_id).is_set())
        self.assertTrue(old.is_set())

    def test_qwen4_pi_model(self):
        opt = {
            "mode": "plan",
            "tokens": 1024,
            "budget": "off",
            "allowed": [],
            "requirements": [],
        }
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv, env = command(self.p, opt, "Inspect", 8787, 102400, 3, model="qwen4")
        provider = json.loads(
            (Path(env["PI_CODING_AGENT_DIR"]) / "models.json").read_text(
                encoding="utf8"
            )
        )["providers"]["warp"]
        self.assertEqual(provider["models"][0]["id"], "qwen4")
        self.assertEqual(argv[argv.index("--model") + 1], "qwen4")
        self.assertEqual(provider["models"][0]["contextWindow"], 102400)
        self.assertEqual(provider["baseUrl"], "http://127.0.0.1:8787/reason/off/v1")

    def test_js_static_check_does_not_run_draft(self):
        path = self.p.draft / "app.js"
        path.write_text("export function broken( {")
        self.assertTrue(self.p.inspect())
        path.write_text("export const ok = 1; throw Error('must not execute')")
        self.assertEqual(self.p.inspect(), [])
        self.assertEqual(self.p.meta["changes"][0]["check"], "pass")
        path.write_text("const await = 3; module.exports = await")
        self.assertEqual(self.p.inspect(), [])

    def test_protected_and_linked_files(self):
        for name in (
            "../main.py",
            "notes/../file.py",
            "C:/outside.py",
            ".env",
            "keys.pem",
            "credentials.json",
            ".git/cmd.py",
            "aux.txt",
            "main.py:alt.txt",
            "a\\b.py",
        ):
            with self.assertRaises(ValueError, msg=name):
                safe(self.root, name)
        (self.root / ".env").write_text("sample")
        (self.root / "node_modules").mkdir()
        (self.root / "other.txt").hardlink_to(self.source)
        self.p.refresh()
        self.assertEqual(self.p.meta["files"], [])
        self.assertEqual(self.p.meta["skipped"], 4)

    def propose(self):
        (self.p.draft / "main.py").write_bytes(b"x=2\n")
        (self.p.draft / "next.json").write_text('{"ok":true}')
        self.assertFalse(self.p.inspect())
        self.assertIn("+x=2", self.p.view("main.py")["diff"])
        self.assertFalse((self.root / "next.json").exists())

    def test_apply_persist_undo(self):
        self.propose()
        self.p.apply()
        self.assertEqual(self.source.read_bytes(), b"x=2\n")
        reloaded = Workbench(SimpleNamespace(), self.w.home)
        p = reloaded.projects[self.p.meta["id"]]
        p.apply(True)
        self.assertFalse((self.root / "next.json").exists())
        self.assertEqual(self.source.read_bytes(), b"x = 1\r\n")

    def test_external_change_blocks_batch(self):
        self.propose()
        (self.root / "next.json").write_text("new")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            self.p.apply()
        self.assertEqual(self.source.read_bytes(), b"x = 1\r\n")

    def test_undo_refuses_to_clobber_user(self):
        self.propose()
        self.p.apply()
        self.source.write_bytes(b"newer")
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            self.p.apply(True)
        self.assertEqual(self.source.read_bytes(), b"newer")
        self.assertTrue((self.root / "next.json").exists())

    def test_draft_integrity(self):
        self.propose()
        (self.p.draft / "next.json").write_text("42")
        with self.assertRaisesRegex(ValueError, "Draft changed"):
            self.p.apply()
        self.assertEqual(self.source.read_bytes(), b"x = 1\r\n")

    def test_parser_and_content_gates(self):
        draft = self.p.draft / "main.py"
        self.p.meta["requirements"] = [{"path": "main.py", "text": "keep_me"}]
        draft.write_text("if :")
        self.assertEqual(len(self.p.inspect()), 2)
        draft.write_text("pass")
        self.assertEqual(len(self.p.inspect()), 1)
        with self.assertRaisesRegex(ValueError, "Verification"):
            self.p.apply()
        draft.write_text("keep_me=2")
        self.assertEqual(self.p.inspect(), [])
        self.p.apply()
        self.assertEqual(self.source.read_text(), "keep_me=2")

    def test_invalid_paths_and_options(self):
        b = {
            "prompt": "ok",
            "steps": 6,
            "tokens": 1000,
            "minutes": 1,
            "allowed": ["main.py"],
        }
        self.assertEqual(options(self.p, b)["mode"], "plan")
        for extra in (
            {"mode": "evil"},
            {"allowed": ["../file.txt"]},
            {"steps": 0},
            {"minutes": 1440},
            {"budget": "--no"},
            {"requirements": [{"text": "abc", "path": ".git/test.py"}]},
        ):
            with self.assertRaises(ValueError):
                options(self.p, {**b, **extra})

    def test_recovery_respects_total_budget(self):
        opt = options(
            self.p,
            {
                "prompt": "fix",
                "steps": 12,
                "tokens": 512,
                "minutes": 1,
                "mode": "build",
                "repair": True,
            },
        )
        turn = {
            "settings": opt,
            "prompt": "fix",
            "state": "running",
            "tools": 0,
            "events": [],
            "started": time.time(),
        }
        self.p.meta["turns"] = [turn]
        self.w.server.server_port = 8787
        self.w.active = self.p.meta["id"]
        with (
            patch("workbench.command", return_value=(["pi"], {})) as cmd,
            patch("workbench.subprocess.Popen") as launch,
        ):
            proc = launch.return_value
            proc.wait.return_value = 0
            proc.stdout.__iter__.side_effect = [
                iter(
                    [b'{"type":"tool_execution_start"}'] * 10
                    + [b"[Warp] Tool budget reached."]
                ),
                iter(
                    [
                        b'{"type":"tool_execution_start"}',
                        b'{"type":"message_end","message":{"role":"assistant","stopReason":"stop","content":[{"type":"text","text":"Fixed"}]}}',
                    ]
                ),
            ]
            self.w.run(self.p, turn, 32768)
        self.assertEqual([c.args[-1] for c in cmd.call_args_list], [9, 3])
        self.assertEqual(turn["tools"], 10)
        self.assertEqual(turn["state"], "done")
        self.assertIn("Tool budget reached", cmd.call_args.args[2])

    def test_stale_revision_and_active_guards(self):
        b = {"id": self.p.meta["id"], "revision": 0}
        with self.assertRaisesRegex(ValueError, "another tab"):
            self.w.request("apply", b)
        self.w.active = b["id"]
        for key in ("unload", "reload", "apply", "undo", "discard", "forget", "run"):
            with self.assertRaisesRegex(ValueError, "active"):
                self.w.request(key, b)

    def test_interrupted_session(self):
        self.p.meta["turns"] = [{"state": "running"}]
        self.p.save()
        (self.p.draft / "new.txt").write_text("recovery")
        again = Workbench(SimpleNamespace(), self.w.home)
        p = again.projects[self.p.meta["id"]]
        self.assertEqual(p.meta["turns"][-1]["state"], "interrupted")
        self.assertEqual(p.meta["changes"][0]["path"], "new.txt")
        self.assertFalse((self.root / "new.txt").exists())


class Worker:
    def __init__(self, args):
        self.status = "offline" if args.gpu == 10 else "ready"
        self.lock = threading.Lock()

    def stop(self):
        self.status = "offline"


class LifecycleChecks(unittest.TestCase):
    def test_validate(self):
        self.assertEqual(runtime.validate(runtime.DEFAULT), runtime.DEFAULT)
        for extra in (
            {"threads": 9},
            {"gpu": -2},
            {"ctx": 131073},
            {"lazy": 1},
            {"batch": -1},
            {"expert_cache": True, "threads": 4},
            {"expert_cache": True, "ctx": 8192},
        ):
            with self.assertRaises(ValueError):
                runtime.validate({**runtime.DEFAULT, **extra})

    def test_qwen4_settings(self):
        with (
            tempfile.TemporaryDirectory() as home,
            patch.object(runtime, "STORE", Path(home) / "engine.json"),
        ):
            cyber = dict(runtime.DEFAULT, batch=5120, expert_cache=True)
            runtime.STORE.write_text(json.dumps(cyber))
            args = SimpleNamespace(ctx=None, qwen4="ple.gguf", expert_cache=False)
            self.assertEqual(runtime.initial(args), runtime.DEFAULT)
            q4 = dict(runtime.DEFAULT, batch=256, ctx=102400)
            runtime.config_file(True).write_text(json.dumps(q4))
            self.assertEqual(runtime.initial(args), q4)
            opts = SimpleNamespace(**q4, model="body.gguf", qwen4=args.qwen4)
            self.assertEqual(
                runtime.flags(opts)[-4:], ["--model", opts.model, "--qwen4", args.qwen4]
            )
            self.assertEqual(
                runtime.initial(SimpleNamespace(ctx=None, expert_cache=False)), cyber
            )
            for size in [257, 384, 512]:
                self.assertEqual(runtime.validate(dict(q4, batch=size), True)["batch"], size)
            for invalid in [dict(q4, batch=513), dict(q4, expert_cache=True)]:
                with self.assertRaises(ValueError):
                    runtime.validate(invalid, True)

    def test_persist_and_fallback(self):
        def wait():
            for _ in range(100):
                if not engine.transition:
                    return
                time.sleep(0.02)
            self.fail("lifecycle timeout")

        args = SimpleNamespace(model=None, ctx=None, expert_cache=False)
        server = SimpleNamespace()
        with (
            tempfile.TemporaryDirectory() as home,
            patch.object(runtime, "STORE", Path(home) / "cfg.json"),
        ):
            engine = runtime.Runtime(server, args, Worker)
            with server.worker.lock, self.assertRaises(ValueError):
                engine.change(None)
            engine.change(dict(runtime.DEFAULT, ctx=65536))
            wait()
            self.assertEqual(runtime.initial(args)["ctx"], 65536)
            engine.change(dict(runtime.DEFAULT, gpu=10))
            wait()
            self.assertIn("Restored", engine.error)
            self.assertEqual(engine.current["ctx"], 65536)
            self.assertEqual(server.worker.status, "ready")
            self.assertEqual(runtime.initial(args)["gpu"], -1)
            engine.change(None)
            wait()
            self.assertEqual(server.worker.status, "offline")


if __name__ == "__main__":
    unittest.main()
