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

    def test_checkpoint_and_rewind(self):
        t1 = {
            "id": "a" * 16,
            "prompt": "First prompt",
            "settings": {"mode": "build", "steps": 12},
            "state": "done",
            "events": [],
            "answer": "One",
            "started": 1.0,
            "seconds": 1.0,
            "tools": 1,
            "attempt": 1,
        }
        self.p.save_checkpoint(t1["id"])
        (self.p.draft / "main.py").write_bytes(b"x = 2\n")
        self.p.inspect()
        t2 = dict(t1, id="b" * 16, prompt="Second prompt", answer="Two", started=2.0)
        self.p.save_checkpoint(t2["id"])
        (self.p.draft / "extra.py").write_bytes(b"y = 3\n")
        self.p.inspect()
        self.p.meta["turns"] = [t1, t2]
        self.p.save()

        res = self.w.request(
            "rewind",
            {"id": self.p.meta["id"], "revision": self.p.meta["revision"], "turnIndex": 1},
        )
        self.assertEqual(res["restoredPrompt"], "Second prompt")
        self.assertEqual(len(res["project"]["turns"]), 1)
        self.assertFalse((self.p.draft / "extra.py").exists())
        self.assertEqual((self.p.draft / "main.py").read_bytes(), b"x = 2\n")
        self.assertTrue(res["project"]["turns"][0]["canRewind"])

        res2 = self.w.request(
            "rewind",
            {"id": self.p.meta["id"], "revision": self.p.meta["revision"], "turnIndex": 0},
        )
        self.assertEqual(res2["restoredPrompt"], "First prompt")
        self.assertEqual(res2["project"]["turns"], [])
        self.assertEqual((self.p.draft / "main.py").read_bytes(), b"x = 1\r\n")
        self.assertEqual(self.p.meta["changes"], [])

    def test_dynamic_and_web_search_command_flags(self):
        opt = options(
            self.p,
            {
                "mode": "build",
                "prompt": "Build and test",
                "steps": 24,
                "tokens": 12288,
                "budget": "4096",
                "minutes": 10,
                "dynamicTest": True,
                "webSearch": True,
            },
        )
        self.assertEqual(opt["budget"], "4096")
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv, env = command(self.p, opt, "Build and test", 8787, 32768, 24)
        tools = argv[argv.index("--tools") + 1]
        for expected in ("browser_check", "run_test", "web_search", "web_fetch"):
            self.assertIn(expected, tools)
        self.assertEqual(env["WARP_PI_DYNAMIC"], "1")
        self.assertEqual(env["WARP_PI_WEBSEARCH"], "1")

        plan_opt = dict(opt, mode="plan")
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            pargv, penv = command(self.p, plan_opt, "Research", 8787, 32768, 12)
        # Prefix (--tools and --system-prompt) must stay identical across Build <-> Plan
        # so switching modes never wipes the KV cache, while env flags & turn header enforce PLAN mode.
        self.assertEqual(argv[:-1], pargv[:-1])
        self.assertEqual(penv["WARP_PI_STABLE_TOOLS"], "1")
        self.assertEqual(penv["WARP_PI_PLAN"], "1")
        self.assertEqual(penv["WARP_PI_DYNAMIC"], "0")
        self.assertEqual(penv["WARP_PI_COMMANDS"], "0")
        self.assertIn("PLAN mode (read-only)", pargv[-1])
        self.assertIn("web_search", pargv[-1])
        self.assertNotIn("browser_check", pargv[-1])
        self.assertNotIn("run_test", pargv[-1])

        # Toggling dynamicTest, webSearch, allowCommands, visionReview, allowed, requirements,
        # webEntry, or adding a minified bundle also keeps the entire KV prefix identical.
        (self.p.draft / "lib.min.js").write_text("var Foo={bar:1};", encoding="utf8")
        self.p.inspect()
        toggled_opt = dict(
            opt,
            mode="build",
            dynamicTest=False,
            webSearch=False,
            allowCommands=False,
            visionReview=True,
            webEntry="index.html",
            allowed=["a.js"],
            requirements=["hello"],
        )
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            targv, tenv = command(self.p, toggled_opt, "Tweak", 8787, 32768, 8)
        self.assertEqual(argv[:-1], targv[:-1])
        self.assertEqual(tenv["WARP_PI_DYNAMIC"], "0")
        self.assertEqual(tenv["WARP_PI_WEBSEARCH"], "0")
        self.assertEqual(tenv["WARP_PI_COMMANDS"], "0")
        self.assertIn("Only change these files", targv[-1])
        self.assertIn("Required literal text", targv[-1])
        self.assertIn("index.html", targv[-1])

    def test_runcheck_and_websearch_guards(self):
        import runcheck
        import websearch

        (self.p.draft / "test_sample.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): self.assertEqual(2+2, 4)\n"
        )
        py_res = runcheck.run_check(self.p.draft, "python_unittest", "test_sample.py")
        self.assertTrue(py_res["ok"], py_res)

        (self.p.draft / "manifest.json").write_text(
            json.dumps(
                {
                    "manifest_version": 3,
                    "name": "Demo",
                    "version": "1.0",
                    "background": {"service_worker": "bg.js"},
                }
            )
        )
        (self.p.draft / "bg.js").write_text(
            'chrome.notifications.create("id", { type: "basic", title: "Hi", message: "Done" });\n'
        )
        ext_res = runcheck.run_check(self.p.draft, "extension_validate")
        self.assertTrue(ext_res["ok"], ext_res)
        self.assertTrue(any("iconUrl" in w for w in ext_res["warnings"]))

        for bad_url in ("http://127.0.0.1:8787/", "http://localhost/", "file:///C:/Windows"):
            with self.assertRaises(ValueError):
                websearch.fetch_page(bad_url)

        parser = websearch._ReadableHTML()
        parser.feed(
            "<html><head><title>Doc</title><style>body{color:red}</style></head>"
            "<body><nav>Menu</nav><h1>Heading</h1><p>Hello <b>world</b></p>"
            "<script>alert(1)</script></body></html>"
        )
        self.assertEqual(parser.title, "Doc")
        self.assertIn("# Heading", parser.text())
        self.assertNotIn("alert(1)", parser.text())
        self.assertNotIn("Menu", parser.text())

    def test_delete_and_undo(self):
        (self.p.draft / "main.py").unlink()
        self.assertEqual(self.p.inspect(), [])
        self.assertEqual(len(self.p.meta["changes"]), 1)
        self.assertTrue(self.p.meta["changes"][0]["deleted"])
        view = self.p.view("main.py")
        self.assertTrue(view["deleted"])
        self.assertIn("-x = 1", view["diff"])
        self.p.apply()
        self.assertFalse(self.source.exists())
        self.p.apply(True)
        self.assertTrue(self.source.exists())
        self.assertEqual(self.source.read_bytes(), b"x = 1\r\n")

    def test_binary_image_asset_lifecycle(self):
        png_bytes = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\x0bIDATx\x9cc``\x00\x00\x00\x02\x00\x01"
            b"\xe2!\xbc3\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        (self.p.draft / "icon.png").write_bytes(png_bytes)
        self.assertEqual(self.p.inspect(), [])
        self.assertEqual(len(self.p.meta["changes"]), 1)
        self.assertTrue(self.p.meta["changes"][0]["binary"])
        v = self.p.view("icon.png")
        self.assertTrue(v["binary"])
        self.assertIn(f"{len(png_bytes):,} bytes", v["diff"])
        # Verify webcheck.py serves binary .png assets cleanly with zero blocked-asset errors
        import webcheck

        (self.p.draft / "index.html").write_text(
            '<!doctype html><link rel="icon" href="favicon.png">'
            '<img src="icon.png" width="16" height="16"><h1>Icon</h1>'
        )
        (self.p.draft / "favicon.png").write_bytes(png_bytes)
        wc = webcheck.run(self.p.draft, "index.html")
        self.assertEqual(wc["errors"], [], wc)
        (self.p.draft / "index.html").unlink()
        (self.p.draft / "favicon.png").unlink()
        self.p.inspect()
        self.p.apply()
        self.assertEqual((self.root / "icon.png").read_bytes(), png_bytes)
        self.p.apply(True)
        self.assertFalse((self.root / "icon.png").exists())

    def test_revert_file_and_selective_apply(self):
        (self.p.draft / "main.py").write_bytes(b"x = 99\n")
        (self.p.draft / "keep.py").write_bytes(b"k = 1\n")
        (self.p.draft / "drop.py").write_bytes(b"d = 2\n")
        self.assertEqual(self.p.inspect(), [])
        self.assertEqual(len(self.p.meta["changes"]), 3)
        # Revert newly added drop.py and modified main.py
        self.p.revert_file("drop.py")
        self.assertFalse((self.p.draft / "drop.py").exists())
        self.assertEqual({c["path"] for c in self.p.meta["changes"]}, {"main.py", "keep.py"})
        # Selective apply only keep.py; main.py remains pending in draft
        self.p.apply(paths=["keep.py"])
        self.assertTrue((self.root / "keep.py").exists())
        self.assertEqual(self.source.read_bytes(), b"x = 1\r\n")
        self.assertEqual({c["path"] for c in self.p.meta["changes"]}, {"main.py"})
        # Revert main.py back to base
        self.p.revert_file("main.py")
        self.assertEqual((self.p.draft / "main.py").read_bytes(), b"x = 1\r\n")
        self.assertEqual(self.p.meta["changes"], [])

    def test_command_prefix_extraction(self):
        from workbench import command_prefix

        self.assertEqual(command_prefix("python -m unittest test_a.py"), "python -m unittest")
        self.assertEqual(command_prefix("npm test"), "npm test")
        self.assertEqual(command_prefix("node --test test_game.mjs"), "node --test")
        self.assertEqual(command_prefix("node make_icon.js"), "node")
        self.assertEqual(command_prefix("cargo test --lib"), "cargo test")
        self.assertEqual(command_prefix("pytest -q"), "pytest")

    def test_command_approval_and_steering(self):
        self.w.active = self.p.meta["id"]
        self.w.ipc_token = "tok123"
        self.w.command_policy = "ask"
        self.w.cancel = threading.Event()
        self.p.meta["turns"] = [{"events": [], "settings": {"commandPolicy": "ask"}}]

        # 1. Approve once -> approved, does not remember prefix
        res_holder = {}
        t = threading.Thread(
            target=lambda: res_holder.update(
                self.w.request_command_approval("tok123", {"command": "node a.js", "reason": "Build icon"})
            )
        )
        t.start()
        for _ in range(100):
            if self.w.pending_approval:
                break
            time.sleep(0.01)
        pa = self.w.pending_approval
        self.assertIsNotNone(pa)
        self.assertEqual(pa["prefix"], "node")
        self.w.request("approve", {"id": self.p.meta["id"], "approvalId": pa["id"], "decision": "once"})
        t.join(2)
        self.assertTrue(res_holder["allowed"])
        self.assertEqual(self.p.meta["allowedPrefixes"], [])

        # 2. Approve prefix -> remembers "node" and auto-approves subsequent "node" calls
        res2 = {}
        t2 = threading.Thread(
            target=lambda: res2.update(
                self.w.request_command_approval("tok123", {"command": "node b.js", "reason": "Run script"})
            )
        )
        t2.start()
        for _ in range(100):
            if self.w.pending_approval:
                break
            time.sleep(0.01)
        pa2 = self.w.pending_approval
        self.w.request("approve", {"id": self.p.meta["id"], "approvalId": pa2["id"], "decision": "prefix"})
        t2.join(2)
        self.assertTrue(res2["allowed"])
        self.assertIn("node", self.p.meta["allowedPrefixes"])
        auto = self.w.request_command_approval("tok123", {"command": "node c.js", "reason": "Auto"})
        self.assertTrue(auto["allowed"])
        self.assertEqual(auto["policy"], "prefix")

        # 3. Clear prefix removes remembered approval; deny blocks
        self.w.request("clear_prefixes", {"id": self.p.meta["id"], "prefix": "node"})
        self.assertEqual(self.p.meta["allowedPrefixes"], [])
        res3 = {}
        t3 = threading.Thread(
            target=lambda: res3.update(
                self.w.request_command_approval("tok123", {"command": "python gen.py", "reason": "Gen"})
            )
        )
        t3.start()
        for _ in range(100):
            if self.w.pending_approval:
                break
            time.sleep(0.01)
        self.w.request("approve", {"id": self.p.meta["id"], "approvalId": self.w.pending_approval["id"], "decision": "deny"})
        t3.join(2)
        self.assertFalse(res3["allowed"])

        # 4. Allow all auto-approves any subsequent command
        res4 = {}
        t4 = threading.Thread(
            target=lambda: res4.update(
                self.w.request_command_approval("tok123", {"command": "python gen2.py", "reason": "Gen2"})
            )
        )
        t4.start()
        for _ in range(100):
            if self.w.pending_approval:
                break
            time.sleep(0.01)
        self.w.request("approve", {"id": self.p.meta["id"], "approvalId": self.w.pending_approval["id"], "decision": "allow_all"})
        t4.join(2)
        self.assertTrue(res4["allowed"])
        self.assertEqual(self.w.command_policy, "allow_all")
        auto_any = self.w.request_command_approval("tok123", {"command": "npm test", "reason": "Tests"})
        self.assertTrue(auto_any["allowed"])
        self.assertEqual(auto_any["policy"], "allow_all")

        # 5. Mid-run steering queue
        self.w.request("steer", {"id": self.p.meta["id"], "text": "Use pastel sky colors"})
        self.assertEqual(self.w.pop_steering("tok123")["notes"], ["Use pastel sky colors"])
        self.assertEqual(self.w.pop_steering("tok123")["notes"], [])
        with self.assertRaises(PermissionError):
            self.w.pop_steering("wrong")

    def test_project_rules_autoload(self):
        (self.p.draft / "AGENTS.md").write_text("Always keep physics in physics.js.\n")
        opt = options(
            self.p,
            {
                "mode": "build",
                "prompt": "Build game",
                "steps": 12,
                "tokens": 4096,
                "budget": "256",
                "minutes": 5,
                "allowCommands": True,
                "commandPolicy": "ask",
                "projectRules": True,
            },
        )
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv, env = command(self.p, opt, "Build game", 8787, 32768, 12, ipc_token="abc")
        self.assertIn("Always keep physics in physics.js.", argv[argv.index("--system-prompt") + 1])
        tools = argv[argv.index("--tools") + 1]
        for expected in ("delete_file", "rename_file", "run_command"):
            self.assertIn(expected, tools)
        self.assertEqual(env["WARP_PI_COMMANDS"], "1")
        self.assertEqual(env["WARP_PI_IPC_TOKEN"], "abc")

        opt_off = dict(opt, projectRules=False, allowCommands=False)
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv2, env2 = command(self.p, opt_off, "Build game", 8787, 32768, 12)
        self.assertNotIn("Always keep physics in physics.js.", argv2[argv2.index("--system-prompt") + 1])

        # Editing/creating WARP.md mid-session must NOT mutate --system-prompt for the same session ID (preserves KV/SSD cache)
        (self.p.draft / "AGENTS.md").write_text("Changed mid-session!\n")
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv3, _ = command(self.p, opt, "Build game", 8787, 32768, 12)
        self.assertEqual(argv3[argv3.index("--system-prompt") + 1], argv[argv.index("--system-prompt") + 1])
        # Rotating to a fresh session ID picks up the updated rules
        self.p.meta["session"] = "freshsessionid1234567890abcdef12"
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv4, _ = command(self.p, opt, "Build game", 8787, 32768, 12)
        self.assertIn("Changed mid-session!", argv4[argv4.index("--system-prompt") + 1])
        self.assertNotIn("Always keep physics in physics.js.", argv2[argv2.index("--system-prompt") + 1])
        self.assertNotIn("run_command", argv2[-1])
        self.assertIn("No shell.", argv2[-1])
        self.assertEqual(env2["WARP_PI_COMMANDS"], "0")

    def test_goal_store_lifecycle_and_verification_gates(self):
        from goals import GoalStore

        g = self.p.goal
        g.create(
            {
                "title": "Build Vector Search",
                "objective": "Research HNSW and implement a tested local index.",
                "kind": "hybrid",
                "criteria": ["Unit tests pass"],
                "budget": {"maxCycles": 10, "maxHours": 2, "cooldownSeconds": 0, "freshContextEvery": 1},
            }
        )
        # Cannot finish before creating and completing milestones
        blocked = g.handle_map_op({"action": "finish_goal", "summary": "Done"})
        self.assertFalse(blocked["ok"])
        self.assertFalse(blocked["completed"])

        g.handle_map_op(
            {
                "action": "set_plan",
                "milestones": [
                    {"id": "M1", "title": "Research algorithms"},
                    {"id": "M2", "title": "Implement and test", "dependsOn": ["M1"]},
                ],
                "criteria": ["C1 Unit tests pass", "C1: Unit tests pass"],
            }
        )
        self.assertEqual(len(g.data["criteria"]), 1, "Prefixed duplicate criteria must be deduplicated")
        self.assertEqual(g.next_milestone()["id"], "M1")
        g.handle_map_op({"action": "update_milestone", "id": "M1", "status": "done", "notes": "Surveyed HNSW"})
        self.assertEqual(g.next_milestone()["id"], "M2")

        # Knowledge notebook add / search / export
        g.handle_note_op(
            {
                "action": "add",
                "topic": "HNSW complexity",
                "summary": "Logarithmic search with hierarchical navigable small worlds.",
                "source": "https://arxiv.org/abs/1603.09320",
                "tags": ["ann", "hnsw"],
            }
        )
        found = g.handle_note_op({"action": "search", "query": "hierarchical"})
        self.assertEqual(found["count"], 1)
        exp = g.handle_note_op({"action": "export_report", "path": "GOAL_REPORT.md"}, draft_dir=self.p.draft)
        self.assertTrue(exp["ok"])
        self.assertIn("HNSW complexity", (self.p.draft / "GOAL_REPORT.md").read_text(encoding="utf8"))

        # Criterion verification requires evidence
        with self.assertRaises(ValueError):
            g.handle_map_op({"action": "verify_criterion", "id": "C1", "verified": True, "evidence": ""})
        g.handle_map_op({"action": "verify_criterion", "id": "C1", "verified": True, "evidence": "12/12 tests pass"})

        # Still blocked until M2 is done
        self.assertFalse(g.handle_map_op({"action": "finish_goal", "summary": "All done"})["ok"])
        g.handle_map_op({"action": "update_milestone", "id": "M2", "status": "done", "artifacts": ["main.py"]})

        # Still blocked if draft has verification failures
        self.assertFalse(
            g.handle_map_op({"action": "finish_goal", "summary": "All done"}, draft_failures=["main.py · SyntaxError"])["ok"]
        )

        # All gates green -> completes cleanly
        done = g.handle_map_op({"action": "finish_goal", "summary": "Verified end-to-end."}, draft_failures=[])
        self.assertTrue(done["ok"])
        self.assertTrue(done["completed"])
        self.assertEqual(g.data["status"], "completed")

        # Crash recovery: reload running goal -> auto-pauses
        g.data["status"] = "running"
        g.save()
        reloaded = GoalStore(self.p.home)
        self.assertEqual(reloaded.data["status"], "paused")

    def test_research_tools_parsers_and_doc_reader(self):
        import research_tools

        atom = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            "<entry><id>http://arxiv.org/abs/2401.00001</id>"
            "<published>2024-01-15T00:00:00Z</published>"
            "<title>Fast MoE Caching</title>"
            "<summary>Hot expert caching improves decode throughput.</summary>"
            "<author><name>Ada Lovelace</name></author></entry></feed>"
        )
        arx = research_tools.parse_arxiv_atom(atom, 5)
        self.assertEqual(len(arx), 1)
        self.assertEqual(arx[0]["title"], "Fast MoE Caching")
        self.assertEqual(arx[0]["published"], "2024-01-15")

        wiki = research_tools.parse_wikipedia_json(
            json.dumps({"query": {"search": [{"title": "Mixture of experts", "snippet": "A <span>machine learning</span> technique"}]}}),
            5,
        )
        self.assertEqual(len(wiki), 1)
        self.assertIn("Mixture_of_experts", wiki[0]["url"])
        self.assertNotIn("<span>", wiki[0]["snippet"])

        (self.p.draft / "metrics.csv").write_text("step,tok_s\n1,20.5\n2,29.5\n", encoding="utf8")
        csv_doc = research_tools.read_document(self.p.draft, "metrics.csv")
        self.assertTrue(csv_doc["ok"])
        self.assertIn("mean=25", csv_doc["content"])

        (self.p.draft / "notes.md").write_text("# Overview\nHello\n## Results\nGood\n", encoding="utf8")
        md_doc = research_tools.read_document(self.p.draft, "notes.md")
        self.assertIn("L1: # Overview", md_doc["content"])
        self.assertIn("L3: ## Results", md_doc["content"])

        with self.assertRaises(ValueError):
            research_tools.read_document(self.p.draft, "../escape.txt")

    def test_goal_loop_command_and_context_rotation(self):
        opt = options(
            self.p,
            {
                "mode": "build",
                "prompt": "Goal cycle",
                "steps": 16,
                "tokens": 4096,
                "budget": "512",
                "minutes": 5,
                "allowCommands": True,
                "webSearch": True,
                "dynamicTest": True,
            },
        )
        with patch("workbench.pi_install", return_value=("node", "pi", None)):
            argv, env = command(self.p, opt, "Cycle 1", 8787, 32768, 16, ipc_token="xyz", goal_mode=True)
        tools = argv[argv.index("--tools") + 1]
        for expected in ("goal_map", "goal_note", "research_search", "read_document"):
            self.assertIn(expected, tools)
        self.assertEqual(env["WARP_PI_GOAL"], "1")

        # Multi-cycle loop with context rotation on freshContextEvery=1
        self.w.server.worker = SimpleNamespace(status="ready", ctx=32768, last={})
        self.w.server.runtime = SimpleNamespace(transition=False)
        sessions_seen = []

        def fake_run(proj, turn, ctx, *, goal_mode=False, keep_active=False):
            self.assertTrue(goal_mode)
            self.assertTrue(keep_active)
            sessions_seen.append(proj.meta["session"])
            turn["tools"] = 2
            turn["state"] = "done"
            turn["seconds"] = 0.5
            turn["answer"] = f"Completed cycle {turn['goalCycle']}"
            if turn["goalCycle"] == 1:
                proj.goal.handle_map_op(
                    {"action": "set_plan", "milestones": [{"id": "M1", "title": "First"}], "criteria": ["Done"]}
                )
            else:
                proj.goal.handle_map_op({"action": "update_milestone", "id": "M1", "status": "done"})
                proj.goal.handle_map_op({"action": "verify_criterion", "id": "C1", "verified": True, "evidence": "ok"})
                proj.goal.handle_map_op({"action": "finish_goal", "summary": "Complete"})

        with patch.object(self.w, "run", side_effect=fake_run):
            self.w.request(
                "goal_start",
                {
                    "id": self.p.meta["id"],
                    "revision": self.p.meta["revision"],
                    "title": "Two Cycle Test",
                    "objective": "Run two cycles and complete.",
                    "budget": {"maxCycles": 5, "cooldownSeconds": 0, "freshContextEvery": 1},
                },
            )
            for _ in range(100):
                if self.w.goal_active is None:
                    break
                time.sleep(0.02)
        self.assertIsNone(self.w.goal_active)
        self.assertEqual(self.p.goal.data["status"], "completed")
        self.assertEqual(len(sessions_seen), 2)
        self.assertNotEqual(sessions_seen[0], sessions_seen[1], "Session ID should rotate on freshContextEvery=1")
        self.assertEqual(len(self.p.goal.data["journal"]), 2)

    def test_goal_batch_verify_and_verification_grace_cycle(self):
        # Batch verify_criterion updates multiple criteria in a single tool call
        g = self.p.goal
        g.create(
            {
                "title": "Grace Period Test",
                "objective": "Verify grace close-out cycle.",
                "criteria": ["Alpha done", "Beta done"],
                "budget": {"maxCycles": 1, "cooldownSeconds": 0, "freshContextEvery": 3},
            }
        )
        g.handle_map_op({"action": "set_plan", "milestones": [{"id": "M1", "title": "Build"}]})
        res = g.handle_map_op(
            {
                "action": "verify_criterion",
                "items": [
                    {"id": "C1", "verified": True, "evidence": "alpha ok"},
                    {"id": "C2", "verified": True, "evidence": "beta ok"},
                ],
            }
        )
        self.assertTrue(res["ok"])
        self.assertTrue(all(c["verified"] for c in g.data["criteria"]))

        # Goal loop grants 1 verification grace cycle past maxCycles=1 when near completion
        self.w.server.worker = SimpleNamespace(status="ready", ctx=32768, last={})
        self.w.server.runtime = SimpleNamespace(transition=False)
        cycles_seen = []

        def fake_grace_run(proj, turn, ctx, *, goal_mode=False, keep_active=False):
            cycles_seen.append((turn["goalCycle"], "VERIFICATION GRACE PERIOD" in turn["cyclePrompt"]))
            turn["tools"] = 3
            turn["state"] = "done"
            turn["seconds"] = 0.2
            turn["answer"] = f"Cycle {turn['goalCycle']}"
            if turn["goalCycle"] == 1:
                proj.goal.handle_map_op({"action": "set_plan", "milestones": [{"id": "M1", "title": "Build"}]})
                proj.goal.handle_map_op({"action": "update_milestone", "id": "M1", "status": "done"})
            else:
                proj.goal.handle_map_op(
                    {"action": "verify_criterion", "id": "C1", "verified": True, "evidence": "verified in grace"}
                )
                proj.goal.handle_map_op({"action": "finish_goal", "summary": "Closed in grace cycle."})

        with patch.object(self.w, "run", side_effect=fake_grace_run):
            self.w.request(
                "goal_start",
                {
                    "id": self.p.meta["id"],
                    "revision": self.p.meta["revision"],
                    "title": "Grace Run",
                    "objective": "Finish cleanly in verification grace cycle.",
                    "criteria": ["Verified"],
                    "budget": {"maxCycles": 1, "cooldownSeconds": 0, "freshContextEvery": 3},
                },
            )
            for _ in range(100):
                if self.w.goal_active is None:
                    break
                time.sleep(0.02)
        self.assertEqual(cycles_seen, [(1, False), (2, True)])
        self.assertEqual(self.p.goal.data["status"], "completed")

    def test_context_breakdown_manual_compaction_and_warp_md_distill(self):
        sess_dir = self.p.home / "pi" / "sessions" / "draft-dir"
        sess_dir.mkdir(parents=True, exist_ok=True)
        sid = self.p.meta["session"]
        sf = sess_dir / f"2026-12-25T00-00-00-000Z_{sid}.jsonl"
        entries = [
            {"type": "session", "id": sid, "version": 3},
            {"type": "message", "id": "m1", "parentId": None, "message": {"role": "user", "content": [{"type": "text", "text": "Build coastal 3D scene"}]}},
            {"type": "message", "id": "m2", "parentId": "m1", "message": {"role": "toolResult", "toolName": "browser_check", "content": [{"type": "text", "text": "x" * 2400}, {"type": "image", "mimeType": "image/png", "data": "AAAA"}]}},
            {"type": "message", "id": "m3", "parentId": "m2", "message": {"role": "assistant", "content": [{"type": "text", "text": "Added procedural asphalt textures."}]}},
            {"type": "message", "id": "m4", "parentId": "m3", "message": {"role": "user", "content": [{"type": "text", "text": "Now add pine trees"}]}},
        ]
        sf.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf8")

        self.w.server.worker = SimpleNamespace(status="ready", ctx=80000, last={})
        self.w.server.runtime = SimpleNamespace(transition=False)
        self.w.server.server_port = 18787
        self.w.server.model_id = "qwen4"

        info = self.w.request("context_info", {"id": self.p.meta["id"]})
        self.assertEqual(info["imageCount"], 1)
        self.assertEqual(info["imageTokens"], 512)
        self.assertTrue(info["canCompact"])
        self.assertGreater(info["toolResults"], 400)

        with patch("workbench._local_oneshot_chat", return_value="## Goal\nCoastal 3D scene.\n## Current Architecture & Working State\nProcedural asphalt textures done in main.js."):
            comp = self.w.request("compact_session", {"id": self.p.meta["id"]})
        self.assertEqual(comp["after"]["compactions"], 1)
        self.assertEqual(comp["after"]["imageCount"], 0)
        self.assertLess(comp["after"]["totalEst"], comp["before"]["totalEst"])
        lines = [json.loads(ln) for ln in sf.read_text(encoding="utf8").splitlines() if ln.strip()]
        self.assertEqual(lines[-1]["type"], "compaction")
        self.assertEqual(lines[-1]["firstKeptEntryId"], "m4")

        self.p.meta["turns"].append({
            "id": "t1",
            "prompt": "Build coastal 3D scene",
            "answer": "Created procedural road and car.",
            "verification": "Browser tested",
            "settings": {"mode": "build"},
        })
        self.p.save()
        with patch("workbench._local_oneshot_chat", return_value="# Project Memory (WARP.md)\n\n## Architecture & Key Files\n- `index.html`: entry\n- `textures.js`: procedural PBR maps\n\n## Conventions & User Steering\n- Always use procedural CanvasTextures."):
            out = self.w.request("distill_memory", {"id": self.p.meta["id"]})
        self.assertEqual(out["distilled"]["path"], "WARP.md")
        self.assertTrue((self.p.draft / "WARP.md").is_file())
        self.assertIn("procedural PBR maps", (self.p.draft / "WARP.md").read_text(encoding="utf8"))
        self.assertTrue(any(c["path"] == "WARP.md" for c in self.p.meta["changes"]))

    def test_live_budget_override_mid_run_and_goal_propagation(self):
        self.p.goal.create({"objective": "Test live budget", "budget": {"budget": "512"}})
        self.p.meta["turns"].append({
            "id": "t_live",
            "prompt": "Work task",
            "state": "running",
            "settings": {"mode": "build", "budget": "512", "tokens": 15512},
            "events": [],
        })
        self.w.active = self.p.meta["id"]
        self.w.goal_active = self.p.meta["id"]
        self.w.run_id = "a" * 32
        self.assertIsNone(self.w.live_budget_for("a" * 32))

        self.w.request("live_budget", {"id": self.p.meta["id"], "budget": "4096", "tokens": 19096})
        ov = self.w.live_budget_for("a" * 32)
        self.assertEqual(ov, {"budget": "4096", "tokens": 19096})
        self.assertIsNone(self.w.live_budget_for("b" * 32))
        self.assertEqual(self.p.meta["turns"][-1]["settings"]["budget"], "4096")
        self.assertEqual(self.p.meta["turns"][-1]["settings"]["tokens"], 19096)
        self.assertEqual(self.p.goal.data["budget"]["budget"], "4096")
        self.assertTrue(any("4096" in e for e in self.p.meta["turns"][-1]["events"]))

        # Switching to "off" works too
        self.w.request("live_budget", {"id": self.p.meta["id"], "budget": "off", "tokens": 15000})
        self.assertEqual(self.w.live_budget_for("a" * 32), {"budget": "off", "tokens": 15000})

        # Invalid budget rejected
        with self.assertRaises(ValueError):
            self.w.request("live_budget", {"id": self.p.meta["id"], "budget": "99999"})

    def test_screenshot_steer_snapshots_and_cache_routes(self):
        import os, struct
        # Minimal valid 1x1 PNG
        png_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
            "/x8AAwMCAO+a8J0AAAAASUVORK5CYII="
        )
        # 1. Screenshot steer while active
        self.p.meta["turns"].append({
            "id": "t_steer",
            "prompt": "Polish road",
            "state": "running",
            "settings": {"mode": "build", "budget": "512", "tokens": 15512},
            "events": [],
        })
        self.w.active = self.p.meta["id"]
        self.w.ipc_token = "tok123"
        self.w.request("steer", {
            "id": self.p.meta["id"],
            "text": "Fix the circled grass seam",
            "images": [{"name": "annotated.png", "base64": png_b64}],
        })
        popped = self.w.pop_steering("tok123")
        self.assertEqual(popped["notes"], ["Fix the circled grass seam"])
        self.assertEqual(len(popped["images"]), 1)
        self.assertTrue((self.p.shots / popped["images"][0]["file"]).is_file())
        self.w.active = None
        self.w.ipc_token = None

        # 2. Golden snapshots save -> mutate -> restore -> delete
        (self.p.draft / "scene.js").write_text("const v = 1;\n", encoding="utf8")
        self.p.inspect()
        saved = self.w.request("snapshot_save", {"id": self.p.meta["id"], "name": "v1 clean", "note": "before glow"})
        snap_id = saved["snapshot"]["id"]
        (self.p.draft / "scene.js").write_text("const v = 2;\n", encoding="utf8")
        (self.p.draft / "extra.js").write_text("const x = 9;\n", encoding="utf8")
        self.w.request("snapshot_restore", {"id": self.p.meta["id"], "snapId": snap_id})
        self.assertEqual((self.p.draft / "scene.js").read_text(encoding="utf8"), "const v = 1;\n")
        self.assertFalse((self.p.draft / "extra.js").exists())
        after_del = self.w.request("snapshot_delete", {"id": self.p.meta["id"], "snapId": snap_id})
        self.assertEqual(after_del["snapshots"], [])

        # 3. SSD cache slots + pin + evict routes via temp WARP_Q4_CACHE_DIR
        with tempfile.TemporaryDirectory() as cdir:
            pdir = Path(cdir) / "prefix-v1"
            pdir.mkdir(parents=True)
            hdr = bytearray(128)
            struct.pack_into("<IIIIQ", hdr, 96, 100, 50, 2048, 0, 1024)
            (pdir / "slot-0.snap").write_bytes(bytes(hdr) + b"\x00" * 64)
            (pdir / "slot-0.kv").write_bytes(b"\x00" * 1024)
            with patch.dict(os.environ, {"WARP_Q4_CACHE_DIR": cdir}):
                listed = self.w.request("cache_slots", {})
                self.assertEqual(len(listed["slots"]), 1)
                self.assertEqual(listed["slots"][0]["tokens"], 2048)
                pinned = self.w.request("cache_pin", {"slot": 0, "pinned": True})
                self.assertTrue(pinned["slots"][0]["pinned"])
                evicted = self.w.request("cache_evict", {"slot": 0})
                self.assertEqual(evicted["slots"], [])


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
