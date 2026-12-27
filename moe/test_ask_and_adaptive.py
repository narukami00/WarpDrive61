"""Unit and UI contract tests for Adaptive 'Auto+' Reasoning and `ask_user` Clarification."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import adaptive_reason
import director
import goals
import projects
import workbench


class AdaptiveReasonUnitTests(unittest.TestCase):
    def test_work_step_routing_and_error_escalation(self):
        tr = adaptive_reason.AdaptiveTracker()

        # 1. Deep algorithmic prompt -> 2560
        r0 = adaptive_reason.choose_work_budget(
            [{"role": "user", "content": "Active mode: BUILD mode.\nImplement an MVCC 2D R-tree with CRC32 WAL crash recovery and invariant fuzz tests."}],
            tracker=tr,
        )
        self.assertEqual(r0["budget"], 2560)

        # 2. First read/outline -> 512 (fast exploration)
        msgs_read1 = [
            {"role": "user", "content": "Active mode: BUILD mode.\nFix pathfinding."},
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "outline", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "class Grid { ... }"},
        ]
        r1 = adaptive_reason.choose_work_budget(msgs_read1, tracker=tr)
        self.assertEqual(r1["budget"], 512)

        # 3. Second consecutive read -> 1024 (multi-file synthesis)
        r2 = adaptive_reason.choose_work_budget(msgs_read1, tracker=tr)
        self.assertEqual(r2["budget"], 1024)

        # 4. Clean write with '0 console errors' -> 512 (no false error trigger!)
        msgs_write = [
            {"role": "user", "content": "Active mode: BUILD mode.\nBuild game."},
            {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "write", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c2", "content": "Wrote game.js · 0 console errors · 0 syntax errors."},
        ]
        r3 = adaptive_reason.choose_work_budget(msgs_write, tracker=tr)
        self.assertEqual(r3["budget"], 512)

        # 5. First test failure -> 2560
        msgs_err = [
            {"role": "user", "content": "Active mode: BUILD mode.\nFix bug."},
            {"role": "assistant", "tool_calls": [{"id": "c3", "function": {"name": "run_test", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c3", "content": "[Warp] Test · Failed: AssertionError: expected 4 != 5"},
        ]
        r4 = adaptive_reason.choose_work_budget(msgs_err, tracker=tr)
        self.assertEqual(r4["budget"], 2560)

        # 6. Second consecutive error -> 4096 (deep recovery)
        r5 = adaptive_reason.choose_work_budget(msgs_err, tracker=tr)
        self.assertEqual(r5["budget"], 4096)

        # 7. Clean edit after error recovery -> 1024 (smooth cooldown)
        r6 = adaptive_reason.choose_work_budget(msgs_write, tracker=tr)
        self.assertEqual(r6["budget"], 1024)

        # 8. Clean browser_check returning PNG image -> 2048
        msgs_img = [
            {"role": "user", "content": "Active mode: BUILD mode.\nBuild UI."},
            {"role": "assistant", "tool_calls": [{"id": "c4", "function": {"name": "browser_check", "arguments": "{}"}}]},
            {
                "role": "tool",
                "tool_call_id": "c4",
                "content": [
                    {"type": "text", "text": "[Warp] Browser check passed · 0 console errors"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            },
        ]
        r7 = adaptive_reason.choose_work_budget(msgs_img, tracker=tr)
        self.assertEqual(r7["budget"], 2048)

        # 9. Polish pass with image -> 3072
        msgs_polish = [
            {"role": "user", "content": "Active mode: BUILD mode.\nVisual Polish Pass 1\nAdversarial Visual Rubric"},
            {"role": "assistant", "tool_calls": [{"id": "c5", "function": {"name": "browser_check", "arguments": "{}"}}]},
            {
                "role": "tool",
                "tool_call_id": "c5",
                "content": [
                    {"type": "text", "text": "[Warp] Browser check passed"},
                    {"type": "image", "data": "abc"},
                ],
            },
        ]
        r8 = adaptive_reason.choose_work_budget(msgs_polish, tracker=tr)
        self.assertEqual(r8["budget"], 3072)

        # 10. User answered ask_user -> 1536
        msgs_ans = [
            {"role": "user", "content": "Active mode: BUILD mode.\nMake a cozy game."},
            {"role": "assistant", "tool_calls": [{"id": "c6", "function": {"name": "ask_user", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c6", "content": "[Warp] User answered your clarification questions:\n- Theme: Cozy cafe"},
        ]
        r9 = adaptive_reason.choose_work_budget(msgs_ans, tracker=tr)
        self.assertEqual(r9["budget"], 1536)

        # 11. node_script PASSED -> 512 (checks passed)
        msgs_pass = [
            {"role": "user", "content": "Active mode: BUILD mode.\nBuild game."},
            {"role": "assistant", "tool_calls": [{"id": "c6b", "function": {"name": "run_test", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c6b", "content": "[Warp] Test · node_script PASSED\nstdout:\nok - all good"},
        ]
        r9b = adaptive_reason.choose_work_budget(msgs_pass, tracker=tr)
        self.assertEqual(r9b["budget"], 512)

        # 12. Boilerplate Craft standard must NOT inflate short user prompt complexity
        r_short = adaptive_reason.choose_work_budget(
            [{"role": "user", "content": "Active mode: BUILD mode.\nUser task (up to 24 tool calls this pass)\nBuild a cozy 2D arcade game in HTML\n\nCraft standard:\nCheck physics collision state machine algorithm architecture"}],
            tracker=adaptive_reason.AdaptiveTracker(),
        )
        self.assertEqual(r_short["budget"], 1536)

        # 12b. Successful `read` of a test file containing `KeyError` / `RuntimeError` must NOT trigger error recovery!
        tr_read = adaptive_reason.AdaptiveTracker()
        r_read_test = adaptive_reason.choose_work_budget(
            [
                {"role": "user", "content": "Active mode: BUILD mode.\nFix scheduler.py"},
                {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "r1", "content": "with self.assertRaises(KeyError):\n    raise RuntimeError('transient')"},
            ],
            tracker=tr_read,
        )
        self.assertEqual(r_read_test["budget"], 512)

        # 13. Wrap-up warning locks subsequent steps to 512
        msgs_wrap = [
            {"role": "user", "content": "Active mode: BUILD mode.\nWrap up."},
            {"role": "assistant", "tool_calls": [{"id": "c7", "function": {"name": "run_test", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c7", "content": "[Warp] Test · Passed\n[Warp] ~2 minute(s) remaining on this turn's time limit"},
        ]
        r10 = adaptive_reason.choose_work_budget(msgs_wrap, tracker=tr)
        self.assertEqual(r10["budget"], 512)
        r11 = adaptive_reason.choose_work_budget(msgs_img, tracker=tr)
        self.assertEqual(r11["budget"], 512)
        self.assertEqual(len(tr.history), 13)

    def test_chat_budget_routing(self):
        self.assertEqual(
            adaptive_reason.choose_chat_budget([{"role": "user", "content": "What is the capital of Japan?"}])["budget"],
            512,
        )
        self.assertEqual(
            adaptive_reason.choose_chat_budget(
                [{"role": "user", "content": [{"type": "text", "text": "Inspect this UI screenshot"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]
            )["budget"],
            2048,
        )
        self.assertEqual(
            adaptive_reason.choose_chat_budget(
                [{"role": "user", "content": "Derive the amortized complexity proof for a lock-free concurrency B-tree with MVCC deadlock avoidance and compare architectural tradeoffs across cache-line layouts.\n```rust\nstruct Node { }\n```"}]
            )["budget"],
            4096,
        )

    def test_director_underspecified_and_adaptive_phase_budget(self):
        self.assertTrue(director.is_underspecified("Build a cozy 2D arcade game in HTML", "game", []))
        self.assertFalse(director.is_underspecified("Build a Flappy Bird game in HTML", "game", []))
        self.assertFalse(director.is_underspecified("Fix collision bug in physics.js", "game", ["physics.js"]))
        self.assertFalse(
            director.is_underspecified(
                "Create a single-file interactive spring-physics floating dock UI animation in HTML/CSS/JS with light theme, hover magnification, cubic-bezier rebound, and FPS toggle.",
                "web_ui",
                [],
            )
        )
        self.assertEqual(director.phase_reasoning_budget("adaptive", "blueprint", "game"), "2048")
        self.assertEqual(director.phase_reasoning_budget("adaptive", "blueprint", "code"), "1536")
        self.assertEqual(director.phase_reasoning_budget("adaptive", "polish", "game"), "adaptive")
        self.assertEqual(goals.default_budget({"budget": "adaptive"})["budget"], "adaptive")


class AskUserIpcTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.fake_server = SimpleNamespace(
            server_port=8787,
            model_id="qwen4",
            worker=SimpleNamespace(ctx=80000, status="ready", native_vision=True, last={}),
            runtime=SimpleNamespace(transition=False),
        )
        self.wb = workbench.Workbench(self.fake_server, home=self.home)
        root = self.home / "proj"
        root.mkdir()
        (root / "index.html").write_text("<h1>Hi</h1>", encoding="utf8")
        self.proj = projects.Project.create(self.home / "sessions" / ("1" * 32), root)
        self.wb.projects[self.proj.meta["id"]] = self.proj

    def tearDown(self):
        self.wb.vision.close()
        self.tmp.cleanup()

    def test_options_and_kv_stable_command(self):
        opt = workbench.options(
            self.proj,
            {
                "mode": "build",
                "prompt": "Build a cozy 2D arcade game",
                "steps": 24,
                "tokens": 19096,
                "minutes": 20,
                "budget": "adaptive",
                "askUser": True,
            },
        )
        self.assertEqual(opt["budget"], "adaptive")
        self.assertTrue(opt["askUser"])

        args1, env1 = workbench.command(self.proj, opt, "hello", 8787, 80000, 24, model="qwen4", run_id="a" * 32)
        opt_no_ask = dict(opt, askUser=False)
        args2, env2 = workbench.command(self.proj, opt_no_ask, "hello", 8787, 80000, 24, model="qwen4", run_id="a" * 32)
        # System prompt and --tools MUST stay byte-identical for KV-cache reuse!
        self.assertEqual(args1[args1.index("--tools") + 1], args2[args2.index("--tools") + 1])
        self.assertEqual(args1[args1.index("--system-prompt") + 1], args2[args2.index("--system-prompt") + 1])
        self.assertIn("ask_user", args1[args1.index("--tools") + 1])
        self.assertEqual(env1["WARP_PI_ASK_USER"], "1")
        self.assertEqual(env2["WARP_PI_ASK_USER"], "0")
        # Disabled in Goal mode!
        _, env_goal = workbench.command(self.proj, opt, "hello", 8787, 80000, 24, model="qwen4", goal_mode=True)
        self.assertEqual(env_goal["WARP_PI_ASK_USER"], "0")

    def test_ask_user_ipc_answer_and_stop_unblock(self):
        self.wb.active = self.proj.meta["id"]
        self.wb.ipc_token = "tok123"
        self.proj.meta["turns"].append({"id": "t1", "state": "running", "events": []})

        out = {}

        def call_ipc():
            out["res"] = self.wb.request_user_question(
                "tok123",
                {
                    "title": "Game direction",
                    "questions": [
                        {
                            "id": "theme",
                            "question": "Which cozy theme?",
                            "options": [
                                {"label": "Cafe rush", "description": "Serve warm pastries"},
                                {"label": "Meadow glide", "description": "Collect fireflies"},
                            ],
                            "multi": False,
                        }
                    ],
                },
            )

        th = threading.Thread(target=call_ipc)
        th.start()
        deadline = time.time() + 3
        while not self.wb.pending_question and time.time() < deadline:
            time.sleep(0.02)
        self.assertIsNotNone(self.wb.pending_question)
        st = self.wb.state(self.proj)
        self.assertEqual(st["pendingQuestion"]["title"], "Game direction")

        qid = st["pendingQuestion"]["id"]
        st2 = self.wb.request(
            "answer_question",
            {
                "id": self.proj.meta["id"],
                "questionId": qid,
                "answers": {"theme": {"selected": ["Meadow glide"], "custom": "Add firefly trails"}},
            },
        )
        th.join(timeout=3)
        self.assertFalse(th.is_alive())
        self.assertTrue(out["res"]["answered"])
        self.assertEqual(out["res"]["answers"][0]["selected"], ["Meadow glide"])
        self.assertEqual(out["res"]["answers"][0]["custom"], "Add firefly trails")
        self.assertIsNone(self.wb.pending_question)
        self.assertIsNone(st2["pendingQuestion"])

        # Goal mode auto-skips immediately without blocking
        self.wb.goal_active = self.proj.meta["id"]
        res_goal = self.wb.request_user_question(
            "tok123",
            {"title": "Should skip", "questions": [{"question": "Q?", "options": ["A", "B"]}]},
        )
        self.assertTrue(res_goal["skipped"])
        self.assertFalse(res_goal["answered"])
        self.wb.goal_active = None

        # Stop unblocks waiting question immediately
        out2 = {}
        th2 = threading.Thread(
            target=lambda: out2.setdefault(
                "res",
                self.wb.request_user_question(
                    "tok123",
                    {"title": "Will stop", "questions": [{"question": "Q?", "options": ["A", "B"]}]},
                ),
            )
        )
        th2.start()
        while not self.wb.pending_question:
            time.sleep(0.02)
        self.wb.stop()
        th2.join(timeout=3)
        self.assertFalse(th2.is_alive())
        self.assertTrue(out2["res"]["skipped"])

    def test_resolve_adaptive_budget_records_turn_log(self):
        self.wb.active = self.proj.meta["id"]
        self.wb.run_id = "r" * 32
        self.proj.meta["turns"].append({"id": "t2", "state": "running", "events": []})
        dec1 = self.wb.resolve_adaptive_budget(
            "r" * 32,
            {"messages": [{"role": "user", "content": "Active mode: BUILD mode.\nBuild a game."}]},
        )
        dec2 = self.wb.resolve_adaptive_budget(
            "r" * 32,
            {
                "messages": [
                    {"role": "user", "content": "Active mode: BUILD mode.\nBuild a game."},
                    {"role": "assistant", "tool_calls": [{"id": "a1", "function": {"name": "run_test", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "a1", "content": "[Warp] Test · Failed: AssertionError"},
                ]
            },
        )
        self.assertEqual(dec1["budget"], 1536)
        self.assertEqual(dec2["budget"], 2560)
        turn = self.proj.meta["turns"][-1]
        self.assertEqual(len(turn["adaptiveLog"]), 2)
        self.assertTrue(any("Auto+ · 2560 tok" in ev for ev in turn["events"]))


class AskUserAndAutoUiTests(unittest.TestCase):
    def test_auto_plus_and_question_banner_in_browser(self):
        from playwright.sync_api import sync_playwright

        answered_payloads = []
        root_dir = Path(__file__).parent
        html = (root_dir / "ui" / "index.html").read_text(encoding="utf8").replace("__MODEL_ID__", "qwen4")
        panel = (root_dir / "ui" / "work.html").read_text(encoding="utf8")
        css = (root_dir / "ui" / "work.css").read_text(encoding="utf8")
        js = (root_dir / "ui" / "work.js").read_text(encoding="utf8").replace("__CONTROL__", "test-token")
        js += "\n;\n" + (root_dir / "ui" / "workspace.js").read_text(encoding="utf8")
        for ext in ("annotator", "chat_ext", "work_queue_snaps", "power_tools", "project_hub"):
            ec, ej = root_dir / "ui" / f"{ext}.css", root_dir / "ui" / f"{ext}.js"
            if ec.is_file():
                css += "\n" + ec.read_text(encoding="utf8")
            if ej.is_file():
                js += "\n;\n" + ej.read_text(encoding="utf8")
        html = html.replace("</head>", "<style>" + css + "</style></head>", 1)
        html = html.replace("</script></body></html>", "</script>" + panel + "<script>" + js + "</script></body></html>")

        pid = "a" * 32
        state_obj = {
            "active": pid,
            "goalActive": None,
            "nativeVision": True,
            "promptAttachments": True,
            "pi": "1.8.0",
            "liveThought": "",
            "pendingApproval": None,
            "pendingQuestion": {
                "id": "q_test_1",
                "projectId": pid,
                "title": "Game direction",
                "questions": [
                    {
                        "id": "theme",
                        "question": "Which cozy theme?",
                        "options": [
                            {"label": "Cafe rush", "description": "Serve pastries"},
                            {"label": "Meadow glide", "description": "Collect fireflies"},
                        ],
                        "multi": False,
                    },
                    {
                        "id": "extras",
                        "question": "Pick polish extras",
                        "options": [
                            {"label": "Particles", "description": "Soft sparkles"},
                            {"label": "Sound FX", "description": "Web Audio chimes"},
                        ],
                        "multi": True,
                    },
                ],
            },
            "queuedSteer": 0,
            "commandPolicy": "ask",
            "goal": None,
            "projects": [{"id": pid, "name": "CozyGame", "root": "C:/tmp/cozy", "revision": 1, "pending": 0, "kind": "sandbox", "activeThreadId": "th1", "threads": [{"id": "th1", "title": "Main"}], "threadCount": 1}],
            "project": {
                "id": pid,
                "name": "CozyGame",
                "root": "C:/tmp/cozy",
                "kind": "sandbox",
                "activeThreadId": "th1",
                "threads": [{"id": "th1", "title": "Main"}],
                "files": [],
                "changes": [],
                "allowedPrefixes": [],
                "turns": [{"id": "t1", "state": "running", "prompt": "Build a cozy 2D arcade game", "events": ["Waiting for your input · Game direction"], "tools": 1, "settings": {"mode": "build", "budget": "adaptive", "tokens": 19096}}],
                "revision": 1,
            },
        }

        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
            page = b.new_page(viewport={"width": 1280, "height": 840})
            errs = []
            page.on("pageerror", lambda e: errs.append(str(e)))

            def handler(route):
                url = route.request.url
                if url.endswith("/"):
                    return route.fulfill(body=html, content_type="text/html; charset=utf-8")
                if url.endswith("/health"):
                    return route.fulfill(json={"status": "ready", "model": "qwen4", "context": 80000, "nativeVision": True, "last": {}})
                if url.endswith("/v1/token-count"):
                    return route.fulfill(json={"tokens": 10, "context": 80000})
                if url.endswith("/control/state"):
                    return route.fulfill(json=state_obj)
                if url.endswith("/control/answer_question"):
                    answered_payloads.append(route.request.post_data_json)
                    state_obj["pendingQuestion"] = None
                    return route.fulfill(json=state_obj)
                if url.endswith("/control/live_budget"):
                    return route.fulfill(json=state_obj)
                return route.fulfill(json={"ok": True})

            page.route("**/*", handler)
            page.goto("http://127.0.0.1:8787/", wait_until="domcontentloaded")
            page.wait_for_selector("#reason")

            # 1. Chat Auto+ picker & /auto slash command
            page.click("#reason")
            page.click('#reasonMenu [data-level="Auto+"]')
            self.assertEqual(page.inner_text("#reason").strip(), "Auto+")
            self.assertEqual(page.evaluate("[current.budget, current.limit, current.thinking]"), ["adaptive", 19096, True])

            # 2. Switch to Work -> verify Auto+ shown and #questionBanner interactive!
            page.evaluate(f"localStorage.warpProject='{pid}'")
            page.click("#workMode")
            page.wait_for_selector("#questionBanner:not([hidden])")
            self.assertEqual(page.inner_text("#workLevel").strip(), "Auto+")
            self.assertEqual(page.inner_text("#questionTitle").strip(), "Game direction")

            # Click second single-select option, toggle second multi-select option, type custom note, submit
            page.locator("#questionBody .qItem").nth(0).locator(".qOpt", has_text="Meadow glide").click()
            page.locator("#questionBody .qItem").nth(1).locator(".qOpt", has_text="Sound FX").click()
            page.locator("#questionBody .qItem").nth(0).locator(".qCustom").fill("Warm sunset lighting")
            page.click("#questionSubmit")
            page.wait_for_selector("#questionBanner[hidden]", state="attached")

            self.assertEqual(len(answered_payloads), 1)
            ans = answered_payloads[0]["answers"]
            self.assertEqual(ans["theme"]["selected"], ["Meadow glide"])
            self.assertEqual(ans["theme"]["custom"], "Warm sunset lighting")
            self.assertEqual(ans["extras"]["selected"], ["Particles", "Sound FX"])
            self.assertEqual(errs, [])
            b.close()


if __name__ == "__main__":
    unittest.main()
