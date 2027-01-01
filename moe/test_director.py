"""Offline unit and Chrome integration tests for the Work-Mode Director overhaul.

Zero GPU / model server required. Covers:
- Task classification, smart Guided Auto/Always/Off gating, adaptive reasoning budgets
- Standalone .svg browser_check + SVG getBBox/layer/defs/text-overlap/clipping audit
- 3D window.__inspect auto multi-view capture & sceneBounds grounding/clipping audit
- Loop-safe visual critic (repetition dedupe + penalty params + blinding preserved)
- Full Guided Build -> Inspect -> Polish loop in Workbench.run()
- Mid-review user steer rerouting from read-only Goal critic to Builder
"""

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import director
import visual_review
import webcheck
from goals import GoalStore
from workbench import Workbench, command, options


class DirectorLogicTests(unittest.TestCase):
    def test_classify_and_should_guide_gating(self):
        self.assertEqual(
            director.classify_task("Create a detailed SVG vintage brass astrolabe"),
            "svg",
        )
        self.assertEqual(
            director.classify_task("Build a 3D cherry bonsai in Three.js"),
            "3d",
        )
        self.assertEqual(
            director.classify_task("Make a lighthearted Flappy Bird arcade game"),
            "game",
        )
        self.assertEqual(
            director.classify_task("Inspect files", ["three.min.js"]),
            "3d",
        )

        # Legacy off never guides
        self.assertFalse(
            director.should_guide(
                {"mode": "build", "guidedMode": "off", "allowed": []},
                "Create a detailed SVG astrolabe",
                [],
            )
        )
        # Always guides any build
        self.assertTrue(
            director.should_guide(
                {"mode": "build", "guidedMode": "always", "allowed": ["a.py"]},
                "Update a.py",
                ["a.py"],
            )
        )
        # Auto skips narrow surgical edits on existing repos, activates on visual/greenfield builds
        self.assertFalse(
            director.should_guide(
                {"mode": "build", "guidedMode": "auto", "allowed": ["model.py"]},
                "Update model.py",
                ["model.py", "index.html"],
            )
        )
        self.assertFalse(
            director.should_guide(
                {"mode": "build", "guidedMode": "auto", "allowed": []},
                "Run commands and create two files",
                ["model.py", "index.html"],
            )
        )
        self.assertTrue(
            director.should_guide(
                {"mode": "build", "guidedMode": "auto", "allowed": []},
                "Create a detailed standalone SVG astrolabe",
                ["model.py"],
            )
        )
        self.assertTrue(
            director.should_guide(
                {"mode": "build", "guidedMode": "auto", "allowed": []},
                "Build a cherry bonsai",
                ["three.min.js"],  # vendor-only = greenfield
            )
        )

    def test_phase_reasoning_budget(self):
        self.assertEqual(director.phase_reasoning_budget("off", "blueprint", "svg"), "off")
        self.assertEqual(director.phase_reasoning_budget("auto", "blueprint", "svg"), "1024")
        self.assertEqual(director.phase_reasoning_budget("auto", "polish", "3d"), "1024")
        self.assertEqual(director.phase_reasoning_budget("auto", "polish", "code"), "512")
        self.assertEqual(director.phase_reasoning_budget("256", "blueprint", "svg"), "512")
        self.assertEqual(director.phase_reasoning_budget("256", "polish", "svg"), "512")
        self.assertEqual(director.phase_reasoning_budget("256", "build", "svg"), "256")
        self.assertEqual(director.phase_reasoning_budget("4096", "blueprint", "svg"), "4096")

    def test_repetition_dedupe_and_critic_penalties(self):
        loop = (
            "View 1 shows a brown ground with sparse twigs. "
            "There is a small pink cluster near the top edge. "
            "There is a small pink cluster near the top edge. "
            "There is a small pink cluster near the top edge. "
            "There is a small pink cluster near the top edge."
        )
        cleaned = visual_review._dedupe_repetition(loop)
        self.assertEqual(cleaned.count("small pink cluster"), 1)
        self.assertIn("brown ground", cleaned)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        shots = Path(tmp.name)
        from PIL import Image

        img_path = shots / "v1.png"
        Image.new("RGB", (120, 80), (40, 120, 200)).save(img_path)

        seen_req = []

        class MockCritic(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen_req.append(body)
                self.send_response(200)
                self.end_headers()
                reply = {
                    "choices": [
                        {
                            "message": {
                                "content": "Centered blue panel. Clean edges. Clean edges. Clean edges."
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
                self.wfile.write(json.dumps(reply).encode())

        with HTTPServer(("127.0.0.1", 0), MockCritic) as srv:
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                out = visual_review.critique(
                    shots,
                    [{"file": "v1.png", "label": "hero"}],
                    "check astrolabe rings",
                    env={"WARP_VISION_MODEL": "qwen-v", "WARP_VISION_PORT": str(srv.server_port)},
                )
            finally:
                srv.shutdown()
                t.join()

        self.assertEqual(seen_req[0]["repeat_penalty"], 1.15)
        self.assertGreater(seen_req[0]["presence_penalty"], 0)
        self.assertNotIn("astrolabe", str(seen_req[0]["messages"]))
        self.assertIn("Centered blue panel.", out)
        self.assertEqual(out.count("Clean edges"), 1)

    def test_goal_paraphrase_dedupe(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        store = GoalStore(Path(tmp.name))
        store.create(
            {
                "objective": "3D scene",
                "criteria": [
                    "Tree has layered organic branches and petals on sunlit sage ground.",
                    "Desktop and 390px mobile views fit without overflow.",
                ],
            }
        )
        store.handle_map_op(
            {
                "action": "set_plan",
                "milestones": [{"id": "M1", "title": "Build"}],
                "criteria": [
                    "Ensure the tree has organic layered branches and petals over sunlit sage ground",
                    "Verify desktop and 390px mobile views fit cleanly without horizontal overflow",
                    "Desktop and 480px tablet views fit without overflow",
                ],
            }
        )
        # First two are paraphrases of C1/C2; third introduces distinct numeric 480px
        self.assertEqual(len(store.data["criteria"]), 3)


class ChromeTelemetryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "draft"
        self.root.mkdir()
        self.shots = self.root.parent / "shots"

    def test_standalone_svg_spatial_audit_and_defect_detection(self):
        # 1. Poorly framed, clipped, unstyled flat SVG with overlapping text
        (self.root / "bad.svg").write_text(
            """<svg id="art" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="400" height="400">
            <rect x="-30" y="10" width="260" height="180"/>
            <circle cx="100" cy="100" r="40"/>
            <circle cx="100" cy="100" r="20"/>
            <path d="M10 10 L190 190"/>
            <rect x="20" y="20" width="10" height="10"/>
            <rect x="30" y="30" width="10" height="10"/>
            <text x="80" y="100" font-size="16">North</text>
            <text x="82" y="102" font-size="16">South</text>
            </svg>""",
            encoding="utf8",
        )
        rep = webcheck.run(self.root, shot_dir=self.shots)
        self.assertEqual(rep["errors"], [], rep)
        self.assertEqual(rep["entry"], "bad.svg")
        svg = rep["visual"]["svgs"][0]
        self.assertTrue(svg["clipped"], svg)
        self.assertGreaterEqual(svg["textOverlaps"], 1)
        self.assertEqual(svg["defs"]["gradients"], 0)
        self.assertGreaterEqual(svg["unstyledBlack"], 3)
        audit = director.audit_visual_report(rep, "svg")
        self.assertTrue(audit["has_defects"])
        joined = "\n".join(audit["issues"])
        self.assertIn("outside", joined.lower())
        self.assertIn("gradient", joined.lower())
        self.assertIn("overlap", joined.lower())

        # 2. Well-composed layered SVG with gradients, margins, and clean text
        (self.root / "bad.svg").unlink()
        (self.root / "good.svg").write_text(
            """<svg id="dial" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">
            <defs>
              <radialGradient id="g1"><stop offset="0%" stop-color="#f3d89a"/><stop offset="100%" stop-color="#8b6226"/></radialGradient>
              <filter id="f1"><feDropShadow dx="0" dy="4" stdDeviation="4" flood-opacity="0.3"/></filter>
            </defs>
            <g id="bezel"><circle cx="200" cy="200" r="150" fill="url(#g1)" stroke="#5c3d14" stroke-width="6" filter="url(#f1)"/></g>
            <g id="ring"><circle cx="200" cy="200" r="120" fill="#1e2a38" stroke="#d8b467" stroke-width="3"/></g>
            <g id="needle"><polygon points="200,90 212,200 200,295 188,200" fill="#e5c171"/></g>
            <g id="labels">
              <text x="200" y="75" text-anchor="middle" fill="#fff6df" font-size="16">N</text>
              <text x="200" y="335" text-anchor="middle" fill="#fff6df" font-size="16">S</text>
            </g>
            </svg>""",
            encoding="utf8",
        )
        rep2 = webcheck.run(self.root, shot_dir=self.shots)
        self.assertEqual(rep2["errors"], [], rep2)
        svg2 = rep2["visual"]["svgs"][0]
        self.assertFalse(svg2["clipped"], svg2)
        self.assertEqual(svg2["textOverlaps"], 0)
        self.assertEqual(svg2["layerCount"], 4)
        self.assertGreaterEqual(svg2["defs"]["gradients"], 1)
        audit2 = director.audit_visual_report(rep2, "svg")
        self.assertFalse(audit2["has_defects"], audit2["issues"])
        summary = webcheck.format_report(rep2)
        self.assertIn("layers=4", summary)
        self.assertIn("grad=1", summary)

    def test_auto_views_and_scene_bounds_and_noise_filter(self):
        (self.root / "index.html").write_text(
            """<!doctype html><body style="margin:0;background:#dff">
            <canvas id="c" width="320" height="200" style="width:100vw;height:100vh;display:block"></canvas>
            <script>
            const c = document.getElementById('c');
            const ctx = c.getContext('2d');
            console.warn('An iframe which has both allow-scripts and allow-same-origin for its sandbox attribute can escape its sandboxing.');
            const colors = { hero: '#336699', side: '#cc5533', closeup: '#33aa66' };
            function draw(v) {
              ctx.fillStyle = colors[v] || '#111';
              ctx.fillRect(0, 0, 320, 200);
              ctx.fillStyle = '#fff';
              ctx.fillRect(40, 40, 120, 80);
            }
            draw('hero');
            window.__inspect = {
              views: () => ['hero', 'side', 'closeup'],
              setView: (v) => draw(v),
              bounds: () => ({
                pot: { worldMinY: 0, clipped: false, floatingGap: 0 },
                canopy: { worldMinY: 0.4, clipped: true, floatingGap: 0.25 }
              })
            };
            </script></body>""",
            encoding="utf8",
        )
        rep = webcheck.run(self.root, shot_dir=self.shots, auto_views=True)
        self.assertEqual(rep["errors"], [], rep)
        self.assertEqual(len(rep["captures"]), 3)
        self.assertEqual([c["label"] for c in rep["captures"]], ["view:hero", "view:side", "view:closeup"])
        self.assertGreater(rep["captures"][1]["pixels"]["diffPct"], 50)
        self.assertEqual(rep["warnings"], [], "Sandbox boilerplate warning must be filtered")
        self.assertIn("canopy", rep["visual"]["sceneBounds"])
        issues_txt = "\n".join(rep["visual"]["layoutIssues"])
        self.assertIn("canopy", issues_txt)
        self.assertIn("floating", issues_txt.lower())
        self.assertIn("SceneBounds:", webcheck.format_report(rep))


class GuidedWorkflowIntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "project"
        self.root.mkdir()
        self.w = Workbench(
            SimpleNamespace(
                worker=SimpleNamespace(status="ready", ctx=32768),
                runtime=SimpleNamespace(transition=False),
                model_id="qwen4",
            ),
            self.home / "private",
        )
        self.p = self.w.add(self.root)

    def test_painting_review_repair_and_noop_stop(self):
        self.w.server.worker.native_vision = True
        self.w.server.server_port = 12345
        self.w.active = self.p.meta["id"]
        self.w.run_id = "test_paint"
        self.w.cancel = threading.Event()
        prompt = "Paint a watercolor illustration and deliver a PNG"
        opt = options(self.p, dict(prompt=prompt, mode="build", steps=24, tokens=4096, budget="512",
            minutes=5, repair=True, dynamicTest=True, visionReview=True, guidedMode="always", polishPasses=3))
        t = dict(id="z"*16,prompt=prompt,settings=opt,state="running",events=[],thoughts=[],shots=[],searches=[],
                 answer="", started=time.time(), seconds=0,tools=0,attempt=1)
        self.p.meta["turns"]=[t]
        calls=[]
        def attempt(p,t,prompt,ctx,**kw):
            calls.append((prompt,kw.get("references",[])))
            t["tools"]+=1
            if len(calls)==1:
                (p.draft/"a.paint.txt").write_text("canvas 100 100 #ffffff\nbrush #222222 12 5 8 90 90")
            elif len(calls)==2:
                (p.draft/"a.paint.txt").write_text("canvas 100 100 #ffffff\nbrush #222222 30 5 8 90 90")
            return ""
        with (patch.object(self.w,"attempt",side_effect=attempt),
              patch("director.request_blueprint",return_value={"text":"plan","seconds":1}),
              patch("director.request_visual_critique",return_value={"text":"Check stroke width."})):
            self.w.run(self.p,t,32768)
        self.assertFalse(t.get("error"),str(t["events"]))
        self.assertEqual(len(calls),3)
        self.assertIn("Check stroke width.",calls[1][0])
        self.assertEqual(len(calls[1][1]),2)
        self.assertNotEqual(calls[1][1][0].read_bytes(),calls[2][1][0].read_bytes())
        self.assertEqual((self.p.draft/"a.png").read_bytes(),calls[2][1][0].read_bytes())
        self.assertFalse((self.root/"a.png").exists())

    def test_guided_blueprint_inspect_polish_end_to_end(self):
        # Local mock server for Blueprint SSE response
        bp_requests = []

        class MockBlueprintServer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                bp_requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Planning SVG layers..."}}]},
                    {"choices": [{"delta": {"content": "1. Architecture & Files\n- astrolabe.svg\n2. Visual & Spatial Spec\n- viewBox 0 0 400 400 with gradients\n3. Inspection & Verification Plan\n- Check margins and labels"}}]},
                ]
                for ch in chunks:
                    self.wfile.write(("data: " + json.dumps(ch) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n")

        with HTTPServer(("127.0.0.1", 0), MockBlueprintServer) as srv:
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                self.w.server.server_port = srv.server_port
                self.w.active = self.p.meta["id"]
                self.w.run_id = "run123456"
                self.w.cancel = threading.Event()
                opt = options(
                    self.p,
                    {
                        "mode": "build",
                        "prompt": "Create a detailed standalone SVG astrolabe",
                        "steps": 24,
                        "tokens": 4096,
                        "budget": "256",
                        "minutes": 5,
                        "repair": True,
                        "dynamicTest": True,
                        "guidedMode": "always",
                        "polishPasses": 1,
                    },
                )
                turn = {
                    "id": "t" * 16,
                    "prompt": "Create a detailed standalone SVG astrolabe",
                    "settings": opt,
                    "state": "running",
                    "events": [],
                    "thoughts": [],
                    "shots": [],
                    "searches": [],
                    "answer": "",
                    "started": time.time(),
                    "seconds": 0,
                    "tools": 0,
                    "attempt": 1,
                }
                self.p.meta["turns"] = [turn]

                attempt_calls = []

                def fake_attempt(p, t, prompt, ctx, *, goal_mode=False, budget_override=None):
                    attempt_calls.append((prompt, budget_override))
                    t["tools"] += 2
                    if len(attempt_calls) == 1:
                        # Pass 1 creates a rough unstyled SVG (triggers Inspect flags!)
                        (p.draft / "astrolabe.svg").write_text(
                            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="300" height="300">'
                            '<rect x="-20" y="0" width="240" height="200"/>'
                            '<circle cx="100" cy="100" r="50"/><circle cx="100" cy="100" r="30"/>'
                            '<circle cx="100" cy="100" r="15"/><path d="M0 0 L200 200"/><rect x="10" y="10" width="10" height="10"/></svg>',
                            encoding="utf8",
                        )
                        t["answer"] = "Initial SVG drafted."
                    else:
                        # Polish pass repairs clipping & adds gradients/layers
                        (p.draft / "astrolabe.svg").write_text(
                            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">'
                            '<defs><radialGradient id="b"><stop offset="0%" stop-color="#f2d68a"/><stop offset="100%" stop-color="#8c6323"/></radialGradient></defs>'
                            '<g id="frame"><circle cx="200" cy="200" r="150" fill="url(#b)" stroke="#4f3510" stroke-width="5"/></g>'
                            '<g id="inner"><circle cx="200" cy="200" r="110" fill="#1b2633" stroke="#d9b25f" stroke-width="2"/></g>'
                            '<g id="pointer"><polygon points="200,80 210,200 200,300 190,200" fill="#f5d57f"/></g></svg>',
                            encoding="utf8",
                        )
                        t["testedBrowser"] = False
                        t["answer"] = "Polished SVG with brass gradients and clean margins."
                    return ""

                with patch.object(self.w, "attempt", side_effect=fake_attempt):
                    self.w.run(self.p, turn, 32768)
            finally:
                srv.shutdown()
                thread.join()

        # Verify Blueprint executed at elevated 512 budget (upgraded from 256)
        self.assertEqual(len(bp_requests), 1)
        self.assertIn("/reason/512/", bp_requests[0][0])
        self.assertIn("blueprint", turn)
        self.assertEqual(turn["blueprint"]["domain"], "svg")
        self.assertIn("ARCHITECT BLUEPRINT", attempt_calls[0][0])
        # Verify Polish pass ran with detected clipping/gradient defects & elevated 512 budget
        self.assertEqual(len(attempt_calls), 2)
        self.assertEqual(attempt_calls[1][1], "512")
        self.assertIn("VISUAL & CRAFT POLISH PASS 1", attempt_calls[1][0])
        self.assertIn("gradient", attempt_calls[1][0].lower())
        # Verify Before (Pass 1) and After (Polish 1) captures both recorded
        labels = [s["label"] for s in turn["shots"]]
        self.assertTrue(any("Pass 1" in l for l in labels), labels)
        self.assertTrue(any("Polish 1" in l for l in labels), labels)
        self.assertEqual(turn["state"], "done")
        self.assertEqual(turn["verification"], "Guided · polished & verified")

    def test_steer_during_independent_review_reroutes_to_builder(self):
        (self.root / "main.py").write_text("x = 1\n", encoding="utf8")
        self.p.refresh()
        seen_phases = []

        def scripted(p, t, ctx, *, goal_mode, keep_active):
            is_critic = bool(t["settings"].get("critic"))
            seen_phases.append(("critic" if is_critic else "builder", t["goalCycle"]))
            if is_critic and len([x for x in seen_phases if x[0] == "critic"]) == 1:
                # Simulate user sending steer while read-only reviewer is running
                self.w.request("steer", {"id": p.meta["id"], "text": "Make the colors warmer"})
                t.update(state="stopped", seconds=0.2, tools=1, answer="")
                return
            t.update(state="done", seconds=0.2, tools=2)
            if is_critic:
                t["readEvidence"] = True
                t["answer"] = json.dumps({"C1": "PASS"})
            else:
                if t["goalCycle"] == 2:
                    self.assertIn("Make the colors warmer", t["cyclePrompt"])
                op = p.goal.handle_map_op
                op({"action": "set_plan", "milestones": [{"id": "M1", "title": "Build"}]})
                op({"action": "update_milestone", "id": "M1", "status": "done"})
                op({"action": "verify_criterion", "id": "C1", "evidence": "verified"})
                op({"action": "finish_goal", "summary": "Done"})

        with patch.object(self.w, "run", side_effect=scripted):
            self.w.request(
                "goal_start",
                {
                    "id": self.p.meta["id"],
                    "revision": self.p.meta["revision"],
                    "objective": "Verify main.py",
                    "criteria": ["main exists"],
                    "budget": {
                        "independentReview": True,
                        "maxCycles": 4,
                        "cooldownSeconds": 0,
                    },
                },
            )
            for _ in range(250):
                if self.w.goal_active is None:
                    break
                time.sleep(0.02)

        self.assertEqual(self.p.goal.data["status"], "completed")
        self.assertEqual(
            seen_phases,
            [("builder", 1), ("critic", 1), ("builder", 2), ("builder", 3), ("critic", 3)],
        )

    def test_native_vision_preserves_prompt_cache_across_views_polish_and_followups(self):
        # Enable native_vision on the mock worker
        self.w.server.worker.native_vision = True
        (self.p.draft / "index.html").write_text(
            "<!doctype html><body style='margin:0;background:#eef'><div style='padding:24px'>Cherry Tree</div></body>",
            encoding="utf8",
        )
        self.p.inspect()
        rev = webcheck.render_revision(self.p.draft)

        # 1. webcheck.run sets renderRevision even when sidecar WARP_PI_VISION=0
        with patch.dict(os.environ, WARP_PI_VISION="0"):
            rep = webcheck.run(self.p.draft, "index.html", shot_dir=self.p.shots)
        self.assertEqual(rep.get("renderRevision"), rev)

        # 2. complete_views skips when turn made zero draft updates (e.g. Q&A follow-up)
        opt = options(
            self.p,
            {
                "mode": "build",
                "prompt": "how do i run it?",
                "steps": 24,
                "tokens": 4096,
                "budget": "512",
                "minutes": 5,
                "visionReview": True,
                "repair": True,
            },
        )
        qa_turn = {
            "id": "q" * 16,
            "prompt": "how do i run it?",
            "settings": opt,
            "events": [],
            "shots": [],
            "attempt": 1,
            "tools": 0,
        }
        with patch("webcheck.run") as mock_wc, patch("director.request_visual_critique") as mock_vc:
            fails, notes = self.w.complete_views(self.p, qa_turn, False)
        self.assertEqual((fails, notes), ([], []))
        mock_wc.assert_not_called()
        mock_vc.assert_not_called()

        # 3. complete_views under native vision captures unseen view WITHOUT calling
        # standalone request_visual_critique (which would wipe the hot KV cache),
        # and stages the PNG in _pendingVisualRefs for direct repair inspection.
        edit_turn = {
            "id": "e" * 16,
            "prompt": "refine the cherry tree leaves",
            "settings": opt,
            "events": [],
            "shots": [],
            "attempt": 1,
            "tools": 2,
            "draftUpdates": 1,
        }
        with patch("director.request_visual_critique") as mock_vc:
            fails, notes = self.w.complete_views(self.p, edit_turn, False)
        self.assertEqual(fails, [])
        self.assertEqual(len(notes), 1)
        mock_vc.assert_not_called()
        self.assertEqual(edit_turn["checkedViews"].get("desktop"), rev)
        self.assertEqual(len(edit_turn.get("_pendingVisualRefs") or []), 1)
        self.assertTrue(edit_turn["_pendingVisualRefs"][0].is_file())

        # 4. Second call with checkedViews already matching rev is a complete no-op
        with patch("webcheck.run") as mock_wc, patch("director.request_visual_critique") as mock_vc:
            fails2, notes2 = self.w.complete_views(self.p, edit_turn, False)
        self.assertEqual((fails2, notes2), ([], []))
        mock_wc.assert_not_called()
        mock_vc.assert_not_called()

        # 5. Guided multi-turn follow-up under guidedMode="auto" skips standalone
        # Blueprint and attaches PNGs directly to Polish pass via references (0 KV wipes)
        (self.root / "index.html").write_text(
            "<!doctype html><body style='margin:0;background:#eef'><div style='padding:24px'>Cherry Tree</div></body>",
            encoding="utf8",
        )
        self.p.refresh()
        self.w.active = self.p.meta["id"]
        self.w.run_id = "run_cache_test"
        self.w.cancel = threading.Event()
        prior_turn = {"id": "p" * 16, "settings": {"mode": "build"}, "state": "done"}
        follow_opt = options(
            self.p,
            {
                "mode": "build",
                "prompt": "Create a richer 3D cherry tree canopy with falling petals",
                "steps": 24,
                "tokens": 4096,
                "budget": "512",
                "minutes": 5,
                "repair": True,
                "dynamicTest": True,
                "visionReview": True,
                "guidedMode": "auto",
                "polishPasses": 1,
            },
        )
        follow_turn = {
            "id": "f" * 16,
            "prompt": "Create a richer 3D cherry tree canopy with falling petals",
            "settings": follow_opt,
            "state": "running",
            "events": [],
            "thoughts": [],
            "shots": [],
            "searches": [],
            "answer": "",
            "started": time.time(),
            "seconds": 0,
            "tools": 0,
            "attempt": 1,
        }
        self.p.meta["turns"] = [prior_turn, follow_turn]
        seen_calls = []

        def fake_attempt(p, t, prompt, ctx, *, goal_mode=False, budget_override=None, references=()):
            seen_calls.append({"prompt": prompt, "refs": list(references)})
            t["tools"] += 1
            t["draftUpdates"] = t.get("draftUpdates", 0) + 1
            if len(seen_calls) == 1:
                (p.draft / "index.html").write_text(
                    "<!doctype html><body style='margin:0;background:#eef'><div style='padding:24px'>Cherry Tree v2</div></body>",
                    encoding="utf8",
                )
            t["answer"] = "Updated."
            return ""

        with (
            patch.object(self.w, "attempt", side_effect=fake_attempt),
            patch("director.request_blueprint") as mock_bp,
            patch("director.request_visual_critique") as mock_vc,
        ):
            self.w.run(self.p, follow_turn, 80000)

        self.assertEqual(follow_turn.get("error", ""), "")
        mock_bp.assert_not_called()
        mock_vc.assert_not_called()
        self.assertEqual(len(seen_calls), 2)
        self.assertGreaterEqual(len(seen_calls[1]["refs"]), 1)
        self.assertTrue(seen_calls[1]["refs"][0].is_file())

    def test_goal_steer_persists_as_directive_and_critic_receives_native_vision_shots(self):
        self.w.server.worker.native_vision = True
        (self.root / "index.html").write_text(
            "<!doctype html><body><canvas id='c'></canvas></body>", encoding="utf8"
        )
        self.p.refresh()
        self.p.shots.mkdir(parents=True, exist_ok=True)
        shot_file = self.p.shots / "goal-hero.png"
        shot_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        critic_calls = []

        def scripted(p, t, ctx, *, goal_mode, keep_active, references=()):
            is_critic = bool(t["settings"].get("critic"))
            if is_critic:
                critic_calls.append({"prompt": t["cyclePrompt"], "refs": list(references)})
                t.update(state="done", seconds=0.2, tools=2, readEvidence=True)
                t["answer"] = json.dumps({"C1": "PASS"})
                return
            t.update(state="done", seconds=0.2, tools=2)
            # Simulate mid-cycle live steer during active goal -> must persist as directive!
            if t["goalCycle"] == 1:
                self.w.request("steer", {"id": p.meta["id"], "text": "Use procedural asphalt textures"})
                self.assertTrue(
                    any("procedural asphalt textures" in d["text"] for d in p.goal.data["directives"])
                )
            t["shots"] = [{"file": "goal-hero.png", "label": "hero"}]
            op = p.goal.handle_map_op
            op({"action": "set_plan", "milestones": [{"id": "M1", "title": "Build 3D road"}]})
            op({"action": "update_milestone", "id": "M1", "status": "done"})
            op({"action": "verify_criterion", "id": "C1", "evidence": "verified"})
            op({"action": "finish_goal", "summary": "Done"})

        with patch.object(self.w, "run", side_effect=scripted):
            self.w.request(
                "goal_start",
                {
                    "id": self.p.meta["id"],
                    "revision": self.p.meta["revision"],
                    "objective": "Create a 3D Three.js sports car diorama",
                    "criteria": ["Richly textured 3D scene"],
                    "budget": {
                        "independentReview": True,
                        "maxCycles": 3,
                        "cooldownSeconds": 0,
                    },
                },
            )
            for _ in range(250):
                if self.w.goal_active is None:
                    break
                time.sleep(0.02)

        self.assertEqual(self.p.goal.data["status"], "completed")
        self.assertEqual(len(critic_calls), 1)
        self.assertIn("Adversarial Art-Director Rubric", critic_calls[0]["prompt"])
        self.assertEqual(critic_calls[0]["refs"], [shot_file])


if __name__ == "__main__":
    unittest.main()
