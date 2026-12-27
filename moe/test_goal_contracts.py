"""Goal mutations use disposable state. No server, model or Work history required."""

import tempfile
import unittest
from pathlib import Path

from goals import GoalStore


class GoalContracts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.store = GoalStore(self.home)
        self.store.create(
            dict(
                objective="Check totals",
                budget={},
                criteria=["Totals", "Currency"],
                milestones=[
                    {"id": "M2", "title": "Ship", "dependsOn": ["M1"]},
                    {"id": "M1", "title": "Check"},
                ],
            )
        )

    def op(self, action, **values):
        return self.store.handle_map_op({"action": action, **values})

    def ready(self):
        for mid in ("M1", "M2"):
            self.op("update_milestone", id=mid, status="done")
        self.op(
            "verify_criterion",
            items=[
                {"id": "C1", "evidence": "Matched sample"},
                {"id": "C2", "evidence": "USD"},
            ],
        )

    def finish(self):
        return self.op("finish_goal", summary="Ready")["completed"]

    def test_plan_does_not_repeat_operator_checks(self):
        self.store.create(dict(objective="Layout", criteria=[
            "Verify the composition and usability on desktop and 390px mobile, including multiple angles.",
            "Time controls work."]))
        self.op("set_plan", criteria=[
            "composition/usability verified on desktop and 390px mobile incl. multiple angles",
            "Time controls work",
            "Verify the composition and usability on desktop and 320px mobile including multiple angles"])
        self.assertEqual(len(self.store.data["criteria"]), 3)
        self.store.handle_note_op({"action":"add","summary":"Render tested."})
        self.assertEqual(self.store.data["knowledge"][-1]["topic"],"Render tested.")

    def test_requested_breakpoints_need_fresh_views(self):
        from webcheck import render_revision
        draft = self.home / "draft"
        draft.mkdir()
        entry = draft / "index.html"
        entry.write_text("<body>Example")
        self.store.edit({"objective":"Desktop and mobile", "budget":{"visionReview":True}})
        self.ready()
        def record(width):
            self.store.record_visual(dict(renderRevision=render_revision(draft),
                screenshot=f"{width}.png", entry="index.html",critique="Controls",
                visual={"viewport":[width,800]}))
        record(1280)
        self.assertFalse(self.finish())
        record(390)
        self.assertTrue(self.finish())
        entry.write_text("<body>Revision")
        self.ready()
        record(390)
        self.assertFalse(self.finish())
        record(1280)
        self.assertTrue(self.finish())

    def test_review_verdict_parser(self):
        from workbench import parse_review
        ids = ["C1", "C2"]
        obj = '{"C1":"PASS","C2":"PASS with caveat: missing evidence"}'
        for text in (obj, "Findings here.\n"+obj, "Notes\n```json\n"+obj+"\n```"):
            verdict = parse_review(text, ids)
            self.assertEqual(verdict["C1"], "PASS")
            self.assertEqual(verdict["C2"], "PASS with caveat: missing evidence")
        for text in ("", "PASS", obj+obj, obj+" trailing text", '{"C1":"PASS"}',
                     '{"C1":"fail","C1":"PASS","C2":"PASS"}', '{"C1":true,"C2":"PASS"}'):
            with self.assertRaises(ValueError):
                parse_review(text, ids)

    def test_vision_gate_needs_current_successful_screen(self):
        import webcheck
        draft = self.home / "draft"
        draft.mkdir()
        entry = draft / "index.html"
        entry.write_text("<p>Visible</p>")
        self.store.edit({"budget": {"visionReview": True}})
        self.ready()
        self.assertFalse(self.finish())
        report = dict(renderRevision=webcheck.render_revision(draft),
                      screenshot="shot.png", entry="index.html", critique="Valid")
        self.store.record_visual(dict(report, errors=["load error"]))
        self.assertFalse(self.finish())
        self.store.record_visual(report)
        self.assertTrue(self.store.current_visual())
        entry.write_text("<p>Updated</p>")
        self.ready()
        self.assertFalse(self.finish())
        self.store.record_visual(dict(report, renderRevision=webcheck.render_revision(draft)))
        self.assertTrue(self.finish())

    def test_forward_references_and_rejected_plan_keep_old_map(self):
        self.assertEqual(self.store.next_milestone()["id"], "M1")
        with self.assertRaises(ValueError):
            self.op("update_milestone", id="M2", status="done")
        for dep in ["M2", "missing", "M1"]:
            with self.assertRaises(ValueError):
                self.op(
                    "set_plan",
                    milestones=[{"id": "M1", "title": "Broken", "dependsOn": [dep]}],
                )
        self.store.edit({"title": "Saved later"})
        self.assertEqual(GoalStore(self.home).next_milestone()["title"], "Check")

    def test_batch_rolls_back_before_unrelated_save(self):
        for bad in [
            {"id": "missing", "evidence": "ok"},
            {"id": "C2", "evidence": ""},
            None,
        ]:
            with self.assertRaises(ValueError):
                self.op("verify_criterion", items=[{"id": "C1", "evidence": "ok"}, bad])
        self.store.edit({"title": "Saved later"})
        self.assertFalse(
            any(c["verified"] for c in GoalStore(self.home).data["criteria"])
        )

    def test_changed_draft_invalidates_even_completed_goal(self):
        draft = self.home / "draft"
        draft.mkdir()
        f = draft / "prices.py"
        f.write_bytes(b"price = 5")
        self.ready()
        self.assertTrue(self.finish())
        f.write_bytes(b"price = 6")
        self.store = GoalStore(self.home)
        self.assertFalse(self.finish())
        self.assertEqual(self.store.data["status"], "paused")
        self.assertFalse(any(c["verified"] for c in self.store.data["criteria"]))
        self.ready()
        self.store.edit({"objective": "Include VAT"})
        self.assertFalse(self.finish())

    def test_deliver_at_least_once_and_do_not_ack_new_directives(self):
        self.store.edit({"directive": "Use cents"})
        delivered = {d["id"] for d in self.store.data["directives"]}
        self.assertIn("Use cents", self.store.build_cycle_prompt(1, [], [], True))
        self.store = GoalStore(self.home)
        self.assertIn("Use cents", self.store.build_cycle_prompt(2, [], [], True))
        self.store.edit({"directive": "Add tax"})
        self.ready()
        self.store.acknowledge(delivered)
        self.assertFalse(self.finish())
        self.assertIn("Add tax", self.store.build_cycle_prompt(3, [], [], False))
        self.store.acknowledge({d["id"] for d in self.store.data["directives"]})
        self.assertTrue(self.finish())

    def test_set_plan_blocks_bulk_done_for_new_or_pending_milestones(self):
        # Adding a new milestone with status="done" must never land as "done"
        self.op(
            "set_plan",
            milestones=[{"id": "M3", "title": "Skip ahead", "status": "done"}],
        )
        m3 = next(m for m in self.store.data["milestones"] if m["id"] == "M3")
        self.assertNotEqual(m3["status"], "done")
        # Replacing pending M1 with status="done" must also downgrade (never bulk-done)
        self.op(
            "set_plan",
            replace=True,
            milestones=[{"id": "M1", "title": "Check", "status": "done"}],
        )
        self.assertNotEqual(self.store.data["milestones"][0]["status"], "done")
        # Once M1 is genuinely marked done via update_milestone, preserving its done status in set_plan works
        self.op("update_milestone", id="M1", status="done")
        res = self.op(
            "set_plan",
            replace=True,
            milestones=[
                {"id": "M1", "title": "Check", "status": "done"},
                {"id": "M2", "title": "Ship", "dependsOn": ["M1"], "status": "in_progress"},
            ],
        )
        self.assertTrue(res["ok"])
        self.assertEqual(self.store.data["milestones"][0]["status"], "done")

    def test_native_vision_records_visual_gate_without_sidecar_critique(self):
        import webcheck

        draft = self.home / "draft"
        draft.mkdir()
        (draft / "index.html").write_text("<canvas id='c'></canvas>", encoding="utf8")
        self.store.edit({"budget": {"visionReview": True}})
        self.ready()
        rev = webcheck.render_revision(draft)
        report = {
            "renderRevision": rev,
            "screenshot": "final.png",
            "entry": "index.html",
            "label": "final",
            "visual": {"viewport": [1280, 800]},
            "captures": [{"label": "hero", "file": "hero.png", "pixels": {"diffPct": 12.5}}],
        }
        # Legacy sidecar mode (native_vision=False) rejects missing critique
        self.store.record_visual(report, native_vision=False)
        self.assertFalse(self.store.current_visual())
        # Native Vision mode persists capture and passes the gate
        self.store.record_visual(report, native_vision=True)
        self.assertTrue(self.store.current_visual())
        views = self.store.review_views()
        self.assertEqual(len(views), 1)
        self.assertEqual(views[0]["file"], "final.png")
        self.assertEqual(views[0]["captures"][0]["file"], "hero.png")
        self.assertTrue(self.finish())

    def test_visual_domain_cycle_prompt_includes_craft_guidance_and_rubric(self):
        self.store.create(
            dict(
                objective="Create a richly textured 3D Three.js open-world coastal car racing game",
                criteria=["Procedural PBR road and sculpted sports car"],
                budget={},
            )
        )
        prompt = self.store.build_cycle_prompt(1, ["index.html"], [], False)
        self.assertIn("CanvasTexture", prompt)
        self.assertIn("Adversarial Art-Director Rubric", prompt)
        self.assertIn("1-10", prompt)


if __name__ == "__main__":
    unittest.main()
