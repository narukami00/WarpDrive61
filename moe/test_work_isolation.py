"""Temporary repositories and scripted Pi sessions only. No real model required."""

import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from workbench import Workbench, command


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "project"
        self.root.mkdir()
        (self.root / "main.py").write_bytes(b"x = 1\n")
        self.w = Workbench(
            SimpleNamespace(
                worker=SimpleNamespace(status="ready", ctx=32768),
                runtime=SimpleNamespace(transition=False),
            ),
            self.root.parent / "private",
        )
        self.p = self.w.add(self.root)

    def request(self, action, **extra):
        return self.w.request(
            action,
            dict(id=self.p.meta["id"], revision=self.p.meta["revision"], **extra),
        )

    def test_isolated_git(self):
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(self.root), "-c", "core.hooksPath=NUL", *args],
                env={
                    k: v
                    for k, v in os.environ.items()
                    if not k.upper().startswith("GIT_")
                },
            )

        with self.assertRaises(ValueError):
            self.request("worktree")
        git("init", "-q")
        git("add", "main.py")
        git(
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        )
        original = git("rev-parse", "HEAD").decode().strip()
        (self.root / "other.txt").write_text("untracked")
        with self.assertRaisesRegex(ValueError, "pending changes"):
            self.request("worktree")
        (self.root / "other.txt").unlink()
        result = self.request("worktree")
        branch = self.w.projects[result["project"]["id"]]
        self.assertNotEqual(branch.root, self.root)
        self.assertEqual(branch.meta["worktree"]["base"], original)
        self.assertTrue(branch.meta["worktree"]["branch"].startswith("warp/review-"))
        (branch.draft / "main.py").write_bytes(b"x = 42\n")
        self.assertEqual(branch.inspect(), [])
        branch.apply()
        self.assertEqual((branch.root / "main.py").read_bytes(), b"x = 42\n")
        self.assertEqual((self.root / "main.py").read_bytes(), b"x = 1\n")
        self.assertEqual(git("status", "--porcelain"), b"")

    def test_publication_lookup(self):
        from research_tools import research_search

        item = {
            "type": "journal-article",
            "DOI": "10.1000/abc_1",
            "author": [{"family": "Smith", "given": "J"}],
            "title": ["A &amp; <i>B</i>"],
            "issued": {"date-parts": [[2024]]},
            "container-title": ["Fixture"],
        }
        with patch(
            "research_tools._http_get", return_value=json.dumps({"message": item})
        ) as fetch:
            doc = research_search("https://doi.org/10.1000/abc_1", "crossref")
            fetch.assert_called_once_with(
                "https://api.crossref.org/works/10.1000/abc_1"
            )
            self.assertTrue(doc["ok"])
            citation = doc["results"][0]["bibtex"]
            self.assertIn("@article", citation)
            self.assertIn("Smith, J", citation)
            self.assertIn("2024", citation)
            self.assertNotIn("<i>", citation)
            self.assertNotIn("&amp;", citation)
        with patch(
            "research_tools._http_get",
            return_value=json.dumps({"message": {"items": [item, item]}}),
        ) as fetch:
            query = research_search("two words", "crossref")
            self.assertIn("query.bibliographic=two+words", fetch.call_args.args[0])
            self.assertEqual(query["results"], doc["results"])

    def test_bad_review_stops_without_spending_another_cycle(self):
        seen = []
        def fake(p, t, ctx, **kw):
            t.update(state="done", seconds=1, tools=1)
            seen.append(t["goalCycle"])
            if t["settings"].get("critic"):
                t.update(answer="No parseable result", readEvidence=True)
                return
            op = p.goal.handle_map_op
            op({"action":"set_plan","milestones":[{"id":"M1","title":"Check"}]})
            op({"action":"update_milestone","id":"M1","status":"done"})
            op({"action":"verify_criterion","id":"C1","evidence":"File read"})
            op({"action":"finish_goal","summary":"Done"})
        with patch.object(self.w,"run",side_effect=fake):
            self.request("goal_start",objective="Read",criteria=["Read"],
                         budget={"independentReview":True,"maxCycles":3,"cooldownSeconds":0})
            for _ in range(150):
                if self.w.goal_active is None:
                    break
                time.sleep(.02)
        self.assertEqual(self.p.goal.data["status"],"blocked")
        self.assertEqual(seen,[1,1])

    def test_review_gate(self):
        sessions = []

        def scripted(p, t, ctx, *, goal_mode, keep_active):
            t.update(state="done", seconds=1, tools=2)
            if t["settings"].get("critic"):
                with patch("workbench.pi_install", return_value=("node", "pi", None)):
                    args, env = command(
                        p, t["settings"], "audit", 8787, ctx, 8, goal_mode=goal_mode
                    )
                sessions.append(
                    (
                        args[args.index("--session-id") + 1],
                        p.meta["session"],
                        args[args.index("--tools") + 1],
                        env["WARP_PI_GOAL"],
                    )
                )
                t["readEvidence"] = len(sessions) != 1
                t["answer"] = "Reviewed.\\n" + json.dumps(
                    {"C1": "fix evidence" if len(sessions) == 2 else "PASS"}
                )
            else:
                if len(sessions)==2:
                    self.assertIn("fix evidence",t["cyclePrompt"])
                    self.assertFalse(p.goal.data["criteria"][0]["verified"])
                m = p.goal.handle_map_op
                m({"action": "set_plan", "milestones": [{"id": "M1", "title": "one"}]})
                m({"action": "update_milestone", "id": "M1", "status": "done"})
                m({"action": "verify_criterion", "id": "C1", "evidence": "main.py"})
                res = m(
                    {"action": "finish_goal", "summary": "complete", "reviewed": True}
                )
                t["answer"] = str(res["completed"])

        with patch.object(self.w, "run", side_effect=scripted):
            self.request(
                "goal_start",
                objective="Verify main.py",
                criteria=["x exists"],
                budget={
                    "independentReview": True,
                    "autoApplyMilestone": True,
                    "maxCycles": 4,
                    "cooldownSeconds": 0,
                },
            )
            for _ in range(250):
                if self.w.goal_active is None:
                    break
                time.sleep(0.02)
        self.assertIsNone(self.w.goal_active)
        g = self.p.goal.data
        self.assertEqual(g["status"], "completed", g.get("reviewFeedback"))
        self.assertFalse(g["budget"]["autoApplyMilestone"])
        self.assertEqual(len(sessions), 3)
        self.assertEqual(len({s[0] for s in sessions}), 3)
        for critic, builder, tools, goal in sessions:
            self.assertNotEqual(critic, builder)
            self.assertEqual(tools, "read,grep,find,ls,read_document")
            self.assertEqual(goal, "0")
        turns = self.p.meta["turns"]
        self.assertTrue(all(t["answer"] == "False" for t in turns[::2]))
        self.assertIn("file read", turns[2]["cyclePrompt"])
        self.assertIn("fix evidence", turns[4]["cyclePrompt"])


if __name__ == "__main__":
    unittest.main()
