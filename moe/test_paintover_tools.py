"""Unit & integration tests for WarpDrive61 `rra-paintover` harness integration."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import director
import paintover_tools
import skills_engine


class TestPaintoverIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wd_paint_")).resolve()
        self.draft = self.tmp / "draft"
        self.shots = self.tmp / "shots"
        self.draft.mkdir(parents=True, exist_ok=True)
        self.shots.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_skill_discovery_finds_codex_rra_paintover_and_assets(self) -> None:
        skills = skills_engine.list_skills(include_external=True)
        slugs = {s["slug"] for s in skills}
        if not (Path.home() / ".codex" / "skills" / "rra-paintover" / "SKILL.md").is_file():
            self.skipTest("rra-paintover not installed in ~/.codex/skills")
        self.assertIn("rra-paintover", slugs)
        # Verify reading sibling references and assets works safely
        ref = skills_engine.read_skill_asset("rra-paintover", "references/workbench.md", include_external=True)
        self.assertIn("paint.cjs", ref["content"])
        asset = skills_engine.read_skill_asset("rra-paintover", "assets/job.json", include_external=True)
        self.assertIn("protect.svg", asset["content"])
        # Auto-match triggers on paintover prompts
        matched = skills_engine.auto_match_skills(
            "Do a local paintover on this 2D sprite sleeve",
            ["hero.png"],
            skills,
        )
        self.assertIn("rra-paintover", matched)

    def test_director_classifies_paintover_and_rubric(self) -> None:
        self.assertEqual(
            director.classify_task("Paintover a leather bracer onto the courier forearm"),
            "paintover",
        )
        self.assertIn("Registration & Scope Discipline", director.visual_craft_rubric("paintover"))
        self.assertIn("paintover(action='render')", director.build_polish_prompt("Fix cuff", "", "paintover", []))

    def test_paintover_inspect_palette_render_compare_and_cli(self) -> None:
        try:
            script = paintover_tools.find_paint_script()
        except FileNotFoundError:
            self.skipTest("rra-paintover/scripts/paint.cjs not found")
        demo_dir = script.parent.parent / "assets"
        for fn in ("arm.svg", "job.json", "protect.svg", "remove.svg", "cuff.svg"):
            shutil.copy2(demo_dir / fn, self.draft / fn)

        # 1. Full-canvas inspect (rect omitted)
        r_full = paintover_tools.run_paintover(
            self.draft,
            {"action": "inspect", "input": "arm.svg"},
            shot_dir=self.shots,
        )
        self.assertTrue(r_full["ok"])
        self.assertTrue(r_full["full_canvas"])
        self.assertEqual(r_full["report"]["canvas"], [208, 164])
        self.assertEqual(len(r_full["shots"]), 1)
        self.assertRegex(r_full["shots"][0]["file"], r"^shot-\d+-[a-f0-9]{6}\.png$")

        # 2. Zoomed inspect with samples
        r_roi = paintover_tools.run_paintover(
            self.draft,
            {"action": "inspect", "input": "arm.svg", "rect": [36, 48, 116, 100], "samples": [[54, 80], [106, 88]]},
            shot_dir=self.shots,
        )
        self.assertTrue(r_roi["ok"])
        self.assertEqual(r_roi["report"]["samples"][0]["medianRGB"], "#f5b38a")
        self.assertEqual(r_roi["report"]["samples"][1]["medianRGB"], "#392b59")

        # 3. Render job.json -> compare.png, result.png, changes.png shots
        r_ren = paintover_tools.run_paintover(
            self.draft,
            {"action": "render", "input": "arm.svg", "job": "job.json"},
            shot_dir=self.shots,
        )
        self.assertTrue(r_ren["ok"])
        self.assertEqual(r_ren["report"]["border"], 0)
        self.assertGreater(r_ren["report"]["changes"], 1000)
        self.assertEqual([s["kind"] for s in r_ren["shots"]], ["compare", "result", "changes"])
        self.assertTrue((self.draft / r_ren["result_path"]).is_file())

        # 4. Fast palette sampling on rendered PNG
        r_pal = paintover_tools.run_paintover(
            self.draft,
            {"action": "palette", "input": r_ren["result_path"], "samples": [[54, 80]]},
        )
        self.assertTrue(r_pal["ok"])
        self.assertEqual(r_pal["samples"][0]["medianRGB"], "#f5b38a")

        # 5. Compare before vs after
        r_cmp = paintover_tools.run_paintover(
            self.draft,
            {"action": "compare", "before": "arm.svg", "after": r_ren["result_path"], "rect": [36, 48, 116, 100]},
            shot_dir=self.shots,
        )
        self.assertTrue(r_cmp["ok"])
        self.assertEqual(r_cmp["report"]["outsideRect"], 0)

        # 6. CLI invocation + traversal rejection
        proc = subprocess.run(
            [sys.executable, "-P", str(HERE / "paintover_tools.py"), "--run"],
            cwd=str(self.draft),
            input=json.dumps({"action": "palette", "input": "../escape.png", "samples": [[0, 0]]}),
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(json.loads(proc.stdout)["ok"])


if __name__ == "__main__":
    unittest.main()
