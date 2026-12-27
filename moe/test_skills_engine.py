"""Unit tests for WarpDrive61 skills_engine and templates_engine."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import skills_engine
import templates_engine


def _write_skill(root: Path, slug: str, content: str, extra: dict[str, str | bytes] | None = None) -> Path:
    sdir = root / slug
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "SKILL.md").write_text(content, encoding="utf-8")
    for rel, data in (extra or {}).items():
        p = sdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            p.write_bytes(data)
        else:
            p.write_text(data, encoding="utf-8")
    return sdir


class TestFrontmatterParser(unittest.TestCase):
    def test_single_line_and_quoted(self) -> None:
        raw = (
            "\ufeff---\n"
            'name: "My Skill"\n'
            "description: 'A single-quoted ''desc'''\n"
            "enabled: true\n"
            "disabled: false\n"
            "empty_key:\n"
            "---\n\n"
            "# Hello\nBody text.\n"
        )
        meta, body = skills_engine.parse_frontmatter(raw)
        self.assertEqual(meta["name"], "My Skill")
        self.assertEqual(meta["description"], "A single-quoted 'desc'")
        self.assertIs(meta["enabled"], True)
        self.assertIs(meta["disabled"], False)
        self.assertEqual(meta["empty_key"], "")
        self.assertEqual(body, "# Hello\nBody text.\n")

    def test_folded_and_literal_multiline(self) -> None:
        raw = (
            "---\n"
            "name: multi-test\n"
            "description: >-\n"
            "  First line of a folded\n"
            "  description that wraps\n"
            "  across three lines.\n"
            "notes: |\n"
            "  Line one\n"
            "  Line two\n"
            "---\n"
            "Body\n"
        )
        meta, body = skills_engine.parse_frontmatter(raw)
        self.assertEqual(
            meta["description"],
            "First line of a folded description that wraps across three lines.",
        )
        self.assertEqual(meta["notes"], "Line one\nLine two\n")
        self.assertEqual(body, "Body\n")

    def test_inline_and_block_lists(self) -> None:
        raw = (
            "---\n"
            "name: list-test\n"
            "tags: [alpha, \"beta, gamma\", 'delta']\n"
            "triggers:\n"
            "  - \"slide deck\"\n"
            "  - powerpoint\n"
            "  # comment inside list\n"
            "  - pptx\n"
            "---\n"
            "OK\n"
        )
        meta, _ = skills_engine.parse_frontmatter(raw)
        self.assertEqual(meta["tags"], ["alpha", "beta, gamma", "delta"])
        self.assertEqual(meta["triggers"], ["slide deck", "powerpoint", "pptx"])

    def test_missing_frontmatter(self) -> None:
        meta, body = skills_engine.parse_frontmatter("# Just Markdown\nHello")
        self.assertEqual(meta, {})
        self.assertIn("# Just Markdown", body)


class TestDiscoveryAndPriority(unittest.TestCase):
    def test_all_seven_builtins_present(self) -> None:
        expected = {"slides", "latex", "docx", "review-doc", "cite", "plot", "diagram"}
        builtins = skills_engine.list_skills(include_external=False, custom_root=Path(tempfile.gettempdir()) / "nonexistent_wd61_skills_xyz")
        found = {s["slug"] for s in builtins if s["source"] == "builtin"}
        self.assertTrue(expected.issubset(found), f"Missing builtins: {expected - found}")
        for s in builtins:
            self.assertTrue(s["name"])
            self.assertTrue(s["description"])
            self.assertFalse(s["editable"])

    def test_priority_override_project_over_custom_over_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            custom_root = base / "custom_skills"
            project_draft = base / "proj"

            _write_skill(
                custom_root,
                "slides",
                "---\nname: Custom Slides\ndescription: Custom override\n---\nCustom body\n",
            )
            skills_after_custom = {
                s["slug"]: s
                for s in skills_engine.list_skills(
                    project_draft=project_draft,
                    custom_root=custom_root,
                    include_external=False,
                )
            }
            self.assertEqual(skills_after_custom["slides"]["source"], "custom")
            self.assertTrue(skills_after_custom["slides"]["editable"])
            self.assertEqual(skills_after_custom["slides"]["name"], "Custom Slides")

            _write_skill(
                project_draft / ".agents" / "skills",
                "slides",
                "---\nname: Project Slides\ndescription: Project override\n---\nProject body\n",
            )
            skills_after_proj = {
                s["slug"]: s
                for s in skills_engine.list_skills(
                    project_draft=project_draft,
                    custom_root=custom_root,
                    include_external=False,
                )
            }
            self.assertEqual(skills_after_proj["slides"]["source"], "project")
            self.assertFalse(skills_after_proj["slides"]["editable"])
            self.assertEqual(skills_after_proj["slides"]["name"], "Project Slides")

    def test_real_external_skills_discovery(self) -> None:
        ext_dir = Path.home() / ".gemini" / "config" / "skills"
        rrra_md = ext_dir / "rrra-slides" / "SKILL.md"
        lab_md = ext_dir / "cs-lab-report-writer" / "SKILL.md"
        if not rrra_md.is_file() and not lab_md.is_file():
            self.skipTest("No external target skills present on disk")

        with tempfile.TemporaryDirectory() as td:
            if rrra_md.is_file():
                s = skills_engine.get_skill("rrra-slides", custom_root=td, include_external=True)
                self.assertIsNotNone(s)
                assert s is not None
                self.assertEqual(s["source"], "external")
                self.assertTrue(s["description"].startswith("Build, iterate, animate"))
                self.assertTrue(s["hasScripts"])
                self.assertTrue(s["hasReferences"])
                self.assertTrue(any(sc["rel"].endswith("add_animations.py") for sc in s["scripts"]))
                self.assertTrue(any(rf["rel"].endswith("patterns.md") for rf in s["references"]))

                inj = skills_engine.build_skill_injection(["rrra-slides"], custom_root=td, max_chars=5000)
                self.assertIn("add_animations.py", inj)
                self.assertIn("patterns.md", inj)

            if lab_md.is_file():
                s2 = skills_engine.get_skill("cs-lab-report-writer", custom_root=td, include_external=True)
                self.assertIsNotNone(s2)
                assert s2 is not None
                self.assertEqual(s2["source"], "external")
                self.assertIn("CS Lab Report Writer", s2["body"])


class TestMatchingAndInjection(unittest.TestCase):
    def setUp(self) -> None:
        self.available = [
            {"slug": "slides", "name": "slides", "tags": ["slides", "pptx"], "domains": ["slides"]},
            {"slug": "rrra-slides", "name": "rrra-slides", "tags": ["slides"], "domains": ["slides"]},
            {"slug": "latex", "name": "latex", "tags": ["latex", "tex"], "domains": ["latex"]},
            {"slug": "docx", "name": "docx", "tags": ["docx"], "domains": ["docx"]},
            {"slug": "review-doc", "name": "review-doc", "tags": ["redline"], "domains": ["review-doc"]},
            {"slug": "cite", "name": "cite", "tags": ["bibtex"], "domains": ["cite"]},
            {"slug": "plot", "name": "plot", "tags": ["matplotlib", "xlsx"], "domains": ["plot"]},
            {"slug": "diagram", "name": "diagram", "tags": ["tikz", "drawio"], "domains": ["diagram"]},
        ]

    def test_extract_explicit_skills_ignores_paths_and_urls(self) -> None:
        prompt = "/slides Build a deck referencing https://example.com/slides and /usr/bin/latex with /cite"
        matched, cleaned = skills_engine.extract_explicit_skills(prompt, self.available)
        self.assertEqual(matched, ["slides", "cite"])
        self.assertEqual(
            cleaned,
            "Build a deck referencing https://example.com/slides and /usr/bin/latex with",
        )

    def test_auto_match_and_conflict_avoidance(self) -> None:
        # File extension + keyword match
        m1 = skills_engine.auto_match_skills("Fix undefined citations in my paper", ["main.tex"], self.available)
        self.assertIn("latex", m1)
        self.assertIn("cite", m1)
        self.assertLessEqual(len(m1), 2)

        # Explicit /rrra-slides should prevent generic `slides` auto-match AND pinned `slides`
        m2 = skills_engine.auto_match_skills(
            "Make a PowerPoint presentation deck",
            ["talk.pptx"],
            self.available,
            pinned_slugs=["slides"],
            explicit_slugs=["rrra-slides"],
        )
        self.assertNotIn("slides", m2)

        # Pinned skills take priority
        m3 = skills_engine.auto_match_skills(
            "Make a chart and a diagram",
            [],
            self.available,
            pinned_slugs=["latex"],
        )
        self.assertEqual(m3[0], "latex")
        self.assertEqual(len(m3), 2)

    def test_build_skill_injection_respects_max_chars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom_root = Path(td)
            long_body = "Step instruction.\n" * 400
            _write_skill(
                custom_root,
                "alpha-skill",
                f"---\nname: Alpha\ndescription: Desc\n---\n{long_body}",
                extra={
                    "scripts/run.py": "print('hi')\n",
                    "references/guide.md": "# Guide\n",
                },
            )
            block = skills_engine.build_skill_injection(
                ["alpha-skill"],
                custom_root=custom_root,
                style_ref="IEEE clean serif",
                max_chars=1200,
                include_external=False,
            )
            self.assertLessEqual(len(block), 1200)
            self.assertIn("IEEE clean serif", block)
            self.assertIn("scripts/run.py", block)
            self.assertIn("references/guide.md", block)


class TestSafeAssetReadAndCRUD(unittest.TestCase):
    def test_read_asset_and_block_traversal_and_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom_root = Path(td)
            _write_skill(
                custom_root,
                "safe-skill",
                "---\nname: Safe\ndescription: Safe skill\n---\nHello SKILL\n",
                extra={
                    "references/notes.md": "# Notes\nDetails here.\n",
                    "scripts/tool.py": "print(1)\n",
                    "references/img.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR",
                    "references/raw.txt": b"abc\x00def",
                    "secret.txt": "should not be readable",
                    "other/file.txt": "disallowed dir",
                },
            )
            ok_md = skills_engine.read_skill_asset("safe-skill", "SKILL.md", custom_root=custom_root, include_external=False)
            self.assertIn("Hello SKILL", ok_md["content"])

            ok_ref = skills_engine.read_skill_asset("safe-skill", "references/notes.md", custom_root=custom_root, include_external=False)
            self.assertIn("Details here.", ok_ref["content"])

            for bad in (
                "../safe-skill/SKILL.md",
                "references/../../secret.txt",
                "/etc/passwd",
                "C:\\Windows\\System32\\drivers\\etc\\hosts",
                "secret.txt",
                "other/file.txt",
                "references/img.png",
                "references/raw.txt",
            ):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad!r}"):
                    skills_engine.read_skill_asset("safe-skill", bad, custom_root=custom_root, include_external=False)

    def test_custom_skill_crud_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            custom_root = Path(td)
            saved = skills_engine.save_custom_skill(
                "my-custom",
                "My Custom",
                "First version",
                "# Body v1",
                custom_root=custom_root,
                tags=["custom", "test"],
            )
            self.assertEqual(saved["slug"], "my-custom")
            self.assertEqual(saved["source"], "custom")
            self.assertTrue(saved["editable"])
            self.assertEqual(saved["tags"], ["custom", "test"])

            updated = skills_engine.save_custom_skill(
                "my-custom",
                "My Custom v2",
                "Second version",
                "# Body v2",
                custom_root=custom_root,
            )
            self.assertEqual(updated["name"], "My Custom v2")
            self.assertIn("Body v2", updated["body"])

            self.assertTrue(skills_engine.delete_custom_skill("my-custom", custom_root=custom_root))
            self.assertFalse(skills_engine.delete_custom_skill("my-custom", custom_root=custom_root))

            for bad_slug in ("../oops", "BAD SLUG", "-leading", "a" * 60, ""):
                with self.assertRaises(ValueError):
                    skills_engine.save_custom_skill(bad_slug, "X", "Y", "Z", custom_root=custom_root)

    def test_cli_read_mode(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-P", str(HERE / "skills_engine.py"), "--read"],
            input=json.dumps({"slug": "latex", "asset": "SKILL.md", "max_chars": 2000}),
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["slug"], "latex")
        self.assertIn("LaTeX", data["content"])


class TestTemplatesEngine(unittest.TestCase):
    def test_list_and_scaffold_all_four_templates(self) -> None:
        tpls = templates_engine.list_templates()
        ids = {t["id"] for t in tpls}
        self.assertEqual(ids, {"ieee-paper", "animated-deck", "lab-report", "data-analysis"})

        with tempfile.TemporaryDirectory() as td:
            for tid in sorted(ids):
                out_dir = Path(td) / tid
                res = templates_engine.scaffold_template(tid, out_dir)
                self.assertEqual(res["template_id"], tid)
                self.assertTrue(res["title"])
                self.assertTrue(res["defaultSkills"])
                self.assertIn("WARP.md", res["files"])
                for rel in res["files"]:
                    fpath = out_dir / rel
                    self.assertTrue(fpath.is_file(), f"Missing scaffolded file: {fpath}")
                    if fpath.suffix == ".py":
                        src = fpath.read_text(encoding="utf-8")
                        compile(src, str(fpath), "exec")

    def test_unknown_template_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                templates_engine.scaffold_template("does-not-exist", td)


if __name__ == "__main__":
    unittest.main()
