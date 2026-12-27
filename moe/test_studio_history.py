import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import studio_history
from studio_history import History
from test_studio import expect, open_view, studio, tool
from workbench import Workbench


class VersionTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name).resolve() / "files"
        root.mkdir()
        for name in ["one.txt", "two.txt"]:
            (root / name).write_text("First")
        self.p = Workbench(SimpleNamespace(), root.parent / "work").add(root)
        self.h = History(self.p)

    def test_history_isolation(self):
        first = self.h.ensure()
        self.assertEqual(len(self.h.entries), 1)
        for name in ["one.txt", "two.txt", "new.txt"]:
            (self.p.draft / name).write_text("Second")
        second = self.h.ensure()
        self.h.restore(first["id"], ["one.txt", "new.txt"], second["id"])
        self.assertEqual((self.p.draft / "one.txt").read_text(), "First")
        self.assertEqual((self.p.draft / "two.txt").read_text(), "Second")
        self.assertFalse((self.p.draft / "new.txt").exists())
        self.assertEqual((self.p.root / "two.txt").read_text(), "First")
        self.assertEqual(len(History(self.p).entries), 3)
        with self.assertRaisesRegex(ValueError, "draft changed"):
            self.h.restore(first["id"], ["two.txt"], second["id"])
        with self.assertRaises(ValueError):
            self.h.restore(first["id"], ["../private"], self.h.entries[-1]["id"])

    def test_rollback(self):
        first = self.h.ensure()
        (self.p.draft / "one.txt").write_text("Second")
        latest = self.h.ensure()
        with patch.object(self.p, "inspect", side_effect=ValueError("injected")):
            with self.assertRaisesRegex(ValueError, "injected"):
                self.h.restore(first["id"], ["one.txt"], latest["id"])
        self.assertEqual((self.p.draft / "one.txt").read_text(), "Second")

    def test_bounded(self):
        for n in range(22):
            (self.p.draft / "one.txt").write_text(str(n))
            self.h.ensure()
        self.assertEqual(len(self.h.entries), studio_history.MAX_VERSIONS)
        self.assertEqual(len(list(self.h.blobs.iterdir())), studio_history.MAX_VERSIONS + 1)

    def test_visual_comparison(self):
        with studio() as (p, s, project):
            f = open_view(p)
            f.locator("body[data-loaded]").wait_for()
            tool(p, "history")
            p.fill('[aria-label="Version label"]', "Dark theme")
            p.click("#saveVersion")
            expect(p.locator("#versionAfter option")).to_have_count(2)
            p.keyboard.press("Escape")
            css = (
                (project.draft / "site.css")
                .read_text()
                .replace("#ffedd4", "#332054")
                .replace("#19282f", "#faf1df")
                .replace("#ffcd79", "#f5acbf")
                .replace("#e46b59", "#9259bc")
            )
            (project.draft / "site.css").write_text(css)
            project.inspect()
            project.save()
            p.reload()
            f = open_view(p)
            f.locator("body[data-loaded]").wait_for()
            tool(p, "history")
            expect(p.locator("#versionAfter option")).to_have_count(3)
            p.click("#renderVersions")
            p.wait_for_selector("#versionSlider", timeout=50000)
            p.click("#pixelChanges")
            expect(p.locator(".ws-pair .ws-hint")).to_contain_text("% changed")
            p.click("#pixelChanges")
            p.screenshot(path="target/studio-history.png")
            p.click(".ws-history summary")
            p.locator(".ws-paths label", has_text="site.css").click()
            p.once("dialog", lambda d: d.accept())
            p.click("#restoreVersion")
            p.wait_for_selector("#studio", state="hidden")
            self.assertEqual(
                (project.draft / "site.css").read_bytes(), (project.root / "site.css").read_bytes()
            )


if __name__ == "__main__":
    unittest.main()
