"""Integration checks with disposable profiles and tiny offline scenes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import webcheck

class Capture(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name).resolve() / "draft"
        self.root.mkdir()
        self.shots = self.root.parent / "shots"
        self.events = []

    def check(self, html, **options):
        (self.root / "index.html").write_text(html, encoding="utf8")
        def record(view):
            self.assertTrue((self.shots / view["file"]).read_bytes().startswith(b"\x89PNG"))
            self.events.append(view["file"])
        return webcheck.run(self.root, shot_dir=self.shots, progress=record, **options)

    def test_quick(self):
        report = self.check("<button onclick='this.innerText=123'>go</button>",
            mode="quick", auto_views=True, actions=[{"type":"click","selector":"button"}],
            vision_env={}, freeze=True)
        self.assertFalse(report["errors"], report)
        self.assertIn("123", report["visual"]["textSample"])
        self.assertEqual(self.events, [report["screenshot"]])
        self.assertNotIn("criticWarning", report)

    def test_standard(self):
        report = self.check("<p>hello</p>", mode="standard")
        self.assertFalse(report["errors"], report)
        self.assertEqual(report["mobileVisual"]["viewport"], [390,844])
        self.assertEqual(report["visual"]["viewport"], [1280,800])
        self.assertEqual(len(self.events), 2)

    def test_deep(self):
        report = self.check("""<p>camera</p><script>window.__inspect={
            views:()=>['blue','red','red'], setView:c=>document.body.style.background=c
        }</script>""", mode="deep", auto_views=True, freeze=True)
        self.assertFalse(report["errors"], report)
        self.assertIn("view:red", [c["label"] for c in report["captures"]])
        self.assertTrue(any("identical" in w for w in report["warnings"]))
        self.assertEqual(len(set(self.events)),len(self.events))

    def test_hung_camera(self):
        with patch.object(webcheck, "_deadline", return_value=32):
            report = self.check("""<p>Ready</p><script>window.__inspect={
                views:()=>['stuck'], setView:()=>new Promise(()=>{})
            }</script>""", mode="deep", auto_views=True)
        self.assertTrue(report["partial"],report)
        self.assertIn("camera stuck", report["errors"][0])
        self.assertEqual([c["file"] for c in report["captures"]],self.events)
        self.assertEqual(len(self.events),1)
        self.assertEqual(report["fallback"], self.events[0])
        self.assertNotIn("renderRevision",report)
        self.assertIn("FAILED",webcheck.format_report(report))

    def test_hold_key_and_baseline_diff(self):
        html = """<!doctype html><body><div id="out">0</div><script>
        let down = 0, held = 0;
        window.addEventListener('keydown', e => { if (e.key === 'ArrowUp' && !down) down = performance.now(); });
        window.addEventListener('keyup', e => {
            if (e.key === 'ArrowUp' && down) {
                held = Math.round(performance.now() - down);
                down = 0;
                document.getElementById('out').innerText = 'held:' + held;
                document.body.style.background = '#1d4ed8';
            }
        });
        </script></body>"""
        base = self.check(html, mode="quick")
        self.assertFalse(base["errors"], base)
        after = self.check(
            html,
            mode="deep",
            auto_views=False,
            baseline=base["screenshot"],
            actions=[{"type": "hold", "key": "ArrowUp", "ms": 220}],
        )
        self.assertFalse(after["errors"], after)
        self.assertIn("held:", after["visual"]["textSample"])
        self.assertGreater(after["visual"].get("baselineDiffPct", 0), 10.0)
        self.assertIn("Baseline diff vs", webcheck.format_report(after))
