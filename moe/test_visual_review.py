"""Offline checks for rendered PNGs, WebGL and the optional local critic bridge."""

import base64
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

import webcheck


class BrowserViews(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "draft"
        self.root.mkdir()
        self.shots = self.root.parent / "shots"

    def check(self, html, actions, **options):
        (self.root / "index.html").write_text(html, encoding="utf8")
        return webcheck.run(self.root, actions=actions, shot_dir=self.shots, **options)

    def test_webgl_and_local_critic(self):
        calls = []

        class FakeVision(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                calls.append((self.path, json.loads(body)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    b'{"choices":[{"message":{"content":"Check the side view."}}]}'
                )

        with HTTPServer(("127.0.0.1", 0), FakeVision) as local:
            thread = threading.Thread(target=local.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(
                    os.environ,
                    WARP_PI_VISION="1",
                    WARP_VISION_MODEL="test",
                    WARP_VISION_PORT=str(local.server_port),
                ):
                    report = self.check(
                        """
                    <style>body {margin:0}</style><canvas width="240" height="160"></canvas>
                    <script>
                    const gl=document.querySelector("canvas").getContext("webgl2");
                    if(!gl) throw Error("no WebGL 2");
                    window.view=side=>{
                      gl.disable(gl.SCISSOR_TEST);
                      gl.clearColor(0,0,0,1); gl.clear(gl.COLOR_BUFFER_BIT);
                      gl.enable(gl.SCISSOR_TEST); gl.scissor(side?120:0,0,120,160);
                      gl.clearColor(1,0,0,1); gl.clear(gl.COLOR_BUFFER_BIT);
                    };
                    view(false);
                    </script>
                    """,
                        [
                            {
                                "type": "screenshot",
                                "label": "front",
                                "selector": "canvas",
                            },
                            {"type": "eval", "expression": "view(true)"},
                            {
                                "type": "screenshot",
                                "label": "side",
                                "selector": "canvas",
                            },
                        ],
                        focus="compare silhouettes",
                    )
            finally:
                local.shutdown()
                thread.join()
        self.assertEqual(report["errors"], [], report)
        self.assertIn("Observed: Check the side view.", report["critique"])
        self.assertEqual(report["renderRevision"], webcheck.render_revision(self.root))
        front, side = report["captures"]
        self.assertEqual(front["pixels"]["size"], [240, 160])
        self.assertGreater(side["pixels"]["diffPct"], 95)
        self.assertGreater(report["visual"]["pixels"]["diffPct"], 1)
        self.assertEqual(len(list(self.shots.glob("*.png"))), 3)
        self.assertEqual(len(calls), 1)
        endpoint, req = calls[0]
        self.assertEqual(endpoint, "/v1/chat/completions")
        content = req["messages"][0]["content"]
        self.assertNotIn("compare silhouettes", str(content))
        self.assertIn("compare silhouettes", report["critique"])
        images = [c["image_url"]["url"] for c in content if c["type"] == "image_url"]
        self.assertEqual(len(images), 3)
        self.assertTrue(
            all(
                base64.b64decode(url.split(",")[1]).startswith(b"\xff\xd8")
                for url in images
            )
        )
        self.assertIn("side 240x160", webcheck.format_report(report))

    def test_delayed_webgl(self):
        report = self.check(
            """
            <canvas width="150" height="80"></canvas>
            <script>
            window.start = () => {
                const gl = document.querySelector('canvas').getContext('webgl2');
                if (!gl) throw Error('context already bound');
                gl.clearColor(0, 1, 0, 1);
                gl.clear(gl.COLOR_BUFFER_BIT);
            };
            </script>
            """,
            [
                {"type": "eval", "expression": "start()"},
                {"type": "screenshot", "selector": "canvas", "label": "started"},
            ],
        )
        self.assertFalse(report.get("errors"), report)
        self.assertEqual(report["captures"][0]["pixels"]["palette"][0], "#00f000")

    def test_local_query_applied_before_page_script(self):
        report = self.check(
            """<body><script>
          console.warn("Repeated diagnostic")
          console.warn("Repeated diagnostic")
          document.body.textContent = location.origin + location.search
        </script>""",
            [],
            query="?seed=61&time=4",
        )
        self.assertFalse(report["errors"])
        self.assertIn(
            "https://draft.invalid?seed=61&time=4", report["visual"]["textSample"]
        )
        self.assertEqual(report["warnings"].count("Repeated diagnostic"), 1)
        with self.assertRaises(ValueError):
            self.check("<div/>", [], query="abc#other")

    def test_interactive_3d_tools_and_long_eval(self):
        result = self.check(
            """<canvas width="240" height="120"></canvas><script>
            const c=document.querySelector('canvas')
            c.getContext('2d').fillRect(0,0,70,70)
            window.dragged=0;window.wheeled=0
            c.onpointermove=e=>{if(e.buttons)window.dragged++}
            c.onwheel=e=>window.wheeled=e.deltaY
            </script>""",
            [{"type":"drag","dx":30},{"type":"wheel","dy":-127},{"ms":120},
             {"type":"eval","expression":"(()=>{ /*"+"x"*580+"*/ return [dragged>0,wheeled] })()"}],
        )
        self.assertFalse(result["errors"], result["errors"])
        self.assertIn("[true, -127]", str(result["actions"]))

    def test_blank_body_is_still_an_error(self):
        report = self.check("<html><body></body></html>", [])
        self.assertIn("Empty page", report["errors"])

    def test_missing_sidecar_preserves_scrolled_capture(self):
        with patch.dict(os.environ, WARP_PI_VISION="1", WARP_VISION_MODEL=""):
            report = self.check(
                """
                <div style="height:1900px"></div>
                <div id="panel" style="height:125px;width:115px;background:red"></div>
            """,
                [{"type": "screenshot", "selector": "#panel", "label": "footer"}],
            )
        self.assertFalse(report.get("errors"), report)
        self.assertIn("WARP_VISION_MODEL", report["criticWarning"])
        self.assertNotIn("critique", report)
        stats = report["captures"][0]["pixels"]
        self.assertEqual(stats["size"], [115, 125])
        self.assertEqual(stats["palette"][0], "#f00000")

    def test_mobile_svg_and_capture_limits(self):
        with patch.dict(os.environ, WARP_PI_VISION="0", WARP_VISION_MODEL="test"):
            report = self.check(
                """
                <svg width="160" height="100"><rect width="80" height="100" fill="blue"/></svg>
                <div style="background:white;width:120px;height:120px"></div>""",
                [
                    {"type": "screenshot", "selector": s, "label": "../../outside"}
                    for s in ["svg", "div", "svg", "div", "svg"]
                ],
                viewport="mobile",
            )
        self.assertIn("Maximum 4", str(report["errors"]))
        self.assertNotIn("critique", report)
        self.assertNotIn("criticWarning", report)
        self.assertEqual(len(report["captures"]), 4)
        first, blank = report["captures"][:2]
        self.assertEqual(first["pixels"]["size"], [160, 100])
        self.assertGreater(first["pixels"]["lumaSpan"], 100)
        self.assertTrue(blank["pixels"]["hints"])
        self.assertEqual(report["visual"]["pixels"]["size"], [390, 844])
        for view in report["captures"]:
            self.assertRegex(view["file"], r"^shot-[0-9]+-[a-f0-9]{6}\.png$")
            self.assertTrue((self.shots / view["file"]).is_file())


if __name__ == "__main__":
    unittest.main()
