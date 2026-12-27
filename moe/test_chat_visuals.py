"""Automated test suite for WarpDrive61 Chat Mode Inline Visuals & Python Lab.

Covers:
1. moe/chat_lab.py: sympy integration, matplotlib auto-captured PNG on plt.show(),
   office_helpers / xlsx artifact generation & download, input file sanitization,
   timeout enforcement, path traversal rejection, job cleanup pruning.
2. moe/ui/chat_visuals.js (Node): safe recursive-descent math evaluator & injection
   rejection, chart SVG generation across all chart types (line, area, bar,
   grouped_bar, stacked_bar, scatter, errorbar, radar, heatmap, function w/ sliders),
   SVG XSS sanitizer, academic LaTeX renderer.
3. Playwright (Chromium): full live rendering with local bundled graph.js, zero
   console/page errors, interactive slider drag, hover tooltip, Visual/Table/Code
   toggles, SVG XSS block, Graphviz DOT render, LaTeX Copy button, Python Lab
   disclosure & artifact chip, Chat Tools popover badge dot, light/dark themes.
"""

from __future__ import annotations

import base64
import gzip
import http.server
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

MOE_DIR = Path(__file__).resolve().parent
if str(MOE_DIR) not in os.sys.path:
    os.sys.path.insert(0, str(MOE_DIR))

import chat_lab  # noqa: E402

CHAT_VISUALS_JS = MOE_DIR / "ui" / "chat_visuals.js"
CHAT_VISUALS_CSS = MOE_DIR / "ui" / "chat_visuals.css"
GRAPH_JS_GZ = MOE_DIR / "ui" / "assets" / "graph.js.gz"


class TestChatLab(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="warp_chat_lab_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sympy_integration(self) -> None:
        code = (
            "import sympy as sp\n"
            "x = sp.Symbol('x')\n"
            "res = sp.integrate(sp.sin(x)**2, (x, 0, sp.pi))\n"
            "print(res)\n"
        )
        out = chat_lab.run_python_snippet(code, timeout_s=20, work_root=self.tmp)
        self.assertTrue(out["ok"], msg=out["stderr"])
        self.assertEqual(out["exitCode"], 0)
        self.assertFalse(out["timedOut"])
        self.assertEqual(out["stdout"].strip(), "pi/2")
        self.assertRegex(out["jobId"], r"^[a-f0-9]{12,32}$")

    def test_matplotlib_autocapture_on_show(self) -> None:
        code = (
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "x = np.linspace(0, 6.28, 80)\n"
            "plt.figure(figsize=(4, 3))\n"
            "plt.plot(x, np.sin(x), label='sin')\n"
            "plt.legend()\n"
            "plt.show()\n"
        )
        out = chat_lab.run_python_snippet(code, timeout_s=25, work_root=self.tmp)
        self.assertTrue(out["ok"], msg=out["stderr"])
        self.assertGreaterEqual(len(out["images"]), 1)
        img0 = out["images"][0]
        self.assertEqual(img0["mime"], "image/png")
        self.assertTrue(img0["dataUrl"].startswith("data:image/png;base64,"))
        b64_part = img0["dataUrl"].split(",", 1)[1]
        raw = base64.b64decode(b64_part)
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))

        png_arts = [a for a in out["artifacts"] if a["name"].endswith(".png")]
        self.assertGreaterEqual(len(png_arts), 1)
        self.assertEqual(png_arts[0]["url"], f"/control/chat_lab_file/{out['jobId']}/{png_arts[0]['name']}")

        fetched, mime = chat_lab.read_artifact(out["jobId"], png_arts[0]["name"], work_root=self.tmp)
        self.assertEqual(mime, "image/png")
        self.assertEqual(fetched, raw)

    def test_office_helpers_importable_and_xlsx_artifact(self) -> None:
        # Ensure office_helpers is wired onto sys.path by creating a minimal helper if absent in work_root
        helper_dir = self.tmp / "office_helpers"
        helper_dir.mkdir(parents=True, exist_ok=True)
        (helper_dir / "__init__.py").write_text("", encoding="utf-8")
        (helper_dir / "warp_xlsx.py").write_text(
            "import openpyxl\n"
            "def write_demo(path):\n"
            "    wb = openpyxl.Workbook()\n"
            "    ws = wb.active\n"
            "    ws.title = 'Summary'\n"
            "    ws.append(['Metric', 'Value'])\n"
            "    ws.append(['Accuracy', 0.94])\n"
            "    wb.save(path)\n",
            encoding="utf-8",
        )
        code = (
            "from office_helpers import warp_xlsx\n"
            "warp_xlsx.write_demo('report.xlsx')\n"
            "print('saved')\n"
        )
        out = chat_lab.run_python_snippet(code, timeout_s=20, work_root=self.tmp)
        self.assertTrue(out["ok"], msg=out["stderr"])
        self.assertIn("saved", out["stdout"])
        xlsx_arts = [a for a in out["artifacts"] if a["name"] == "report.xlsx"]
        self.assertEqual(len(xlsx_arts), 1)
        blob, mime = chat_lab.read_artifact(out["jobId"], "report.xlsx", work_root=self.tmp)
        self.assertIn("spreadsheetml.sheet", mime)
        self.assertTrue(blob.startswith(b"PK\x03\x04"))

    def test_attached_csv_and_filename_sanitization(self) -> None:
        code = (
            "with open('data.csv', 'r', encoding='utf-8') as f:\n"
            "    print(len(f.read().strip().splitlines()))\n"
        )
        out = chat_lab.run_python_snippet(
            code,
            files={"data.csv": "x,y\n1,2\n3,4\n5,6\n"},
            timeout_s=15,
            work_root=self.tmp,
        )
        self.assertTrue(out["ok"], msg=out["stderr"])
        self.assertEqual(out["stdout"].strip(), "4")
        # Unmodified attached input file should not appear as a generated artifact
        self.assertFalse(any(a["name"] == "data.csv" for a in out["artifacts"]))

        with self.assertRaises(ValueError):
            chat_lab.run_python_snippet("print(1)", files={"../evil.csv": "x"}, work_root=self.tmp)

    def test_timeout_enforcement(self) -> None:
        out = chat_lab.run_python_snippet("import time; time.sleep(10)", timeout_s=1.0, work_root=self.tmp)
        self.assertFalse(out["ok"])
        self.assertTrue(out["timedOut"])
        self.assertEqual(out["exitCode"], 124)
        self.assertIn("timed out", out["stderr"].lower())

    def test_path_traversal_rejection(self) -> None:
        good = chat_lab.run_python_snippet("open('ok.md','w').write('# hi')", timeout_s=10, work_root=self.tmp)
        jid = good["jobId"]
        data, mime = chat_lab.read_artifact(jid, "ok.md", work_root=self.tmp)
        self.assertEqual(data, b"# hi")
        self.assertIn("markdown", mime)

        bad_cases = [
            ("not-hex", "ok.md"),
            ("../etc", "ok.md"),
            (jid, "../secret.txt"),
            (jid, "sub/ok.md"),
            (jid, "sub\\ok.md"),
            (jid, ".hidden.md"),
            (jid, "script.py"),
            (jid, "ok.md\x00.png"),
        ]
        for bad_jid, bad_file in bad_cases:
            with self.assertRaises(ValueError, msg=f"Should reject {(bad_jid, bad_file)}"):
                chat_lab.read_artifact(bad_jid, bad_file, work_root=self.tmp)

    def test_cleanup_old_jobs(self) -> None:
        root = self.tmp / "target" / "chat-lab"
        root.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            d = root / f"{i:016x}"
            d.mkdir()
            os.utime(d, (1000 + i * 10, 1000 + i * 10))
        removed = chat_lab.cleanup_old_jobs(work_root=self.tmp, keep=3)
        self.assertEqual(removed, 3)
        remaining = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.assertEqual(len(remaining), 3)
        self.assertIn(f"{5:016x}", remaining)


class TestChatVisualsNode(unittest.TestCase):
    def _run_node(self, js_body: str) -> dict:
        wrapped = (
            f"const assert = require('assert');\n"
            f"const v = require({json.dumps(str(CHAT_VISUALS_JS))});\n"
            + js_body
        )
        proc = subprocess.run(
            ["node", "-e", wrapped],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        return json.loads(proc.stdout.strip()) if proc.stdout.strip() else {}

    def test_safe_math_evaluator_and_rejection(self) -> None:
        res = self._run_node(
            r"""
            const approx = (a, b, eps = 1e-6) => {
              assert.ok(Math.abs(a - b) < eps, `Expected ${a} ≈ ${b}`);
            };
            approx(v.evalMathExpr('sin(a*x)/x', { a: 2, x: 0.5 }), Math.sin(1) / 0.5);
            approx(v.evalMathExpr('2x^2 + 3x - 1', { x: 2 }), 13);
            approx(v.evalMathExpr('log10(100) + ln(e) + sqrt(abs(-9))'), 6);
            approx(v.evalMathExpr('cos(pi) + max(2, 5) + min(1, 4) + floor(2.9) + ceil(2.1)'), -1 + 5 + 1 + 2 + 3);
            approx(v.evalMathExpr('-x^2', { x: 3 }), -9);
            approx(v.evalMathExpr('2^-3'), 0.125);
            approx(v.evalMathExpr('sinh(0) + cosh(0) + tanh(0) + exp(0)'), 2);
            approx(v.evalMathExpr('asin(0) + acos(1) + atan(0)'), 0);

            const badExprs = [
              'constructor',
              'process.exit(1)',
              'globalThis.x',
              'a.b',
              'x = 1',
              'eval("1")',
              '1; alert(1)',
              'window',
              '__proto__',
              'foo(1)',
            ];
            let rejected = 0;
            for (const expr of badExprs) {
              let threw = false;
              try { v.evalMathExpr(expr, { x: 1, a: 2 }); } catch { threw = true; }
              assert.ok(threw, `Should have rejected: ${expr}`);
              rejected++;
            }
            console.log(JSON.stringify({ ok: true, rejected }));
            """
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["rejected"], 10)

    def test_all_chart_types_svg_generation(self) -> None:
        res = self._run_node(
            r"""
            const specs = [
              { type: 'line', title: 'Loss', labels: ['E1','E2','E3'], series: [{ label: 'Train', values: [1.2, 0.8, 0.4] }] },
              { type: 'area', title: 'Throughput', x: [1,2,3,4], values: [10, 24, 31, 45] },
              { type: 'bar', title: 'Scores', labels: ['A','B','C'], values: [12, 19, 7] },
              { type: 'grouped_bar', title: 'Compare', labels: ['Q1','Q2'], series: [{ label: 'X', values: [4,7] }, { label: 'Y', values: [5,6] }] },
              { type: 'stacked_bar', title: 'Stack', labels: ['M1','M2'], series: [{ label: 'CPU', values: [30,45] }, { label: 'GPU', values: [50,40] }] },
              { type: 'scatter', title: 'Clusters', series: [{ label: 'S1', values: [[1,2],[2,3.5],[3,2.8]] }] },
              { type: 'errorbar', title: 'Ablation', labels: ['B1','B2','B3'], series: [{ label: 'Acc', values: [81,85,89], yErr: [1.5,1.2,0.9] }] },
              { type: 'radar', title: 'Benchmarks', labels: ['Speed','Quality','Memory','Safety','Cost'], series: [{ label: 'V1', values: [70,82,65,90,78] }, { label: 'V2', values: [88,91,80,92,84] }] },
              { type: 'heatmap', title: 'Confusion', xLabels: ['P','N'], yLabels: ['P','N'], z: [[0.92,0.08],[0.11,0.89]] },
              { type: 'function', title: 'Damped Sine', domain: [-6, 6], expr: 'exp(-0.2*abs(x))*sin(a*x)', params: [{ name: 'a', min: 0.5, max: 5, step: 0.1, value: 1.5 }] },
            ];
            const out = [];
            for (const s of specs) {
              const built = v.buildChartSvg(s);
              assert.ok(built.svg.startsWith('<svg') && built.svg.endsWith('</svg>'), `Invalid svg for ${s.type}`);
              assert.ok(built.csv && built.csv.includes(','), `Missing CSV for ${s.type}`);
              if (s.type === 'function') assert.strictEqual(built.hasSliders, true);
              out.push(built.type);
            }
            // Verify parameter change alters function SVG path
            const fnSpec = specs[specs.length - 1];
            const svgA1 = v.buildChartSvg(fnSpec, { params: { a: 1.0 } }).svg;
            const svgA4 = v.buildChartSvg(fnSpec, { params: { a: 4.0 } }).svg;
            assert.notStrictEqual(svgA1, svgA4, 'Changing param a must alter curve SVG');
            console.log(JSON.stringify({ count: out.length, types: out }));
            """
        )
        self.assertEqual(res["count"], 10)

    def test_svg_sanitizer_and_rich_math(self) -> None:
        res = self._run_node(
            r"""
            const dirty = '<svg viewBox="0 0 100 100" onload="alert(1)"><script>evil()</script><foreignObject><div>hi</div></foreignObject><circle cx="50" cy="50" r="20" onclick="xss()" fill="#78f5d0"/><a href="javascript:alert(2)"><rect width="10" height="10"/></a></svg>';
            const clean = v.sanitizeSvgString(dirty);
            assert.ok(!/<script/i.test(clean), 'script must be stripped');
            assert.ok(!/foreignObject/i.test(clean), 'foreignObject must be stripped');
            assert.ok(!/onload/i.test(clean), 'onload must be stripped');
            assert.ok(!/onclick/i.test(clean), 'onclick must be stripped');
            assert.ok(!/javascript:/i.test(clean), 'javascript: must be stripped');
            assert.ok(/<circle/i.test(clean), 'safe circle should remain');

            const mathHtml = v.renderRichMathHtml('\\sum_{i=1}^{n} \\frac{\\sqrt{x_i}}{\\alpha} + \\begin{bmatrix} 1 & 2 \\\\ 3 & 4 \\end{bmatrix}', true);
            assert.ok(mathHtml.includes('mBigOp'), 'missing mBigOp');
            assert.ok(mathHtml.includes('mFrac'), 'missing mFrac');
            assert.ok(mathHtml.includes('mSqrt'), 'missing mSqrt');
            assert.ok(mathHtml.includes('mMat'), 'missing mMat');
            assert.ok(mathHtml.includes('α'), 'missing Greek alpha');

            const aligned = v.renderRichMathHtml('\\begin{aligned} y &= mx + b \\\\ &= 2x + 1 \\end{aligned}', true);
            assert.ok(aligned.includes('mAligned'), 'missing mAligned');

            const xssMath = v.renderRichMathHtml('\\text{<script>alert(1)</script>}', false);
            assert.ok(!xssMath.includes('<script>'), 'XSS in \\text must be escaped');
            assert.ok(xssMath.includes('&lt;script&gt;'), 'Escaped script entity expected');

            console.log(JSON.stringify({ ok: true }));
            """
        )
        self.assertTrue(res["ok"])


class TestChatVisualsPlaywright(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.graph_js_bytes = gzip.decompress(GRAPH_JS_GZ.read_bytes()) if GRAPH_JS_GZ.is_file() else b""
        cls.test_html = """<!doctype html>
<html lang="en" data-theme="mint">
<head>
<meta charset="utf-8">
<title>Chat Visuals Harness</title>
<style>
  [data-theme="mint"]{--base:#101318;--rail:#0c0e12;--panel:#181c22;--raised:#1c2128;--hover:#252c34;--line:#292e35;--ink:#f2f4f6;--muted:#969da8;--accent:#78f5d0;--link:#a29bff;--selected:#15342f;--edge:#367266;--mono:Consolas,monospace}
  [data-theme="paper"]{--base:#f5f7fb;--rail:#e9eef6;--panel:#fff;--raised:#fff;--hover:#e4ebf5;--line:#c9d4e3;--ink:#19293d;--muted:#50647a;--accent:#245ec5;--link:#6944bc;--selected:#e3ecfb;--edge:#8eb0ea;--mono:Consolas,monospace}
  body{margin:0;padding:24px;background:var(--base);color:var(--ink);font:14px 'Segoe UI',system-ui,sans-serif}
</style>
<link rel="stylesheet" href="/chat_visuals.css">
</head>
<body>
<div id="composer"><div class="tools"><button id="chatWeb" aria-pressed="false">Web</button><button id="chatSettingsButton">Controls</button></div></div>
<div id="messages">
  <div class="answer" id="ans1">
    <p>Inline math check: \\(\\frac{\\alpha + \\beta}{2}\\) and display:</p>
    <p>$$\\sum_{k=1}^{n} \\frac{1}{k^2} = \\frac{\\pi^2}{6}$$</p>
    <div class="block" data-language="chart"><div><span>chart.json</span></div><pre>{"type":"function","title":"Wave","domain":[-6,6],"expr":"sin(a*x)/x","params":[{"name":"a","min":0.5,"max":5,"step":0.1,"value":1.5}]}</pre></div>
    <div class="block" data-language="chart"><div><span>bar.json</span></div><pre>{"type":"bar","title":"Latency","labels":["T1","T2","T3"],"series":[{"label":"ms","values":[14,9,22]}]}</pre></div>
    <div class="block" data-language="chart"><div><span>radar.json</span></div><pre>{"type":"radar","title":"Profile","labels":["A","B","C","D"],"series":[{"label":"M1","values":[70,85,60,90]}]}</pre></div>
    <div class="block" data-language="chart"><div><span>hm.json</span></div><pre>{"type":"heatmap","title":"Grid","xLabels":["X1","X2"],"yLabels":["Y1","Y2"],"z":[[1,0.2],[0.3,0.9]]}</pre></div>
    <div class="block" data-language="svg"><div><span>art.svg</span></div><pre>&lt;svg viewBox="0 0 120 80" onload="window.__svgXss=true"&gt;&lt;script&gt;window.__svgXss=true&lt;/script&gt;&lt;rect width="120" height="80" rx="8" fill="#1e293b"/&gt;&lt;circle cx="60" cy="40" r="22" fill="#78f5d0"/&gt;&lt;/svg&gt;</pre></div>
    <div class="block" data-language="dot"><div><span>flow.dot</span></div><pre>digraph G { rankdir=LR; A -> B -> C; }</pre></div>
    <div class="block" data-language="python"><div><span>demo.py</span></div><pre>print("hello lab")</pre></div>
  </div>
</div>
<script src="/chat_visuals.js"></script>
</body>
</html>"""

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                if self.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                if self.path == "/":
                    body = cls.test_html.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/chat_visuals.js":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(CHAT_VISUALS_JS.read_bytes())
                    return
                if self.path == "/chat_visuals.css":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/css; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(CHAT_VISUALS_CSS.read_bytes())
                    return
                if self.path == "/studio-assets/graph.js":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(cls.graph_js_bytes)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):  # noqa: N802
                if self.path == "/control/chat_python":
                    length = int(self.headers.get("Content-Length", "0"))
                    self.rfile.read(length)
                    png_1px = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
                    resp = {
                        "ok": True,
                        "jobId": "0123456789abcdef",
                        "stdout": "hello lab\n",
                        "stderr": "",
                        "exitCode": 0,
                        "timedOut": False,
                        "elapsed": 0.42,
                        "images": [{"name": "plot_1.png", "mime": "image/png", "dataUrl": f"data:image/png;base64,{png_1px}"}],
                        "artifacts": [{"name": "plot_1.png", "size": 68, "mime": "image/png", "jobId": "0123456789abcdef", "url": "/control/chat_lab_file/0123456789abcdef/plot_1.png"}],
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(resp).encode("utf-8"))
                    return
                self.send_response(404)
                self.end_headers()

        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_interactive_visuals_in_chromium(self) -> None:
        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        page_errors: list[str] = []
        with sync_playwright() as p:
            browser = None
            for ch in ("chrome", "msedge", None):
                try:
                    kwargs = {"headless": True, "args": ["--disable-gpu"]}
                    if ch:
                        kwargs["channel"] = ch
                    browser = p.chromium.launch(**kwargs)
                    break
                except Exception:
                    continue
            if browser is None:
                self.fail("No Chromium/Chrome/Edge browser available for Playwright")
            page = browser.new_page(viewport={"width": 1100, "height": 900})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="networkidle")

            # Wait for Graphviz WASM render to complete
            page.wait_for_selector(".warp-dot-card svg", timeout=15000)

            # Verify no XSS from inline SVG
            xss_flag = page.evaluate("Boolean(window.__svgXss)")
            self.assertFalse(xss_flag)
            self.assertEqual(page.locator(".warp-svg-card script").count(), 0)
            self.assertEqual(page.locator(".warp-svg-card circle").count(), 1)

            # Verify 4 chart cards rendered
            self.assertEqual(page.locator(".warp-chart-card").count(), 4)

            # Drag Desmos function slider and confirm SVG path changes
            first_card = page.locator(".warp-chart-card").first
            path_before = first_card.locator("path.warp-fn-path").get_attribute("d")
            slider = first_card.locator('input[type="range"][data-param="a"]')
            slider.fill("4.2")
            slider.dispatch_event("input")
            path_after = first_card.locator("path.warp-fn-path").get_attribute("d")
            self.assertNotEqual(path_before, path_after)

            # Hover chart stage and verify tooltip appears
            stage = first_card.locator(".warp-chart-stage")
            box = stage.bounding_box()
            assert box is not None
            page.mouse.move(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.5)
            page.wait_for_timeout(100)
            self.assertFalse(first_card.locator(".warp-chart-tooltip").is_hidden())

            # Toggle Table and Code and back to Visual
            first_card.get_by_role("button", name="Table").click()
            self.assertFalse(first_card.locator(".warp-vis-table").is_hidden())
            first_card.get_by_role("button", name="Code").click()
            self.assertFalse(first_card.locator(".warp-vis-code").is_hidden())
            first_card.get_by_role("button", name="Visual").click()
            self.assertFalse(stage.is_hidden())

            # Verify upgraded academic LaTeX math & Copy LaTeX button
            self.assertGreaterEqual(page.locator(".mDisplay .mBigOp").count(), 1)
            self.assertGreaterEqual(page.locator(".mDisplay .mCopyBtn").count(), 1)
            self.assertGreaterEqual(page.locator(".mInline .mFrac").count(), 1)

            # Run mocked Python Lab block & verify collapsible disclosure + image + artifact chip
            page.locator(".warp-py-run").click()
            page.wait_for_selector(".warp-py-result.is-ok", timeout=5000)
            self.assertIn("Ran Python", page.locator(".warp-py-result summary").inner_text())
            self.assertEqual(page.locator(".warp-py-images img").count(), 1)
            self.assertEqual(page.locator(".warp-artifact-chip").count(), 1)

            # Verify Chat Tools popover badge dot syncs with Python Lab toggle
            dot = page.locator("#chatToolsBtn .warp-tools-dot")
            self.assertTrue(dot.is_hidden())
            page.evaluate("window.warpChatVisuals.setPythonLabEnabled(true)")
            self.assertFalse(dot.is_hidden())

            # Verify light theme renders cleanly without errors
            page.evaluate("document.documentElement.dataset.theme = 'paper'")
            page.wait_for_timeout(50)

            browser.close()

        self.assertEqual(page_errors, [], msg=f"Uncaught page errors: {page_errors}")
        self.assertEqual(console_errors, [], msg=f"Console errors: {console_errors}")


if __name__ == "__main__":
    unittest.main()
