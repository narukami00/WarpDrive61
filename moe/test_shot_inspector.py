"""Offline Playwright tests for the redesigned #shotDialog Inspector & Compare Studio.

Serves the real moe/ui/shot_inspector.css and moe/ui/shot_inspector.js against an
ephemeral local HTTP fixture with 4 generated PNGs (wide 1280x400, square 600x600,
square-alt 600x600, ultra-tall 160x640). Zero GPU server needed.
"""

from __future__ import annotations

import functools
import http.server
import re
import struct
import threading
import unittest
import zlib
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

UI_DIR = Path(__file__).resolve().parent / "ui"


def make_png(width: int, height: int, rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]) -> bytes:
    """Create a crisp two-tone RGB PNG using only the Python stdlib."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack("!I", len(data)) + body + struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)

    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0 (None)
        band = (y // 40) % 2
        for x in range(width):
            border = x < 4 or x >= width - 4 or y < 4 or y >= height - 4
            if border:
                rows.extend((245, 245, 245))
            elif ((x // 40) + band) % 2 == 0:
                rows.extend(rgb_a)
            else:
                rows.extend(rgb_b)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + chunk(b"IEND", b"")
    )


IMAGES: dict[str, bytes] = {
    "/img/wide.png": make_png(1280, 400, (44, 130, 118), (22, 62, 68)),
    "/img/square.png": make_png(600, 600, (124, 96, 198), (42, 34, 72)),
    "/img/square_alt.png": make_png(600, 600, (206, 112, 66), (78, 42, 30)),
    "/img/tall.png": make_png(160, 640, (66, 158, 196), (26, 52, 74)),
}

FIXTURE_HTML = r"""<!doctype html>
<html lang="en" data-theme="mint">
<head>
<meta charset="utf-8">
<title>Shot Inspector Fixture</title>
<style>
  [data-theme="mint"]{--base:#101318;--rail:#0c0e12;--panel:#151a22;--raised:#1d242e;--hover:#27303c;--line:#2d3745;--ink:#eef3f8;--muted:#95a3b4;--accent:#78f5d0;--link:#a29bff;--selected:#18322c;--onAccent:#0c221d;--mono:ui-monospace,Consolas,monospace;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  [data-theme="iris"]{--base:#171527;--rail:#100f1e;--panel:#211e34;--raised:#29253f;--hover:#373150;--line:#433e5c;--ink:#f6f2ff;--muted:#b6aecf;--accent:#c3a4ff;--link:#85ccff;--selected:#2d2549;--onAccent:#171321;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  [data-theme="ember"]{--base:#211919;--rail:#181313;--panel:#2d2221;--raised:#362926;--hover:#48352f;--line:#54403b;--ink:#fff2e5;--muted:#d0b6a8;--accent:#ffae76;--link:#ffda84;--selected:#402b22;--onAccent:#1f130f;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  [data-theme="paper"]{color-scheme:light;--base:#f5f7fb;--rail:#e9eef6;--panel:#fff;--raised:#fff;--hover:#e4ebf5;--line:#c9d4e3;--ink:#19293d;--muted:#50647a;--accent:#245ec5;--link:#6944bc;--selected:#e7effc;--onAccent:#fff;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  [data-theme="sage"]{color-scheme:light;--base:#f2f6ed;--rail:#e4ecdf;--panel:#fcfff9;--raised:#fff;--hover:#deead9;--line:#c4d3c1;--ink:#1d342b;--muted:#496456;--accent:#146849;--link:#22668b;--selected:#e2efe8;--onAccent:#fff;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  [data-theme="clay"]{color-scheme:light;--base:#fcf4ea;--rail:#f4e6d8;--panel:#fffaf4;--raised:#fffdf9;--hover:#f2e1d0;--line:#deccbc;--ink:#38281f;--muted:#735847;--accent:#a53f26;--link:#834576;--selected:#f6e6df;--onAccent:#fff;--theme-base:var(--base);--theme-panel:var(--panel);--theme-rail:var(--rail);--theme-line:var(--line);--theme-ink:var(--ink);--theme-muted:var(--muted);--theme-accent:var(--accent)}
  body{margin:0;background:var(--base);color:var(--ink);font:14px/1.45 system-ui,-apple-system,sans-serif}
  /* Intentionally include legacy rules that shot_inspector.css must override cleanly */
  #shotDialog{width:min(960px,95vw);max-height:90dvh;overflow-y:auto}
  #shotFrame{max-height:49dvh;overflow:auto}
  #shotCompare:has(#shotOverlay:not([hidden])):after{content:"";position:absolute;inset:0 auto 0 var(--split);width:1px;background:var(--accent);pointer-events:none}
  #shotOverlay img{width:100%;height:100%;object-fit:fill}
</style>
<link rel="stylesheet" href="/ui/shot_inspector.css">
</head>
<body>
<dialog id="shotDialog">
  <div class="engineTitle"><h2 id="shotTitle">Browser capture</h2><button type="button" data-dismiss aria-label="Close screenshot">✕</button></div>
  <p id="shotMeta" class="small"></p>
  <nav id="captureStrip" aria-label="Screenshot gallery"></nav>
  <div class="shotChoices"><label>Before <select id="shotBefore"></select></label><label>After <select id="shotAfter"></select></label></div>
  <div id="shotFrame"><div id="shotCompare"><img id="shotImg" alt="Before capture"><div id="shotOverlay"><img id="shotAfterImg" alt="After capture"></div></div></div>
  <label class="shotSlider">Compare captures <input id="shotSplit" type="range" min="0" max="100" value="50" aria-label="Comparison position"></label>
  <footer><button type="button" id="attachCapture" hidden>Attach to prompt</button><button type="button" data-dismiss class="primary">Close</button></footer>
</dialog>
<script src="/ui/shot_inspector.js"></script>
<script>
  const $ = id => document.getElementById(id);
  let compareShots = [];
  window.openShotFixture = (shots, beforeIdx, afterIdx, splitVal = 50, meta = '') => {
    compareShots = shots;
    const dlg = $('shotDialog');
    dlg.querySelector('.shotChoices').hidden = shots.length < 2;
    const strip = $('captureStrip');
    strip.replaceChildren();
    strip.hidden = shots.length < 2;
    shots.forEach((item, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.title = item.label;
      btn.setAttribute('aria-pressed', String(i === afterIdx));
      const img = document.createElement('img');
      img.src = item.url;
      img.alt = item.label;
      btn.append(img);
      btn.onclick = () => window.openShotFixture(shots, Math.max(0, i - 1), i, 50, meta);
      strip.append(btn);
    });
    for (const id of ['shotBefore', 'shotAfter']) {
      const sel = $(id);
      sel.replaceChildren();
      shots.forEach((item, i) => {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.textContent = item.label + ' · ' + (i + 1);
        sel.append(opt);
      });
    }
    $('shotBefore').value = String(beforeIdx);
    $('shotAfter').value = String(afterIdx);
    $('shotSplit').value = String(splitVal);
    $('shotMeta').textContent = meta;
    window.updateCompareFixture();
    if (!dlg.open) dlg.showModal();
  };
  window.updateCompareFixture = () => {
    const b = compareShots[Number($('shotBefore').value)];
    const a = compareShots[Number($('shotAfter').value)];
    if (b) $('shotImg').src = b.url;
    if (a) {
      $('shotAfterImg').src = a.url;
      $('shotTitle').textContent = a.label;
      Array.from($('captureStrip').children).forEach((el, i) => el.setAttribute('aria-pressed', String(i === Number($('shotAfter').value))));
    }
    const diff = Boolean(b && a && b.url !== a.url);
    $('shotOverlay').hidden = !diff;
    $('shotDialog').querySelector('.shotSlider').hidden = !diff;
    $('shotCompare').style.setProperty('--split', $('shotSplit').value + '%');
    $('shotOverlay').style.clipPath = 'inset(0 0 0 ' + Number($('shotSplit').value) + '%)';
  };
  $('shotBefore').onchange = $('shotAfter').onchange = () => { $('shotSplit').value = '50'; window.updateCompareFixture(); };
  $('shotSplit').oninput = window.updateCompareFixture;
  document.addEventListener('click', e => {
    if (e.target.closest('#shotDialog [data-dismiss]')) $('shotDialog').close();
  });
</script>
</body>
</html>
"""


class FixtureHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        pass

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if path == "/" or path == "/index.html":
            data = FIXTURE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path in IMAGES:
            data = IMAGES[path]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ("/ui/shot_inspector.css", "/ui/shot_inspector.js"):
            file_path = UI_DIR / Path(path).name
            data = file_path.read_bytes()
            ctype = "text/css; charset=utf-8" if path.endswith(".css") else "application/javascript; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(404)
        self.end_headers()


def parse_transform(transform: str) -> tuple[float, float, float]:
    """Extract (tx, ty, scale) from computed CSS matrix(a, b, c, d, tx, ty)."""
    if not transform or transform == "none":
        return 0.0, 0.0, 1.0
    m = re.match(r"matrix\(([^)]+)\)", transform)
    if m:
        vals = [float(x.strip()) for x in m.group(1).split(",")]
        return vals[4], vals[5], vals[0]
    return 0.0, 0.0, 1.0


class TestShotInspector(unittest.TestCase):
    server: http.server.ThreadingHTTPServer
    thread: threading.Thread
    base_url: str
    _pw = None
    _browser = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls._pw = sync_playwright().start()
        try:
            cls._browser = cls._pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        except Exception:
            cls._browser = cls._pw.chromium.launch(headless=True, args=["--disable-gpu"])

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._browser:
            cls._browser.close()
        if cls._pw:
            cls._pw.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def _new_page(self, theme: str = "mint", width: int = 1280, height: int = 800):
        page = self._browser.new_page(viewport={"width": width, "height": height})
        errors: list[str] = []
        page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
        page.on("console", lambda msg: errors.append(f"console.{msg.type}: {msg.text}") if msg.type == "error" else None)
        page.goto(self.base_url, wait_until="networkidle")
        page.evaluate("t => document.documentElement.setAttribute('data-theme', t)", theme)
        return page, errors

    def _wait_images_loaded(self, page) -> None:
        page.wait_for_function(
            """() => {
              const b = document.getElementById('shotImg');
              const a = document.getElementById('shotAfterImg');
              const ov = document.getElementById('shotOverlay');
              const okB = !b.getAttribute('src') || (b.complete && b.naturalWidth > 0);
              const okA = ov.hidden || !a.getAttribute('src') || (a.complete && a.naturalWidth > 0);
              return okB && okA;
            }"""
        )
        page.wait_for_timeout(120)

    def test_aspect_ratios_fit_without_overflow_or_cutting(self) -> None:
        page, errors = self._new_page("mint")
        try:
            cases = [
                ("/img/wide.png", "Wide banner", 1280, 400),
                ("/img/square.png", "Square canvas", 600, 600),
                ("/img/tall.png", "Ultra-tall strip", 160, 640),
            ]
            for url, label, nw, nh in cases:
                page.evaluate("([u, l]) => window.warpShotInspector.openSingle(u, { title: l })", [url, label])
                self._wait_images_loaded(page)

                metrics = page.evaluate(
                    """() => {
                      const stage = document.getElementById('shotFrame').getBoundingClientRect();
                      const box = document.getElementById('shotCompare').getBoundingClientRect();
                      const img = document.getElementById('shotImg');
                      const dims = document.getElementById('shotDims').textContent;
                      const dlg = document.getElementById('shotDialog');
                      return {
                        stageW: stage.width,
                        stageH: stage.height,
                        boxW: box.width,
                        boxH: box.height,
                        boxLeft: box.left,
                        boxRight: box.right,
                        boxTop: box.top,
                        boxBottom: box.bottom,
                        stageLeft: stage.left,
                        stageRight: stage.right,
                        stageTop: stage.top,
                        stageBottom: stage.bottom,
                        natW: img.naturalWidth,
                        natH: img.naturalHeight,
                        dims,
                        overflowX: dlg.scrollWidth > dlg.clientWidth + 1,
                        overflowY: dlg.scrollHeight > dlg.clientHeight + 1,
                      };
                    }"""
                )
                self.assertEqual(metrics["natW"], nw)
                self.assertEqual(metrics["natH"], nh)
                self.assertEqual(metrics["dims"], f"{nw} × {nh}")
                self.assertLessEqual(metrics["boxW"], metrics["stageW"] + 0.5)
                self.assertLessEqual(metrics["boxH"], metrics["stageH"] + 0.5)
                self.assertGreaterEqual(metrics["boxLeft"], metrics["stageLeft"] - 0.5)
                self.assertLessEqual(metrics["boxRight"], metrics["stageRight"] + 0.5)
                self.assertGreaterEqual(metrics["boxTop"], metrics["stageTop"] - 0.5)
                self.assertLessEqual(metrics["boxBottom"], metrics["stageBottom"] + 0.5)
                self.assertFalse(metrics["overflowX"], f"Dialog overflowX on {label}")
                self.assertFalse(metrics["overflowY"], f"Dialog overflowY on {label}")
                natural_ratio = nw / nh
                rendered_ratio = metrics["boxW"] / metrics["boxH"]
                self.assertAlmostEqual(rendered_ratio / natural_ratio, 1.0, delta=0.02)

            self.assertEqual(errors, [])
        finally:
            page.close()

    def test_zoom_native_reset_dblclick_and_clamped_pan(self) -> None:
        page, errors = self._new_page("mint")
        try:
            page.evaluate("() => window.warpShotInspector.openSingle('/img/wide.png', { title: 'Wide zoom test' })")
            self._wait_images_loaded(page)

            # Start at Fit
            self.assertEqual(page.text_content("#shotZoomReset"), "Fit")
            # Click + button twice
            page.click("#shotZoomIn")
            page.click("#shotZoomIn")
            page.wait_for_timeout(60)
            tf_after_btn = page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform")
            _, _, scale_btn = parse_transform(tf_after_btn)
            self.assertGreater(scale_btn, 1.45)

            # Mouse wheel zoom in
            frame_box = page.locator("#shotFrame").bounding_box()
            cx = frame_box["x"] + frame_box["width"] / 2
            cy = frame_box["y"] + frame_box["height"] / 2
            page.mouse.move(cx, cy)
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(60)
            tf_after_wheel = page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform")
            _, _, scale_wheel = parse_transform(tf_after_wheel)
            self.assertGreater(scale_wheel, scale_btn)

            # Drag pan while zoomed in
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 120, cy + 40, steps=6)
            page.mouse.up()
            page.wait_for_timeout(60)
            tf_after_pan = page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform")
            tx_pan, _, _ = parse_transform(tf_after_pan)
            self.assertGreater(tx_pan, 30.0)

            # Extreme pan attempt must clamp so image never vanishes off-screen
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 2500, cy + 2500, steps=6)
            page.mouse.up()
            page.wait_for_timeout(60)
            clamped_check = page.evaluate(
                """() => {
                  const s = document.getElementById('shotFrame').getBoundingClientRect();
                  const b = document.getElementById('shotCompare').getBoundingClientRect();
                  return b.left < s.right && b.right > s.left && b.top < s.bottom && b.bottom > s.top;
                }"""
            )
            self.assertTrue(clamped_check, "Image panned completely off-screen")

            # 1:1 native zoom sets rendered CSS width equal to naturalWidth (1280) and readout 100%
            page.click("#shotZoomNative")
            page.wait_for_timeout(60)
            self.assertEqual(page.text_content("#shotZoomReset"), "100%")
            rendered_w = page.evaluate("document.getElementById('shotCompare').getBoundingClientRect().width")
            self.assertAlmostEqual(rendered_w, 1280.0, delta=3.0)

            # Reset to Fit
            page.click("#shotZoomReset")
            page.wait_for_timeout(60)
            self.assertEqual(page.text_content("#shotZoomReset"), "Fit")
            tf_reset = page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform")
            tx_r, ty_r, scale_r = parse_transform(tf_reset)
            self.assertAlmostEqual(tx_r, 0.0, delta=0.5)
            self.assertAlmostEqual(ty_r, 0.0, delta=0.5)
            self.assertAlmostEqual(scale_r, 1.0, delta=0.02)

            # Double-click zooms to 2x, second double-click returns to Fit
            page.mouse.dblclick(cx, cy)
            page.wait_for_timeout(60)
            _, _, s_dbl = parse_transform(page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform"))
            self.assertAlmostEqual(s_dbl, 2.0, delta=0.05)
            page.mouse.dblclick(cx, cy)
            page.wait_for_timeout(60)
            _, _, s_dbl2 = parse_transform(page.evaluate("getComputedStyle(document.getElementById('shotCompare')).transform"))
            self.assertAlmostEqual(s_dbl2, 1.0, delta=0.05)

            self.assertEqual(errors, [])
        finally:
            page.close()

    def test_compare_slider_divider_mismatch_and_side_by_side(self) -> None:
        page, errors = self._new_page("mint")
        try:
            page.evaluate(
                """() => window.openShotFixture(
                  [
                    { label: 'Wide banner', url: '/img/wide.png' },
                    { label: 'Ultra-tall', url: '/img/tall.png' }
                  ],
                  0, 1, 50,
                  'Line 1 summary\\nLine 2 detailed observation about aspect ratio mismatch and layout.'
                )"""
            )
            self._wait_images_loaded(page)

            # Compare mode auto-selected; slider & handle & aspect hint visible
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-mode"), "compare")
            self.assertTrue(page.is_visible("#shotSplit"))
            self.assertTrue(page.is_visible("#shotDividerHandle"))
            self.assertTrue(page.is_visible("#shotAspectHint"))

            # Multi-line meta toggle works without overflowing dialog
            self.assertTrue(page.is_visible(".si-meta-toggle"))
            page.click(".si-meta-toggle")
            self.assertEqual(page.get_attribute(".si-meta-toggle", "aria-expanded"), "true")
            self.assertTrue(page.evaluate("document.getElementById('shotDialog').scrollHeight <= document.getElementById('shotDialog').clientHeight + 1"))
            page.click(".si-meta-toggle")

            # Slider -> divider sync
            page.locator("#shotSplit").fill("25")
            page.locator("#shotSplit").dispatch_event("input")
            self.assertEqual(page.get_attribute("#shotDividerHandle", "aria-valuenow"), "25")
            self.assertEqual(page.evaluate("document.getElementById('shotCompare').style.getPropertyValue('--split')"), "25%")

            # Drag on-canvas divider handle -> slider sync
            cmp_box = page.locator("#shotCompare").bounding_box()
            handle_box = page.locator("#shotDividerHandle").bounding_box()
            hx = handle_box["x"] + handle_box["width"] / 2
            hy = handle_box["y"] + handle_box["height"] / 2
            target_x = cmp_box["x"] + cmp_box["width"] * 0.72
            page.mouse.move(hx, hy)
            page.mouse.down()
            page.mouse.move(target_x, hy, steps=8)
            page.mouse.up()
            page.wait_for_timeout(60)
            slider_val = int(page.input_value("#shotSplit"))
            self.assertGreaterEqual(slider_val, 68)
            self.assertLessEqual(slider_val, 76)

            # Swap Before & After
            page.click("#shotSwapBtn")
            page.wait_for_timeout(60)
            self.assertEqual(page.input_value("#shotBefore"), "1")
            self.assertEqual(page.input_value("#shotAfter"), "0")

            # Clicking mismatch pill switches straight to Side-by-Side
            page.click("#shotAspectHint")
            page.wait_for_timeout(120)
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-mode"), "split")
            self.assertTrue(page.is_visible("#shotSplitBeforeImg"))
            self.assertTrue(page.is_visible("#shotSplitAfterImg"))

            split_metrics = page.evaluate(
                """() => {
                  const b = document.getElementById('shotSplitBeforeImg');
                  const a = document.getElementById('shotSplitAfterImg');
                  const br = b.getBoundingClientRect();
                  const ar = a.getBoundingClientRect();
                  return {
                    bNatRatio: b.naturalWidth / b.naturalHeight,
                    bRenRatio: br.width / br.height,
                    aNatRatio: a.naturalWidth / a.naturalHeight,
                    aRenRatio: ar.width / ar.height,
                    bFits: br.width > 0 && br.height > 0 && br.right <= innerWidth,
                    aFits: ar.width > 0 && ar.height > 0 && ar.right <= innerWidth,
                  };
                }"""
            )
            self.assertTrue(split_metrics["bFits"])
            self.assertTrue(split_metrics["aFits"])
            self.assertAlmostEqual(split_metrics["bRenRatio"] / split_metrics["bNatRatio"], 1.0, delta=0.02)
            self.assertAlmostEqual(split_metrics["aRenRatio"] / split_metrics["aNatRatio"], 1.0, delta=0.02)

            # Switching to another pair preserves user's chosen Side-by-Side mode
            page.evaluate(
                """() => window.openShotFixture(
                  [
                    { label: 'Square A', url: '/img/square.png' },
                    { label: 'Square B', url: '/img/square_alt.png' }
                  ],
                  0, 1, 50
                )"""
            )
            self._wait_images_loaded(page)
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-mode"), "split")

            # Matching aspect ratios hide aspect mismatch hint in Compare mode
            page.click('[data-si-mode="compare"]')
            page.wait_for_timeout(80)
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-mode"), "compare")
            self.assertFalse(page.is_visible("#shotAspectHint"))

            # Reopening dialog with matching pair also defaults cleanly to Compare
            page.locator("#shotDialog [data-dismiss]").first.click()
            page.evaluate(
                """() => window.openShotFixture(
                  [
                    { label: 'Square A', url: '/img/square.png' },
                    { label: 'Square B', url: '/img/square_alt.png' }
                  ],
                  0, 1, 50
                )"""
            )
            self._wait_images_loaded(page)
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-mode"), "compare")
            self.assertFalse(page.is_visible("#shotAspectHint"))

            # Dynamically injected #shotAllGalleryBtn moves cleanly inside .si-compare-bar
            page.evaluate(
                """() => {
                  const btn = document.createElement('button');
                  btn.id = 'shotAllGalleryBtn';
                  btn.textContent = 'All turns & snapshots';
                  document.querySelector('.shotChoices').before(btn);
                }"""
            )
            page.wait_for_timeout(60)
            self.assertTrue(page.evaluate("Boolean(document.getElementById('shotAllGalleryBtn').closest('.si-compare-bar'))"))

            self.assertEqual(errors, [])
        finally:
            page.close()

    def test_pixel_toggle_matte_cycling_and_themes(self) -> None:
        for theme in ("clay", "mint"):
            page, errors = self._new_page(theme)
            try:
                page.evaluate("() => window.warpShotInspector.openSingle('/img/square.png', { title: 'Sprite check' })")
                self._wait_images_loaded(page)

                # Px toggle
                self.assertEqual(page.get_attribute("#shotDialog", "data-si-pixel"), "false")
                page.click("#shotPixelBtn")
                self.assertEqual(page.get_attribute("#shotDialog", "data-si-pixel"), "true")
                self.assertEqual(page.get_attribute("#shotPixelBtn", "aria-pressed"), "true")
                rendering = page.evaluate("getComputedStyle(document.getElementById('shotImg')).imageRendering")
                self.assertIn(rendering, ("pixelated", "crisp-edges"))

                # Matte cycling: neutral -> checker -> dark -> light -> neutral
                self.assertEqual(page.get_attribute("#shotFrame", "data-si-matte"), "neutral")
                for expected in ("checker", "dark", "light", "neutral"):
                    page.click("#shotMatteBtn")
                    self.assertEqual(page.get_attribute("#shotFrame", "data-si-matte"), expected)

                # Close via top-right [data-dismiss]
                page.locator("#shotDialog [data-dismiss]").first.click()
                self.assertFalse(page.is_visible("#shotDialog"))

                self.assertEqual(errors, [], f"Errors in theme {theme}: {errors}")
            finally:
                page.close()

    def test_compare_wipe_orientation_single_mode_peek_and_hint(self) -> None:
        page, errors = self._new_page("mint", width=1280, height=800)
        try:
            # Add a focusable trigger button to test focus restoration on close
            page.evaluate(
                """() => {
                  const btn = document.createElement('button');
                  btn.id = 'openTrigger';
                  btn.textContent = 'Open shot';
                  document.body.prepend(btn);
                  btn.focus();
                  window.openShotFixture(
                    [
                      { label: 'Before shot', url: '/img/square.png' },
                      { label: 'After shot', url: '/img/square_alt.png' }
                    ],
                    0, 1, 50
                  );
                }"""
            )
            self._wait_images_loaded(page)

            # 1) Compare wipe orientation at split=50: Left (0..50%) = Before, Right (50..100%) = After
            info_50 = page.evaluate(
                """() => {
                  const cmp = document.getElementById('shotCompare').getBoundingClientRect();
                  const ov = document.getElementById('shotOverlay');
                  const handle = document.getElementById('shotDividerHandle').getBoundingClientRect();
                  const bBadge = document.querySelector('.si-corner-badge--before').getBoundingClientRect();
                  const aBadge = document.querySelector('.si-corner-badge--after').getBoundingClientRect();
                  return {
                    inlineClip: ov.style.clipPath,
                    computedClip: getComputedStyle(ov).clipPath,
                    handleCenterX: handle.left + handle.width / 2,
                    cmpMidX: cmp.left + cmp.width * 0.5,
                    beforeLeft: bBadge.left,
                    afterLeft: aBadge.left,
                  };
                }"""
            )
            self.assertEqual(info_50["computedClip"], "inset(0px 0px 0px 50%)")
            self.assertAlmostEqual(info_50["handleCenterX"], info_50["cmpMidX"], delta=2.0)
            self.assertLess(info_50["beforeLeft"], info_50["afterLeft"])

            # Verify split=25 and split=75 wipe Left -> Right cleanly
            for val in (25, 75):
                page.locator("#shotSplit").fill(str(val))
                page.locator("#shotSplit").dispatch_event("input")
                clip = page.evaluate("getComputedStyle(document.getElementById('shotOverlay')).clipPath")
                self.assertEqual(clip, f"inset(0px 0px 0px {val}%)")

            # 2) Space peek in Compare mode preserves exact split value (35%)
            page.locator("#shotSplit").fill("35")
            page.locator("#shotSplit").dispatch_event("input")
            page.click("#shotFrame")
            page.keyboard.down("Space")
            page.wait_for_timeout(40)
            peek_cmp = page.evaluate(
                """() => ({
                  peek: document.getElementById('shotDialog').dataset.siPeek,
                  beforeOpacity: getComputedStyle(document.getElementById('shotImg')).opacity,
                  overlayOpacity: getComputedStyle(document.getElementById('shotOverlay')).opacity,
                  handleOpacity: getComputedStyle(document.getElementById('shotDividerHandle')).opacity,
                })"""
            )
            self.assertEqual(peek_cmp["peek"], "true")
            self.assertEqual(peek_cmp["beforeOpacity"], "1")
            self.assertEqual(peek_cmp["overlayOpacity"], "0")
            self.assertEqual(peek_cmp["handleOpacity"], "0")

            page.keyboard.up("Space")
            page.wait_for_timeout(40)
            after_peek_cmp = page.evaluate(
                """() => ({
                  peek: document.getElementById('shotDialog').dataset.siPeek || null,
                  split: document.getElementById('shotSplit').value,
                  clip: getComputedStyle(document.getElementById('shotOverlay')).clipPath,
                  overlayOpacity: getComputedStyle(document.getElementById('shotOverlay')).opacity,
                })"""
            )
            self.assertIsNone(after_peek_cmp["peek"])
            self.assertEqual(after_peek_cmp["split"], "35")
            self.assertEqual(after_peek_cmp["clip"], "inset(0px 0px 0px 35%)")
            self.assertEqual(after_peek_cmp["overlayOpacity"], "1")

            # 3) Single mode with pair loaded shows After 100% unclipped & Space peeks Before
            page.click('[data-si-mode="single"]')
            page.wait_for_timeout(60)
            single_state = page.evaluate(
                """() => ({
                  mode: document.getElementById('shotDialog').dataset.siMode,
                  clip: getComputedStyle(document.getElementById('shotOverlay')).clipPath,
                  beforeOpacity: getComputedStyle(document.getElementById('shotImg')).opacity,
                  overlayOpacity: getComputedStyle(document.getElementById('shotOverlay')).opacity,
                })"""
            )
            self.assertEqual(single_state["mode"], "single")
            self.assertEqual(single_state["clip"], "none")
            self.assertEqual(single_state["beforeOpacity"], "0")
            self.assertEqual(single_state["overlayOpacity"], "1")

            page.click("#shotFrame")
            page.keyboard.down("Space")
            page.wait_for_timeout(40)
            self.assertEqual(page.get_attribute("#shotDialog", "data-si-peek"), "true")
            self.assertEqual(page.evaluate("getComputedStyle(document.getElementById('shotImg')).opacity"), "1")
            self.assertEqual(page.evaluate("getComputedStyle(document.getElementById('shotOverlay')).opacity"), "0")
            self.assertTrue(page.is_visible(".si-corner-badge--before"))
            page.keyboard.up("Space")
            page.wait_for_timeout(40)
            self.assertIsNone(page.get_attribute("#shotDialog", "data-si-peek"))
            self.assertEqual(page.evaluate("getComputedStyle(document.getElementById('shotImg')).opacity"), "0")

            # 4) Keyboard shortcuts hint visible on desktop, hidden on narrow viewport
            self.assertTrue(page.is_visible("#shotKbdHint"))
            page.set_viewport_size({"width": 900, "height": 800})
            page.wait_for_timeout(60)
            self.assertFalse(page.is_visible("#shotKbdHint"))
            page.set_viewport_size({"width": 1280, "height": 800})

            # 5) Download button instant visual feedback
            page.click("#shotDownloadBtn")
            self.assertEqual(page.get_attribute("#shotDownloadBtn", "data-si-feedback"), "saved")

            # 6) Close restores focus cleanly to the opener trigger button
            page.locator("#shotDialog [data-dismiss]").first.click()
            page.wait_for_timeout(80)
            self.assertEqual(page.evaluate("document.activeElement?.id"), "openTrigger")

            self.assertEqual(errors, [])
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()
