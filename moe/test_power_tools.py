"""Unit and Playwright UI tests for cache_admin.py, power_tools.js, and power_tools.css."""
from __future__ import annotations

import functools
import http.server
import json
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

MOE_DIR = Path(__file__).resolve().parent
if str(MOE_DIR) not in sys.path:
    sys.path.insert(0, str(MOE_DIR))

import cache_admin  # noqa: E402

try:
    from playwright.sync_api import sync_playwright

    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False


def make_header(
    *,
    tag_byte: int = 0xAB,
    base_byte: int = 0xCD,
    tail_byte: int = 0xEF,
    length: int = 1234,
    skip: int = 64,
    pos: int = 42100,
    checksum: int = 0x11223344,
    kv_bytes: int = 870 * (1 << 20),
    header_crc: int = 0x55667788,
    shared: bool = True,
) -> bytes:
    """Build a synthetic 128-byte header matching src/worker/cache.rs:Entry::header()."""
    buf = bytearray(128)
    buf[0:32] = bytes([tag_byte]) * 32
    buf[32:64] = bytes([base_byte]) * 32
    buf[64:96] = bytes([tail_byte]) * 32
    struct.pack_into("<IIII", buf, 96, length, skip, pos, checksum)
    struct.pack_into("<QIB", buf, 112, kv_bytes, header_crc, 1 if shared else 0)
    return bytes(buf)


class CacheAdminTests(unittest.TestCase):
    def test_parse_slot_header_exact_layout(self) -> None:
        raw = make_header(
            tag_byte=0xA1,
            base_byte=0xB2,
            tail_byte=0xC3,
            length=500,
            skip=32,
            pos=16384,
            checksum=0xDEADBEEF,
            kv_bytes=1024 * 1024 * 512,
            header_crc=0xCAFEBABE,
            shared=True,
        )
        parsed = cache_admin.parse_slot_header(raw)
        self.assertEqual(parsed["tag"], "a1" * 32)
        self.assertEqual(parsed["base"], "b2" * 32)
        self.assertEqual(parsed["tail"], "c3" * 32)
        self.assertEqual(parsed["len"], 500)
        self.assertEqual(parsed["skip"], 32)
        self.assertEqual(parsed["pos"], 16384)
        self.assertEqual(parsed["sum"], 0xDEADBEEF)
        self.assertEqual(parsed["kvBytes"], 512 * (1 << 20))
        self.assertEqual(parsed["crc"], 0xCAFEBABE)
        self.assertTrue(parsed["shared"])

        raw_session = make_header(shared=False, pos=2048)
        self.assertFalse(cache_admin.parse_slot_header(raw_session)["shared"])
        self.assertEqual(cache_admin.parse_slot_header(raw_session)["pos"], 2048)

    def test_parse_slot_header_rejects_short_buffer(self) -> None:
        with self.assertRaises(ValueError):
            cache_admin.parse_slot_header(b"\x00" * 127)

    def test_resolve_cache_dir_and_limit(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"WARP_Q4_CACHE_DIR": "D:/custom_cache", "WARP_Q4_CACHE_MIB": "8192"},
            clear=False,
        ):
            self.assertEqual(cache_admin.resolve_cache_dir(), Path("D:/custom_cache/prefix-v1"))
            self.assertEqual(cache_admin.resolve_limit_mib(), 8192)

        with mock.patch.dict(
            os.environ,
            {"WARP_Q4_CACHE_DIR": "", "LOCALAPPDATA": "C:/Users/Test/AppData/Local", "WARP_Q4_CACHE_MIB": "999999"},
            clear=False,
        ):
            self.assertEqual(
                cache_admin.resolve_cache_dir(),
                Path("C:/Users/Test/AppData/Local/WarpDrive61/prefix-v1"),
            )
            self.assertEqual(cache_admin.resolve_limit_mib(), 65536)

    def test_live_budget(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ):
            os.environ.pop("WARP_Q4_CACHE_MIB", None)
            root = Path(tmp) / "prefix-v1"
            self.assertEqual(cache_admin.list_slots(root)["limitMiB"], 4096)
            self.assertEqual(cache_admin.set_budget(8192, root)["limitMiB"], 8192)
            for value in (True, "8192", -1, 0, 4097, 65000):
                with self.assertRaises(ValueError):
                    cache_admin.set_budget(value, root)
            with mock.patch.object(cache_admin, "list_slots", return_value={"totalBytes": 5 << 30}):
                with self.assertRaises(ValueError):
                    cache_admin.set_budget(4096, root)
            self.assertEqual((root / "limit-mib").read_bytes(), b"8192")
            os.environ["WARP_Q4_CACHE_MIB"] = "0"
            self.assertEqual(cache_admin.list_slots(root)["budgetsMiB"], [])
            self.assertEqual(cache_admin.resolve_limit_mib(root), 0)
            with self.assertRaises(ValueError):
                cache_admin.set_budget(12288, root)

    def test_list_pin_and_evict_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "prefix-v1"
            root.mkdir()

            # Slot 0: older, shared, has prev
            s0 = root / "slot-0.snap"
            s0.write_bytes(make_header(tag_byte=0x11, pos=42100, kv_bytes=1000, shared=True) + b"x" * 72)
            (root / "slot-0.kv").write_bytes(b"k" * 1000)
            (root / "slot-0.prev").write_bytes(b"p" * 200)
            old_ts = time.time() - 600
            os.utime(s0, (old_ts, old_ts))

            # Slot 3: newer, session, no prev
            s3 = root / "slot-3.snap"
            s3.write_bytes(make_header(tag_byte=0x22, pos=8192, kv_bytes=500, shared=False))
            (root / "slot-3.kv").write_bytes(b"k" * 500)

            listing = cache_admin.list_slots(root)
            self.assertEqual(listing["slotCount"], 2)
            self.assertEqual([s["slot"] for s in listing["slots"]], [3, 0])
            self.assertEqual(listing["totalBytes"], (200 + 1000 + 200) + (128 + 500))

            s0_info = next(s for s in listing["slots"] if s["slot"] == 0)
            self.assertTrue(s0_info["shared"])
            self.assertTrue(s0_info["hasPrev"])
            self.assertFalse(s0_info["pinned"])
            self.assertEqual(s0_info["tokens"], 42100)
            self.assertEqual(s0_info["tagPrefix"], "11" * 6)

            # Pin slot 0 -> moves to front ahead of newer slot 3
            pinned = cache_admin.toggle_pin(0, cache_dir=root)
            self.assertEqual([s["slot"] for s in pinned["slots"]], [0, 3])
            self.assertTrue((root / "slot-0.pin").is_file())
            self.assertTrue(pinned["slots"][0]["pinned"])

            # Explicit unpin
            unpinned = cache_admin.toggle_pin(0, pinned=False, cache_dir=root)
            self.assertFalse((root / "slot-0.pin").exists())
            self.assertEqual([s["slot"] for s in unpinned["slots"]], [3, 0])

            # Validation errors
            for bad in (-1, 12, 99, True, "0"):
                with self.assertRaises(ValueError):
                    cache_admin.toggle_pin(bad, cache_dir=root)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    cache_admin.evict_slot(bad, cache_dir=root)  # type: ignore[arg-type]
            with self.assertRaises(FileNotFoundError):
                cache_admin.toggle_pin(5, cache_dir=root)

            # Busy refusal
            with self.assertRaises(ValueError):
                cache_admin.evict_slot(0, cache_dir=root, busy=True)
            self.assertTrue(s0.is_file())

            # Pin then evict removes snap, kv, prev, and pin
            cache_admin.toggle_pin(0, pinned=True, cache_dir=root)
            after_evict = cache_admin.evict_slot(0, cache_dir=root, busy=False)
            self.assertEqual(after_evict["slotCount"], 1)
            for ext in ("snap", "kv", "prev", "pin"):
                self.assertFalse((root / f"slot-0.{ext}").exists())


FIXTURE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Power Tools Fixture</title>
  <link rel="stylesheet" href="/power_tools.css">
</head>
<body>
  <div id="workspaceActions"></div>
  <dialog id="preferences"><h3>Appearance</h3></dialog>
  <button id="engineOpen" type="button">Engine</button>
  <dialog id="engineDialog">
    <form id="engineForm">
      <div class="engineTitle"><h2>Local engine</h2></div>
      <details><summary>Worker log and launch flags</summary><pre id="engineLog"></pre></details>
      <footer><button type="button" id="restartModel">Save & reload</button></footer>
    </form>
  </dialog>
  <dialog id="commandDialog">
    <h2>Commands</h2>
    <input id="commandSearch" placeholder="Search commands">
    <div id="commandResults"></div>
  </dialog>
  <script>
    window.__mockCalls = [];
    window.__limit = 4096;
    window.__mockSlots = [
      { slot: 0, tokens: 42100, kvBytes: 870 * 1048576, totalBytes: 870 * 1048576, shared: true, pinned: false, hasPrev: true, modifiedAt: 1000, tagPrefix: 'abcdef123456' },
      { slot: 2, tokens: 8192, kvBytes: 120 * 1048576, totalBytes: 120 * 1048576, shared: false, pinned: true, hasPrev: false, modifiedAt: 900, tagPrefix: '123456abcdef' }
    ];
    window.__warpAsk = async (action, body = {}) => {
      window.__mockCalls.push({ action, body });
      if (action === 'cache_budget') window.__limit = body.mib;
      if (action === 'cache_pin') {
        const target = window.__mockSlots.find(s => s.slot === body.slot);
        if (target) target.pinned = Boolean(body.pinned);
      } else if (action === 'cache_evict') {
        window.__mockSlots = window.__mockSlots.filter(s => s.slot !== body.slot);
      }
      window.__mockSlots.sort((a, b) => (Number(b.pinned) - Number(a.pinned)) || (b.modifiedAt - a.modifiedAt));
      return {
        dir: 'C:/cache/prefix-v1',
        limitMiB: window.__limit,
        budgetsMiB: [4096, 8192],
        totalBytes: window.__mockSlots.reduce((sum, s) => sum + s.totalBytes, 0),
        slotCount: window.__mockSlots.length,
        slots: structuredClone(window.__mockSlots)
      };
    };
    const dlg = document.getElementById('commandDialog');
    const search = document.getElementById('commandSearch');
    const results = document.getElementById('commandResults');
    function renderBase() {
      results.replaceChildren();
      const b = document.createElement('button');
      b.textContent = 'New chat';
      results.append(b);
    }
    search.addEventListener('input', renderBase);
    window.__openPalette = () => { search.value = ''; renderBase(); dlg.showModal(); search.focus(); };
    document.getElementById('engineOpen').addEventListener('click', () => {
      const ed = document.getElementById('engineDialog');
      if (!ed.open) ed.showModal();
    });
    window.__events = [];
    document.addEventListener('warp:reasoning', e => window.__events.push({ type: 'reasoning', detail: e.detail }));
    document.addEventListener('warp:alert', e => window.__events.push({ type: 'alert', detail: e.detail }));
  </script>
  <script src="/power_tools.js"></script>
</body>
</html>
"""


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/fixture.html":
            raw = FIXTURE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass


@unittest.skipUnless(HAS_PLAYWRIGHT, "playwright not installed")
class PowerToolsUITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler = functools.partial(_QuietHandler, directory=str(MOE_DIR / "ui"))
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_ssd_cache_alerts_and_command_palette(self) -> None:
        url = f"http://127.0.0.1:{self.port}/fixture.html"
        with sync_playwright() as p:
            browser = None
            last_err: Exception | None = None
            for kwargs in ({}, {"channel": "chrome"}, {"channel": "msedge"}):
                try:
                    browser = p.chromium.launch(**kwargs)
                    break
                except Exception as exc:
                    last_err = exc
            if browser is None:
                self.skipTest(f"No Chromium/Chrome/Edge browser available for Playwright: {last_err}")
            page = browser.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(url, wait_until="networkidle")

            # 1. SSD Cache section placed before Worker log details
            order = page.evaluate(
                """() => {
                    const ed = document.getElementById('engineDialog');
                    const details = Array.from(ed.querySelectorAll('details'));
                    return details.map(d => d.id || d.querySelector('summary')?.textContent);
                }"""
            )
            self.assertEqual(order[0], "ssdCacheSection")
            self.assertIn("Worker log", order[1])

            # Open engineDialog -> expands SSD cache -> loads cache_slots
            page.click("#engineOpen")
            page.click("#ssdCacheSection > summary")
            page.wait_for_selector(".ssdCacheRow")
            rows = page.locator(".ssdCacheRow")
            self.assertEqual(rows.count(), 2)
            # Pinned slot 2 appears first
            self.assertIn("Slot 2", rows.nth(0).inner_text())
            self.assertIn("42,100 tok", rows.nth(1).inner_text())
            self.assertIn("870 MiB", rows.nth(1).inner_text())
            self.assertIn("Shared", rows.nth(1).inner_text())

            page.select_option("#ssdCacheLimit", "8192")
            page.wait_for_function("() => document.querySelector('.ssdCacheMetaText').textContent.includes('8.00 GiB')")
            self.assertEqual(page.locator("#ssdCacheLimit").input_value(), "8192")

            # Pin slot 0
            rows.nth(1).locator(".ssdPinBtn").click()
            page.wait_for_function(
                "() => window.__mockCalls.some(c => c.action === 'cache_pin' && c.body.slot === 0 && c.body.pinned === true)"
            )
            # Evict slot 2
            page.locator('.ssdCacheRow[data-slot="2"] .ssdEvictBtn').click()
            page.wait_for_function("() => document.querySelectorAll('.ssdCacheRow').length === 1")
            self.assertEqual(page.locator(".ssdCacheRow").count(), 1)

            # Close modal before interacting with toolbar
            page.evaluate("() => document.getElementById('engineDialog').close()")

            # 2. Alerts persistence & notify()
            initial = page.evaluate("() => window.warpAlerts.get()")
            self.assertEqual(initial, {"sound": True, "desktop": False})
            page.click("#alertToggleButton")
            saved = page.evaluate("() => JSON.parse(localStorage.getItem('warpAlerts'))")
            self.assertEqual(saved["sound"], False)
            page.evaluate("() => window.warpAlerts.notify('approval', 'Approval needed', 'Run pytest')")
            alert_ev = page.evaluate("() => window.__events.find(e => e.type === 'alert')")
            self.assertEqual(alert_ev["detail"]["kind"], "approval")

            # Reload and verify persistence
            page.reload(wait_until="networkidle")
            self.assertEqual(page.evaluate("() => window.warpAlerts.get().sound"), False)

            # 3. Extended Command Palette search & invocation
            page.evaluate("() => window.__openPalette()")
            page.fill("#commandSearch", "Reasoning: High")
            page.wait_for_selector("#commandResults .powerCmd")
            self.assertEqual(page.locator("#commandResults .powerCmd").count(), 1)
            page.locator("#commandResults .powerCmd").first.click()
            reasoning_ev = page.evaluate("() => window.__events.find(e => e.type === 'reasoning')")
            self.assertEqual(reasoning_ev["detail"]["budget"], 4096)

            # Toggle sound via palette
            page.evaluate("() => window.__openPalette()")
            page.fill("#commandSearch", "Alerts: Toggle sound")
            page.wait_for_selector("#commandResults .powerCmd")
            page.locator("#commandResults .powerCmd").first.click()
            self.assertEqual(page.evaluate("() => window.warpAlerts.get().sound"), True)

            # Open SSD prefix cache via palette
            page.evaluate("() => window.__openPalette()")
            page.fill("#commandSearch", "Inspect SSD prefix cache")
            page.wait_for_selector("#commandResults .powerCmd")
            page.locator("#commandResults .powerCmd").first.click()
            self.assertTrue(page.evaluate("() => document.getElementById('engineDialog').open"))
            self.assertTrue(page.evaluate("() => document.getElementById('ssdCacheSection').open"))

            self.assertEqual(errors, [])
            browser.close()


if __name__ == "__main__":
    unittest.main()
