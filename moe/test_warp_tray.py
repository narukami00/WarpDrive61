"""Offline unit tests for WarpDrive61 Windows System Tray Controller.

Strictly zero side effects: never touches live port 8787, GPU, WSL, or real registry.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from PIL import Image

MOE_DIR = Path(__file__).resolve().parent
if str(MOE_DIR) not in sys.path:
    sys.path.insert(0, str(MOE_DIR))

import warp_tray as wt


class _MockKey:
    def __init__(self, store: dict[str, str]):
        self._store = store

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _MockWinreg:
    HKEY_CURRENT_USER = object()
    KEY_READ = 1
    KEY_SET_VALUE = 2
    REG_SZ = 1

    def __init__(self):
        self.store: dict[str, str] = {}

    def OpenKey(self, root, subkey, reserved, access):
        assert root is self.HKEY_CURRENT_USER
        assert subkey == wt.STARTUP_REG_PATH
        return _MockKey(self.store)

    def QueryValueEx(self, key: _MockKey, name: str):
        if name not in key._store:
            raise FileNotFoundError(name)
        return key._store[name], self.REG_SZ

    def SetValueEx(self, key: _MockKey, name: str, reserved: int, typ: int, value: str):
        key._store[name] = value

    def DeleteValue(self, key: _MockKey, name: str):
        if name not in key._store:
            raise FileNotFoundError(name)
        del key._store[name]


class TestStateAndTooltip(unittest.TestCase):
    def test_classify_all_five_states(self):
        cases = [
            (
                "ready_all",
                wt.TraySnapshot(server_up=True, status="ready", bridge_ok=True, gateway_ok=True),
            ),
            (
                "ready",
                wt.TraySnapshot(server_up=True, status="ready", bridge_ok=True, gateway_ok=False),
            ),
            (
                "ready",
                wt.TraySnapshot(server_up=True, status="ready", bridge_ok=False, gateway_ok=True),
            ),
            (
                "busy",
                wt.TraySnapshot(server_up=True, status="loading"),
            ),
            (
                "busy",
                wt.TraySnapshot(server_up=True, status="ready", working=True),
            ),
            (
                "busy",
                wt.TraySnapshot(server_up=True, status="ready", changing=True),
            ),
            (
                "busy",
                wt.TraySnapshot(server_up=True, status="ready", encoding=True),
            ),
            (
                "busy",
                wt.TraySnapshot(server_up=False, status="stopped", starting_all=True),
            ),
            (
                "idle",
                wt.TraySnapshot(server_up=False, status="stopped"),
            ),
            (
                "idle",
                wt.TraySnapshot(server_up=True, status="offline"),
            ),
            (
                "error",
                wt.TraySnapshot(server_up=False, status="stopped", error="model missing"),
            ),
        ]
        for expected, snap in cases:
            with self.subTest(expected=expected, snap=snap):
                self.assertEqual(wt.classify_state(snap), expected)

    def test_tooltip_formatting_and_clamp(self):
        samples = [
            wt.TraySnapshot(
                server_up=True,
                status="ready",
                model="qwen4",
                context=81920,
                tok_s=31.4,
                vram_used_mb=6963,
                vram_total_mb=8192,
                gpu_temp_c=48,
                bridge_ok=True,
                gateway_ok=True,
            ),
            wt.TraySnapshot(
                server_up=True,
                status="ready",
                model="qwen4",
                context=81920,
                tok_s=28.0,
                vram_used_mb=6963,
                vram_total_mb=8192,
                gpu_temp_c=50,
            ),
            wt.TraySnapshot(
                server_up=True,
                status="loading",
                model="qwen4",
                context=81920,
                vram_used_mb=6144,
                vram_total_mb=8192,
                gpu_temp_c=49,
            ),
            wt.TraySnapshot(
                server_up=False,
                status="stopped",
                vram_used_mb=512,
                vram_total_mb=8192,
                gpu_temp_c=44,
            ),
            wt.TraySnapshot(
                server_up=True,
                status="offline",
                vram_used_mb=512,
                vram_total_mb=8192,
                gpu_temp_c=44,
            ),
            wt.TraySnapshot(
                error="X" * 300,
                vram_used_mb=512,
                vram_total_mb=8192,
                gpu_temp_c=44,
            ),
        ]
        for snap in samples:
            tip = wt.format_tooltip(snap)
            self.assertTrue(tip.startswith("WarpDrive61"))
            self.assertLessEqual(len(tip), wt.TOOLTIP_MAX_LEN)
            self.assertNotIn("\n", tip)
            self.assertNotIn("\r", tip)

        self.assertIn("Sunna ON", wt.format_tooltip(samples[0]))
        self.assertIn("Qwen4 35B (80K)", wt.format_tooltip(samples[0]))
        self.assertIn("31.4 t/s", wt.format_tooltip(samples[0]))
        self.assertIn("Sunna OFF", wt.format_tooltip(samples[1]))
        self.assertIn("Loading", wt.format_tooltip(samples[2]))
        self.assertIn("Stopped", wt.format_tooltip(samples[3]))
        self.assertIn("Unloaded", wt.format_tooltip(samples[4]))
        self.assertIn("Error:", wt.format_tooltip(samples[5]))

    def test_gemma4_tooltip_and_launch_command(self):
        snap_ready = wt.TraySnapshot(
            server_up=True,
            status="ready",
            model="gemma4",
            context=16384,
            tok_s=40.2,
            vram_used_mb=5120,
            vram_total_mb=8192,
            gpu_temp_c=52,
        )
        tip = wt.format_tooltip(snap_ready)
        self.assertIn("Gemma 4 E4B (16K)", tip)
        self.assertIn("40.2 t/s", tip)
        self.assertLessEqual(len(tip), wt.TOOLTIP_MAX_LEN)

        snap_loading = wt.TraySnapshot(server_up=True, status="loading", model="gemma4", context=16384)
        self.assertIn("Loading Gemma 4", wt.format_tooltip(snap_loading))

        cmd = wt.gemma4_launch_command(port=8787, ctx=16384, py_exe="python.exe")
        self.assertEqual(
            cmd,
            ["python.exe", "-u", str(wt.MOE_DIR / "server.py"), "--gemma4", "--ctx", "16384", "--no-browser", "--port", "8787"],
        )

    def test_gemma4_context_menu_item_present(self):
        if wt.win32gui is None:
            self.skipTest("pywin32 unavailable")
        import win32gui_struct

        menu = wt.build_context_menu(wt.TraySnapshot(port=8787), startup_on=False)
        try:
            items = []
            for i in range(wt.win32gui.GetMenuItemCount(menu)):
                item_id = wt.win32gui.GetMenuItemID(menu, i)
                if item_id == wt.CMD_START_GEMMA4:
                    buf, _ = win32gui_struct.EmptyMENUITEMINFO()
                    wt.win32gui.GetMenuItemInfo(menu, i, True, buf)
                    info = win32gui_struct.UnpackMENUITEMINFO(buf)
                    items.append(info.text)
            self.assertEqual(items, ["Start Light Mode (Gemma 4 E4B)"])
        finally:
            wt.win32gui.DestroyMenu(menu)


class TestIcons(unittest.TestCase):
    def test_render_pil_and_ico_all_states(self):
        import brand_icon

        self.assertEqual(brand_icon.DEFAULT_BRAND, "supernova")
        for st in wt.TRAY_STATES:
            with self.subTest(state=st):
                img = wt.render_state_pil(st, size=64)
                self.assertEqual(img.mode, "RGBA")
                self.assertEqual(img.size, (64, 64))
                alpha_min, alpha_max = img.getchannel("A").getextrema()
                self.assertEqual(alpha_max, 255)
                self.assertLess(alpha_min, 255)  # rounded corners have transparent alpha

                raw = wt.render_icon_ico_bytes(st)
                self.assertGreater(len(raw), 500)
                # ICO magic header: 00 00 01 00
                self.assertEqual(raw[:4], b"\x00\x00\x01\x00")
                parsed = Image.open(io.BytesIO(raw))
                self.assertEqual(parsed.format, "ICO")

    def test_ensure_icon_file_in_tempdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = wt.ensure_icon_file("ready_all", icon_dir=Path(tmp))
            self.assertTrue(p.is_file())
            self.assertEqual(p.name, "warp61-ready_all.ico")
            self.assertGreater(p.stat().st_size, 500)


class TestPathsAndRegistry(unittest.TestCase):
    def test_find_qwen4_paths_primary_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_fb = root / "fallback"
            p_dir = fake_home / ".lmstudio" / "models" / wt.MODEL_REL_DIR
            f_dir = fake_fb / wt.MODEL_REL_DIR
            p_dir.mkdir(parents=True)
            f_dir.mkdir(parents=True)

            # Empty dirs -> None, None
            body, table = wt.find_qwen4_paths(home=fake_home, fallback_root=fake_fb)
            self.assertIsNone(body)
            self.assertIsNone(table)

            # Body in primary, table in fallback
            (p_dir / wt.MODEL_BODY_NAME).write_bytes(b"body")
            (f_dir / wt.MODEL_TABLE_NAME).write_bytes(b"table")
            body, table = wt.find_qwen4_paths(home=fake_home, fallback_root=fake_fb)
            self.assertEqual(body, p_dir / wt.MODEL_BODY_NAME)
            self.assertEqual(table, f_dir / wt.MODEL_TABLE_NAME)

            # Primary wins when both exist
            (p_dir / wt.MODEL_TABLE_NAME).write_bytes(b"table-primary")
            _, table = wt.find_qwen4_paths(home=fake_home, fallback_root=fake_fb)
            self.assertEqual(table, p_dir / wt.MODEL_TABLE_NAME)

    def test_win_to_wsl_path(self):
        self.assertEqual(
            wt.win_to_wsl_path(r"F:\__Projects\_Research\Warp Drive 61\moe\start-warp61-bridge.sh"),
            "/mnt/f/__Projects/_Research/Warp Drive 61/moe/start-warp61-bridge.sh",
        )

    def test_startup_registry_helpers_mocked(self):
        reg = _MockWinreg()
        fake_vbs = Path(r"F:\Example\WarpDrive61-Tray.vbs")
        self.assertFalse(wt.is_startup_enabled(winreg_mod=reg))
        self.assertTrue(wt.set_startup_enabled(True, vbs_path=fake_vbs, winreg_mod=reg))
        self.assertTrue(wt.is_startup_enabled(winreg_mod=reg))
        self.assertIn(str(fake_vbs), reg.store[wt.STARTUP_REG_NAME])
        self.assertFalse(wt.set_startup_enabled(False, vbs_path=fake_vbs, winreg_mod=reg))
        self.assertFalse(wt.is_startup_enabled(winreg_mod=reg))
        # Deleting when absent must stay a clean no-op
        self.assertFalse(wt.set_startup_enabled(False, vbs_path=fake_vbs, winreg_mod=reg))


class TestHttpControlHelpers(unittest.TestCase):
    def setUp(self):
        self.token = "a" * 64
        self.seen: list[tuple[str, str, dict, str]] = []
        self.status_mode = "ready"
        self.shutdown_code = 200
        self.unload_code = 200
        parent = self

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _send_json(self, code: int, obj: dict):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    return self._send_json(
                        200,
                        {
                            "status": parent.status_mode,
                            "model": "qwen4",
                            "context": 81920,
                            "nativeVision": True,
                            "last": {"tok_s": 30.5},
                            "working": False,
                            "goalActive": False,
                            "changing": False,
                            "encoding": None,
                        },
                    )
                if self.path == "/":
                    html = f"<html><script>const token='{parent.token}'</script></html>".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8", "replace")
                parent.seen.append((self.command, self.path, dict(self.headers), body))
                if self.path == "/shutdown":
                    if self.headers.get("X-Warp-Control") != "shutdown":
                        return self._send_json(403, {"error": {"message": "missing header"}})
                    if parent.shutdown_code != 200:
                        return self._send_json(parent.shutdown_code, {"error": {"message": "Stop generation first"}})
                    return self._send_json(200, {"status": "stopping"})
                if self.path == "/control/unload":
                    if self.headers.get("X-Warp-Session") != parent.token:
                        return self._send_json(403, {"error": {"message": "bad session"}})
                    if self.headers.get("Origin") != f"http://{self.headers.get('Host')}":
                        return self._send_json(403, {"error": {"message": "bad origin"}})
                    if parent.unload_code != 200:
                        return self._send_json(parent.unload_code, {"error": {"message": "Worker busy"}})
                    parent.status_mode = "offline"
                    return self._send_json(200, {"status": "offline"})
                if self.path == "/control/engine":
                    return self._send_json(200, {"config": {"ctx": 81920, "threads": 8, "batch": 0, "gpu": -1, "expert_cache": False, "lazy": False}})
                if self.path == "/control/reload":
                    if self.headers.get("X-Warp-Session") != parent.token:
                        return self._send_json(403, {"error": {"message": "bad session"}})
                    return self._send_json(200, {"status": "loading"})
                self._send_json(404, {"error": {"message": "unknown"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_probe_health_success(self):
        ok, data, err = wt.probe_health(self.port)
        self.assertTrue(ok)
        self.assertEqual(err, "")
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["context"], 81920)
        self.assertTrue(data["nativeVision"])

    def test_unload_and_reload_model(self):
        ok, msg = wt.unload_model(self.port)
        self.assertTrue(ok)
        self.assertIn("VRAM", msg)
        self.assertEqual(self.status_mode, "offline")

        ok2, msg2 = wt.reload_model(self.port)
        self.assertTrue(ok2)
        self.assertIn("Loading", msg2)

    def test_stop_server_ok_and_busy(self):
        self.shutdown_code = 409
        ok, msg = wt.stop_server(self.port)
        self.assertFalse(ok)
        self.assertIn("Stop generation first", msg)

        self.shutdown_code = 200
        ok2, msg2 = wt.stop_server(self.port)
        self.assertTrue(ok2)
        self.assertIn("stopping", msg2.lower())


class TestSelfTestSubprocess(unittest.TestCase):
    def test_cli_self_test_exits_zero(self):
        res = subprocess.run(
            [sys.executable, str(MOE_DIR / "warp_tray.py"), "--self-test"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
        self.assertIn("self-test OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
