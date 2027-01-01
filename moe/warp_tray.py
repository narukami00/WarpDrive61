"""Pure-Windows system tray controller for WarpDrive61 (Qwen4 + WSL2 Sunna).

Zero extra pip dependencies: uses Python stdlib, Pillow, and pywin32 directly.
Runs invisibly under pythonw.exe via WarpDrive61-Tray.vbs.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass, field
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback for import safety
    winreg = None

from PIL import Image, ImageDraw

try:
    import win32api
    import win32con
    import win32event
    import win32gui
    import winerror
except ImportError:  # pragma: no cover - allows pure-logic imports without pywin32
    win32api = None
    win32con = None
    win32event = None
    win32gui = None
    winerror = None


# ---------------------------------------------------------------------------
# Constants & paths
# ---------------------------------------------------------------------------

APP_NAME = "WarpDrive61"
DEFAULT_PORT = 8787
MUTEX_NAME = "Local\\WarpDrive61TrayMutex"
STARTUP_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_REG_NAME = "WarpDrive61Tray"
TOOLTIP_MAX_LEN = 127
BALLOON_TITLE_MAX_LEN = 63
BALLOON_TEXT_MAX_LEN = 255

HEALTH_INTERVAL_S = 3.5
GPU_INTERVAL_S = 8.0
WSL_INTERVAL_S = 20.0
SUNNA_GATEWAY_PID_FILE = "$HOME/.hermes/profiles/warp61/gateway.pid"

MODEL_REL_DIR = Path("huihui-ai") / "Huihui-Qwen4-35B-A3B-abliterated-GGUF"
MODEL_BODY_NAME = "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
MODEL_TABLE_NAME = "Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
GEMMA4_DEFAULT_CTX = 16384
GEMMA4_MODEL_REL_DIR = Path("llmfan46") / "gemma-4-E4B-it-ultra-uncensored-heretic-GGUF"
GEMMA4_MODEL_NAME = "gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf"
DEFAULT_FALLBACK_MODELS_DIR = Path(r"F:\AI Models")

MOE_DIR = Path(__file__).resolve().parent
REPO_ROOT = MOE_DIR.parent
PASCAL_EXE_PATH = REPO_ROOT / "pascal" / "target" / "release" / "pascal.exe"
VBS_LAUNCHER = REPO_ROOT / "WarpDrive61-Tray.vbs"
TARGET_DIR = MOE_DIR / "target"
ICON_DIR = TARGET_DIR / "tray-icons"
SERVER_LOG_PATH = TARGET_DIR / "tray-server.log"
BRIDGE_SCRIPT = MOE_DIR / "start-warp61-bridge.sh"
GATEWAY_SCRIPT = MOE_DIR / "start-warp61-gateway.sh"

TRAY_STATES = ("ready_all", "ready", "busy", "idle", "error")
STATE_DOT_COLORS = {
    "ready_all": (52, 211, 153, 255),  # emerald
    "ready": (34, 211, 238, 255),      # cyan
    "busy": (251, 191, 36, 255),       # amber
    "idle": (148, 163, 184, 255),      # slate
    "error": (248, 113, 113, 255),     # red
}
ICO_SIZES = (16, 24, 32, 48, 64)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

# Custom Win32 messages (only meaningful when win32con is present)
WM_APP = 0x8000
WM_TRAY_CALLBACK = WM_APP + 20
WM_TRAY_REFRESH = WM_APP + 21
WM_TRAY_NOTIFY = WM_APP + 22

# Menu command IDs
CMD_START_ALL = 1001
CMD_OPEN_UI = 1002
CMD_OPEN_WORK = 1003
CMD_START_GEMMA4 = 1004
CMD_LOAD_SERVER = 1010
CMD_UNLOAD_MODEL = 1011
CMD_STOP_SERVER = 1012
CMD_ENSURE_SUNNA = 1020
CMD_RESTART_BRIDGE = 1021
CMD_OPEN_SUNNA_CLI = 1022
CMD_VIEW_GATEWAY_LOG = 1023
CMD_RESTART_SUNNA_GATEWAY = 1024
CMD_OPEN_FOLDER = 1030
CMD_OPEN_LOG = 1031
CMD_REFRESH_NOW = 1032
CMD_TOGGLE_STARTUP = 1033
CMD_QUIT_KEEP = 1090
CMD_QUIT_STOP = 1091

TOKEN_RE = re.compile(r"const token='([0-9a-f]{64})'")


# ---------------------------------------------------------------------------
# Snapshot, state classification, and tooltip formatting
# ---------------------------------------------------------------------------

@dataclass
class TraySnapshot:
    port: int = DEFAULT_PORT
    server_up: bool = False
    status: str = "stopped"
    model: str = ""
    context: int = 0
    native_vision: bool = False
    tok_s: float | None = None
    working: bool = False
    goal_active: bool = False
    changing: bool = False
    encoding: bool = False
    starting_all: bool = False
    bridge_ok: bool = False
    gateway_ok: bool = False
    wsl_available: bool = True
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None
    gpu_temp_c: int | None = None
    gpu_util_pct: int | None = None
    error: str = ""
    updated_at: float = field(default_factory=time.time)

    def copy(self) -> "TraySnapshot":
        return TraySnapshot(**self.__dict__)


def classify_state(snap: TraySnapshot | dict) -> str:
    """Classify runtime snapshot into one of the 5 tray icon states."""
    if isinstance(snap, dict):
        get = snap.get
    else:
        get = lambda k, d=None: getattr(snap, k, d)

    server_up = bool(get("server_up", False))
    status = str(get("status", "stopped") or "stopped").lower()
    error = str(get("error", "") or "").strip()
    busy = bool(
        get("starting_all", False)
        or get("changing", False)
        or get("working", False)
        or get("goal_active", False)
        or get("encoding", False)
        or status in ("loading", "generating", "starting", "reloading")
    )

    if busy:
        return "busy"
    if error:
        return "error"
    if server_up and status == "ready":
        if get("bridge_ok", False) and get("gateway_ok", False):
            return "ready_all"
        return "ready"
    return "idle"


def _fmt_ctx(ctx: int) -> str:
    if not ctx or ctx <= 0:
        return ""
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    if ctx >= 1000:
        return f"{round(ctx / 1000)}K"
    return str(ctx)


def _fmt_model_label(model: str, ctx: int) -> str:
    m = (model or "").strip().lower()
    if m == "qwen4":
        base = "Qwen4 35B"
    elif m == "gemma4":
        base = "Gemma 4 E4B"
    elif m == "cyber-tiel":
        base = "Cyber-Tiel"
    elif m:
        base = model.strip()
    else:
        base = "Model"
    ctx_s = _fmt_ctx(ctx)
    return f"{base} ({ctx_s})" if ctx_s else base


def _fmt_vram_short(used_mb: int | None, total_mb: int | None) -> str:
    if used_mb is None or total_mb is None or total_mb <= 0:
        return ""
    return f"{used_mb / 1024.0:.1f}/{total_mb / 1024.0:.1f}G"


def _fmt_gpu_segment(snap: TraySnapshot, include_idle_label: bool = False) -> str:
    vram = _fmt_vram_short(snap.vram_used_mb, snap.vram_total_mb)
    temp = f"{snap.gpu_temp_c}C" if snap.gpu_temp_c is not None else ""
    if vram and temp:
        prefix = "GPU Idle " if include_idle_label else "VRAM "
        return f"{prefix}{vram} {temp}"
    if vram:
        prefix = "GPU Idle " if include_idle_label else "VRAM "
        return f"{prefix}{vram}"
    if temp:
        return f"GPU {temp}"
    return ""


def _clamp_win_text(text: str, max_len: int) -> str:
    cleaned = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    if len(cleaned) <= max_len:
        return cleaned
    if max_len <= 1:
        return cleaned[:max_len]
    return cleaned[: max_len - 1].rstrip() + "\u2026"


def format_sunna_gateway_status(snap: TraySnapshot) -> str:
    """Format the Sunna (warp61) Telegram gateway status label for tray menus."""
    if not snap.wsl_available:
        return "Sunna Telegram: WSL Unavailable"
    if snap.gateway_ok:
        return "Sunna Telegram: Online"
    return "Sunna Telegram: Offline"


def _fmt_sunna_tooltip_tag(snap: TraySnapshot) -> str:
    if snap.bridge_ok and snap.gateway_ok:
        return "Sunna ON"
    if snap.gateway_ok:
        return "Sunna TG ON"
    return "Sunna OFF"


def format_tooltip(snap: TraySnapshot) -> str:
    """Build compact status tooltip strictly clamped to <= 127 chars."""
    state = classify_state(snap)
    sunna_tag = _fmt_sunna_tooltip_tag(snap)

    if state == "error":
        gpu = _fmt_gpu_segment(snap, include_idle_label=False)
        err_short = snap.error.strip()[:56]
        parts = [APP_NAME, f"Error: {err_short}"]
        if gpu:
            parts.append(gpu)
        return _clamp_win_text(" \u00b7 ".join(parts), TOOLTIP_MAX_LEN)

    if state == "busy":
        if snap.starting_all:
            label = "Starting All\u2026"
        elif snap.changing:
            label = "Reloading\u2026"
        elif snap.encoding:
            label = "Encoding Image\u2026"
        elif snap.status == "loading":
            label = (
                "Loading Gemma 4\u2026"
                if (snap.model or "").strip().lower() == "gemma4"
                else "Loading Qwen4\u2026"
            )
        elif snap.goal_active:
            label = "Running Goal\u2026"
        elif snap.working:
            label = "Working\u2026"
        else:
            label = "Generating\u2026"
        parts = [APP_NAME, label]
        gpu = _fmt_gpu_segment(snap, include_idle_label=False)
        if gpu:
            parts.append(gpu)
        return _clamp_win_text(" \u00b7 ".join(parts), TOOLTIP_MAX_LEN)

    if state in ("ready_all", "ready"):
        parts = [APP_NAME, _fmt_model_label(snap.model, snap.context)]
        if snap.tok_s is not None and snap.tok_s > 0:
            parts.append(f"{snap.tok_s:.1f} t/s")
        gpu = _fmt_gpu_segment(snap, include_idle_label=False)
        if gpu:
            parts.append(gpu)
        parts.append(sunna_tag)
        return _clamp_win_text(" \u00b7 ".join(parts), TOOLTIP_MAX_LEN)

    # idle (stopped or unloaded)
    status_label = "Unloaded" if (snap.server_up and snap.status == "offline") else "Stopped"
    parts = [APP_NAME, status_label]
    gpu = _fmt_gpu_segment(snap, include_idle_label=True)
    if gpu:
        parts.append(gpu)
    else:
        parts.append("GPU Free")
    if snap.gateway_ok or snap.wsl_available:
        parts.append(sunna_tag)
    return _clamp_win_text(" \u00b7 ".join(parts), TOOLTIP_MAX_LEN)


# ---------------------------------------------------------------------------
# Brand icon rendering & native .ico generation
# ---------------------------------------------------------------------------

def _render_alcubierre_fallback(state: str, size: int = 64) -> Image.Image:
    """Crisp built-in Alcubierre Ring geometric mark with state indicator dot."""
    st = state if state in TRAY_STATES else "idle"
    dot_color = STATE_DOT_COLORS[st]

    # Supersample at 4x (min 256px) for razor-sharp anti-aliasing down to 16x16.
    scale = 4
    canvas_size = max(256, size * scale)
    img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    pad = int(canvas_size * 0.04)
    radius = int(canvas_size * 0.22)
    bg_box = [pad, pad, canvas_size - pad - 1, canvas_size - pad - 1]
    draw.rounded_rectangle(
        bg_box,
        radius=radius,
        fill=(14, 19, 28, 255),
        outline=(51, 65, 85, 255),
        width=max(2, canvas_size // 42),
    )

    # Alcubierre outer warp field glow ring (drawn on a layer and rotated).
    ring_layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ring_layer, "RGBA")
    cx = cy = canvas_size // 2

    rx_outer = int(canvas_size * 0.34)
    ry_outer = int(canvas_size * 0.19)
    ring_w = max(4, int(canvas_size * 0.075))
    accent = (120, 245, 208, 255) if st != "idle" else (148, 163, 184, 210)
    glow = (56, 189, 248, 95) if st in ("ready_all", "ready", "busy") else (100, 116, 139, 60)

    rd.ellipse(
        [cx - rx_outer - ring_w // 2, cy - ry_outer - ring_w // 2,
         cx + rx_outer + ring_w // 2, cy + ry_outer + ring_w // 2],
        outline=glow,
        width=ring_w * 2,
    )
    rd.ellipse(
        [cx - rx_outer, cy - ry_outer, cx + rx_outer, cy + ry_outer],
        outline=accent,
        width=ring_w,
    )

    # Subtle inner counter-ring for depth.
    rx_in = int(canvas_size * 0.22)
    ry_in = int(canvas_size * 0.115)
    rd.ellipse(
        [cx - rx_in, cy - ry_in, cx + rx_in, cy + ry_in],
        outline=(224, 242, 254, 155 if st != "idle" else 90),
        width=max(2, ring_w // 2),
    )

    ring_rot = ring_layer.rotate(-26, resample=Image.Resampling.BICUBIC)
    img.alpha_composite(ring_rot)

    # Center warp core dot.
    core_r = max(4, int(canvas_size * 0.082))
    draw.ellipse(
        [cx - core_r, cy - core_r, cx + core_r, cy + core_r],
        fill=(240, 253, 250, 255) if st != "idle" else (203, 213, 225, 215),
    )

    # High-contrast corner status dot with dark cutout collar.
    dot_r = max(8, int(canvas_size * 0.155))
    dx = canvas_size - pad - dot_r - int(canvas_size * 0.02)
    dy = canvas_size - pad - dot_r - int(canvas_size * 0.02)
    collar = max(3, int(canvas_size * 0.04))
    draw.ellipse(
        [dx - dot_r - collar, dy - dot_r - collar, dx + dot_r + collar, dy + dot_r + collar],
        fill=(14, 19, 28, 255),
    )
    draw.ellipse(
        [dx - dot_r, dy - dot_r, dx + dot_r, dy + dot_r],
        fill=dot_color,
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def render_state_pil(state: str, size: int = 64) -> Image.Image:
    """Render tray icon PIL RGBA image, adopting brand_icon.render_tray_pil if available."""
    st = state if state in TRAY_STATES else "idle"
    try:
        if str(MOE_DIR) not in sys.path:
            sys.path.insert(0, str(MOE_DIR))
        import brand_icon  # type: ignore[import-not-found]

        renderer = getattr(brand_icon, "render_tray_pil", None)
        if callable(renderer):
            try:
                img = renderer(st, size=size)
            except TypeError:
                img = renderer(st, size)
            if isinstance(img, Image.Image):
                rgba = img.convert("RGBA")
                if rgba.size != (size, size):
                    rgba = rgba.resize((size, size), Image.Resampling.LANCZOS)
                return rgba
    except Exception:
        pass
    return _render_alcubierre_fallback(st, size=size)


def render_icon_ico_bytes(state: str, sizes: tuple[int, ...] = ICO_SIZES) -> bytes:
    """Render a multi-resolution Windows .ico payload into bytes."""
    max_sz = max(sizes)
    base_img = render_state_pil(state, size=max_sz)
    buf = io.BytesIO()
    base_img.save(buf, format="ICO", sizes=[(s, s) for s in sorted(set(sizes))])
    return buf.getvalue()


def ensure_icon_file(state: str, icon_dir: Path = ICON_DIR) -> Path:
    """Write a multi-resolution .ico file for `state` and return its path."""
    st = state if state in TRAY_STATES else "idle"
    icon_dir.mkdir(parents=True, exist_ok=True)
    ico_path = icon_dir / f"warp61-{st}.ico"
    data = render_icon_ico_bytes(st)
    tmp_path = icon_dir / f"warp61-{st}.{os.getpid()}.tmp"
    tmp_path.write_bytes(data)
    tmp_path.replace(ico_path)
    return ico_path


def load_hicon(state: str, icon_dir: Path = ICON_DIR) -> int:
    """Load a crisp DPI-sized native Windows HICON for `state`."""
    ico_path = ensure_icon_file(state, icon_dir=icon_dir)
    cx = win32api.GetSystemMetrics(win32con.SM_CXSMICON) or 16
    cy = win32api.GetSystemMetrics(win32con.SM_CYSMICON) or 16
    hicon = win32gui.LoadImage(
        0,
        str(ico_path),
        win32con.IMAGE_ICON,
        cx,
        cy,
        win32con.LR_LOADFROMFILE,
    )
    if not hicon:
        hicon = win32gui.LoadImage(
            0,
            str(ico_path),
            win32con.IMAGE_ICON,
            0,
            0,
            win32con.LR_LOADFROMFILE | win32con.LR_DEFAULTSIZE,
        )
    return int(hicon)


# ---------------------------------------------------------------------------
# Path discovery, WSL conversion, and Windows startup registry helpers
# ---------------------------------------------------------------------------

def find_qwen4_paths(
    home: Path | None = None,
    fallback_root: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate Qwen4 body and PLE table GGUF shards matching start-warp61-sunna.bat."""
    user_home = Path(home) if home is not None else Path(os.environ.get("USERPROFILE") or Path.home())
    fb_root = Path(fallback_root) if fallback_root is not None else DEFAULT_FALLBACK_MODELS_DIR

    primary_dir = user_home / ".lmstudio" / "models" / MODEL_REL_DIR
    fallback_dir = fb_root / MODEL_REL_DIR

    def _pick(name: str) -> Path | None:
        for base in (primary_dir, fallback_dir):
            candidate = base / name
            if candidate.is_file():
                return candidate
        return None

    return _pick(MODEL_BODY_NAME), _pick(MODEL_TABLE_NAME)


def find_gemma4_paths(
    home: Path | None = None,
    fallback_root: Path | None = None,
    pascal_exe: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate pascal.exe and the default Gemma 4 E4B GGUF model."""
    user_home = Path(home) if home is not None else Path(os.environ.get("USERPROFILE") or Path.home())
    fb_root = Path(fallback_root) if fallback_root is not None else DEFAULT_FALLBACK_MODELS_DIR
    exe_candidate = Path(pascal_exe) if pascal_exe is not None else PASCAL_EXE_PATH
    exe = exe_candidate if exe_candidate.is_file() else None
    model = None
    for base in (fb_root / GEMMA4_MODEL_REL_DIR, user_home / ".lmstudio" / "models" / GEMMA4_MODEL_REL_DIR):
        candidate = base / GEMMA4_MODEL_NAME
        if candidate.is_file():
            model = candidate
            break
    return exe, model


def gemma4_launch_command(
    port: int = DEFAULT_PORT,
    ctx: int = GEMMA4_DEFAULT_CTX,
    py_exe: str | None = None,
) -> list[str]:
    """Build the command line used to start Gemma 4 E4B Light Mode."""
    return [
        py_exe or resolve_python_exe(),
        "-u",
        str(MOE_DIR / "server.py"),
        "--gemma4",
        "--ctx",
        str(int(ctx)),
        "--no-browser",
        "--port",
        str(int(port)),
    ]


def win_to_wsl_path(path: Path | str) -> str:
    """Convert a Windows drive path like F:\\dir\\file to /mnt/f/dir/file."""
    raw = str(path).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):/(.*)$", raw)
    if m:
        return f"/mnt/{m.group(1).lower()}/{m.group(2)}"
    return raw


def _sh_quote(text: str) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"


def startup_command(vbs_path: Path | None = None) -> str:
    target = Path(vbs_path) if vbs_path is not None else VBS_LAUNCHER
    return f'wscript.exe //nologo "{target}"'


def is_startup_enabled(winreg_mod=None) -> bool:
    reg = winreg_mod if winreg_mod is not None else winreg
    if reg is None:
        return False
    try:
        with reg.OpenKey(reg.HKEY_CURRENT_USER, STARTUP_REG_PATH, 0, reg.KEY_READ) as key:
            val, _ = reg.QueryValueEx(key, STARTUP_REG_NAME)
            return bool(str(val).strip())
    except OSError:
        return False


def set_startup_enabled(
    enabled: bool,
    vbs_path: Path | None = None,
    winreg_mod=None,
) -> bool:
    reg = winreg_mod if winreg_mod is not None else winreg
    if reg is None:
        return False
    access = reg.KEY_SET_VALUE | getattr(reg, "KEY_READ", 0)
    with reg.OpenKey(reg.HKEY_CURRENT_USER, STARTUP_REG_PATH, 0, access) as key:
        if enabled:
            reg.SetValueEx(key, STARTUP_REG_NAME, 0, reg.REG_SZ, startup_command(vbs_path))
        else:
            try:
                reg.DeleteValue(key, STARTUP_REG_NAME)
            except FileNotFoundError:
                pass
    return bool(enabled)


def resolve_python_exe() -> str:
    """Find console python.exe (not pythonw.exe) for spawning server.py with log capture."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sibling = exe.with_name("python.exe")
        if sibling.is_file():
            return str(sibling)
    found = shutil.which("python")
    if found:
        return found
    return str(exe)


def find_nvidia_smi() -> str | None:
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidate = os.path.join(sys_root, "System32", "nvidia-smi.exe")
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("nvidia-smi")


# ---------------------------------------------------------------------------
# Local loopback HTTP helpers (no proxy interference)
# ---------------------------------------------------------------------------

def _auth_headers(api_key: str | None = None) -> dict[str, str]:
    key = os.getenv("WARP_API_KEY", "") if api_key is None else api_key
    if key:
        return {"Authorization": f"Bearer {key}"}
    return {}


def probe_health(
    port: int = DEFAULT_PORT,
    timeout: float = 1.5,
    api_key: str | None = None,
) -> tuple[bool, dict | None, str]:
    """Query GET /health on 127.0.0.1:<port> without any proxy."""
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
        headers = {"Host": f"127.0.0.1:{int(port)}", **_auth_headers(api_key)}
        conn.request("GET", "/health", headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return False, None, f"HTTP {resp.status}"
        data = json.loads(raw.decode("utf-8", "replace"))
        if not isinstance(data, dict):
            return False, None, "Invalid /health payload"
        return True, data, ""
    except (OSError, http.client.HTTPException, ValueError) as exc:
        return False, None, str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def fetch_control_token(
    port: int = DEFAULT_PORT,
    timeout: float = 2.0,
    api_key: str | None = None,
) -> str | None:
    """Read the loopback session control token embedded by server.py in GET /."""
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
        headers = {"Host": f"127.0.0.1:{int(port)}", **_auth_headers(api_key)}
        conn.request("GET", "/", headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            return None
        match = TOKEN_RE.search(body)
        return match.group(1) if match else None
    except (OSError, http.client.HTTPException):
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def _control_post(
    port: int,
    path: str,
    payload: dict,
    token: str,
    timeout: float = 5.0,
    api_key: str | None = None,
) -> tuple[bool, int, dict | str]:
    conn: http.client.HTTPConnection | None = None
    try:
        body = json.dumps(payload).encode("utf-8")
        host = f"127.0.0.1:{int(port)}"
        headers = {
            "Host": host,
            "Origin": f"http://{host}",
            "X-Warp-Session": token,
            "Content-Type": "application/json",
            "Content-Length": str(len(body)),
            **_auth_headers(api_key),
        }
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = raw
        return (200 <= resp.status < 300), resp.status, data
    except (OSError, http.client.HTTPException) as exc:
        return False, 0, str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def _extract_error_message(data: dict | str, status: int) -> str:
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if data.get("message"):
            return str(data["message"])
    if isinstance(data, str) and data.strip():
        return data.strip()[:160]
    return f"HTTP {status}" if status else "Request failed"


def unload_model(
    port: int = DEFAULT_PORT,
    timeout: float = 5.0,
    api_key: str | None = None,
) -> tuple[bool, str]:
    """Unload the active model via POST /control/unload so VRAM is freed."""
    token = fetch_control_token(port, timeout=min(timeout, 2.5), api_key=api_key)
    if not token:
        return False, "Could not obtain control session token from server."
    ok, status, data = _control_post(port, "/control/unload", {}, token, timeout=timeout, api_key=api_key)
    if ok:
        return True, "Model unloaded — VRAM ready for gaming."
    return False, _extract_error_message(data, status)


def reload_model(
    port: int = DEFAULT_PORT,
    timeout: float = 8.0,
    api_key: str | None = None,
) -> tuple[bool, str]:
    """Reload model using the server's current engine config via POST /control/reload."""
    token = fetch_control_token(port, timeout=min(timeout, 2.5), api_key=api_key)
    if not token:
        return False, "Could not obtain control session token from server."
    ok, status, eng = _control_post(port, "/control/engine", {}, token, timeout=timeout, api_key=api_key)
    if not ok or not isinstance(eng, dict) or not isinstance(eng.get("config"), dict):
        return False, _extract_error_message(eng, status)
    ok2, status2, res = _control_post(
        port, "/control/reload", {"config": eng["config"]}, token, timeout=timeout, api_key=api_key
    )
    if ok2:
        return True, "Loading Qwen4 model…"
    return False, _extract_error_message(res, status2)


def stop_server(
    port: int = DEFAULT_PORT,
    timeout: float = 5.0,
    api_key: str | None = None,
) -> tuple[bool, str]:
    """Cleanly stop server.py via POST /shutdown with X-Warp-Control: shutdown."""
    conn: http.client.HTTPConnection | None = None
    try:
        headers = {
            "Host": f"127.0.0.1:{int(port)}",
            "X-Warp-Control": "shutdown",
            "Content-Length": "0",
            **_auth_headers(api_key),
        }
        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=timeout)
        conn.request("POST", "/shutdown", body=b"", headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            data = raw
        if 200 <= resp.status < 300:
            return True, "Server stopping cleanly."
        return False, _extract_error_message(data, resp.status)
    except (OSError, http.client.HTTPException) as exc:
        return False, str(exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# GPU & WSL2 telemetry helpers
# ---------------------------------------------------------------------------

def query_gpu_stats(timeout: float = 2.5) -> dict | None:
    tool = find_nvidia_smi()
    if not tool:
        return None
    try:
        out = subprocess.check_output(
            [
                tool,
                "-i",
                "0",
                "--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            timeout=timeout,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=CREATE_NO_WINDOW,
        )
        first = out.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) < 4:
            return None
        return {
            "vram_used_mb": int(float(parts[0])),
            "vram_total_mb": int(float(parts[1])),
            "gpu_temp_c": int(float(parts[2])),
            "gpu_util_pct": int(float(parts[3])),
        }
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def build_sunna_gateway_check_cmd(gateway_script: Path | str = GATEWAY_SCRIPT) -> str:
    """Build a lightweight WSL bash check scoped strictly to the warp61 (Sunna) gateway.

    Checks ``start-warp61-gateway.sh check`` first, then falls back to
    ``~/.hermes/profiles/warp61/gateway.pid``. Never reads or touches Lucy's
    default ``~/.hermes/gateway.pid``.
    """
    g_sh = win_to_wsl_path(gateway_script)
    return (
        f"if bash {_sh_quote(g_sh)} check >/dev/null 2>&1; then "
        "exit 0; "
        f'elif [ -f "{SUNNA_GATEWAY_PID_FILE}" ]; then '
        f'wpid=$(tr -d "[:space:]" < "{SUNNA_GATEWAY_PID_FILE}" 2>/dev/null); '
        'case "$wpid" in ""|*[!0-9]*) exit 1 ;; esac; '
        'if kill -0 "$wpid" 2>/dev/null; then '
        'wcmd=$(ps -p "$wpid" -o args= 2>/dev/null || true); '
        'case "$wcmd" in *hermes*|*gateway*) exit 0 ;; esac; '
        "fi; "
        "fi; "
        "exit 1"
    )


def check_sunna_gateway_status(
    timeout: float = 4.0,
    gateway_script: Path | str = GATEWAY_SCRIPT,
) -> tuple[bool, bool]:
    """Return (wsl_available, gateway_ok) via a lightweight short-timeout WSL check."""
    wsl_exe = shutil.which("wsl")
    if not wsl_exe:
        return False, False
    cmd = build_sunna_gateway_check_cmd(gateway_script)
    try:
        res = subprocess.run(
            [wsl_exe, "-e", "bash", "-lc", cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        return True, (res.returncode == 0)
    except (OSError, subprocess.SubprocessError):
        return True, False


def build_sunna_gateway_restart_cmd(gateway_script: Path | str = GATEWAY_SCRIPT) -> str:
    """Build a WSL bash command that stops ONLY the warp61 gateway and starts it via launcher.

    Strictly scoped to ``~/.hermes/profiles/warp61/gateway.pid`` and processes
    explicitly bound to profile ``warp61``. Never touches Lucy's default
    ``~/.hermes/gateway.pid`` or non-warp61 gateway processes.
    """
    g_sh = win_to_wsl_path(gateway_script)
    awk_filter = (
        "$1 != self && "
        "($0 ~ /hermes_cli/ || $0 ~ /(^|[[:space:]\\/])hermes[[:space:]]/) && "
        "$0 ~ /gateway/ && "
        "$0 ~ /((-p[[:space:]]+warp61|--profile([[:space:]]+|=)warp61)($|[[:space:]])|profiles\\/warp61)/ && "
        "$0 !~ /awk/ && $0 !~ /start-warp61-gateway/ && $0 !~ /bash[[:space:]]+-lc/ "
        "{print $1}"
    )
    return (
        f'pid_file="{SUNNA_GATEWAY_PID_FILE}"; '
        'pids=""; '
        'if [ -f "$pid_file" ]; then '
        'p=$(tr -d "[:space:]" < "$pid_file" 2>/dev/null); '
        'case "$p" in ""|*[!0-9]*) p="" ;; esac; '
        'if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then '
        'c=$(ps -p "$p" -o args= 2>/dev/null || true); '
        'case "$c" in *hermes*|*gateway*) pids="$p" ;; esac; '
        "fi; "
        "fi; "
        f"extra=$(ps -eo pid=,args= 2>/dev/null | awk -v self=\"$$\" '{awk_filter}'); "
        'for p in $extra; do '
        'case " $pids " in *" $p "*) ;; *) pids="$pids $p" ;; esac; '
        "done; "
        'for p in $pids; do kill -TERM "$p" 2>/dev/null || true; done; '
        'if [ -n "$pids" ]; then '
        'i=0; while [ "$i" -lt 30 ]; do '
        'alive=0; for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done; '
        '[ "$alive" -eq 0 ] && break; sleep 0.1; i=$((i+1)); '
        "done; "
        'for p in $pids; do kill -0 "$p" 2>/dev/null && kill -KILL "$p" 2>/dev/null || true; done; '
        "fi; "
        '[ -f "$pid_file" ] && rm -f "$pid_file"; '
        f"bash {_sh_quote(g_sh)} ensure"
    )


def restart_sunna_gateway(
    timeout: float = 75.0,
    gateway_script: Path | str = GATEWAY_SCRIPT,
) -> tuple[bool, str]:
    """Stop only the warp61 (Sunna) gateway if running and start it via the launcher script."""
    cmd = build_sunna_gateway_restart_cmd(gateway_script)
    return _run_wsl_script(cmd, timeout=timeout)


def query_wsl_status(port: int = DEFAULT_PORT, timeout: float = 4.0) -> tuple[bool, bool, bool]:
    """Return (wsl_available, bridge_ok, gateway_ok) via non-blocking shell call."""
    wsl_exe = shutil.which("wsl")
    if not wsl_exe:
        return False, False, False
    bridge_sh = win_to_wsl_path(BRIDGE_SCRIPT)
    gw_check = build_sunna_gateway_check_cmd(GATEWAY_SCRIPT)
    cmd = (
        f"WARP61_PORT={int(port)} WARP61_TARGET_PORT={int(port)} "
        f"bash {_sh_quote(bridge_sh)} status >/dev/null 2>&1; b=$?; "
        f"( {gw_check} ); g=$?; "
        f'echo "B=$b G=$g"'
    )
    try:
        res = subprocess.run(
            [wsl_exe, "-e", "bash", "-lc", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        m = re.search(r"B=(\d+)\s+G=(\d+)", res.stdout or "")
        if not m:
            return True, False, False
        return True, (int(m.group(1)) == 0), (int(m.group(2)) == 0)
    except (OSError, subprocess.SubprocessError):
        return True, False, False


def _run_wsl_script(script_cmd: str, timeout: float = 60.0) -> tuple[bool, str]:
    wsl_exe = shutil.which("wsl")
    if not wsl_exe:
        return False, "wsl.exe not found on PATH"
    try:
        res = subprocess.run(
            [wsl_exe, "-e", "bash", "-lc", script_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW,
        )
        out = (res.stdout or "").strip()
        tail = out.splitlines()[-1] if out else ""
        return res.returncode == 0, tail
    except subprocess.TimeoutExpired:
        return False, f"WSL command timed out after {int(timeout)}s"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# Win32 native tray controller
# ---------------------------------------------------------------------------

def _notify_tuple(
    hwnd: int,
    flags: int,
    hicon: int,
    tip: str,
    info_title: str = "",
    info_text: str = "",
    info_flags: int = 0,
):
    safe_tip = _clamp_win_text(tip, TOOLTIP_MAX_LEN)
    # NIF_INFO lives in win32gui on most pywin32 builds, not win32con.
    nif_info = getattr(win32gui, "NIF_INFO", getattr(win32con, "NIF_INFO", 0x10))
    if flags & nif_info:
        return (
            hwnd,
            1,
            flags,
            WM_TRAY_CALLBACK,
            hicon,
            safe_tip,
            _clamp_win_text(info_text, BALLOON_TEXT_MAX_LEN),
            10000,
            _clamp_win_text(info_title, BALLOON_TITLE_MAX_LEN),
            info_flags,
        )
    return (hwnd, 1, flags, WM_TRAY_CALLBACK, hicon, safe_tip)


def _append_item(menu, item_id: int, label: str, *, enabled: bool = True, checked: bool = False):
    flags = win32con.MF_STRING
    if not enabled:
        flags |= win32con.MF_GRAYED
    if checked:
        flags |= win32con.MF_CHECKED
    win32gui.AppendMenu(menu, flags, item_id, label)


def build_context_menu(snap: TraySnapshot, startup_on: bool):
    """Build native Win32 popup menu handle for the current snapshot."""
    state = classify_state(snap)
    menu = win32gui.CreatePopupMenu()

    model_hdr = _fmt_model_label(snap.model, snap.context) if snap.server_up and snap.model else (
        "Unloaded" if snap.server_up else "Stopped"
    )
    if state == "busy":
        model_hdr = "Loading / Busy"
    elif state == "error":
        model_hdr = "Error"
    speed = f" ({snap.tok_s:.1f} t/s)" if snap.server_up and snap.tok_s else ""
    _append_item(menu, 0, f"{APP_NAME} \u00b7 {model_hdr}{speed}", enabled=False)

    vram_s = _fmt_vram_short(snap.vram_used_mb, snap.vram_total_mb) or "n/a"
    temp_s = f"{snap.gpu_temp_c}\u00b0C" if snap.gpu_temp_c is not None else "n/a"
    sunna_s = "ON" if (snap.bridge_ok and snap.gateway_ok) else "OFF"
    _append_item(menu, 0, f"GPU: {vram_s} \u00b7 {temp_s}  |  Sunna: {sunna_s}", enabled=False)
    _append_item(menu, 0, format_sunna_gateway_status(snap), enabled=False)
    win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")

    _append_item(menu, CMD_START_ALL, "Start Everything (Web + Bridge + Sunna)", enabled=not snap.starting_all)
    _append_item(
        menu,
        CMD_START_GEMMA4,
        "Start Light Mode (Gemma 4 E4B)",
        enabled=not (snap.starting_all or (snap.server_up and snap.status in ("ready", "loading", "generating"))),
    )
    _append_item(menu, CMD_OPEN_UI, f"Open Web Harness (127.0.0.1:{snap.port})")
    _append_item(menu, CMD_OPEN_WORK, "Open Worker Activity")
    _append_item(menu, CMD_RESTART_SUNNA_GATEWAY, "Restart Sunna Gateway", enabled=snap.wsl_available)

    default_cmd = CMD_OPEN_UI if state in ("ready", "ready_all") else CMD_START_ALL
    try:
        win32gui.SetMenuDefaultItem(menu, default_cmd, False)
    except Exception:
        pass

    win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")

    # Model & GPU submenu
    model_menu = win32gui.CreatePopupMenu()
    _append_item(
        model_menu,
        CMD_LOAD_SERVER,
        "Start / Load Qwen4 Server",
        enabled=not (snap.server_up and snap.status in ("ready", "loading", "generating")),
    )
    _append_item(
        model_menu,
        CMD_UNLOAD_MODEL,
        "Unload Model (Free VRAM for Gaming)",
        enabled=bool(snap.server_up and snap.status == "ready" and not snap.working),
    )
    _append_item(
        model_menu,
        CMD_STOP_SERVER,
        "Stop Server (Free GPU & RAM)",
        enabled=bool(snap.server_up),
    )
    win32gui.AppendMenu(menu, win32con.MF_POPUP, model_menu, "Model & GPU")

    # Hermes / Sunna (WSL2) submenu
    sunna_menu = win32gui.CreatePopupMenu()
    _append_item(sunna_menu, CMD_ENSURE_SUNNA, "Ensure Bridge + Sunna Gateway", enabled=snap.wsl_available)
    _append_item(sunna_menu, CMD_RESTART_SUNNA_GATEWAY, "Restart Sunna Gateway", enabled=snap.wsl_available)
    _append_item(sunna_menu, CMD_RESTART_BRIDGE, "Restart WSL2 Bridge", enabled=snap.wsl_available)
    _append_item(sunna_menu, CMD_OPEN_SUNNA_CLI, "Open Sunna CLI (WSL2 Terminal)", enabled=snap.wsl_available)
    _append_item(sunna_menu, CMD_VIEW_GATEWAY_LOG, "View Gateway Log", enabled=snap.wsl_available)
    win32gui.AppendMenu(menu, win32con.MF_POPUP, sunna_menu, "Hermes / Sunna (WSL2)")

    # Tools & Startup submenu
    tools_menu = win32gui.CreatePopupMenu()
    _append_item(tools_menu, CMD_OPEN_FOLDER, "Open Project Folder")
    _append_item(tools_menu, CMD_OPEN_LOG, "Open Tray / Server Log")
    _append_item(tools_menu, CMD_REFRESH_NOW, "Refresh Status Now")
    win32gui.AppendMenu(tools_menu, win32con.MF_SEPARATOR, 0, "")
    _append_item(tools_menu, CMD_TOGGLE_STARTUP, "Start with Windows", checked=startup_on)
    win32gui.AppendMenu(menu, win32con.MF_POPUP, tools_menu, "Tools & Startup")

    win32gui.AppendMenu(menu, win32con.MF_SEPARATOR, 0, "")
    _append_item(menu, CMD_QUIT_KEEP, "Quit Tray (Keep Server Running)")
    _append_item(menu, CMD_QUIT_STOP, "Stop Server & Quit")
    return menu


class WarpTrayApp:
    def __init__(self, port: int = DEFAULT_PORT, start_all: bool = False, open_browser: bool = False):
        self.port = int(port)
        self.start_all_on_launch = bool(start_all)
        self.open_on_launch = bool(open_browser)

        self._lock = threading.Lock()
        self._snapshot = TraySnapshot(port=self.port)
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._balloon_queue: list[tuple[str, str, int]] = []
        self._last_state: str | None = None
        self._last_tip: str = ""
        self._hicon: int = 0
        self._hwnd: int = 0
        self._hinstance: int = 0
        self._class_name = f"WarpDrive61TrayWindow_{os.getpid()}"
        self._class_atom = None
        self._taskbar_created_msg = win32gui.RegisterWindowMessage("TaskbarCreated") if win32gui is not None else 0
        self._server_proc: subprocess.Popen | None = None
        self._last_left_click = 0.0
        self._busy_action = threading.Lock()
        self._gateway_action_lock = threading.Lock()
        self._next_health = 0.0
        self._next_gpu = 0.0
        self._next_wsl = 0.0
        self._mutex = None

    # -- Snapshot access --

    def _get_snapshot(self) -> TraySnapshot:
        with self._lock:
            return self._snapshot.copy()

    def _update_snapshot(self, **changes) -> TraySnapshot:
        with self._lock:
            for k, v in changes.items():
                if hasattr(self._snapshot, k):
                    setattr(self._snapshot, k, v)
            self._snapshot.updated_at = time.time()
            return self._snapshot.copy()

    def _queue_balloon(self, title: str, text: str, level: str = "info") -> None:
        flag_map = {
            "info": getattr(win32con, "NIIF_INFO", 1),
            "warning": getattr(win32con, "NIIF_WARNING", 2),
            "error": getattr(win32con, "NIIF_ERROR", 3),
        }
        # Respect Windows toast/balloon cleanly with NIIF_INFO/WARNING/ERROR.
        flags = flag_map.get(level, 1)
        with self._lock:
            self._balloon_queue.append((title, text, flags))
        if self._hwnd:
            try:
                win32gui.PostMessage(self._hwnd, WM_TRAY_NOTIFY, 0, 0)
            except Exception:
                pass

    def _request_ui_refresh(self) -> None:
        if self._hwnd:
            try:
                win32gui.PostMessage(self._hwnd, WM_TRAY_REFRESH, 0, 0)
            except Exception:
                pass

    # -- Single-instance mutex --

    def acquire_mutex(self) -> bool:
        handle = win32event.CreateMutex(None, False, MUTEX_NAME)
        last_err = win32api.GetLastError()
        if last_err == winerror.ERROR_ALREADY_EXISTS:
            if handle:
                win32api.CloseHandle(handle)
            return False
        self._mutex = handle
        return True

    def release_mutex(self) -> None:
        if self._mutex:
            try:
                win32api.CloseHandle(self._mutex)
            except Exception:
                pass
            self._mutex = None

    # -- Win32 window & tray icon --

    def _create_window(self) -> None:
        self._hinstance = win32api.GetModuleHandle(None)
        wc = win32gui.WNDCLASS()
        wc.hInstance = self._hinstance
        wc.lpszClassName = self._class_name
        wc.lpfnWndProc = self._wnd_proc
        self._class_atom = win32gui.RegisterClass(wc)
        self._hwnd = win32gui.CreateWindow(
            self._class_atom,
            APP_NAME,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            self._hinstance,
            None,
        )

    def _destroy_icon(self) -> None:
        if self._hicon:
            try:
                win32gui.DestroyIcon(self._hicon)
            except Exception:
                pass
            self._hicon = 0

    def _add_tray_icon(self) -> None:
        snap = self._get_snapshot()
        state = classify_state(snap)
        tip = format_tooltip(snap)
        new_hicon = load_hicon(state)
        nid = _notify_tuple(
            self._hwnd,
            win32gui.NIF_ICON | win32gui.NIF_MESSAGE | win32gui.NIF_TIP,
            new_hicon,
            tip,
        )
        win32gui.Shell_NotifyIcon(win32gui.NIM_ADD, nid)
        old_hicon = self._hicon
        self._hicon = new_hicon
        self._last_state = state
        self._last_tip = tip
        if old_hicon:
            try:
                win32gui.DestroyIcon(old_hicon)
            except Exception:
                pass

    def _remove_tray_icon(self) -> None:
        if self._hwnd:
            try:
                win32gui.Shell_NotifyIcon(win32gui.NIM_DELETE, (self._hwnd, 1))
            except Exception:
                pass
        self._destroy_icon()

    def _apply_tray_update(self) -> None:
        if not self._hwnd:
            return
        snap = self._get_snapshot()
        state = classify_state(snap)
        tip = format_tooltip(snap)
        if state == self._last_state and tip == self._last_tip:
            return
        flags = win32gui.NIF_TIP
        new_hicon = self._hicon
        old_hicon = 0
        if state != self._last_state:
            new_hicon = load_hicon(state)
            old_hicon = self._hicon
            flags |= win32gui.NIF_ICON
        nid = _notify_tuple(self._hwnd, flags, new_hicon, tip)
        try:
            win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, nid)
        except Exception:
            # Recover if Explorer restarted and dropped the tray entry.
            try:
                self._add_tray_icon()
            except Exception:
                pass
            if old_hicon and new_hicon != old_hicon:
                try:
                    win32gui.DestroyIcon(new_hicon)
                except Exception:
                    pass
            return
        self._hicon = new_hicon
        self._last_state = state
        self._last_tip = tip
        if old_hicon and old_hicon != new_hicon:
            try:
                win32gui.DestroyIcon(old_hicon)
            except Exception:
                pass

    def _flush_balloons(self) -> None:
        if not self._hwnd:
            return
        with self._lock:
            pending = self._balloon_queue[:]
            self._balloon_queue.clear()
        for title, text, info_flags in pending:
            nid = _notify_tuple(
                self._hwnd,
                win32gui.NIF_INFO | win32gui.NIF_TIP,
                self._hicon,
                self._last_tip or APP_NAME,
                info_title=title,
                info_text=text,
                info_flags=info_flags,
            )
            try:
                win32gui.Shell_NotifyIcon(win32gui.NIM_MODIFY, nid)
            except Exception:
                pass

    def _wnd_proc(self, hwnd, msg, wparam, lparam):
        if msg == self._taskbar_created_msg:
            self._add_tray_icon()
            return 0
        if msg == WM_TRAY_REFRESH:
            self._apply_tray_update()
            return 0
        if msg == WM_TRAY_NOTIFY:
            self._flush_balloons()
            return 0
        if msg == WM_TRAY_CALLBACK:
            if lparam == win32con.WM_LBUTTONUP:
                now = time.monotonic()
                if now - self._last_left_click > 0.8:
                    self._last_left_click = now
                    self._on_left_click()
                return 0
            if lparam in (win32con.WM_RBUTTONUP, win32con.WM_CONTEXTMENU):
                self._show_context_menu()
                return 0
            return 0
        if msg == win32con.WM_DESTROY:
            self._remove_tray_icon()
            win32gui.PostQuitMessage(0)
            return 0
        return win32gui.DefWindowProc(hwnd, msg, wparam, lparam)

    def _show_context_menu(self) -> None:
        snap = self._get_snapshot()
        menu = build_context_menu(snap, is_startup_enabled())
        try:
            pos = win32gui.GetCursorPos()
            win32gui.SetForegroundWindow(self._hwnd)
            cmd = win32gui.TrackPopupMenu(
                menu,
                win32con.TPM_LEFTALIGN | win32con.TPM_RETURNCMD | win32con.TPM_NONOTIFY | win32con.TPM_RIGHTBUTTON,
                pos[0],
                pos[1],
                0,
                self._hwnd,
                None,
            )
            win32gui.PostMessage(self._hwnd, win32con.WM_NULL, 0, 0)
        finally:
            win32gui.DestroyMenu(menu)
        if cmd:
            self._handle_command(cmd)

    # -- Telemetry polling --

    def _poll_once(self, force_all: bool = False) -> None:
        now = time.monotonic()
        if force_all:
            self._next_health = 0.0
            self._next_gpu = 0.0
            self._next_wsl = 0.0

        updates: dict = {}

        if now >= self._next_health:
            self._next_health = now + HEALTH_INTERVAL_S
            ok, data, _ = probe_health(self.port, timeout=1.5)
            if ok and isinstance(data, dict):
                last = data.get("last") if isinstance(data.get("last"), dict) else {}
                tok_s = last.get("tok_s")
                try:
                    tok_val = float(tok_s) if tok_s is not None else None
                except (TypeError, ValueError):
                    tok_val = None
                updates.update(
                    server_up=True,
                    status=str(data.get("status") or "unknown"),
                    model=str(data.get("model") or ""),
                    context=int(data.get("context") or 0),
                    native_vision=bool(data.get("nativeVision", False)),
                    tok_s=tok_val,
                    working=bool(data.get("working", False)),
                    goal_active=bool(data.get("goalActive", False)),
                    changing=bool(data.get("changing", False)),
                    encoding=bool(data.get("encoding")),
                )
                if updates["status"] == "ready":
                    updates["error"] = ""
            else:
                updates.update(
                    server_up=False,
                    status="stopped",
                    working=False,
                    goal_active=False,
                    changing=False,
                    encoding=False,
                    tok_s=None,
                )

        if now >= self._next_gpu:
            self._next_gpu = now + GPU_INTERVAL_S
            gpu = query_gpu_stats(timeout=2.5)
            if gpu is not None:
                updates.update(gpu)

        if now >= self._next_wsl:
            self._next_wsl = now + WSL_INTERVAL_S
            wsl_ok, bridge_ok, gw_ok = query_wsl_status(self.port, timeout=4.0)
            updates.update(wsl_available=wsl_ok, bridge_ok=bridge_ok, gateway_ok=gw_ok)

        if updates:
            self._update_snapshot(**updates)
            self._request_ui_refresh()

    def _poller_loop(self) -> None:
        self._next_health = 0.0
        self._next_gpu = 0.0
        self._next_wsl = 0.0
        while not self._stop_event.is_set():
            try:
                self._poll_once()
            except Exception:
                pass
            next_due = min(self._next_health, self._next_gpu, self._next_wsl)
            wait_s = max(0.25, min(2.0, next_due - time.monotonic()))
            if self._wake_event.wait(timeout=wait_s):
                self._wake_event.clear()
                if not self._stop_event.is_set():
                    try:
                        self._poll_once(force_all=True)
                    except Exception:
                        pass

    # -- Server process & lifecycle actions --

    def _spawn_server_process(self) -> tuple[bool, str]:
        if self._server_proc is not None and self._server_proc.poll() is None:
            return True, "Server process is already starting."

        body, table = find_qwen4_paths()
        if body is None:
            return False, f"Missing model body GGUF: {MODEL_BODY_NAME}"
        if table is None:
            return False, f"Missing model table GGUF: {MODEL_TABLE_NAME}"

        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        py_exe = resolve_python_exe()
        cmd = [
            py_exe,
            "-u",
            str(MOE_DIR / "server.py"),
            "--model",
            str(body),
            "--qwen4",
            str(table),
            "--no-browser",
            "--port",
            str(self.port),
        ]
        try:
            with open(SERVER_LOG_PATH, "a", encoding="utf-8", errors="replace") as log_fh:
                log_fh.write(f"\n=== WarpDrive61 tray launch {time.strftime('%Y-%m-%d %H:%M:%S')} (port {self.port}) ===\n")
                log_fh.flush()
                self._server_proc = subprocess.Popen(
                    cmd,
                    cwd=str(MOE_DIR),
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
                )
            return True, f"Launched Qwen4 server (PID {self._server_proc.pid})."
        except OSError as exc:
            return False, f"Failed to launch server.py: {exc}"

    def _spawn_gemma4_process(self, ctx: int = GEMMA4_DEFAULT_CTX) -> tuple[bool, str]:
        if self._server_proc is not None and self._server_proc.poll() is None:
            return True, "Server process is already starting."

        exe, model = find_gemma4_paths()
        if exe is None:
            return False, f"Missing pascal.exe: {PASCAL_EXE_PATH}"
        if model is None:
            return False, f"Missing Gemma 4 model GGUF: {GEMMA4_MODEL_NAME}"

        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        cmd = gemma4_launch_command(port=self.port, ctx=ctx)
        try:
            with open(SERVER_LOG_PATH, "a", encoding="utf-8", errors="replace") as log_fh:
                log_fh.write(
                    f"\n=== WarpDrive61 tray Gemma 4 launch {time.strftime('%Y-%m-%d %H:%M:%S')} (port {self.port}, ctx {ctx}) ===\n"
                )
                log_fh.flush()
                self._server_proc = subprocess.Popen(
                    cmd,
                    cwd=str(MOE_DIR),
                    stdin=subprocess.DEVNULL,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
                )
            return True, f"Launched Gemma 4 E4B Light Mode (PID {self._server_proc.pid})."
        except OSError as exc:
            return False, f"Failed to launch server.py --gemma4: {exc}"

    def _wait_for_server_ready(self, timeout_s: float = 180.0, default_model: str = "qwen4") -> tuple[bool, str]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not self._stop_event.is_set():
            ok, data, _ = probe_health(self.port, timeout=1.5)
            if ok and isinstance(data, dict):
                st = str(data.get("status") or "")
                if st == "ready":
                    self._update_snapshot(
                        server_up=True,
                        status="ready",
                        model=str(data.get("model") or default_model),
                        context=int(data.get("context") or 0),
                        native_vision=bool(data.get("nativeVision", False)),
                        error="",
                    )
                    self._request_ui_refresh()
                    return True, "ready"
            elif self._server_proc is not None and self._server_proc.poll() is not None:
                rc = self._server_proc.returncode
                return False, f"Server exited early (code {rc}). Check tray-server.log."
            time.sleep(1.5)
        return False, f"Timed out waiting {int(timeout_s)}s for server ready."

    def _run_bg(self, fn) -> None:
        threading.Thread(target=fn, daemon=True).start()

    def _on_left_click(self) -> None:
        snap = self._get_snapshot()
        state = classify_state(snap)
        if state in ("ready", "ready_all"):
            self._open_url(f"http://127.0.0.1:{self.port}/")
        elif state == "busy" and snap.server_up:
            self._open_url(f"http://127.0.0.1:{self.port}/")
        elif state == "idle":
            self._action_start_all(open_browser=True)
        else:
            self._wake_event.set()
            if snap.error:
                self._queue_balloon(APP_NAME, snap.error, level="error")

    def _open_url(self, url: str) -> None:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    def _action_start_all(self, open_browser: bool = True) -> None:
        if not self._busy_action.acquire(blocking=False):
            return

        def worker():
            try:
                self._update_snapshot(starting_all=True, error="")
                self._request_ui_refresh()

                ok, data, _ = probe_health(self.port, timeout=1.5)
                if not ok:
                    spawned, msg = self._spawn_server_process()
                    if not spawned:
                        self._update_snapshot(starting_all=False, error=msg)
                        self._request_ui_refresh()
                        self._queue_balloon(f"{APP_NAME} Error", msg, level="error")
                        return
                elif isinstance(data, dict) and str(data.get("status") or "") == "offline":
                    reloaded, msg = reload_model(self.port)
                    if not reloaded:
                        self._update_snapshot(starting_all=False, error=msg)
                        self._request_ui_refresh()
                        self._queue_balloon(f"{APP_NAME} Error", msg, level="error")
                        return

                ready, rmsg = self._wait_for_server_ready(timeout_s=180.0)
                if not ready:
                    self._update_snapshot(starting_all=False, error=rmsg)
                    self._request_ui_refresh()
                    self._queue_balloon(f"{APP_NAME} Error", rmsg, level="error")
                    return

                bridge_ok = False
                gw_ok = False
                wsl_exe = shutil.which("wsl")
                if wsl_exe:
                    b_sh = win_to_wsl_path(BRIDGE_SCRIPT)
                    g_sh = win_to_wsl_path(GATEWAY_SCRIPT)
                    b_ok, _ = _run_wsl_script(
                        f"WARP61_PORT={self.port} WARP61_TARGET_PORT={self.port} bash {_sh_quote(b_sh)} start && "
                        f"WARP61_PORT={self.port} WARP61_TARGET_PORT={self.port} bash {_sh_quote(b_sh)} check",
                        timeout=30.0,
                    )
                    bridge_ok = b_ok
                    if bridge_ok:
                        g_ok, _ = _run_wsl_script(
                            f"bash {_sh_quote(g_sh)} ensure",
                            timeout=65.0,
                        )
                        gw_ok = g_ok

                snap = self._update_snapshot(
                    starting_all=False,
                    wsl_available=bool(wsl_exe),
                    bridge_ok=bridge_ok,
                    gateway_ok=gw_ok,
                    error="",
                )
                self._request_ui_refresh()
                self._wake_event.set()

                if bridge_ok and gw_ok:
                    desc = "Qwen4 80K + Native Vision + Sunna online"
                    if snap.context and snap.context != 81920:
                        desc = f"{_fmt_model_label(snap.model, snap.context)} + Sunna online"
                    self._queue_balloon("WarpDrive61 Ready", desc, level="info")
                elif wsl_exe:
                    self._queue_balloon(
                        "WarpDrive61 Ready",
                        f"{_fmt_model_label(snap.model, snap.context)} online (WSL2 Sunna partial/offline)",
                        level="warning",
                    )
                else:
                    self._queue_balloon(
                        "WarpDrive61 Ready",
                        f"{_fmt_model_label(snap.model, snap.context)} online",
                        level="info",
                    )

                if open_browser:
                    self._open_url(f"http://127.0.0.1:{self.port}/")
            finally:
                self._update_snapshot(starting_all=False)
                self._request_ui_refresh()
                self._busy_action.release()

        self._run_bg(worker)

    def _action_start_gemma4(self, open_browser: bool = True) -> None:
        if not self._busy_action.acquire(blocking=False):
            return

        def worker():
            try:
                self._update_snapshot(starting_all=True, model="gemma4", context=GEMMA4_DEFAULT_CTX, error="")
                self._request_ui_refresh()

                ok, data, _ = probe_health(self.port, timeout=1.5)
                if ok and isinstance(data, dict):
                    cur_model = str(data.get("model") or "").strip().lower()
                    if cur_model != "gemma4":
                        msg = f"Port {self.port} is already running {cur_model or 'another model'}. Stop server first."
                        self._update_snapshot(starting_all=False, error=msg)
                        self._request_ui_refresh()
                        self._queue_balloon(f"{APP_NAME} Busy", msg, level="warning")
                        return
                else:
                    spawned, msg = self._spawn_gemma4_process(ctx=GEMMA4_DEFAULT_CTX)
                    if not spawned:
                        self._update_snapshot(starting_all=False, error=msg)
                        self._request_ui_refresh()
                        self._queue_balloon(f"{APP_NAME} Error", msg, level="error")
                        return

                ready, rmsg = self._wait_for_server_ready(timeout_s=120.0, default_model="gemma4")
                if not ready:
                    self._update_snapshot(starting_all=False, error=rmsg)
                    self._request_ui_refresh()
                    self._queue_balloon(f"{APP_NAME} Error", rmsg, level="error")
                    return

                self._update_snapshot(starting_all=False, error="")
                self._request_ui_refresh()
                self._wake_event.set()
                self._queue_balloon(
                    "Gemma 4 E4B Ready",
                    f"Light Mode ({_fmt_ctx(GEMMA4_DEFAULT_CTX)}) online \u2014 low RAM",
                    level="info",
                )
                if open_browser:
                    self._open_url(f"http://127.0.0.1:{self.port}/")
            finally:
                self._update_snapshot(starting_all=False)
                self._request_ui_refresh()
                self._busy_action.release()

        self._run_bg(worker)

    def _action_load_server(self) -> None:
        if not self._busy_action.acquire(blocking=False):
            return

        def worker():
            try:
                self._update_snapshot(error="", changing=True)
                self._request_ui_refresh()
                ok, data, _ = probe_health(self.port, timeout=1.5)
                if ok and isinstance(data, dict) and str(data.get("status") or "") == "offline":
                    reloaded, msg = reload_model(self.port)
                    if not reloaded:
                        self._update_snapshot(changing=False, error=msg)
                        self._queue_balloon(f"{APP_NAME} Load Error", msg, level="error")
                        return
                elif not ok:
                    spawned, msg = self._spawn_server_process()
                    if not spawned:
                        self._update_snapshot(changing=False, error=msg)
                        self._queue_balloon(f"{APP_NAME} Start Error", msg, level="error")
                        return
                ready, rmsg = self._wait_for_server_ready(timeout_s=180.0)
                if not ready:
                    self._update_snapshot(changing=False, error=rmsg)
                    self._queue_balloon(f"{APP_NAME} Error", rmsg, level="error")
                    return
                self._queue_balloon("WarpDrive61 Ready", "Qwen4 server loaded and ready.", level="info")
            finally:
                self._update_snapshot(changing=False)
                self._request_ui_refresh()
                self._wake_event.set()
                self._busy_action.release()

        self._run_bg(worker)

    def _action_unload_model(self) -> None:
        def worker():
            ok, msg = unload_model(self.port)
            if ok:
                self._update_snapshot(status="offline", error="")
                self._queue_balloon("GPU VRAM Freed", "Model unloaded \u2014 VRAM ready for gaming", level="info")
            else:
                self._queue_balloon("Unload Failed", msg, level="warning")
            self._wake_event.set()

        self._run_bg(worker)

    def _stop_server_sync(self, notify: bool = True) -> tuple[bool, str]:
        up, _, _ = probe_health(self.port, timeout=1.5)
        stopped = False
        msg = "Server is already stopped."
        if up:
            ok, res_msg = stop_server(self.port, timeout=5.0)
            if ok:
                # Wait briefly for listener to exit.
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    still_up, _, _ = probe_health(self.port, timeout=0.6)
                    if not still_up:
                        break
                    time.sleep(0.3)
                stopped = True
                msg = "Server stopped cleanly."
            else:
                msg = res_msg

        if self._server_proc is not None and self._server_proc.poll() is None and (not up or not stopped):
            try:
                self._server_proc.terminate()
                try:
                    self._server_proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    self._server_proc.kill()
                    self._server_proc.wait(timeout=3)
                stopped = True
                msg = "Server process stopped."
            except OSError as exc:
                msg = f"Failed to terminate server: {exc}"

        if stopped or not up:
            self._update_snapshot(server_up=False, status="stopped", error="", tok_s=None)
            self._request_ui_refresh()
            if notify and stopped:
                self._queue_balloon("WarpDrive61 Stopped", "Server stopped cleanly \u2014 GPU & RAM free", level="info")
        elif notify:
            self._queue_balloon("Stop Failed", msg, level="warning")
        self._wake_event.set()
        return stopped or not up, msg

    def _action_ensure_sunna(self) -> None:
        def worker():
            b_sh = win_to_wsl_path(BRIDGE_SCRIPT)
            g_sh = win_to_wsl_path(GATEWAY_SCRIPT)
            ok, msg = _run_wsl_script(
                f"WARP61_PORT={self.port} WARP61_TARGET_PORT={self.port} bash {_sh_quote(b_sh)} start && "
                f"bash {_sh_quote(g_sh)} ensure",
                timeout=85.0,
            )
            if ok:
                self._queue_balloon("Sunna Online", "WSL2 bridge + Hermes gateway ready.", level="info")
            else:
                self._queue_balloon("Sunna Error", msg or "Bridge/gateway ensure failed.", level="warning")
            self._wake_event.set()

        self._run_bg(worker)

    def _restart_sunna_gateway_sync(self) -> tuple[bool, str]:
        ok, msg = restart_sunna_gateway(timeout=75.0)
        if ok:
            self._update_snapshot(wsl_available=True, gateway_ok=True)
            self._request_ui_refresh()
            self._queue_balloon(
                "Sunna Gateway Restarted",
                msg or "Sunna (warp61) Telegram gateway is online.",
                level="info",
            )
        else:
            self._update_snapshot(gateway_ok=False)
            self._request_ui_refresh()
            self._queue_balloon(
                "Sunna Gateway Restart Failed",
                msg or "Could not restart Sunna (warp61) Telegram gateway.",
                level="warning",
            )
        self._wake_event.set()
        return ok, msg

    def _action_restart_sunna_gateway(self) -> None:
        if not self._gateway_action_lock.acquire(blocking=False):
            return

        def worker():
            try:
                self._restart_sunna_gateway_sync()
            finally:
                self._gateway_action_lock.release()

        self._run_bg(worker)

    def _action_restart_bridge(self) -> None:
        def worker():
            b_sh = win_to_wsl_path(BRIDGE_SCRIPT)
            ok, msg = _run_wsl_script(
                f"WARP61_PORT={self.port} WARP61_TARGET_PORT={self.port} bash {_sh_quote(b_sh)} restart",
                timeout=30.0,
            )
            if ok:
                self._queue_balloon("WSL2 Bridge Restarted", f"127.0.0.1:{self.port} bridge is active.", level="info")
            else:
                self._queue_balloon("Bridge Restart Failed", msg or "Could not restart bridge.", level="warning")
            self._wake_event.set()

        self._run_bg(worker)

    def _open_wsl_terminal(self, bash_cmd: str) -> None:
        wt_exe = shutil.which("wt")
        if wt_exe:
            cmd = [wt_exe, "wsl", "-e", "bash", "-lc", bash_cmd]
            try:
                subprocess.Popen(cmd, cwd=str(REPO_ROOT))
                return
            except OSError:
                pass
        cmd = ["cmd.exe", "/k", "wsl", "-e", "bash", "-lc", bash_cmd]
        try:
            subprocess.Popen(cmd, cwd=str(REPO_ROOT), creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        except OSError:
            pass

    def _open_log_file(self) -> None:
        TARGET_DIR.mkdir(parents=True, exist_ok=True)
        if not SERVER_LOG_PATH.exists():
            SERVER_LOG_PATH.write_text("WarpDrive61 tray server log (empty)\n", encoding="utf-8")
        try:
            os.startfile(str(SERVER_LOG_PATH))  # type: ignore[attr-defined]
        except Exception:
            try:
                subprocess.Popen(["notepad.exe", str(SERVER_LOG_PATH)])
            except OSError:
                pass

    def _handle_command(self, cmd: int) -> None:
        if cmd == CMD_START_ALL:
            self._action_start_all(open_browser=True)
        elif cmd == CMD_START_GEMMA4:
            self._action_start_gemma4(open_browser=True)
        elif cmd == CMD_OPEN_UI:
            self._open_url(f"http://127.0.0.1:{self.port}/")
        elif cmd == CMD_OPEN_WORK:
            self._open_url(f"http://127.0.0.1:{self.port}/#work")
        elif cmd == CMD_LOAD_SERVER:
            self._action_load_server()
        elif cmd == CMD_UNLOAD_MODEL:
            self._action_unload_model()
        elif cmd == CMD_STOP_SERVER:
            self._run_bg(lambda: self._stop_server_sync(notify=True))
        elif cmd == CMD_ENSURE_SUNNA:
            self._action_ensure_sunna()
        elif cmd == CMD_RESTART_SUNNA_GATEWAY:
            self._action_restart_sunna_gateway()
        elif cmd == CMD_RESTART_BRIDGE:
            self._action_restart_bridge()
        elif cmd == CMD_OPEN_SUNNA_CLI:
            self._open_wsl_terminal("hermes -p warp61 chat")
        elif cmd == CMD_VIEW_GATEWAY_LOG:
            g_sh = win_to_wsl_path(GATEWAY_SCRIPT)
            self._open_wsl_terminal(f"bash {_sh_quote(g_sh)} logs 80; echo; read -n 1 -s -r -p 'Press any key to close...'")
        elif cmd == CMD_OPEN_FOLDER:
            try:
                subprocess.Popen(["explorer.exe", str(REPO_ROOT)])
            except OSError:
                pass
        elif cmd == CMD_OPEN_LOG:
            self._open_log_file()
        elif cmd == CMD_REFRESH_NOW:
            self._wake_event.set()
        elif cmd == CMD_TOGGLE_STARTUP:
            new_val = not is_startup_enabled()
            try:
                set_startup_enabled(new_val)
                label = "enabled" if new_val else "disabled"
                self._queue_balloon("Start with Windows", f"Tray auto-start {label}.", level="info")
            except OSError as exc:
                self._queue_balloon("Startup Setting Failed", str(exc), level="error")
        elif cmd == CMD_QUIT_KEEP:
            self.quit()
        elif cmd == CMD_QUIT_STOP:
            def stop_and_quit():
                self._stop_server_sync(notify=False)
                self.quit()
            self._run_bg(stop_and_quit)

    def quit(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._hwnd:
            try:
                win32gui.PostMessage(self._hwnd, win32con.WM_CLOSE, 0, 0)
            except Exception:
                pass

    def _cleanup_window(self) -> None:
        self._remove_tray_icon()
        if self._hwnd:
            try:
                win32gui.DestroyWindow(self._hwnd)
            except Exception:
                pass
            self._hwnd = 0
        if self._class_atom is not None:
            try:
                win32gui.UnregisterClass(self._class_atom, self._hinstance)
            except Exception:
                pass
            self._class_atom = None

    def run(self) -> int:
        if not self.acquire_mutex():
            if self.open_on_launch:
                self._open_url(f"http://127.0.0.1:{self.port}/")
            return 0
        try:
            self._create_window()
            self._add_tray_icon()
            poller = threading.Thread(target=self._poller_loop, daemon=True)
            poller.start()
            if self.start_all_on_launch:
                self._action_start_all(open_browser=True)
            elif self.open_on_launch:
                self._open_url(f"http://127.0.0.1:{self.port}/")
            win32gui.PumpMessages()
            return 0
        finally:
            self._stop_event.set()
            self._wake_event.set()
            self._cleanup_window()
            self.release_mutex()

    def self_test(self) -> int:
        """Verify icons, hidden Win32 window, native menu, and tooltip limits cleanly."""
        if win32gui is None:
            raise RuntimeError("pywin32 is required on Windows")
        for st in TRAY_STATES:
            ico = ensure_icon_file(st)
            if not ico.is_file() or ico.stat().st_size < 100:
                raise RuntimeError(f"Invalid .ico for state {st}: {ico}")
            hicon = load_hicon(st)
            if not hicon:
                raise RuntimeError(f"LoadImage failed for state {st}")
            win32gui.DestroyIcon(hicon)

        # Verify tooltip clamp across all states (including Gemma 4 E4B Light Mode).
        for st, kwargs in (
            ("ready_all", dict(server_up=True, status="ready", model="qwen4", context=81920, tok_s=31.4, vram_used_mb=6963, vram_total_mb=8192, gpu_temp_c=48, bridge_ok=True, gateway_ok=True)),
            ("ready", dict(server_up=True, status="ready", model="gemma4", context=16384, tok_s=40.2, vram_used_mb=5120, vram_total_mb=8192, gpu_temp_c=52)),
            ("busy", dict(server_up=True, status="loading", model="gemma4", context=16384, vram_used_mb=4096, vram_total_mb=8192, gpu_temp_c=49)),
            ("idle", dict(server_up=False, status="stopped", vram_used_mb=512, vram_total_mb=8192, gpu_temp_c=44)),
            ("error", dict(error="A" * 200, vram_used_mb=512, vram_total_mb=8192, gpu_temp_c=44)),
        ):
            snap = TraySnapshot(port=self.port, **kwargs)
            assert classify_state(snap) == st, f"Expected {st}, got {classify_state(snap)}"
            tip = format_tooltip(snap)
            assert 0 < len(tip) <= TOOLTIP_MAX_LEN, f"Tooltip out of bounds: {len(tip)}"

        self._create_window()
        try:
            menu = build_context_menu(TraySnapshot(port=self.port), startup_on=False)
            count = win32gui.GetMenuItemCount(menu)
            win32gui.DestroyMenu(menu)
            if count < 5:
                raise RuntimeError(f"Unexpected menu item count: {count}")
        finally:
            self._cleanup_window()
        print(f"[warp-tray] self-test OK (icons={len(TRAY_STATES)}, menu_items={count}, max_tip={TOOLTIP_MAX_LEN})")
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WarpDrive61 Windows System Tray Controller")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Local server port (default: 8787)")
    parser.add_argument("--start-all", action="store_true", help="Immediately trigger One-Click Start All")
    parser.add_argument("--open", action="store_true", help="Open Web Harness (also if tray already running)")
    parser.add_argument("--self-test", action="store_true", help="Verify icons, Win32 window, menu, and tooltips")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if os.name == "nt":
        # Make tray icon DPI-aware on Windows 10 when possible.
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    args = parse_args(argv)
    if args.self_test:
        return WarpTrayApp(port=args.port).self_test()
    if win32gui is None:
        print("ERROR: pywin32 is required to run WarpDrive61 tray.", file=sys.stderr)
        return 1
    app = WarpTrayApp(port=args.port, start_all=args.start_all, open_browser=args.open)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
