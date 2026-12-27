"""Loopback app viewer. The parent Work origin never embeds a dev server.

Playwright owns a disposable, credential-free profile in a dedicated thread.
Frames and input events are the interface. No caller-supplied JavaScript.
"""

import base64
import json
import queue
import threading
from concurrent.futures import Future, TimeoutError
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).parent
PRIVATE = (
    '[data-private], input[type=password], input[type=file], [autocomplete^="cc-"], '
    '[autocomplete="one-time-code"], input[name*="password" i], input[name*="token" i], '
    'input[name*="secret" i], input[name*="api_key" i], input[name*="otp" i]'
)
RECORD_MASK = (
    "[data-private], input:not([type=checkbox],[type=radio],[type=button],[type=submit],[type=reset]), "
    "textarea, select, [contenteditable]"
)
COMMANDS = frozenset(
    {
        "regions",
        "inspect",
        "describe",
        "palette",
        "style",
        "undoStyle",
        "resetStyle",
        "record",
        "finishRecord",
        "replay",
        "report",
        "game",
        "metrics",
        "audit",
    }
)


def local_path(path):
    if (
        not isinstance(path, str)
        or len(path) > 2000
        or not path.startswith("/")
        or path.startswith("//")
        or "\\" in path
        or any(ord(c) < 32 for c in path)
        or urlsplit(path).netloc
    ):
        raise ValueError("Use a path on this server, starting with /.")
    return path


def api_request(port, body):
    method = body.get("method", "GET")
    if method not in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
        raise ValueError("Unsupported method")
    path = local_path(body.get("path"))
    data = body.get("body", "")
    if not isinstance(data, str) or len(data) > 32000:
        raise ValueError("Request body must be small.")
    if method not in ("GET", "HEAD") and body.get("confirm") is not True:
        raise ValueError("Confirm this request before sending.")
    headers = {"Accept": "application/json, text/plain, */*"}
    if data:
        json.loads(data)
        headers["Content-Type"] = "application/json"
    conn = HTTPConnection("127.0.0.1", port, timeout=6)
    try:
        conn.request(method, path, data.encode() if data else None, headers)
        res = conn.getresponse()
        raw = res.read(96001)
        text = raw[:96000].decode("utf-8", "replace")
        return dict(
            status=res.status,
            contentType=res.getheader("Content-Type", ""),
            body=text,
            truncated=len(raw) > 96000,
        )
    finally:
        conn.close()


class Viewer:
    def __init__(self, port):
        self.origin = f"http://127.0.0.1:{port}"
        self.queue = queue.Queue(maxsize=6)
        self.closed = threading.Event()
        self.diagnostics = []
        self.thread = threading.Thread(target=self._loop, daemon=True, name="studio-viewer")
        self.thread.start()

    def call(self, body):
        if self.closed.is_set():
            raise ValueError("Viewer closed. Reopen the app.")
        f = Future()
        try:
            self.queue.put((f, body), timeout=0.5)
            return f.result(timeout=115 if "replay" in body else 60 if "path" in body else 22)
        except (queue.Full, TimeoutError) as exc:
            f.cancel()
            raise ValueError("Viewer took too long. Stop the app or reload.") from exc

    def close(self):
        self.closed.set()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=3)

    def report(self, msg):
        msg = str(msg).splitlines()[0][:300] if msg else ""
        if msg and msg not in self.diagnostics:
            self.diagnostics = (self.diagnostics + [msg])[-15:]

    def _loop(self):
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    channel="chrome",
                    headless=True,
                    args=[
                        "--use-angle=swiftshader",
                        "--enable-unsafe-swiftshader",
                        "--disable-background-networking",
                        "--disable-extensions",
                    ],
                )
                try:
                    ctx = browser.new_context(
                        service_workers="block",
                        accept_downloads=False,
                        viewport={"width": 1120, "height": 760},
                    )

                    def route(r):
                        if r.request.url.startswith(self.origin + "/"):
                            return r.continue_()
                        self.report(
                            "Blocked external request · " + urlsplit(r.request.url).hostname
                            if urlsplit(r.request.url).hostname
                            else "External request blocked"
                        )
                        r.abort()

                    ctx.route("**/*", route)

                    def socket(ws):
                        if ws.url.startswith(self.origin.replace("http:", "ws:") + "/"):
                            ws.connect_to_server()
                        else:
                            ws.close()

                    ctx.route_web_socket("**/*", socket)
                    script = "\n;\n".join(
                        p.read_text(encoding="utf-8") for p in sorted((ROOT / "ui/frame").glob("*.js"))
                    )
                    ctx.add_init_script("if(top===window){" + script + "\n}")
                    page = ctx.new_page()
                    page.set_default_timeout(3500)
                    page.on("pageerror", self.report)
                    page.on(
                        "console", lambda msg: self.report(msg.text) if msg.type == "error" else None
                    )
                    page.on(
                        "response",
                        lambda res: (
                            self.report(f"{res.status} {urlsplit(res.url).path}")
                            if res.status >= 400
                            else None
                        ),
                    )
                    page.on("popup", lambda extra: extra.close())
                    while not self.closed.is_set():
                        try:
                            item = self.queue.get(timeout=0.25)
                        except queue.Empty:
                            continue
                        if item is None:
                            break
                        f, body = item
                        if not f.set_running_or_notify_cancel():
                            continue
                        try:
                            f.set_result(self._handle(page, body))
                        except Exception as exc:
                            f.set_exception(ValueError(str(exc)[:400]))
                finally:
                    browser.close()
        except Exception as exc:
            self.report("Could not start isolated Chrome. " + str(exc))
        finally:
            self.closed.set()
            while True:
                try:
                    item = self.queue.get_nowait()
                except queue.Empty:
                    break
                if item and not item[0].done():
                    item[0].set_exception(ValueError("; ".join(self.diagnostics) or "Viewer closed"))

    def _handle(self, page, body):
        w = max(240, min(1920, int(body.get("width", 1120))))
        h = max(180, min(1400, int(body.get("height", 760))))
        if "width" in body and page.viewport_size != {"width": w, "height": h}:
            page.set_viewport_size({"width": w, "height": h})
        if "path" in body or page.url == "about:blank":
            self.diagnostics.clear()
            # Next.js can compile its first route on demand long after the
            # loopback socket starts accepting connections.
            page.goto(
                self.origin + local_path(body.get("path", "/")),
                wait_until="domcontentloaded",
                timeout=48000,
            )
        if not page.url.startswith(self.origin + "/"):
            raise ValueError("Managed app tried to leave its assigned origin.")
        if "replay" in body:
            from studio_replay import app_replay

            log = app_replay(page, body["replay"])
            page.wait_for_timeout(200)
            image = page.screenshot(
                type="png", timeout=5000, mask=[page.locator(RECORD_MASK)], mask_color="#777777"
            )
            return dict(
                frame="data:image/png;base64," + base64.b64encode(image).decode(),
                actions=log,
                errors=self.diagnostics,
            )
        if "command" in body:
            if body["command"] not in COMMANDS:
                raise ValueError("Unknown inspector command")
            value = page.evaluate(
                """async ({command,args})=>Promise.race([
                window.__warpFrame.dispatch(command,args),
                new Promise((_,reject)=>setTimeout(()=>reject(Error('Inspector timeout')),3500))
            ])""",
                {"command": body["command"], "args": body.get("args", {})},
            )
            if len(json.dumps(value)) > 120000:
                raise ValueError("Inspector response too large")
            return {"value": value}
        events = body.get("events", [])
        if not isinstance(events, list) or len(events) > 70:
            raise ValueError("Too many input events")
        for e in events:
            k = e.get("type")
            if k in ("move", "down", "up", "wheel"):
                x = max(0, min(page.viewport_size["width"] - 1, float(e["x"])))
                y = max(0, min(page.viewport_size["height"] - 1, float(e["y"])))
                page.mouse.move(x, y)
                button = "right" if e.get("button") == 2 else "left"
                if k == "down":
                    page.mouse.down(button=button)
                if k == "up":
                    page.mouse.up(button=button)
                if k == "wheel":
                    page.mouse.wheel(
                        max(-2000, min(2000, float(e.get("dx", 0)))),
                        max(-2000, min(2000, float(e["dy"]))),
                    )
            elif k in ("keyUp", "keyDown"):
                key = str(e["key"])[:24]
                if k == "keyUp":
                    page.keyboard.up(key)
                else:
                    page.keyboard.down(key)
            elif k == "text":
                page.keyboard.insert_text(str(e["value"])[:2048])
            else:
                raise ValueError("Unknown input event")
        png = bool(body.get("png"))
        mask = [page.locator(RECORD_MASK if body.get("redactFields") else PRIVATE)] if png else []
        data = page.screenshot(
            type="png" if png else "jpeg",
            quality=None if png else 74,
            timeout=5000,
            mask=mask,
            mask_color="#777777",
        )
        return dict(
            frame="data:image/"
            + ("png" if png else "jpeg")
            + ";base64,"
            + base64.b64encode(data).decode(),
            errors=list(self.diagnostics),
            path=page.url[len(self.origin) :].split("?")[0][:500],
            width=page.viewport_size["width"],
            height=page.viewport_size["height"],
        )
