"""Run a trusted draft in a temporary Chrome profile, without a project server."""

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

ORIGIN = "https://draft.invalid"
TYPES = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".svg": "image/svg+xml",
}
POLICY = (
    "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; "
    "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data: blob:; worker-src 'none'; "
    "sandbox allow-same-origin allow-scripts"
)


def run(root, entry="index.html", visible=False):
    from projects import read, scan

    names, _ = scan(root, True)
    if entry not in names or not entry.lower().endswith(".html"):
        raise ValueError("Choose an HTML entry file in the draft")
    files = {
        k: read(root, k).decode("utf8")
        for k in names
        if Path(k).suffix.lower() in TYPES
    }
    # No project path, credentials, executable or command line from the model.
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "WINDIR",
            "USERPROFILE",
            "LOCALAPPDATA",
            "APPDATA",
            "TEMP",
            "TMP",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "PROGRAMW6432",
            "SYSTEMDRIVE",
            "COMSPEC",
        }
    }
    proc = subprocess.Popen(
        [sys.executable, "-P", str(Path(__file__).resolve())],
        cwd=Path(__file__).parent,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    detached = False
    try:
        timer = threading.Timer(25, proc.kill)
        timer.start()
        try:
            proc.stdin.write(
                json.dumps([files, entry, visible], ensure_ascii=False).encode()
            )
            proc.stdin.close()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Chrome check timed out or could not start")
            result = json.loads(line)
            if result.get("error"):
                raise RuntimeError(result["error"])
            if visible:
                # Keep the worker alive until the user closes the preview.
                threading.Thread(target=proc.wait, daemon=True).start()
                detached = True
            else:
                proc.wait(timeout=5)
            return result
        finally:
            timer.cancel()
    finally:
        if not detached:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        proc.stdout.close()
        proc.stdin.close()


def browse(files, entry, visible):
    from playwright.sync_api import sync_playwright

    errors = []

    def report(message):
        if len(errors) < 5:
            errors.append(str(message)[:240])

    def route(r):
        u = urlsplit(r.request.url)
        key = unquote(u.path[1:])
        if (
            u.scheme != "https"
            or u.netloc != "draft.invalid"
            or key not in files
            or r.request.method != "GET"
        ):
            report("Blocked or missing asset " + u.path)
            return r.abort()
        r.fulfill(
            body=files[key],
            content_type=TYPES[Path(key).suffix.lower()] + "; charset=utf-8",
            headers={
                "Content-Security-Policy": POLICY,
                "X-Content-Type-Options": "nosniff",
            },
        )

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            chromium_sandbox=True,
            headless=not visible,
            args=[
                "--disable-background-networking",
                "--disable-extensions",
                "--disable-gpu",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
            ],
        )
        ctx = browser.new_context(service_workers="block", accept_downloads=False)
        ctx.route("**/*", route)
        ctx.route_web_socket("**/*", lambda ws: ws.close())
        page = ctx.new_page()
        page.set_default_timeout(6000)
        page.on("pageerror", lambda e: report(e.stack or e))
        page.on(
            "console", lambda msg: report(msg.text) if msg.type == "error" else None
        )
        page.on("crash", lambda _: report("Tab crashed"))
        page.goto(ORIGIN + "/" + quote(entry))
        page.wait_for_timeout(400)
        checks = ["load"]
        if not visible:
            start = page.get_by_role(
                "button",
                name=re.compile(r"^(start( game)?|play( now)?)$", re.IGNORECASE),
            )
            if start.count() == 1 and start.is_visible() and start.is_enabled():
                start.click(timeout=2000)
                checks.append("start")
            if page.locator("canvas:visible").count():
                for key in [
                    "ArrowLeft",
                    "ArrowUp",
                    "ArrowDown",
                    "c",
                    "Space",
                    "p",
                    "p",
                ]:
                    page.keyboard.press(key)
                checks.append("canvas keys")
            page.wait_for_timeout(450)
        if (
            not page.locator("body").inner_text().strip()
            and not page.locator("canvas:visible,svg:visible,img:visible").count()
        ):
            report("Empty page")
        print(json.dumps({"checks": checks, "errors": errors}), flush=True)
        if visible:
            while browser.is_connected() and not page.is_closed():
                page.wait_for_timeout(500)
        browser.close()


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--check"]:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            print(json.dumps(run(Path.cwd(), os.environ["WARP_PI_WEB"])))
        else:
            browse(*json.loads(sys.stdin.buffer.read()))
    except Exception as exc:  # noqa: BLE001 - return worker failures over the JSON pipe
        print(
            json.dumps(
                {"error": "Chrome unavailable or check interrupted. " + str(exc)[:240]}
            ),
            flush=True,
        )
