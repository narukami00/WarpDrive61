"""Exercise the Work project selector against an isolated, already linked Pi benchmark store."""
import argparse
from collections import deque
import os
from pathlib import Path
import secrets
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import sync_playwright

import bench  # add the project root to sys.path
import restore
import server
import workbench


def wait(check):
    deadline = time.monotonic() + 30
    while not check():
        if time.monotonic() >= deadline:
            raise TimeoutError("No matching worker event")
        time.sleep(.025)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--exchange", action="store_true", help="Also force two resident switches before interruption")
    config = p.parse_args()
    root = config.root.resolve()
    if not Path(os.environ["WARP_Q4_CACHE_DIR"]).name.startswith("warpbench61-"):
        p.error("Require private cache")
    os.environ.update(WARP_Q4_SEAL="0", WARP_Q4_NO_VISION="1")
    server.MODEL = "qwen4"
    args = SimpleNamespace(model=os.environ["WARP_TEST_Q4_HEADER"], qwen4=os.environ["WARP_TEST_Q4_TABLE"],
                           ctx=126976, threads=8, gpu=0, batch=512, lazy=True,
                           expert_cache=False, log=deque(maxlen=128))
    with tempfile.TemporaryDirectory(prefix="warpbench61-ui-") as tmp, \
            server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd:
        with patch.object(server, "ROOT", root):
            agent = httpd.worker = server.Worker(args)
        httpd.control = secrets.token_hex(32)
        httpd.runtime = SimpleNamespace(transition=False)
        httpd.work = workbench.Workbench(httpd, Path(tmp)/"work")
        httpd.model_id = server.MODEL
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            for n in (50000, 100000):
                path = Path(tmp)/f"bench-{n}"
                path.mkdir()
                pr = httpd.work.add(path)
                pr.meta["session"] = (root/f"project-{n}"/"id").read_text()
            wait(lambda: agent.status == "ready" and agent.prefetch_enabled)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.set_default_timeout(8000)
                if config.exchange:
                    def cold_health(route):
                        response = route.fetch()
                        state = response.json()
                        state.update(status="loading")
                        route.fulfill(response=response, json=state)
                    page.route("**/health", cold_health, times=1)
                page.goto(f"http://127.0.0.1:{httpd.server_port}")
                # Start Work before its first ready poll, as on a cold launch.
                # Delay only the browser's health response. All loads use the real worker.
                page.click("#workMode")
                if config.exchange:
                    page.wait_for_timeout(350)
                    if agent.last_prefetch:
                        raise ValueError("Premature hint during reported worker loading")
                wait(lambda: bool(agent.last_prefetch))
                seq = agent.last_prefetch["seq"]
                print("Initial selection", agent.last_prefetch, flush=True)
                page.locator(".projectMain").filter(has_text="bench-50000").first.click()
                wait(lambda: agent.last_prefetch.get("seq", 0) > seq and agent.last_prefetch["state"] == "ready")
                print("Rapid switch", agent.last_prefetch, flush=True)
                if not 50000 < agent.last_prefetch["tokens"] < 60000:
                    raise ValueError("Selection did not resolve the right saved thread")
                if config.exchange:
                    for depth in [100000, 50000, 100000, 50000]:
                        seq = agent.last_prefetch["seq"]
                        page.locator(".projectMain").filter(has_text=f"bench-{depth}").first.click()
                        wait(lambda: agent.last_prefetch.get("seq", 0) > seq
                             and agent.last_prefetch["state"] == "ready")
                        if not depth < agent.last_prefetch["tokens"] < depth + 12000:
                            raise ValueError("Unexpected prefix after swap")
                        print("Warm selection", agent.last_prefetch, flush=True)
                    wait(lambda: sum("Resident KV exchange:" in m for m in list(args.log)) >= 3)
                # Send an unrelated foreground request while 100K is being loaded.
                seq = agent.last_prefetch["seq"]
                page.locator(".projectMain").filter(has_text="bench-100000").first.click()
                wait(lambda: agent.last_prefetch.get("seq", 0) > seq)
                if config.exchange:
                    # Allow the resident exchange to start overwriting rows.
                    time.sleep(.12)
                start = time.monotonic()
                pieces = []
                with agent.lock:
                    reason, usage = agent.run(dict(messages=[dict(role="user",
                        content="What is 21 + 34? Output only the integer.")],
                        enable_thinking=False, max_tokens=32), {},
                        lambda d: pieces.append(d.get("content", "")), lambda: None)
                print("Divergence", agent.last_prefetch, usage, "wall", time.monotonic()-start, flush=True)
                if (agent.last_prefetch["state"] != "cancelled" or usage["prompt_tokens_details"]["cached_tokens"]
                        or reason != "stop" or "".join(pieces).strip() != "55"):
                    raise ValueError("Divergence did not fall back cleanly")
                if config.exchange:
                    seq = agent.last_prefetch["seq"]
                    page.locator(".projectMain").filter(has_text="bench-50000").first.click()
                    wait(lambda: agent.last_prefetch.get("seq", 0) > seq
                         and agent.last_prefetch["state"] != "loading")
                    # The 38-token foreground chat has no sealed checkpoint.
                    # A hint cannot evict it, but real demand must still return
                    # to the correct Pi slot after an interrupted exchange.
                    if agent.last_prefetch["state"] != "protected":
                        raise ValueError(f"Unsealed chat should be protected: {agent.last_prefetch}")
                    expected, data = restore.continuations(Path(os.environ["WARP_Q4_CACHE_DIR"]))[0]
                    if not 50000 < expected < 62000:
                        raise ValueError("Missing smaller registry")
                    with agent.lock:
                        count = agent.count_bytes(data)
                        agent.seq += 1
                        agent.send(f"{agent.seq} 12 {len(data)} 0 0\n".encode() + data)
                        answer = bytearray()
                        started = False
                        while True:
                            event, *fields = agent.lines.get(timeout=45)
                            if event == "begin":
                                if list(map(int, fields[:2])) != [count, expected]:
                                    raise ValueError("Demand recovery used the wrong checkpoint")
                                started = True
                            elif event == "token":
                                answer.extend(bytes.fromhex(fields[0]))
                            elif event == "end":
                                break
                            elif event != "progress":
                                raise ValueError(event)
                        if not started or answer.strip() != b"130":
                            raise ValueError("Wrong continuation after cancellation")
                        print("Recovered on demand", expected, flush=True)
                browser.close()
            print("PASS")
        finally:
            httpd.shutdown()
            httpd.work.stop()
            agent.stop()


if __name__ == "__main__":
    main()
