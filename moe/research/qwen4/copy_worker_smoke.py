"""Live worker and HTTP smoke. Uses an ephemeral port and a fresh Work directory.

No user sessions, launchers or model defaults are changed. Requires idle GPU.
"""

import argparse
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from copy_bench import BASE, BODY, REL, ROOT, SOURCE, fixture

sys.path.insert(0, str(ROOT))
import runtime
import server


def edit_checks(worker, vision=False):
    def request(messages, limit=224, *, cancel=False, stop=None):
        done = threading.Event()
        body = {
            "messages": messages,
            "max_tokens": limit,
            "enable_thinking": False,
            "_work_cancel": done,
            "_harness": True,
        }
        if stop:
            body["stop"] = stop
        output = []

        def on_delta(delta):
            if "content" in delta:
                output.append(delta["content"])
                if cancel and len(output) == 12:
                    done.set()

        with worker.lock:
            count = worker.count(body)
            try:
                reason, usage = worker.run(body, {}, on_delta, lambda: None)
            except ConnectionAbortedError:
                assert cancel and done.is_set()
                return "".join(output), count, None, None
        assert not cancel
        assert usage["prompt_tokens"] == count
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        return "".join(output), count, cached, reason

    def user(text):
        return {"role": "user", "content": text}

    messages = [user(fixture("edit"))]
    expected = SOURCE.replace("limit: int = 10", "limit: int = 25").rstrip()
    fragment, count, _, _ = request(messages, cancel=True)
    assert 0 < len(fragment) < len(expected) and expected.startswith(fragment)
    full, total, cached, reason = request(messages)
    assert full.rstrip() == expected and reason == "stop"
    assert count == total and 0 < count - cached <= 16, (count, cached)
    print(
        f"Mid-block cancellation and exact retry passed ({cached}/{count} reused)",
        flush=True,
    )

    follow = messages + [
        {"role": "assistant", "content": full},
        user("What is the new default value? Answer only with its decimal number."),
    ]
    warm, _, cached, _ = request(follow, 20)
    assert warm.strip() == "25" and cached >= total, (warm, cached)
    request([user("Output just 7.")], 8)
    cold, _, cached, _ = request(follow, 20)
    assert warm == cold and cached == 0
    cropped, _, _, reason = request(messages, 37)
    assert (
        reason == "length"
        and expected.startswith(cropped)
        and 0 < len(cropped) < len(expected)
    )
    stopped, _, _, reason = request(messages, stop=["def summarize"])
    assert reason == "stop" and stopped == expected.split("def summarize")[0]
    retry, _, cached, _ = request(messages)
    assert retry == full and cached >= total - 16
    print(
        "Live continuation, cold replay, length and stop-sequence checks passed",
        flush=True,
    )
    if vision:
        import base64
        import io

        from PIL import Image

        assert worker.native_vision, "requires the native Qwen4 vision encoder"
        # Identical text with different image hashes must not reuse the old
        # visual prefix. Each swatch spans multiple ordinary prefill chunks.
        for index, color in enumerate(("red", "blue")):
            data = io.BytesIO()
            Image.new("RGB", (512, 512), color).save(data, "PNG")
            url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
            prompt = [
                user(
                    [
                        {"type": "image_url", "image_url": {"url": url}},
                        {
                            "type": "text",
                            "text": "Name the solid color in this image. Reply in English with one word.",
                        },
                    ]
                )
            ]
            first, count, cached, _ = request(prompt, 16)
            assert count > 128 and cached < count - 128, (count, cached)
            assert color in first.lower(), (index, first)
            replay, length, reused, _ = request(prompt, 16)
            assert first == replay and count == length and reused > 128, (
                replay,
                reused,
            )
            print(
                f"Native vision {color} and retry passed ({reused}/{count} reused)",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exe", type=Path, default=ROOT / "target/qwen4-build/release/warp-moe.exe"
    )
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--rows", type=int, default=24, choices=range(8, 33))
    args = parser.parse_args()
    shard = Path.home() / ".lmstudio/models" / REL / (BASE + "2-of-00002.gguf")
    opts = SimpleNamespace(
        qwen4=str(shard), model=str(BODY), ctx=32768, expert_cache=False
    )
    with (
        tempfile.TemporaryDirectory(dir=ROOT / "target") as directory,
        server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as httpd,
    ):
        root = Path(directory)
        exe = root / "target/release/warp-qwen4.exe"
        exe.parent.mkdir(parents=True)
        shutil.copyfile(args.exe, exe)
        runtime.STORE = root / "state/engine.json"
        httpd.model_id = server.MODEL = "qwen4"
        httpd.control = secrets.token_hex(32)
        httpd.work = server.Workbench(httpd, root / "work")
        env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
        # This test explicitly requires a cold control after switching prompts.
        env.update(WARP_Q4_WORK_COPY=str(args.rows), WARP_Q4_HOT_MIB="auto", WARP_Q4_CACHE_MIB="0")
        with (
            patch.object(server, "ROOT", root),
            patch.dict(os.environ, env, clear=True),
        ):
            httpd.runtime = runtime.Runtime(httpd, opts, server.Worker)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 300
            while httpd.worker.status == "loading" and time.monotonic() < deadline:
                time.sleep(0.2)
            assert httpd.worker.status == "ready"
            edit_checks(httpd.worker, args.vision)
            assert any(
                re.search(r"prompt-copy .*accepted=[1-9]", line)
                for line in list(httpd.runtime.log.copy())
            ), "no accepted drafts"
            scripts = [("server_smoke.py", ["--browser"] if args.browser else [])]
            if args.recovery:
                scripts.append(("recovery_smoke.py", []))
            for script, flags in scripts:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).with_name(script)),
                        "--port",
                        str(httpd.server_port),
                        *flags,
                    ],
                    check=True,
                    timeout=900,
                )
        finally:
            httpd.shutdown()
            thread.join()
            httpd.work.stop()
            httpd.runtime.close()


if __name__ == "__main__":
    main()
