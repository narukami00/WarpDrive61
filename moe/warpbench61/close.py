"""Test the real server's idle close, restart, continuation and retry on a private cache."""
import argparse
from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from bench import BASE, MOE, WEIGHTS
import cache_admin
import server


@contextmanager
def start():
    args = SimpleNamespace(model=os.environ["WARP_TEST_Q4_HEADER"],
                           qwen4=os.environ["WARP_TEST_Q4_TABLE"], ctx=32768,
                           threads=8, gpu=0, batch=512, lazy=True,
                           expert_cache=False, log=deque(maxlen=128))
    start_time = time.monotonic()
    agent = server.Worker(args)
    try:
        while agent.status == "loading" and time.monotonic() - start_time < 180:
            time.sleep(.1)
        if agent.status != "ready":
            raise RuntimeError(agent.status)
        yield agent
    finally:
        t0 = time.monotonic()
        agent.stop()
        print("stop", round(time.monotonic() - t0, 3), "exit", agent.proc.poll())


def ask(agent, messages):
    parts = []
    with agent.lock:
        reason, usage = agent.run(dict(_harness=True, messages=messages, enable_thinking=False,
                                       max_tokens=256), {}, lambda d: parts.append(d.get("content", "")),
                                  lambda: None)
        agent.count_bytes(b"barrier")
    answer = "".join(parts)
    print("reply", reason, agent.last, repr(answer[:64]))
    if reason != "stop" or not answer.strip():
        raise RuntimeError("incomplete output")
    return answer, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=MOE / "target/release/warp-qwen4.exe")
    args = p.parse_args()
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
    for i, name in enumerate(("WARP_TEST_Q4_HEADER", "WARP_TEST_Q4_TABLE"), 1):
        env[name] = str(Path(env.get(name, BASE / WEIGHTS.format(i))).resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="warpbench61-close-") as tmp, \
            patch.object(server, "ROOT", Path(tmp)), patch.object(server, "MODEL", "qwen4"), \
            patch.dict(os.environ, env, clear=True):
        os.environ.update(WARP_Q4_CACHE_DIR=tmp, WARP_Q4_CACHE_MIB="512", WARP_Q4_NO_VISION="1",
                          WARP_Q4_HOT_MIB="auto", WARP_Q4_PI_RESUME="1")
        exe = Path(tmp) / "target/release/warp-qwen4.exe"
        exe.parent.mkdir(parents=True)
        shutil.copyfile(args.exe, exe)
        code = "".join(f"const route_{i} = {7*i+11};\n" for i in range(110))
        messages = [dict(role="user", content=code + "Repeat the first 12 declarations verbatim. Code only.")]
        with start() as agent:
            answer, n, cold = ask(agent, messages)
            pos = cache_admin.list_slots()["slots"][0]["tokens"]
            expected = n + agent.last["generated"]
            if cold or expected - pos < 64:
                raise RuntimeError("Fixture did not exercise final persistence")
        sealed = cache_admin.list_slots()["slots"][0]["tokens"]
        print("pre-reply", pos, "prompt", n, "expected", expected, "sealed", sealed)
        if sealed != expected:
            raise RuntimeError("Idle worker did not seal the complete reply")
        with start() as agent:
            follow = messages + [dict(role="assistant", content=answer), dict(
                role="user", content="What is the value of route_17? Reply with just the number.")]
            short, _, cached = ask(agent, follow)
            if short.strip() != "130" or cached < sealed:
                raise RuntimeError("Failed to continue from the sealed reply")
            retry, size, cached = ask(agent, messages)
            if (retry, size, cached) != (answer, n, pos):
                raise RuntimeError("Original cut or answer lost")
        print("PASS")


if __name__ == "__main__":
    main()
