"""Exercise the Pi text envelope and encrypted history in fresh Python workers."""
import os
import shutil
import sys
import tempfile
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import server


@contextmanager
def start(ctx):
    args = SimpleNamespace(model=os.environ["WARP_TEST_Q4_HEADER"],
        qwen4=os.environ["WARP_TEST_Q4_TABLE"], batch=int(os.getenv("WARP_TEST_BATCH","128")),
        threads=8, gpu=int(os.getenv("WARP_TEST_GPU","1")),
        ctx=ctx, lazy=False, expert_cache=False, log=deque(maxlen=64))
    t0 = time.monotonic()
    agent = server.Worker(args)
    try:
        while agent.status=="loading" and time.monotonic()-t0<180:
            time.sleep(.1)
        assert agent.status=="ready"
        print(f"ready {ctx} in {time.monotonic()-t0:.2f}s", flush=True)
        yield agent
    finally:
        agent.stop()


def ask(agent, label, messages):
    output = []
    t0 = time.monotonic()
    def emit(delta):
        output.append(delta.get("content",""))
    with agent.lock:
        reason, usage = agent.run(dict(_harness=True, messages=messages, enable_thinking=True,
            reasoning_budget=32, max_tokens=96), {}, emit, lambda: None)
    elapsed = time.monotonic()-t0
    answer = "".join(output)
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    n = usage["prompt_tokens"]
    print(f"RESULT {label}: {cached}/{n} reused, prefill {agent.last['prefill_s']}s, "
          f"whole reply {elapsed:.3f}s, {answer!r}", flush=True)
    assert reason=="stop" and answer.strip()
    return answer, cached, n


def user(s):
    return dict(role="user", content=s)


def main():
    def code(start, end):
        return "".join(f"const item_{i} = {i + 12};\n" for i in range(start, end))

    with tempfile.TemporaryDirectory() as tmp, patch.object(server,"ROOT",Path(tmp)), patch.dict(
        os.environ, WARP_Q4_CACHE_DIR=tmp, WARP_Q4_CACHE_MIB="1024",
        WARP_Q4_PI_RESUME="1", WARP_Q4_NO_VISION="1"):
        exe = Path(tmp)/"target/release/warp-qwen4.exe"
        exe.parent.mkdir(parents=True)
        shutil.copyfile(ROOT/"target/qwen4-build/release/warp-moe.exe",exe)
        messages = [user("Inspect this JavaScript fixture.\n" + code(0,780)
                         + "What is the value of item_17? Output only the number.")]
        other = [user("Different project. Reply only with 7.")]
        with start(32768) as a:
            answer, hit, n = ask(a, "cold", messages)
            assert hit==0 and n>8192 and answer.strip()=="29"
            messages += [dict(role="assistant",content=answer),
                         user(code(780,880) + "What is the value of item_804? Output only the number.")]
            answer, hit, m = ask(a, "continuation", messages)
            assert hit>=n and m>hit+512 and answer.strip()=="816"
            ask(a, "switch", other)
            assert ask(a, "back", messages)==(answer,m-8,m)
        with start(49152) as a:
            assert a.history.entries
            assert ask(a, "relaunch", messages)==(answer,m-8,m)
            messages += [dict(role="assistant",content=answer),
                         user("Add 1 to that last answer. Output just the number.")]
            final, hit, size = ask(a, "follow_up", messages)
            assert hit>=m and final.strip()=="817"
        print("PASS", flush=True)


if __name__=="__main__":
    main()
