"""WarpBench61: reproducible local Qwen4 worker cache workloads. No HTTP or user sessions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

MOE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MOE))
import chat

BASE = Path.home() / ".lmstudio/models/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"
WEIGHTS = "Qwen4-35B-A3B-UD-Q4_K_S-0000{}-of-00002.gguf"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prompt(project, rows, follow=False):
    source = "".join(f"const route_{i} = {i * 7 + 11};\n" for i in range(rows))
    text = f"Project {project}\n{source}What is the value of route_17? Reply with just the number."
    messages = [{"role": "user", "content": text}]
    if follow:
        extra = "".join(f"const item_{i} = {i * 3};\n" for i in range(64))
        messages.extend([{"role": "assistant", "content": "130"},
                         {"role": "user", "content": extra + "Repeat the value of route_17. Number only."}])
    return chat.prompt({"messages": messages, "enable_thinking": False}, {}, qwen4=True).encode()


def fixture(count, name, target):
    low, high = 18, target // 4
    while low + 1 < high:
        mid = (low + high) // 2
        if count(prompt(name, mid)) <= target:
            low = mid
        else:
            high = mid
    data = prompt(name, low)
    if not target - 32 <= count(data) <= target:
        raise ValueError("Fixture length drift")
    return data, prompt(name, low, follow=True)


@contextmanager
def worker(args, folder, out, launch, *, replay=False, pipe=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WARP_Q4_", "WARP_STUDY_"))}
    env.update(WARP_Q4_CACHE_DIR=str(folder), WARP_Q4_CACHE_MIB=str(args.mib),
               WARP_Q4_HOT_MIB="auto")
    cmd = [args.exe, "--worker", "--model", args.body, "--qwen4", args.table,
           "--ctx", str(args.ctx), "--batch", "512", "--threads", "8"]
    layers = getattr(args, "gpu_layers", 0)
    if layers >= 0:
        cmd.extend(["--gpu-layers", str(layers)])
    if replay:
        # Frozen Pi continuations add only a few tokens. Do not publish a
        # reply or pre-touch ~19 GiB of weights for every A/B launch.
        if not getattr(args, "full_warmup", False):
            cmd.append("--lazy")
        if getattr(args, "resident_mib", None) is not None:
            env["WARP_Q4_RESIDENT_MIB"] = str(args.resident_mib)
        if getattr(args, "greedy", 0):
            env.update(WARP_Q4_WORK_SPEC="0", WARP_Q4_MTP="0")
        if getattr(args, "verify_resident", False):
            env["WARP_Q4_RESIDENT_VERIFY"] = "1"
        env["WARP_Q4_SEAL"] = "0"
    if pipe is not None:
        env["WARP_Q4_RESTORE_PIPE"] = str(int(pipe))
    start = time.perf_counter()
    with (out / f"worker-{launch}.log").open("xb") as log, subprocess.Popen(
            cmd, env=env, cwd=MOE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as proc:
        seq = 0

        def read():
            fields = proc.stdout.readline().split()
            if not fields:
                raise RuntimeError(f"Worker exited or timed out. See worker-{launch}.log")
            return fields

        def ask(data, limit=0, *, expected=None):
            nonlocal seq
            seq += 1
            proc.stdin.write(f"{seq} {limit} {len(data)} 0 0\n".encode() + data)
            proc.stdin.flush()
            if not limit:
                kind, n = read()
                if kind != b"count":
                    raise ValueError(kind)
                return int(n)
            first = None
            tokens = []
            while True:
                fields = read()
                if fields[0] == b"begin":
                    total, cached = map(int, fields[1:3])
                    if expected is not None and cached != expected:
                        proc.kill()
                        raise ValueError(f"Expected {expected} cached tokens, got {cached}")
                elif fields[0] == b"token":
                    first = first or time.perf_counter()
                    tokens.append(bytes.fromhex(fields[1].decode()))
                elif fields[0] == b"end":
                    return total, cached, first, tokens, float(fields[3]), float(fields[4])
                elif fields[0] != b"progress":
                    raise ValueError(fields[0])

        timer = threading.Timer(args.timeout, proc.kill)
        timer.start()
        try:
            if read() != [b"ready", str(args.ctx).encode()]:
                raise RuntimeError("Unexpected worker or context")
            ask.pid = proc.pid
            yield ask, time.perf_counter() - start
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=45)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
    if proc.returncode:
        raise RuntimeError(f"Worker failed ({proc.returncode})")


def trial(ask, data, label, reference, folder):
    start = time.perf_counter()
    count = ask(data)
    counted = time.perf_counter()
    total, cached, first, tokens, pre, tg = ask(data, 12)
    end = time.perf_counter()
    if count != total or first is None or not 0 <= cached < total:
        raise RuntimeError("Invalid worker accounting")
    # Worker emits end before the final checkpoint write. Drain with a count-only barrier.
    ask(b"barrier")
    settled = time.perf_counter()
    key = digest(data)
    response = digest(json.dumps([t.hex() for t in tokens]).encode())
    files = list((folder / "prefix-v1").glob("slot-*"))
    return dict(label=label, prompt_sha256=key, prompt=total, cached=cached,
                replayed=total-cached, count_s=counted-start, ttft_s=first-start,
                wall_s=end-start, drain_s=settled-end, prefill_s=pre, decode_s=tg,
                tokens=len(tokens), output_sha256=response,
                same_output=reference.setdefault(key, response) == response,
                correct=b"".join(tokens).strip() == b"130",
                slots=sum(f.suffix == ".snap" for f in files),
                prev=sum(f.suffix == ".prev" for f in files),
                disk_bytes=sum(f.stat().st_size for f in files))


def summarize(rows):
    returns = [r for r in rows if r["label"].startswith(("switch-", "restart-"))]
    return dict(visits=len(returns), hits=sum(r["cached"] > 0 for r in returns),
                replayed=sum(r["replayed"] for r in returns),
                median_ttft_s=statistics.median(r["ttft_s"] for r in returns),
                worst_ttft_s=max(r["ttft_s"] for r in returns),
                all_correct=all(r["correct"] for r in rows),
                parity=all(r["same_output"] for r in rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=MOE / "target/release/warp-qwen4.exe")
    p.add_argument("--body", type=Path, default=os.getenv("WARP_TEST_Q4_HEADER", BASE / WEIGHTS.format(1)))
    p.add_argument("--table", type=Path, default=os.getenv("WARP_TEST_Q4_TABLE", BASE / WEIGHTS.format(2)))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=int, default=1500)
    p.add_argument("--mib", type=int, default=332)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900, help="Seconds per worker")
    args = p.parse_args()
    if not (1024 <= args.depth <= args.ctx-1024 and args.rounds > 0 and 80 <= args.mib <= 65536):
        p.error("Need depth >=1024, 1024 spare context, positive rounds and valid cache size")
    args.exe, args.body, args.table = [f.resolve(strict=True) for f in (args.exe, args.body, args.table)]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    info = dict(schema=1, workload="carousel", worker=digest(args.exe.read_bytes()),
                harness=digest(Path(__file__).read_bytes()),
                ctx=args.ctx, depth=args.depth, mib=args.mib, rounds=args.rounds,
                model=[(f.name, f.stat().st_size) for f in (args.body, args.table)],
                ready_s=[], batch=512, threads=8, gpu_layers=0)
    history, reference = [], {}
    with tempfile.TemporaryDirectory(prefix="warpbench61-") as tmp, (out/"requests.jsonl").open("x") as fp:
        folder = Path(tmp)
        for i in range(2):
            with worker(args, folder, out, i) as (ask, load_time):
                info["ready_s"].append(load_time)
                (out/"manifest.json").write_text(json.dumps(info, indent=2))
                print("ready", round(load_time, 2), flush=True)
                if i == 0:
                    (a, ext), (b, _), (c, _) = [fixture(ask, name, args.depth) for name in ("Alpha", "Bravo", "Cedar")]
                    if not ext.startswith(a) or ask(ext) < ask(a) + 512:
                        raise RuntimeError("Follow-up must extend the same prompt by a durable segment")
                    cases = [("cold-A", a), ("ram-A", a), ("grow-A", ext), ("cold-B", b), ("cold-C", c)]
                    cases += [(f"switch-{n}-{j}", data) for j in range(args.rounds)
                              for n, data in zip("ABC", (ext,b,c))]
                else:
                    cases = [("restart-A", ext), ("restart-B", b), ("restart-C", c)]
                for name, data in cases:
                    r = trial(ask, data, name, reference, folder)
                    history.append(r)
                    print(json.dumps(r), file=fp, flush=True)
                    print(f"{name:14} {r['cached']:6}/{r['prompt']} TTFT {r['ttft_s']:.3f}s "
                          f"slots {r['slots']}+{r['prev']} correct={r['correct']}", flush=True)
    stats = summarize(history)
    (out/"summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    if not (stats["all_correct"] and stats["parity"]):
        raise SystemExit("Answer or replay parity failed")


if __name__ == "__main__":
    main()
