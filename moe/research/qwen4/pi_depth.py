"""Local Pi Build benchmark on synthetic source. Separate directories, session IDs and cache.

Use a fresh --root below target and a private WARP_Q4_CACHE_DIR. After the
first run, use --revisit with the same root and store to exercise restarts.
Pi writes the functions. We parse the resulting files without executing them.
"""

import argparse
import ast
import json
import os
import secrets
import sys
import threading
import time
import subprocess
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import server
import workbench


def project(root, name):
    home = root / name
    draft = home / "draft"
    draft.mkdir(exist_ok=True, parents=True)
    path = home / "id"
    if not path.exists():
        path.write_text(secrets.token_hex(16))
    return SimpleNamespace(
        home=home, draft=draft, meta=dict(files=[], session=path.read_text())
    )


def fixture(agent, size, seed):
    rows = [
        f"    'route_{i:06}': ({(i * 37 + 11) % 997}, {(i * 953 + 153) % 10007}),\n"
        for i in range(seed, seed + size // 10 + 100)
    ]
    lo, hi = 0, len(rows)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if agent.count_bytes("".join(rows[:mid]).encode()) <= size:
            lo = mid
        else:
            hi = mid
    i = seed + lo // 3
    return (
        "New Python registry data for the migration:\nROUTES = {\n"
        + "".join(rows[:lo])
        + "}\n",
        f"route_{i:06}",
        (i * 37 + 11) % 997,
        (i * 953 + 153) % 10007,
    )


def mixed_source():
    """Fixed public source snapshot, independent of local edits and Pi session files."""
    files = [
        "src/worker.rs", "server.py", "ui/work.js", "src/worker/cache.rs",
        "ui/work.css", "warp-pi.mjs", "src/qwen4/decode/hot.rs", "chat.py",
        "ui/work.html", "src/token.rs", "src/gguf.rs",
    ]
    return "".join(
        f"\n--- {name} ---\n"
        + subprocess.check_output(["git", "show", f"02e8ad7:moe/{name}"], cwd=ROOT).decode()
        for name in files
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=114688)
    ap.add_argument("--depths", default="30000,50000,100000")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--multi", choices=("seed", "restart", "lazy", "predict", "reopen", "exchange"), help="Independent large Pi projects")
    ap.add_argument("--mixed", action="store_true", help="One cold Build turn over real project sources")
    ap.add_argument("--exe", type=Path)
    ap.add_argument("--lazy", action="store_true", help="Skip CPU weight warmup (measure separately)")
    ap.add_argument(
        "--revisit",
        type=int,
        help="Reopen a completed depth and measure the next switch",
    )
    args = ap.parse_args()
    root = args.root.resolve()
    if args.multi:
        if not Path(os.getenv("WARP_Q4_CACHE_DIR", "")).name.startswith("warpbench61-"):
            ap.error("Set WARP_Q4_CACHE_DIR to an isolated warpbench61-* directory")
        if (args.multi == "lazy") != args.lazy:
            ap.error("Use --multi lazy with --lazy for the deferred restart")
        if args.revisit or args.mixed or (args.multi != "seed" and not (root / "metrics.jsonl").exists()):
            ap.error("Use a distinct --multi phase and seed before restart")
    if (root / "metrics.jsonl").exists() and not args.revisit and args.multi not in ("restart", "lazy", "predict", "reopen", "exchange"):
        ap.error("Use a fresh root for a new run or --revisit for a completed depth.")
    root.mkdir(parents=True, exist_ok=True)
    assert os.getenv("WARP_Q4_CACHE_DIR"), "Use an isolated SSD directory"
    os.environ["WARP_Q4_NO_VISION"] = "1"
    server.MODEL = "qwen4"
    if args.exe:
        import shutil

        exe = root / "target/release/warp-qwen4.exe"
        exe.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(args.exe, exe)
        server.ROOT = root
    install = workbench.pi_install()
    if not install:
        ap.error("Install Pi and Node first.")
    print("Pi", install[-1], "context", args.ctx, "batch", args.batch)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    httpd.control = secrets.token_hex(32)
    httpd.model_id = server.MODEL
    httpd.runtime = SimpleNamespace(transition=False)
    httpd.work = server.Workbench(httpd, root / "work")
    opt = SimpleNamespace(
        model=os.environ["WARP_TEST_Q4_HEADER"],
        qwen4=os.environ["WARP_TEST_Q4_TABLE"],
        ctx=args.ctx,
        threads=8,
        gpu=args.gpu,
        batch=args.batch,
        log=[],
        lazy=args.lazy,
        expert_cache=False,
    )
    agent = httpd.worker = server.Worker(opt)
    samples = []
    original = agent.run

    def timed(body, tools, emit, tick):
        t0 = time.monotonic()
        first = None

        def send(delta):
            nonlocal first
            if first is None and ("content" in delta or "tool_calls" in delta):
                first = round(time.monotonic() - t0, 3)
            emit(delta)

        try:
            return original(body, tools, send, tick)
        finally:
            row = {k: v for k, v in agent.last.items() if k != "thought"}
            row.update(wall=round(time.monotonic() - t0, 3), first_visible=first)
            samples.append(row)

    agent.run = timed
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def run(p, label, task, filename, source=""):
        settings = dict(
            mode="build",
            allowed=[filename],
            requirements=[],
            budget=256 if args.mixed else 64,
            tokens=1024 if args.mixed else 640,
            webEntry="",
            # Synthetic projects have no persistent project rules or save() hook.
            projectRules=False, askUser=False,
        )
        run_id = None
        if args.multi in ("predict", "reopen", "exchange"):
            run_id = httpd.work.run_id = secrets.token_hex(16)
            httpd.work.active = p.meta["id"]
            httpd.work.projects[httpd.work.active] = p
        cmd, env = workbench.command(
            p, settings, task, httpd.server_port, args.ctx, 4, model="qwen4", run_id=run_id
        )
        if source:
            cmd.insert(-1, "@" + str(p.home / (label + ".py")))
            (p.home / (label + ".py")).write_text(source, encoding="utf8")
        print("PI START", label, flush=True)
        start = time.monotonic()
        samples.clear()
        log = p.home / (label + ".jsonl")
        with log.open("wb") as f:
            proc = subprocess.Popen(
                cmd,
                cwd=p.draft,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                creationflags=workbench.HIDDEN,
            )
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print(
                        "progress",
                        label,
                        agent.status,
                        agent.last.get("processed"),
                        agent.last.get("prompt"),
                        flush=True,
                    )
        if run_id:
            httpd.work.active = httpd.work.run_id = None
        events = []
        for line in log.read_text(encoding="utf8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "tool_execution_end":
                events.append([event.get("toolName"), event.get("isError")])
            if event.get("type") == "message_end" and event["message"].get("errorMessage"):
                print("PI ERROR", ascii(event["message"]["errorMessage"][:500]), flush=True)
        file = p.draft / filename
        content = file.read_text(encoding="utf8") if file.is_file() else ""
        row = dict(
            label=label,
            elapsed=round(time.monotonic() - start, 3),
            code=proc.returncode,
            samples=samples,
            events=events,
            content=content,
        )
        with (root / "metrics.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row) + "\n")
        print("PI END", label, proc.returncode, events, ascii(content[:200]), flush=True)
        if not samples or proc.returncode or not file.is_file():
            raise RuntimeError(f"Pi failure, inspect {log}")
        return samples[-1]["prompt"] + samples[-1]["generated"]

    try:
        while agent.status == "loading":
            time.sleep(0.2)
        assert agent.status == "ready"
        if args.multi:
            from pi_multi import exercise
            exercise(root, args, agent, run, samples, fixture, project, httpd.work)
            return
        a, b = project(root, "registry"), project(root, "release")
        if args.mixed:
            run(
                a, "mixed",
                "Use write to create cache_stats.py containing only a Python function "
                "def fresh_tokens(usage): that returns the number of uncached input tokens. "
                "Use the OpenAI usage fields in the attached server.py. Missing counts mean zero. "
                "Clamp negative results to zero. No imports. Reply briefly.",
                "cache_stats.py", mixed_source(),
            )
            s = samples[0]
            print("MIXED", s["prompt"], s["cached"], s["prompt"] / s["prefill_s"],
                  s["tok_s"], flush=True)
            assert s["cached"] == 0 and s["prompt"] >= 45000 and not s.get("tool_error")
            assert any(f.name == "fresh_tokens" for f in ast.parse(
                (a.draft / "cache_stats.py").read_text(encoding="utf8")
            ).body if isinstance(f, ast.FunctionDef))
            return
        if args.revisit:
            depth = args.revisit
            name = f"route_{depth}.py"
            assert (a.draft / name).is_file()
            before = (a.draft / name).read_text(encoding="utf8")
            first = run(
                a,
                "reopen",
                f"Edit {name} to rename lookup_route to find_route. Keep its return tuple unchanged. Reply briefly.",
                name,
            )
            mid = (a.draft / name).read_text(encoding="utf8")
            assert (
                mid == before.replace("def lookup_route(", "def find_route(")
                and mid != before
            )
            run(
                b,
                "away",
                "Create check.py containing CHECK = True with write. Reply briefly.",
                "check.py",
            )
            run(
                a,
                "back",
                f"Edit {name} to restore the name lookup_route instead of find_route. Keep its return tuple unchanged. Reply briefly.",
                name,
            )
            print(
                "REVISIT",
                depth,
                "prior",
                first,
                "reused",
                samples[0]["cached"],
                flush=True,
            )
            assert samples[0]["cached"] >= first - 16, (samples[0]["cached"], first)
            assert (a.draft / name).read_text(encoding="utf8") == before
            return
        last = run(
            a,
            "seed",
            "Create config.py with only the Python assignment VERSION = 1. Use write. Reply briefly.",
            "config.py",
        )
        for j, depth in enumerate(map(int, args.depths.split(","))):
            source, key, x, y = fixture(agent, depth - last - 130, j * 10000)
            name = f"route_{depth}.py"
            print("EXPECTED", depth, key, x, y, flush=True)
            last = run(
                a,
                f"grow{depth}",
                f"Look up {key} in the attached registry. Use write to create {name} containing only a Python function def lookup(): returning that exact tuple of two integers as a literal. Reply briefly.",
                name,
                source,
            )
            if abs(samples[0]["prompt"] - depth) > 1200:
                raise RuntimeError(
                    "Unexpected prompt size; check Pi attachment handling."
                )
            run(
                b,
                f"switch{depth}",
                f"Create build_{j}.py containing only BUILD = {depth}. Use write and reply briefly.",
                f"build_{j}.py",
            )
            last = run(
                a,
                f"return{depth}",
                f"In {name} use edit to rename lookup to lookup_route and preserve the exact return value. Reply briefly.",
                name,
            )
            try:
                tree = ast.parse((a.draft / name).read_text(encoding="utf8"))
                ok = any(
                    isinstance(fn, ast.FunctionDef)
                    and fn.name == "lookup_route"
                    and any(
                        isinstance(n, ast.Return)
                        and ast.literal_eval(n.value) == (x, y)
                        for n in fn.body
                    )
                    for fn in tree.body
                )
            except (ValueError, SyntaxError, OSError):
                ok = False
            print("FUNCTION CHECK", depth, ok, flush=True)
            if not ok:
                raise RuntimeError("Registry answer or edit failed validation")
    finally:
        httpd.shutdown()
        httpd.work.stop()
        agent.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
