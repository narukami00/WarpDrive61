"""Run an isolated Pi coding session, worker restart and project switch."""
import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from bench import BASE, MOE, WEIGHTS, digest


def validate(rows, depth):
    labels = ["seed", f"grow{depth}", f"switch{depth}", f"return{depth}", "reopen", "away", "back"]
    if [r["label"] for r in rows] != labels:
        raise ValueError("Incomplete Pi run")
    for r in rows:
        if (r["code"] or not r["events"] or any(error for _, error in r["events"])
                or not r["samples"] or any(s["first_visible"] is None or s.get("tool_error")
                                           for s in r["samples"])):
            raise ValueError(f"Failed turn {r['label']}")
    for i, statement in [(0, "VERSION = 1"), (2, f"BUILD = {depth}"), (5, "CHECK = True")]:
        if ast.dump(ast.parse(rows[i]["content"])) != ast.dump(ast.parse(statement)):
            raise ValueError(f"Unexpected code at {labels[i]}")
    for i, name in [(1, "lookup"), (3, "lookup_route"), (4, "find_route"), (6, "lookup_route")]:
        tree = ast.parse(rows[i]["content"])
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
            raise ValueError(f"Expected {name} at {labels[i]}")
        tree.body[0].name = "lookup"
        if i == 1:
            function = ast.dump(tree)
        elif function != ast.dump(tree):
            raise ValueError(f"Function changed at {labels[i]}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=MOE/"target/release/warp-qwen4.exe")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--depth", type=int, default=16000)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--mib", type=int, default=4096)
    p.add_argument("--lazy-restart", action="store_true")
    args = p.parse_args()
    if not 8000 <= args.depth <= args.ctx - 4096 or not 80 <= args.mib <= 65536:
        p.error("Use >=8K depth, >=4K headroom and a valid cache budget")
    root = args.out.resolve()
    exe = args.exe.resolve(strict=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WARP_Q4_", "WARP_STUDY_"))}
    for i, name in enumerate(("WARP_TEST_Q4_HEADER", "WARP_TEST_Q4_TABLE"), 1):
        env[name] = str(Path(env.get(name, BASE / WEIGHTS.format(i))).resolve(strict=True))
    root.mkdir(parents=True, exist_ok=False)
    meta = dict(schema=1, workload="pi", worker=digest(exe.read_bytes()), depth=args.depth,
                ctx=args.ctx, mib=args.mib, lazy_restart=args.lazy_restart)
    (root/"manifest.json").write_text(json.dumps(meta, indent=2))
    with tempfile.TemporaryDirectory(prefix="warpbench61-pi-") as cache:
        env.update(WARP_Q4_CACHE_DIR=cache, WARP_Q4_CACHE_MIB=str(args.mib),
                   WARP_Q4_HOT_MIB="auto", WARP_Q4_PI_RESUME="1")
        common = [sys.executable, "-B", "-u", str(MOE/"research/qwen4/pi_depth.py"),
                  "--root", str(root), "--exe", str(exe), "--ctx", str(args.ctx),
                  "--batch", "512", "--gpu", "0"]
        for phase, mode in (("initial", ["--depths"]), ("restart", ["--revisit"])):
            cmd = common + mode + [str(args.depth)]
            if phase == "restart" and args.lazy_restart:
                cmd.append("--lazy")
            with (root/(phase+".log")).open("xb") as fp:
                print(phase, "see", fp.name, flush=True)
                subprocess.run(cmd, cwd=MOE, env=env, stdout=fp, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(row) for row in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines()]
    validate(rows, args.depth)
    results = []
    for row in rows:
        r = row["samples"][0]
        results.append(dict(label=row["label"], cached=r["cached"], prompt=r["prompt"],
                            prefill_s=r["prefill_s"], ttft=r["first_visible"], turn_s=row["elapsed"], tools=row["events"]))
    print(json.dumps(results, indent=2))
    (root/"summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
