"""Counterbalanced Qwen worker replays over a private multi-project Pi seed."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import time

from bench import BASE, WEIGHTS, digest, worker
import cache_admin
import chat
import prefix_resume


def snapshots(cache):
    result = {}
    for path in (cache / "prefix-v1").glob("slot-*"):
        if path.suffix in {".snap", ".prev", ".kv"}:
            with path.open("rb") as f:
                result[path.name] = [path.stat().st_size, digest(f.read(128))]
    return result


def continuations(cache):
    """Match complete native histories to on-disk base hashes before launching."""
    _, history, _ = json.loads(prefix_resume.protected((cache / "pi-v1.dpapi").read_bytes(), True))
    bases = {}
    for _, text in history:
        if "New Python registry data for the migration:" in text:
            data = text.removesuffix(chat.END).encode()
            bases[digest(data)] = text
    suffix = chat.START + "user\nReply with only the number 130." + chat.END + chat.Q4_ASSISTANT
    result = []
    for path in (cache / "prefix-v1").glob("slot-*.snap"):
        with path.open("rb") as f:
            h = cache_admin.parse_slot_header(f.read(128))
        if h["shared"]:
            continue
        if h["base"] not in bases or h["skip"] or h["pos"] < 8192:
            raise ValueError("Require a private, fully sealed Pi registry seed")
        result.append((h["pos"], (bases[h["base"]] + suffix).encode()))
    if len(result) < 2 or len({pos for pos, _ in result}) != len(result):
        raise ValueError("Need at least two distinct projects")
    return sorted(result)


def read_hits(log):
    return [(int(n), float(t)) for n, t in re.findall(
        rb"SSD prefix hit: (\d+) tokens in ([\d.]+)s", log.read_bytes())]


def summarize(rows):
    summary = {}
    expected = {}
    for r in rows:
        key = (r["prompt_sha256"], r["prompt"], r["output_sha256"], r["tokens"])
        if expected.setdefault(r["cached"], key) != key:
            raise ValueError("Prompt or answer changed between restores")
    for pos in sorted(expected):
        by_mode = {}
        for mode in sorted({r["mode"] for r in rows}):
            filtered = [r for r in rows if r["mode"] == mode and r["cached"] == pos and r["round"] > 0]
            if not filtered:
                raise ValueError("Incomplete matched comparison")
            by_mode[mode] = dict(n=len(filtered), **{
                key: round(statistics.median(r[key] for r in filtered), 5)
                for key in ("restore_s", "count_s", "ttft_s", "prefill_s")})
        summary[pos] = by_mode
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--ctx", type=int, default=126976)
    parser.add_argument("--mib", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--order", default="ABBA", help="A=reference B=candidate S=candidate serial transfer")
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    cache = args.cache.resolve(strict=True)
    if (not cache.name.startswith("warpbench61-") or args.rounds < 1
            or set(args.order) - set("ABS") or len(set(args.order)) < 2):
        parser.error("Use a dedicated warpbench61-* seed and two or more variants")
    initial = snapshots(cache)
    cases = continuations(cache)
    if max(n for n, _ in cases) > args.ctx-256 or sum(x[0] for x in initial.values()) > args.mib << 20:
        parser.error("Insufficient context or cache budget")
    args.body = Path(os.getenv("WARP_TEST_Q4_HEADER", BASE / WEIGHTS.format(1))).resolve(strict=True)
    args.table = Path(os.getenv("WARP_TEST_Q4_TABLE", BASE / WEIGHTS.format(2))).resolve(strict=True)
    exes = {k: p.resolve(strict=True) for k, p in
            [("A", args.reference), ("B", args.candidate), ("S", args.candidate)]}
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    info = dict(order=args.order, ctx=args.ctx, mib=args.mib, rounds=args.rounds,
                sha256={k: digest(v.read_bytes()) for k, v in exes.items()},
                workers=[], disk_bytes=sum(x[0] for x in initial.values()))
    rows = []
    for launch, mode in enumerate(args.order):
        args.exe = exes[mode]
        batch = []
        with worker(args, cache, out, launch, replay=True, pipe=mode != "S") as (ask, ready):
            info["workers"].append(dict(mode=mode, ready_s=ready))
            (out / "manifest.json").write_text(json.dumps(info, indent=2))
            # First rotation per worker includes deferred loading. Keep it separate.
            for j in range(args.rounds+1):
                for pos, data in (cases if launch % 2 == 0 else reversed(cases)):
                    start = time.perf_counter()
                    count = ask(data)
                    counted = time.perf_counter()
                    n, cached, first, tokens, pp, tg = ask(data, 12, expected=pos)
                    if count != n or cached != pos or b"".join(tokens).strip() != b"130":
                        raise RuntimeError(f"Unexpected reply or prefix, {mode} at {pos}")
                    ask(b"barrier")
                    row = dict(mode=mode, launch=launch, round=j, prompt=n, cached=cached,
                               count_s=counted-start, ttft_s=first-start, prefill_s=pp, decode_s=tg,
                               tokens=len(tokens), prompt_sha256=digest(data),
                               output_sha256=digest(json.dumps([t.hex() for t in tokens]).encode()))
                    batch.append(row)
                    print(mode, j, pos, "count", round(counted-start, 4), "prefill", pp, flush=True)
        if snapshots(cache) != initial:
            raise RuntimeError("Frozen slot headers or lengths changed")
        for r, (pos, elapsed) in zip(batch, read_hits(out / f"worker-{launch}.log"), strict=True):
            if r["cached"] != pos:
                raise RuntimeError("Unmatched SSD diagnostic")
            r["restore_s"] = elapsed
        rows.extend(batch)
        with (out / "requests.jsonl").open("a") as fp:
            for r in batch:
                print(json.dumps(r), file=fp)
    if len(rows) != len(args.order)*len(cases)*(args.rounds+1):
        raise RuntimeError("Incomplete measurements")
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
