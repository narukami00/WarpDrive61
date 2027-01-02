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


def continuations(cache, greedy=0):
    """Match complete native histories to on-disk base hashes before launching."""
    _, history, _ = json.loads(prefix_resume.protected((cache / "pi-v1.dpapi").read_bytes(), True))
    bases = {}
    for _, text in history:
        if "New Python registry data for the migration:" in text:
            data = text.removesuffix(chat.END).encode()
            bases[digest(data)] = text
    task = ("Write a complete Python module with a route registry, typed lookup, duplicate checks, "
            "and ten separate unit tests. Include all code." if greedy else "Reply with only the number 130.")
    suffix = chat.START + "user\n" + task + chat.END + chat.Q4_ASSISTANT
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
    parser.add_argument("--greedy", type=int, choices=(64, 96, 128), help="Fixed-size ordinary code generation")
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--full-warmup", action="store_true", help="Preload CPU experts, as in Work")
    parser.add_argument("--resident-mib", type=int, help="Override candidate hot prefix budget")
    parser.add_argument("--verify-resident", action="store_true", help="Diagnostic only. Compare GPU KV back to SSD")
    parser.add_argument("--monitor", action="store_true", help="Record Windows memory and host-wide read deltas (psutil)")
    args = parser.parse_args()
    if args.monitor:
        import psutil
    cache = args.cache.resolve(strict=True)
    if (not cache.name.startswith("warpbench61-") or args.rounds < 1
            or set(args.order) - set("ABS") or len(set(args.order)) < 2):
        parser.error("Use a dedicated warpbench61-* seed and two or more variants")
    initial = snapshots(cache)
    cases = continuations(cache, args.greedy)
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
    info.update(greedy=args.greedy, gpu_layers=args.gpu_layers, full_warmup=args.full_warmup, candidate_mib=args.resident_mib,
                verify_resident=args.verify_resident)
    target_mib = args.resident_mib
    rows = []
    for launch, mode in enumerate(args.order):
        args.exe = exes[mode]
        args.resident_mib = None if mode == "A" else target_mib
        batch = []
        with worker(args, cache, out, launch, replay=True, pipe=mode != "S") as (ask, ready):
            info["workers"].append(dict(mode=mode, ready_s=ready))
            (out / "manifest.json").write_text(json.dumps(info, indent=2))
            # The first rotation per worker includes initial SSD reads.
            for j in range(args.rounds+1):
                for pos, data in (cases if launch % 2 == 0 else reversed(cases)):
                    if args.monitor:
                        proc = psutil.Process(ask.pid)
                        before = proc.memory_info()
                        available = psutil.virtual_memory().available
                        read = psutil.disk_io_counters().read_bytes
                    start = time.perf_counter()
                    count = ask(data)
                    counted = time.perf_counter()
                    n, cached, first, tokens, pp, tg = ask(data, args.greedy or 12, expected=pos)
                    ok = len(tokens) == args.greedy if args.greedy else b"".join(tokens).strip() == b"130"
                    if count != n or cached != pos or not ok:
                        raise RuntimeError(f"Unexpected reply or prefix, {mode} at {pos}")
                    ask(b"barrier")
                    row = dict(mode=mode, launch=launch, round=j, prompt=n, cached=cached,
                               count_s=counted-start, ttft_s=first-start, prefill_s=pp, decode_s=tg,
                               tokens=len(tokens), prompt_sha256=digest(data),
                               output_sha256=digest(json.dumps([t.hex() for t in tokens]).encode()))
                    if args.monitor:
                        after = proc.memory_info()
                        row.update(host_read_mib=(psutil.disk_io_counters().read_bytes-read) >> 20,
                                   free_before_mib=available >> 20,
                                   free_after_mib=psutil.virtual_memory().available >> 20,
                                   faults=after.num_page_faults-before.num_page_faults,
                                   rss_mib=after.rss >> 20, private_mib=after.private >> 20)
                        print("Host MiB read/free/rss/private", row["host_read_mib"], row["free_after_mib"],
                              row["rss_mib"], row["private_mib"], flush=True)
                    batch.append(row)
                    print(mode, j, pos, "count", round(counted-start, 4), "prefill", pp, flush=True)
        if snapshots(cache) != initial:
            raise RuntimeError("Frozen slot headers or lengths changed")
        log = out / f"worker-{launch}.log"
        events = re.findall(rb"(?:Resident KV exchange: (\d+) tokens, (\d+) MiB host\s+)?SSD prefix hit: (\d+) tokens", log.read_bytes())
        for r, (pos, elapsed), (hot, mib, actual) in zip(batch, read_hits(log), events, strict=True):
            if pos != int(actual) or (hot and int(hot) != pos):
                raise ValueError("Unexpected exchange")
            r.update(resident=bool(hot), resident_mib=int(mib or 0))
            if r["cached"] != pos:
                raise RuntimeError("Unmatched SSD diagnostic")
            r["restore_s"] = elapsed
        if args.verify_resident and mode == "B":
            verified = re.findall(rb"Resident KV verified: (\d+) tokens", log.read_bytes())
            if [int(n) for n in verified] != [r["cached"] for r in batch if r["resident"]] or not verified:
                raise ValueError("No verified exchanges or missing byte comparison")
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
