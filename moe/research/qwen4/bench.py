"""A/B Qwen4 prompt and generation schedules on one resident checkpoint."""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

from smoke import BASE, CODE, PROMPTS, REFERENCE, REL, ROOT


def paired_decode(log, repeat, requested):
    """Discard one warm-up pair before comparing alternating schedules."""
    runs = re.findall(
        r"decode fusion=(true|false)\s+Checked \d+ prompt state words\s+"
        r"batch=(\d+) CPU expert weight estimate=[\d.]+ MiB/token\s+"
        r"ids=(\[.*?\])\s+prompt 43 in [\d.]+s \(([\d.]+) tok/s\); "
        r"decode 63 in ([\d.]+)s \(([\d.]+) tok/s\)\s+Checked \d+ prompt state words",
        log,
    )
    if len(runs) != 2 * (repeat + 1):
        raise ValueError("incomplete paired runs")
    old, new = [], []
    for i, (fused, batch, ids, pp, elapsed, tg) in enumerate(runs):
        if (
            int(batch) != requested
            or fused != str((i // 2 + i % 2) % 2 == 1).lower()
            or json.loads(ids) != REFERENCE
        ):
            raise ValueError("unexpected order or coding output")
        if i >= 2:
            (new if fused == "true" else old).append(
                (float(elapsed), float(tg), float(pp))
            )
    for label, rows in (("unfused", old), ("fused", new)):
        elapsed, rates, prefill = zip(*rows, strict=True)
        print(
            f"{label} {repeat} warm runs, rates {rates}, pooled {63 * repeat / sum(elapsed):.2f} tok/s, median prompt {statistics.median(prefill):.2f} tok/s"
        )


def inventory():
    lines = ["Find the release label for service 017 in this deployment manifest."]
    for i in range(48):
        label = "sunflower" if i == 17 else f"build-{i * 107 + 51}"
        lines.append(f"service {i:03} | rack {i % 7} | release {label}")
    lines.append("Return only the release label for service 017.")
    return "\n".join(lines)


def report(log, batches, compare, repeat):
    # Only the 64-token coding completions have comparable decode lengths.
    runs = re.findall(
        r"decode fusion=(true|false)\s+Checked \d+ prompt state words\s+"
        r"batch=(\d+) CPU expert weight estimate=([\d.]+) MiB/token\s+"
        r"ids=(\[.*?\])\s+prompt (\d+) in [\d.]+s \(([\d.]+) tok/s\); "
        r"decode (\d+) in [\d.]+s \(([\d.]+) tok/s\)",
        log,
    )
    if len(runs) != repeat * 3 * len(batches) * (1 + compare):
        raise ValueError("incomplete sweep or state comparison missing")
    if compare and log.count("Checked ") != 2 * len(runs):
        raise ValueError("post-generation state comparison missing")
    totals = {}
    expected = {}
    for fused, batch, traffic, ids, count, pp, steps, tg in runs:
        if int(batch) not in batches:
            raise ValueError("batch reduced by memory limit")
        key = (batch, fused, count)
        output = json.loads(ids)
        if int(count) == 43 and (output != REFERENCE or int(steps) != 63):
            raise ValueError("coding fixture differs")
        if int(count) == 39 and output != [19, 17, 248046]:
            raise ValueError("arithmetic fixture differs")
        if int(count) == 901 and output != [38211, 37471, 248046]:
            raise ValueError("manifest lookup should return sunflower")
        if int(steps) != len(output) - 1:
            raise ValueError("unexpected generation length")
        if output != expected.setdefault(count, output):
            raise ValueError("greedy replay differs")
        totals.setdefault(key, []).append((float(traffic), float(pp), float(tg)))
    if set(expected) != {"39", "43", "901"}:
        raise ValueError("missing fixture")
    for batch in batches:
        for fused in ["false", "true"] if compare else ["true"]:
            for count in sorted(expected, key=int):
                rows = totals[str(batch), fused, count]
                if len(rows) != repeat:
                    raise ValueError("wrong repeat count")
                mib, pp, tg = map(statistics.median, zip(*rows, strict=True))
                rate = f", decode {tg:.2f} tok/s" if count == "43" else ""
                print(
                    f"batch {batch} fused={fused} prompt {count}: {pp:.2f} tok/s{rate}, CPU {mib:.2f} MiB/token"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", default="1,32,128")
    parser.add_argument("--compare-decode", action="store_true")
    parser.add_argument(
        "--paired-code",
        action="store_true",
        help="one warm-up pair plus --repeat alternating pairs on CODE only",
    )
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument(
        "--log", type=Path, help="analyze an existing stderr log instead"
    )
    args = parser.parse_args()
    batches = [int(x) for x in args.batch.split(",")]
    if (
        len(set(batches)) != len(batches)
        or not all(1 <= b <= 256 for b in batches)
        or args.repeat < 1
    ):
        parser.error("choose unique batches in 1..256 and a positive repeat count")
    if args.paired_code:
        if len(batches) != 1:
            parser.error("--paired-code requires a single --batch")
        args.compare_decode = True
    if len(batches) < 2 and not args.compare_decode:
        parser.error("select multiple batches or compare decode")
    if args.log:
        log = args.log
    else:
        log = ROOT / (
            "target/q4-paired.log" if args.paired_code else "target/q4-bench.log"
        )
        prompts = [CODE] if args.paired_code else [PROMPTS[0], CODE, inventory()]
        cmd = [
            ROOT / "target/release/warp-qwen4.exe",
            "--model",
            Path("F:/AI Models") / REL / (BASE + "1-of-00002.gguf"),
            "--qwen4",
            Path.home() / ".lmstudio/models" / REL / (BASE + "2-of-00002.gguf"),
            "-p",
            prompts[0],
            "-n",
            "64",
            "--batch",
            args.batch,
            "--repeat",
            str(args.repeat + int(args.paired_code)),
        ]
        for prompt in prompts[1:]:
            cmd.extend(["--qwen4-prompt", prompt])
        if args.compare_decode:
            cmd.append("--compare-decode")
        with log.open("wb") as f:
            proc = subprocess.run(
                cmd,
                stderr=f,
                env={
                    **{k: v for k, v in os.environ.items() if k != "WARP_Q4_UNFUSED"},
                    "WARP_Q4_VERIFY": "1",
                },
                check=False,
            )
        if proc.returncode:
            raise SystemExit(f"benchmark failed, see {log}")
    text = log.read_text(encoding="utf8")
    if args.paired_code:
        paired_decode(text, args.repeat, batches[0])
    else:
        report(text, batches, args.compare_decode, args.repeat)
