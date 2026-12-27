"""Reproduce native short-context smoke tests without evaluating generated code."""

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = Path("huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF")
BASE = "Qwen4-35B-A3B-UD-Q4_K_S-0000"
BODY = Path.home() / ".lmstudio/models" / REL / (BASE + "1-of-00002.gguf")
if not BODY.is_file():
    BODY = Path("F:/AI Models") / REL / BODY.name
CODE = "Write a Python function that returns the first non-repeating character in a string. Return only code."
PROMPTS = [
    "What is 17 + 25? Reply with just the number.",
    CODE,
    CODE,
    "Write a Python function is_prime(n) that handles 0 and 1. Output code only.",
]


# Greedy llama.cpp Vulkan run of CODE on the pinned Huihui shards.
# fmt: off
REFERENCE = [
    71093, 12305, 198, 727, 1118, 20974, 1243, 62683, 1104, 1590, 198, 262,
    14159, 283, 4535, 198, 262, 364, 509, 303, 274, 25, 198, 285,
    14159, 55824, 60, 283, 14159, 652, 7284, 11, 220, 15, 8, 478,
    220, 16, 198, 262, 364, 509, 303, 274, 25, 198, 285, 413,
    14159, 55824, 60, 606, 220, 16, 25, 198, 309, 460, 509, 198,
    262, 460, 2168, 198,
]
# fmt: on


def report(log, reference=None):
    runs = re.findall(
        r"ids=(\[.*?\])\s+prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\); decode (\d+) in ([\d.]+)s \(([\d.]+) tok/s\)",
        log,
    )
    if len(runs) != len(PROMPTS) * 2:
        raise ValueError("expected two full passes over four prompts")
    token_ids = [json.loads(r[0]) for r in runs]
    if token_ids[0] != [19, 17, 248046]:
        raise ValueError("failed arithmetic smoke test")
    if token_ids[:4] != token_ids[4:] or token_ids[1] != token_ids[2]:
        raise ValueError("non-deterministic greedy replay")
    for i, (_, count, pp, pps, generated, tg, tgs) in enumerate(runs):
        if int(count) != (39 if i % 4 == 0 else 43) or int(generated) + 1 != len(
            token_ids[i]
        ):
            raise ValueError("unexpected prompt or generation length")
        print(f"{i + 1}: {count} prompt at {pps} t/s, {generated} decode at {tgs} t/s")
    for label, col in (("prompt", 3), ("decode", 6)):
        median = statistics.median(float(runs[i][col]) for i in (1, 2, 5, 6))
        print(f"Coding median {label} t/s {median:.2f}")
    ref = (
        json.loads(reference.read_text(encoding="utf8"))["tokens"]
        if reference
        else REFERENCE
    )
    if not ref:
        raise ValueError("reference must include generated token IDs")
    shared = next(
        (i for i, (x, y) in enumerate(zip(ref, token_ids[1])) if x != y),
        min(len(ref), len(token_ids[1])),
    )
    print(f"Shared greedy coding prefix: {shared}/{len(ref)} reference tokens")
    if shared < len(ref):
        raise ValueError(
            "coding output differs from the reference or the cap is too short"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--log", type=Path, help="analyze a previous native stderr log")
    cli.add_argument(
        "--reference", type=Path, help="optional llama.cpp completion JSON for CODE"
    )
    cli.add_argument("--threads", type=int, default=8, choices=range(1, 9))
    cli.add_argument("--gpu-layers", type=int)
    cli.add_argument(
        "--batch", type=int, default=128, help="prompt chunk size, 1 for sequential"
    )
    cli.add_argument(
        "--tokens",
        type=int,
        default=64,
        help="generation cap including first token (>=64)",
    )
    args = cli.parse_args()
    if not 1 <= args.batch <= 512:
        cli.error("--batch must be between 1 and 512")
    if args.tokens < 64:
        cli.error("the coding check requires at least 64 tokens")
    if args.log:
        log = args.log.read_text(encoding="utf8")
    else:
        command = [
            ROOT / "target/release/warp-qwen4.exe",
            "--model",
            BODY,
            "--qwen4",
            Path.home() / ".lmstudio/models" / REL / (BASE + "2-of-00002.gguf"),
            "-n",
            str(args.tokens),
            "--repeat",
            "2",
            "--batch",
            str(args.batch),
            "--threads",
            str(args.threads),
        ]
        if args.gpu_layers is not None:
            command.extend(["--gpu-layers", str(args.gpu_layers)])
        for i, prompt in enumerate(PROMPTS):
            command.extend(["--qwen4-prompt" if i else "-p", prompt])
        proc = subprocess.run(command, stderr=subprocess.PIPE, check=False)
        log = proc.stderr.decode("utf8", errors="replace")
        (ROOT / "target/q4-smoke.log").write_text(log, encoding="utf8")
        if proc.returncode:
            raise SystemExit(log)
    report(log, args.reference)
