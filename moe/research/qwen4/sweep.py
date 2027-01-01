"""Run multiple verified A/B jobs on a single resident Qwen4 model.

Example: python -B research/qwen4/sweep.py --log target/trial.log code:dma:3:64:128 edit:wide:3:8:128
Each job specifies task, variant, number of alternating pairs, output cap, batch.
Pair zero warms up for multi-pair jobs. Single pairs are reported separately.
The CLI checks exact live state, history and IDs within each pair.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from copy_bench import BASE, BODY, REL, ROOT, SOURCE, fixture
from smoke import REFERENCE


def report(log, tasks, jobs, audit):
    blocks = (
        log.read_text(encoding="utf8").partition("end sweep\n")[0].split("job=")[1:]
    )
    assert len(blocks) == len(jobs)
    seen = {}
    for job, block in zip(jobs, blocks, strict=True):
        assert block.startswith(job + "\n")
        index, variant, pairs, cap, batch = job.split(":")
        task = tasks[int(index)]
        runs = block.split("trial=")[1:]
        assert len(runs) == 2 * int(pairs)
        totals = [[0.0] * 4 for _ in range(2)]
        drafts = [0, 0]
        traffic = [0.0, 0.0]
        timings = [[], []]
        for i, run in enumerate(runs):
            r, pos = divmod(i, 2)
            side = (r + pos) % 2
            assert run.startswith(f"{r} candidate={str(bool(side)).lower()} ")
            assert run.count("Checked ") == 2
            ids = json.loads(re.search(r"^ids=(\[.*\])$", run, re.MULTILINE)[1])
            if task == "code":
                assert ids[:64] == REFERENCE[: len(ids)]
            assert ids == seen.setdefault((task, cap), ids)
            m = re.search(
                r"prompt (\d+) in ([\d.]+)s .*?; decode (\d+) in ([\d.]+)s", run
            )
            assert m and int(m[3]) == len(ids) - 1, (
                f"missing/inconsistent timing for {job}"
            )
            if side and (variant.startswith("copy") or variant.startswith("fcopy") or variant.startswith("mtp") or variant == "spec"):
                matches = re.findall(r"attempts=(\d+) accepted=(\d+)/(\d+)", run)
                assert matches, f"missing speculative report for {job}"
                a = sum(int(m[0]) for m in matches)
                b = sum(int(m[1]) for m in matches)
                c = sum(int(m[2]) for m in matches)
                if audit and not variant.startswith("mtp") and variant != "spec":
                    checks = [
                        int(n)
                        for n in re.findall(
                            r"copy head audit: (\d+) rows matched all logits", run
                        )
                    ]
                    assert len(checks) == a and sum(checks) == a + c
                    print("audit", task, sum(checks), "rows")
                if r or int(pairs) == 1:
                    drafts[0] += b
                    drafts[1] += c
            if r or int(pairs) == 1:
                timings[side].append((float(m[2]), float(m[4])))
                estimate = re.search(
                    r"CPU expert weight estimate=([\d.]+) MiB/token", run
                )
                traffic[side] += float(estimate[1]) * int(m[1])
                for j, value in enumerate(m.groups()):
                    totals[side][j] += float(value)
        print(task, variant, batch, "measured pairs", len(timings[0]),
              "(single pair, no warmup)" if int(pairs) == 1 else "")
        if variant.startswith("copy") or variant.startswith("fcopy") or variant.startswith("mtp") or variant == "spec":
            print(" accepted/proposed", drafts)
        if timings[0]:
            wins = [
                sum(b[j] < a[j] for a, b in zip(*timings, strict=True))
                for j in range(2)
            ]
            print(
                " candidate wins PP", wins[0], "TG", wins[1] if int(cap) >= 32 else "-"
            )
        for side, (n, pp, t, tg) in enumerate(totals):
            if n:
                print(
                    " candidate" if side else " control",
                    "PP",
                    round(n / pp, 2),
                    "TG",
                    round(t / tg, 2) if tg and int(cap) >= 32 else "-",
                    "est. CPU expert MiB/tok",
                    round(traffic[side] / n, 2),
                )


def probe_report(log, depths, pairs):
    """Reject partial logs and alternate-order mistakes even on offline replay."""
    _, marker, tail = log.read_text(encoding="utf8").partition("end sweep\n")
    assert marker, "incomplete sweep"
    for depth in depths:
        result = re.search(rf"^probe {depth}: .*recall=true$", tail, re.MULTILINE)
        assert result, f"missing recall at {depth}"
        rows = re.findall(
            rf"^mv depth={depth} pair=(\d+) tuned=(true|false) steps=(\d+) time=([\d.]+)s$",
            tail,
            re.MULTILINE,
        )
        assert len(rows) == 2 * (pairs + 1), f"incomplete comparison at {depth}"
        steps = [0, 0]
        wins = 0
        times = [0.0, 0.0]
        for i, (r, tuned, count, seconds) in enumerate(rows):
            pair, pos = divmod(i, 2)
            side = (pair + pos) % 2
            assert int(r) == pair and (tuned == "true") == bool(side)
            assert int(count) > 0 and count == rows[0][2] and float(seconds) > 0
            if pair:
                times[side] = float(seconds)
                steps[side] += int(count)
                if pos:
                    wins += times[1] < times[0]
        assert steps[0] == steps[1]
        summary = re.search(
            rf"^mv depth={depth} steps/side={steps[0]} .*verified$", tail, re.MULTILINE
        )
        assert summary, f"missing verification at {depth}"
        print(result[0])
        print(summary[0], f"({wins}/{pairs} warm pairs improved)")
    assert tail.count("different logits 0, finite=true") == len(depths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    p.add_argument("--log", type=Path, required=True)
    p.add_argument(
        "--exe", type=Path, default=ROOT / "target/qwen4-build/release/warp-moe.exe"
    )
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--stage-times", action="store_true")
    p.add_argument(
        "--probe", help="follow the sweep with archive depths, e.g. 8192,30000"
    )
    p.add_argument("--probe-pairs", type=int, default=2)
    p.add_argument("--analyze", action="store_true")
    a = p.parse_args()
    if not __debug__:
        p.error("requires Python assertions (remove -O)")
    depths = [int(d) for d in a.probe.split(",")] if a.probe else []
    if depths and (
        not 1 <= a.probe_pairs <= 20
        or depths != sorted(set(depths))
        or depths[0] < 256
        or depths[-1] + 97 > a.ctx
    ):
        p.error(
            "probes must increase, start at 256 or higher, and leave 97 positions. Use 1–20 pairs"
        )
    tasks, jobs = [], []
    for job in a.jobs:
        name, variant, pairs, cap, batch = job.split(":")
        assert name in {"source", "code", "edit", "novel", "sparse", "echo", "registry", "mixed"}
        if not (int(pairs) >= 1 and int(cap) >= 1 and 2 <= int(batch) <= 512):
            p.error("use positive pairs and tokens, batch 2..512")
        if variant.startswith("fill"):
            assert 1 <= int(variant[4:]) <= 512
        else:
            assert re.fullmatch(
                r"ramp|rise8?|ranks|steal|dec|single|p2|stream|span|span8|pack|direct|wide|batch|tiles|dma|grouped|worker|rapid|early|mv|ple|elastic|adaptive|reuse|bulk|lean|stack|gqa|pipe|overlap|joint|f?copy(?:[2-9]|[12]\d|3[0-2])|mtp[1-8]|spec",
                variant,
            )
        if variant.startswith("copy") or variant.startswith("fcopy"):
            assert int(variant.removeprefix("f").removeprefix("copy")) <= int(batch)
        if name not in tasks:
            tasks.append(name)
        jobs.append(
            f"{tasks.index(name)}:{variant}:{int(pairs)}:{int(cap)}:{int(batch)}"
        )
    if not a.analyze:
        env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
        for passthrough in (
            "WARP_Q4_GPU_PCT",
            "WARP_Q4_HOT_V4",
            "WARP_Q4_MTP_WARM",
            "WARP_Q4_MTP_K",
            "WARP_Q4_VERIFY_FILL",
            "WARP_Q4_MTP_OLD_HEAD",
            "WARP_Q4_MTP_SWAP_EH",
            "WARP_Q4_MTP_ROPE_SHIFT",
            "WARP_Q4_MTP_THRESH",
            "WARP_Q4_MTP_STATIC",
        ):
            if passthrough in os.environ:
                env[passthrough] = os.environ[passthrough]
        env.update(
            WARP_Q4_HOT_MIB="auto", WARP_Q4_VERIFY="1", WARP_Q4_SWEEP=",".join(jobs)
        )
        if a.audit:
            env["WARP_Q4_AUDIT_COPY"] = "1"
        if a.stage_times:
            env["WARP_Q4_STAGE_TIMES"] = "1"
        cmd = [
            a.exe,
            "--model",
            BODY,
            "--qwen4",
            Path.home() / ".lmstudio/models" / REL / (BASE + "2-of-00002.gguf"),
            "--ctx",
            str(a.ctx),
            "--gpu-layers",
            str(a.gpu),
            "--batch",
            str(max(128, *[int(j.split(":")[-1]) for j in jobs])),
        ]
        if a.probe:
            assert 1 <= a.probe_pairs <= 20
            env.update(WARP_Q4_PROBE_MV=str(a.probe_pairs))
            cmd.extend(["--probe", a.probe, "-n", "97"])
        for task in tasks:
            if task == "mixed":
                from pi_depth import mixed_source
                source = mixed_source()
                text = "\n".join(s[:1900] for s in source.split("\n--- ")[1:7])
                cmd.extend(["--qwen4-prompt", text + "\nExplain how the worker handles a coding request."])
                continue
            if task == "registry":
                text = "".join(f"    'route_{i:06}': ({(i*37+11)%997}, {(i*953+153)%10007}),\n" for i in range(140))
                cmd.extend(["--qwen4-prompt", "ROUTES = {\n"+text+"}\nWrite a Python lookup function for this mapping."])
                continue
            prompt = (
                fixture(task)
                if task != "source"
                else (
                    "Explain what the main function does.\n"
                    + Path(__file__).with_name("smoke.py").read_text(encoding="utf8")
                )
            )
            cmd.extend(["--qwen4-prompt", prompt])
        with a.log.open("xb") as log, a.log.with_suffix(".out").open("xb") as out:
            subprocess.run(cmd, env=env, stderr=log, stdout=out, check=True)
    report(a.log, tasks, jobs, a.audit)
    if a.probe:
        probe_report(a.log, depths, a.probe_pairs)
    for task in ("edit", "echo"):
        minimum = sum(
            2 * int(j.split(":")[2])
            for j in a.jobs
            if j.startswith(task + ":") and int(j.split(":")[3]) >= 224
        )
        if minimum:
            expected = (
                SOURCE
                if task == "echo"
                else SOURCE.replace("limit: int = 10", "limit: int = 25")
            )
            assert (
                a.log.with_suffix(".out").read_text(encoding="utf8").count(expected)
                >= minimum
            )
            print(task, "literal matches", minimum)


if __name__ == "__main__":
    main()
