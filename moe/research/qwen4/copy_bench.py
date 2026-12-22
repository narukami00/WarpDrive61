"""Paired CLI-only copy verification and CPU rank upload measurements.

Run with an idle GPU. This uses the candidate cargo artifact by default and
never modifies Work sessions or executes generated code.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from smoke import BASE, BODY, CODE, REFERENCE, REL, ROOT

SOURCE = """from collections import Counter
from pathlib import Path


def read_words(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [word.casefold() for word in text.split() if word.isalpha()]


def summarize(paths: list[Path], limit: int = 10) -> list[tuple[str, int]]:
    totals = Counter()
    for path in paths:
        totals.update(read_words(path))
    return totals.most_common(limit)


def render_table(rows: list[tuple[str, int]]) -> str:
    header = "word,count"
    values = [f"{word},{count}" for word, count in rows]
    return "\\n".join([header, *values])


if __name__ == "__main__":
    import sys
    inputs = [Path(name) for name in sys.argv[1:]]
    print(render_table(summarize(inputs)))
"""


def fixture(kind):
    if kind == "code":
        return CODE
    if kind == "novel":
        return (
            "Write a compact Python function for breadth-first distances in a directed "
            "graph. Include a test with an unreachable node and a cycle. Code only."
        )
    if kind == "echo":
        return (
            "Repeat this Python file exactly. Return only its code, no fences.\n\n"
            + SOURCE
        )
    if kind == "sparse":
        context = "".join(f"Build {i}: unchanged. No action.\n" for i in range(232))
    else:
        context = ""
    return (
        context + "Change the default limit of summarize from 10 to 25. "
        "Return the full Python file with only that change, preserving blank lines. "
        "No explanation or markdown fences.\n\n" + SOURCE
    )


def report(log, tasks, rounds, dma, audit=False, grouped=False):
    sections = re.split(
        r"^(?=(?:schedule|range upload|grouped)=)", log, flags=re.MULTILINE
    )[1:]
    if len(sections) != 2 * len(tasks) * rounds:
        raise ValueError("missing paired runs")
    seen = {}
    totals = {}
    for j, section in enumerate(sections):
        run = j // (2 * len(tasks))
        task = tasks[(j // 2) % len(tasks)]
        candidate = section.startswith(
            "grouped=true"
            if grouped
            else "range upload=true"
            if dma
            else "schedule=copy"
        )
        assert candidate == bool((run + j) % 2)
        ids = json.loads(re.search(r"^ids=(\[.*\])$", section, re.MULTILINE)[1])
        assert seen.setdefault(task, ids) == ids, "different IDs"
        if task == "code":
            assert ids[: len(REFERENCE)] == REFERENCE
        assert section.count("Checked ") == 2
        m = re.search(
            r"prompt (\d+) in [\d.]+s \(([\d.]+) tok/s\); decode (\d+) in ([\d.]+)s \(([\d.]+) tok/s\)",
            section,
        )
        length, pp, steps, sec, tg = m.groups()
        assert int(steps) == len(ids) - 1
        if task == "sparse":
            assert int(length) >= 2052
        stats = re.search(r"prompt-copy .*", section)
        if candidate and not (dma or grouped):
            attempts, accepted, proposed, replays = map(
                int,
                re.search(
                    r"attempts=(\d+) accepted=(\d+)/(\d+) replay=(\d+)", stats[0]
                ).groups(),
            )
            assert accepted <= proposed and replays <= attempts
            if task in {"sparse", "edit", "echo"}:
                assert accepted > 0, "copy benchmark had no accepted proposals"
            if audit:
                checked = [
                    int(n)
                    for n in re.findall(
                        r"copy head audit: (\d+) rows matched all logits", section
                    )
                ]
                assert len(checked) == attempts and sum(checked) == proposed + attempts
                print(task, "fully audited rows", sum(checked))
        label = (
            ("grouped" if grouped else "range" if dma else "copy")
            if candidate
            else ("split" if grouped else "full" if dma else "ordinary")
        )
        print(run, task, label, "pp", pp, "tg", tg, stats[0] if stats else "")
        if run:
            pair = totals.setdefault((task, label), [0, 0.0])
            pair[0] += int(steps)
            pair[1] += float(sec)
    for (task, label), (n, duration) in totals.items():
        print("warm", task, label, n, "steps", round(n / duration, 2), "tok/s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, choices=range(2, 33), default=24)
    p.add_argument(
        "--tasks",
        nargs="+",
        choices=["echo", "edit", "sparse", "code", "novel"],
        default=["edit", "novel"],
    )
    p.add_argument("--rounds", type=int, default=3, help="including first warm-up pair")
    p.add_argument("--tokens", type=int, default=224)
    p.add_argument("--ctx", type=int, default=32768)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dma", action="store_true")
    mode.add_argument("--grouped", action="store_true")
    p.add_argument(
        "--audit",
        action="store_true",
        help="compare every proposal logit, timings include audit cost",
    )
    p.add_argument(
        "--exe", type=Path, default=ROOT / "target/qwen4-build/release/warp-moe.exe"
    )
    p.add_argument(
        "--log", type=Path, required=True, help="new file, never overwritten"
    )
    p.add_argument("--analyze", action="store_true")
    p.add_argument(
        "--output", type=Path, help="also save unexecuted model output for inspection"
    )
    args = p.parse_args()
    if (
        args.rounds < 1
        or args.tokens < 64
        or ((args.dma or args.grouped) and args.audit)
    ):
        p.error("use at least one round, 64+ tokens and audit only with copy")
    if not args.analyze:
        env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
        env.update(WARP_Q4_VERIFY="1", WARP_Q4_HOT_MIB="auto")
        cmd = [
            args.exe,
            "--model",
            BODY,
            "--qwen4",
            Path.home() / ".lmstudio/models" / REL / (BASE + "2-of-00002.gguf"),
            "--ctx",
            str(args.ctx),
            "--batch",
            "128",
            "-n",
            str(args.tokens),
            "--repeat",
            str(args.rounds),
        ]
        for task in args.tasks:
            cmd.extend(["--qwen4-prompt", fixture(task)])
        if args.dma or args.grouped:
            key = (
                "WARP_Q4_COMPARE_GROUPED"
                if args.grouped
                else "WARP_Q4_COMPARE_RANK_COPY"
            )
            env[key] = "1"
            cmd.append("--compare-decode")
        else:
            env["WARP_Q4_COPY"] = str(args.rows)
            if args.audit:
                env["WARP_Q4_AUDIT_COPY"] = "1"
        with args.log.open("xb") as log:
            if args.output:
                with args.output.open("xb") as output:
                    subprocess.run(cmd, stdout=output, stderr=log, env=env, check=True)
            else:
                subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=log, env=env, check=True
                )
    report(
        args.log.read_text(encoding="utf8"),
        args.tasks,
        args.rounds,
        args.dma,
        args.audit,
        args.grouped,
    )
    if args.output and "edit" in args.tasks and args.tokens >= 206:
        expected = SOURCE.replace("limit: int = 10", "limit: int = 25")
        assert args.output.read_text(encoding="utf8").count(expected) >= 2 * args.rounds
        print("literal Python edit matched in every pair")


if __name__ == "__main__":
    main()
