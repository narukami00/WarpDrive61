"""Run the same task in fresh directories, leaving generated files untouched."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAMES = ["omp", "pi", "opencode", "codex"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output", type=Path, help="New directory for generated games and logs"
    )
    parser.add_argument("--client", choices=NAMES, action="append")
    parser.add_argument(
        "--html", action="store_true", help="Tool-free Pi and OMP comparison"
    )
    args = parser.parse_args()
    tags = args.client or (NAMES[:2] if args.html else NAMES)
    if args.html and set(tags) - set(NAMES[:2]):
        parser.error("Use Pi and OMP for --html")
    prompt = (HERE / "brief.txt").read_text(encoding="utf8").strip()
    if args.html:
        prompt = (
            "Build an original single-file browser puzzle game called AFTERGLOW. "
            "Inline CSS and vanilla JS only. Offline, no network, external assets, dependencies or file access. "
            "Keep code under 2900 tokens. Return only the complete HTML document.\n"
            + prompt.split("\n", 1)[1]
        )
    output = args.output.resolve()
    output.mkdir(parents=True)
    (output / "prompt.txt").write_text(prompt, encoding="utf8")
    for tag in tags:
        project = output / tag
        project.mkdir()
        cmd = [
            sys.executable,
            ROOT / "coding.py",
            project,
            "--reasoning-budget",
            "384",
            "--prompt",
            prompt,
        ]
        if tag != "pi":
            cmd.append("--" + tag)
        if args.html:
            cmd.append("--html")
        print(f"Starting {tag}", flush=True)
        start = time.monotonic()
        with (output / (tag + ".log")).open("wb") as log:
            result = subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        game = project / "index.html"
        stats = {
            "name": tag,
            "exit": result.returncode,
            "seconds": round(time.monotonic() - start, 2),
            "size": game.stat().st_size if game.is_file() else 0,
        }
        (output / (tag + ".json")).write_text(
            json.dumps(stats, indent=2), encoding="utf8"
        )
        print(stats, flush=True)


if __name__ == "__main__":
    main()
