"""Pair two complete WarpBench61 runs offline. Reject mismatched inputs or outputs."""
import argparse
import json
import math
import statistics
from pathlib import Path

from bench import summarize


def load(root):
    meta = json.loads((root / "manifest.json").read_text())
    rows = [json.loads(line) for line in (root / "requests.jsonl").read_text().splitlines()]
    if (meta["schema"], meta["workload"]) != (1, "carousel") or len(meta["ready_s"]) != 2:
        raise ValueError("Expected a two-launch carousel")
    if meta["rounds"] < 1 or any(not math.isfinite(v) or v <= 0 for v in meta["ready_s"]):
        raise ValueError("Invalid run configuration")
    expected = ["cold-A", "ram-A", "grow-A", "cold-B", "cold-C"]
    expected += [f"switch-{n}-{i}" for i in range(meta["rounds"]) for n in "ABC"]
    expected += ["restart-A", "restart-B", "restart-C"]
    if [r["label"] for r in rows] != expected or not (root/"summary.json").exists():
        raise ValueError("Incomplete or reordered run")
    answers = {}
    for r in rows:
        if not (r["correct"] and r["same_output"] and r["tokens"] > 0
                and 0 <= r["cached"] < r["prompt"] and r["prompt"]-r["cached"] == r["replayed"]
                and 0 < r["ttft_s"] <= r["wall_s"] and math.isfinite(r["wall_s"])
                and 0 <= r["disk_bytes"] <= meta["mib"] * 1048576
                and answers.setdefault(r["prompt_sha256"], r["output_sha256"]) == r["output_sha256"]):
            raise ValueError(f"Invalid measurements or answer at {r['label']}")
    if summarize(rows) != json.loads((root/"summary.json").read_text()):
        raise ValueError("Stored summary disagrees with request records")
    return meta, rows


def compare(before, after):
    left, a = load(before)
    right, b = load(after)
    for key in ("ctx", "model", "depth", "mib", "rounds", "batch", "threads", "gpu_layers", "harness"):
        if left[key] != right[key]:
            raise ValueError(f"Unmatched {key}")
    for x, y in zip(a, b, strict=True):
        for key in ("label", "prompt_sha256", "prompt", "tokens", "output_sha256"):
            if x[key] != y[key]:
                raise ValueError(f"Unmatched {key} at {x['label']}")

    def summary(meta, rows):
        def group(prefix):
            subset = [r for r in rows if r["label"].startswith(prefix)]
            delays = [r["ttft_s"] for r in subset]
            return dict(visits=len(subset), hits=sum(r["cached"] > 0 for r in subset),
                        replayed=sum(r["replayed"] for r in subset), median_s=statistics.median(delays),
                        worst_s=max(delays), total_ttft_s=sum(delays))
        return dict(worker=meta["worker"], ready_s=meta["ready_s"], switch=group("switch-"),
                    restart=group("restart-"), combined=group(("restart-", "switch-")),
                    peak_committed_bytes=max(r["disk_bytes"] for r in rows))
    return dict(matched=len(a), before=summary(left, a), after=summary(right, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2))
