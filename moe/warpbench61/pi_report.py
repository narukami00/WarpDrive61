"""Export aggregate fields for a completed two-phase Pi project run, without transcript data."""
import argparse
import json
from pathlib import Path
import re


def report(root):
    rows = [json.loads(line) for line in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines()]
    storage = [json.loads(line) for line in (root/"storage.jsonl").read_text().splitlines()]
    depths = [int(row["label"][5:]) for row in rows if re.fullmatch("seed-[0-9]+", row["label"])]
    phases = ["seed", "restart"]
    if any(row["label"].startswith("lazy-") for row in rows):
        phases.append("lazy")
    expected = [f"seed-{n}" for n in depths]
    expected.extend(f"{phase}-return{i}-{n}" for phase in phases
                    for i in range(2) for n in depths)
    if len(set(depths)) < 2 or len(set(depths)) != len(depths) or [row["label"] for row in rows] != expected:
        raise ValueError("Expected one seed and one restart over the same projects")
    results = []
    ready = {}
    hits = {}
    for phase in phases:
        log = (root / (phase+".log")).read_bytes()
        ready[phase] = float(re.search(rb"Loaded in ([\d.]+)s", log)[1])
        for section in log.split(b"PI START ")[1:]:
            name = section.splitlines()[0].decode().strip()
            if not re.fullmatch(r"(seed|restart|lazy)(-return[01])?-[0-9]+", name):
                raise ValueError("Unexpected turn")
            diagnostic = re.search(rb"SSD prefix hit: (\d+) tokens in ([\d.]+)s", section)
            if diagnostic:
                hits[name] = int(diagnostic[1]), float(diagnostic[2])
    for row, store in zip(rows, storage, strict=True):
        label = row["label"]
        s = row["samples"][0]
        fresh = s["prompt"] - s["cached"]
        is_return = "-return" in label
        if (store["label"] != label or row["code"] or not row["events"] or
                any(e for _, e in row["events"]) or any(a.get("tool_error") for a in row["samples"])):
            raise ValueError(f"Invalid turn {label}")
        if is_return and (fresh > 512 or label not in hits or hits[label][0] != s["cached"]):
            raise ValueError(f"No confirmed SSD return at {label}")
        results.append(dict(label=label, prompt=s["prompt"], cached=s["cached"], fresh=fresh,
                            restore_s=hits[label][1] if label in hits else None,
                            prefill_s=s["prefill_s"], first_visible_s=s["first_visible"],
                            turn_s=row["elapsed"], tool_calls=len(row["events"]),
                            disk_bytes=store["disk_bytes"]))
    return dict(worker_load_s=ready, turns=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root), indent=2))
