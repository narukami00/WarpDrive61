"""Export aggregate fields for a completed two-phase Pi project run, without transcript data."""
import argparse
import json
from pathlib import Path
import re


def report(root):
    rows = [json.loads(line) for line in (root/"metrics.jsonl").read_text(encoding="utf8").splitlines()]
    storage = [json.loads(line) for line in (root/"storage.jsonl").read_text().splitlines()]
    rows, storage = ([r for r in data if not r["label"].startswith(("predict-", "reopen-", "exchange-"))]
                     for data in (rows, storage))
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


def prefetch_report(root, exchange=False):
    """Validate both warmup schedules against the native diagnostics."""
    phases = {"predict": [None, 7, 0, 7], "reopen": [3, 0, 7, None]}
    if exchange:
        phases = {"exchange": [None, 0, None, 0, None, 0]}

    def read(name):
        return [json.loads(line) for line in (root / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]

    rows = read("metrics")
    depths = [int(r["label"][5:]) for r in rows if re.fullmatch("seed-[0-9]+", r["label"])]
    schedule = {f"{phase}-return{i}-{depth}": pause for phase, pauses in phases.items()
                for i, pause in enumerate(pauses) for depth in depths}
    rows = [r for r in rows if r["label"].partition("-")[0] in phases]
    tickets = [h for h in read("prefetch") if h["label"].partition("-")[0] in phases]
    if (len(set(depths)) < 2 or [r["label"] for r in rows] != list(schedule)
            or [t["label"] for t in tickets] != [k for k, v in schedule.items() if v is not None]):
        raise ValueError("Incomplete or duplicate prediction rounds")
    hints = {t["label"]: t for t in tickets}
    load, sections = {}, {}
    for phase in phases:
        log = (root / f"{phase}.log").read_text(encoding="utf8")
        load[phase] = float(re.search(r"Loaded in ([\d.]+)s", log)[1])
        for turn in log.split("PI START ")[1:]:
            sections[turn.splitlines()[0].strip()] = turn.partition("PI END ")[0]
    resident = {}
    if exchange:
        for tokens, mib in re.findall(r"Resident KV exchange: (\d+) tokens, (\d+) MiB host", log):
            if int(tokens) in resident:
                raise ValueError("Duplicate exchange with same prefix length")
            resident[int(tokens)] = int(mib)
    results = []
    for row in rows:
        label = row["label"]
        s = row["samples"][0]
        fresh = s["prompt"] - s["cached"]
        if (row["code"] or row["events"] != [["edit", False]] or not s["first_visible"]
                or not 0 < fresh <= 512 or any(a.get("tool_error") for a in row["samples"])):
            raise ValueError(f"Invalid edit at {label}")
        demand = re.search(r"SSD prefix hit: (\d+) tokens in ([\d.]+)s", sections[label])
        hint_ms = None
        if schedule[label] is None:
            if not demand or int(demand[1]) != s["cached"]:
                raise ValueError(f"Missing demand restore at {label}")
            seconds = float(demand[2])
        else:
            h = hints[label]
            ticket, result = h["ticket"], h["result"]
            if (demand or h["delay"] != schedule[label] or ticket["state"] != "loading"
                    or ticket["seq"] != result["seq"] or result["state"] != "ready"
                    or result["tokens"] != s["cached"]):
                raise ValueError(f"Unconfirmed prediction at {label}")
            hint_ms = round(h["issued_s"] * 1000, 3)
            seconds = result["seconds"]
        results.append(dict(label=label, pause_s=schedule[label], prompt=s["prompt"],
                            cached=s["cached"], fresh=fresh, hint_ms=hint_ms, restore_s=seconds,
                            first_visible_s=s["first_visible"], turn_s=row["elapsed"]))
        if exchange:
            results[-1].update(resident_mib=resident.pop(s["cached"], 0),
                               generated=s["generated"], decode_s=s["decode_s"])
    if resident:
        raise ValueError("Orphaned resident restore")
    return dict(worker_load_s=load, turns=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prefetch", action="store_true")
    modes.add_argument("--exchange", action="store_true")
    args = parser.parse_args()
    data = prefetch_report(args.root, args.exchange) if args.prefetch or args.exchange else report(args.root)
    print(json.dumps(data, indent=2))
