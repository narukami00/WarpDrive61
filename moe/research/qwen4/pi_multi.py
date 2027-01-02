"""Independent Pi projects for pi_depth.py. Keep all captures in a private benchmark root."""
import ast
import hashlib
import json
import os
import time
from pathlib import Path


def exercise(root, args, agent, run, samples, fixture, project, work):
    depths = list(map(int, args.depths.split(",")))
    if len(set(depths)) != len(depths) or not all(8192 <= n <= args.ctx - 16384 for n in depths):
        raise ValueError("Use distinct depths with space for Pi tools and replies")
    cache = Path(os.environ["WARP_Q4_CACHE_DIR"]) / "prefix-v1"
    if not cache.parent.name.startswith("warpbench61-"):
        raise ValueError("Use a dedicated warpbench61-* cache directory")
    sessions = [(n, project(root, f"project-{n}")) for n in depths]
    send = agent.send
    frames = []

    def record(data):
        header, _, payload = data.partition(b"\n")
        fields = header.split()
        if len(fields) == 4 and int(fields[1]):
            frames.append(hashlib.sha256(payload).hexdigest())
        send(data)

    agent.send = record

    def turn(session, label, task, source=""):
        n, p = session
        frames.clear()
        name = f"{label}-{n}"
        run(p, name, task, "routes.py", source)
        if not frames:
            raise RuntimeError("No native prompt")
        with agent.lock:
            agent.count_bytes(b"barrier")
        paths = list(cache.glob("slot-*"))
        metrics = dict(label=name, prompt_sha256=frames[0], slots=sum(f.suffix == ".snap" for f in paths),
                       prev=sum(f.suffix == ".prev" for f in paths),
                       disk_bytes=sum(f.stat().st_size for f in paths))
        with (root / "storage.jsonl").open("a") as fp:
            print(json.dumps(metrics), file=fp)
        print("STORAGE", metrics, flush=True)
        if any(s.get("tool_error") or not s["first_visible"] for s in samples):
            raise RuntimeError("Incomplete Pi turn")
        return (p.draft / "routes.py").read_text(encoding="utf8")

    if args.multi == "seed":
        for j, session in enumerate(sessions):
            n, p = session
            source, key, x, y = fixture(agent, n - 4500, 10000 * j)
            print("EXPECTED", n, key, x, y, flush=True)
            text = turn(session, "seed",
                        f"Look up {key} in the attached registry. Use write to create routes.py containing "
                        "only a Python function def lookup(): returning that exact tuple of two integers "
                        "as a literal. Reply briefly.", source)
            expected = f"def lookup(): return ({x}, {y})"
            if ast.dump(ast.parse(text)) != ast.dump(ast.parse(expected)):
                raise RuntimeError(f"Wrong function for {key}")
            if abs(samples[0]["prompt"] - n) > 1200:
                raise RuntimeError("Pi attachment drift")

    pauses = {
        "predict": [None, 7, 0, 7],
        "reopen": [3, 0, 7, None],
        "exchange": [None, 0, None, 0, None, 0],
    }.get(args.multi, [None, None])
    for i, pause in enumerate(pauses):
        for session in sessions:
            n, p = session
            old, new = ("lookup", "find_route") if i % 2 == 0 else ("find_route", "lookup")
            before = (p.draft / "routes.py").read_text(encoding="utf8")
            label = f"{args.multi}-return{i}"
            ticket = None
            if pause is not None:
                p.meta["id"] = p.home.name
                work.projects[p.home.name] = p
                start = time.monotonic()
                ticket = work.request("prefetch", {"id": p.home.name, "threadId": ""})
                issued = time.monotonic() - start
                print("PREDICT", n, ticket, pause, flush=True)
                time.sleep(pause)
            else:
                p.meta["id"] = p.home.name
            after = turn(session, label,
                         f"Edit routes.py to rename {old} to {new}. Keep its return tuple unchanged. Reply briefly.")
            if before == after or after != before.replace(f"def {old}(", f"def {new}("):
                raise RuntimeError("Rename changed the registry answer")
            if ticket is not None:
                status = agent.last_prefetch
                with (root / "prefetch.jsonl").open("a") as fp:
                    print(json.dumps(dict(label=f"{label}-{n}", delay=pause, issued_s=issued,
                                          ticket=ticket, result=status)), file=fp)
                if (ticket["state"] != "loading" or status.get("seq") != ticket.get("seq")
                        or status["state"] != "ready" or status["tokens"] != samples[0]["cached"]):
                    raise RuntimeError(f"Prefetch missed {ticket}, {status}")
            print("SWITCH", n, samples[0]["cached"], samples[0]["first_visible"], flush=True)
            if samples[0]["prompt"] - samples[0]["cached"] > 512:
                raise RuntimeError("More than 512 replayed tokens on a project return")
