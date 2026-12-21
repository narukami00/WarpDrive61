"""Behavioral tests for reviewed ledger.py and report.py submissions."""

import copy
import json
import random
import sys
from pathlib import Path


def reference(stock, events):
    free = stock.copy()
    seen = set()
    reservations = {}
    bad = []
    for i, e in enumerate(events):
        key = e.get("id")
        ref = e.get("ref")
        op = e.get("op")
        if not isinstance(key, str) or not key:
            bad.append(i)
            continue
        if key in seen:
            continue
        seen.add(key)
        if not isinstance(ref, str) or not ref:
            bad.append(i)
            continue
        if op == "hold":
            sku = e.get("sku")
            q = e.get("qty")
            if (
                ref not in reservations
                and isinstance(sku, str)
                and sku in stock
                and type(q) is int
                and 0 < q <= free[sku]
            ):
                free[sku] -= q
                reservations[ref] = (sku, q)
                continue
        if op in ("release", "ship") and ref in reservations:
            sku, n = reservations[ref]
            q = e.get("qty", n)
            if type(q) is int and 0 < q <= n:
                reservations[ref] = (sku, n - q)
                if op == "release":
                    free[sku] += q
                continue
        bad.append(i)
    return free, {k: v for k, v in reservations.items() if v[1]}, bad


def check(folder):
    sys.path.insert(0, str(folder.resolve()))
    import ledger
    import report

    results = {}
    prices = {"A": 2**58 + 3, "B": 502, "Z": 7}

    def run(name, events):
        stock = {"B": 6, "Z": 0, "A": 9}
        original = copy.deepcopy((stock, events, prices))
        free, held, bad = reference(stock, events)
        summary = []
        for sku in sorted(stock):
            n = sum(count for item, count in held.values() if item == sku)
            summary.append((sku, free[sku], n, n * prices[sku]))
        try:
            state = ledger.replay(stock, events)
            assert (stock, events, prices) == original, "mutation"
            assert state == (free, held, bad), "state"
            assert report.summary(stock, events, prices) == summary, "summary"
            assert (stock, events, prices) == original, "mutation"
            results[name] = "pass"
        except (
            AssertionError,
            TypeError,
            KeyError,
            AttributeError,
            ValueError,
            IndexError,
        ) as e:
            results[name] = type(e).__name__ + " " + str(e)[:90]

    hold = {"id": "1", "ref": "H", "op": "hold", "sku": "A", "qty": 5}
    release = {"id": "2", "ref": "H", "op": "release"}
    ship = {"id": "3", "ref": "H", "op": "ship"}
    run("empty", [])
    run("hold", [hold])
    run("split", [hold, dict(release, qty=2), dict(ship, qty=1)])
    run("release all", [hold, release])
    run("ship all", [hold, ship])
    run("reuse closed", [hold, ship, dict(hold, id="4")])
    run("insufficient then valid", [dict(hold, id="0", qty=11), hold])
    run("rejected id consumed", [dict(hold, qty=-2), hold])
    run("boolean qty", [dict(hold, qty=True)])
    run("excess", [hold, dict(ship, qty=6)])
    run("invalid ids", [{}, dict(hold, id=None), dict(hold, id=""), dict(hold, id=12)])
    run(
        "bad ops and refs",
        [
            dict(hold, op="get"),
            dict(hold, id="2", ref=""),
            dict(hold, id="3", ref=None),
        ],
    )
    run(
        "unhashable fields",
        [
            dict(hold, id=[]),
            dict(hold, ref=[]),
            dict(hold, id="2", sku={}),
            dict(hold, id="4", op=[]),
        ],
    )
    run("duplicate", [hold, hold, release, release])
    run("unknown ref", [ship, release])
    run("decimal", [hold, dict(ship, qty=2.0)])
    rng = random.Random(419)
    for i in range(120):
        rows = []
        for j in range(40):
            op = rng.choice(["hold", "hold", "release", "ship"])
            e = {"id": str(rng.randrange(55)), "op": op, "ref": str(rng.randrange(7))}
            if op == "hold":
                e["sku"] = rng.choice(["A", "B", "Z", "X"])
            if op == "hold" or rng.random() > 0.4:
                e["qty"] = rng.choice([True, 1, 2, 3, 6, -1, 0, None])
            rows.append(e)
        run("mixed " + str(i), rows)
    print(sum(v == "pass" for v in results.values()), "/", len(results))
    print([(k, v) for k, v in results.items() if v != "pass"][:10])
    (folder / "checks.json").write_text(json.dumps(results, indent=2), encoding="utf8")

    # Diagnostics added after the first attempt. Keep these out of the score.
    results.clear()
    run("explicit null ship", [hold, dict(ship, qty=None)])
    run("invalid operation consumes id", [dict(hold, op="invalid"), hold])
    print("Additional probes", results)
    (folder / "probes.json").write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
