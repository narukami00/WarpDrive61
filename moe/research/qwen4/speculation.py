"""Replay recorded expert IDs. No inference and no synthetic acceptance measurements."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean


def routes(path):
    rows = [bytes.fromhex(line.split()[2]) for line in path.read_text().splitlines()
            if line.startswith("trace ")]
    if not rows or len(rows[0]) % 8 or not rows[0]:
        raise ValueError("expected eight routed experts per layer")
    result = []
    for row in rows:
        unique = {(i // 8, e) for i, e in enumerate(row)}
        if len(row) != len(rows[0]) or len(unique) != len(row):
            raise ValueError("inconsistent route count or duplicate within layer")
        result.append(unique)
    return result


def threshold(width, cost):
    """Minimum constant conditional acceptance if a verify pass costs cost normal steps."""
    if cost >= width:
        return None
    lo, hi = 0., 1.
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(mid ** i for i in range(width)) < cost:
            lo = mid
        else:
            hi = mid
    return hi


def evaluate(rows, width):
    # Use all starting offsets so chunk alignment does not favor particular runs.
    # Every draft is assumed to follow the recorded trajectory (oracle routing).
    windows = (rows[i:i+width] for i in range(len(rows)-width+1))
    return mean(len(set.union(*window)) for window in windows) / len(rows[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[2] / "target/trace.log")
    args = parser.parse_args()
    rows = routes(args.path)
    print("trace SHA256", hashlib.sha256(args.path.read_bytes()).hexdigest())
    print(len(rows), "tokens,", len(rows[0]) // 8, "CPU expert layers")
    print("draft  reads/step  perfect_reuse_saving  break_even_acceptance")
    for width in range(2, min(len(rows), 5) + 1):
        cost = evaluate(rows, width)
        p = threshold(width, cost)
        print(width-1, round(cost, 4), f"{1-cost/width:.2%}",
              f"{p:.2%}" if p is not None else "impossible")
