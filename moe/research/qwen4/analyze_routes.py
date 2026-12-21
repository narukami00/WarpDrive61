"""Analyze real Qwen4 routed expert traces (decode) for reuse, hot-cache, and speculation."""

import argparse
from collections import Counter, OrderedDict
import hashlib
from pathlib import Path
from statistics import mean


def load_trace(path: Path):
    rows = []
    cpu_layers = None
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("meta "):
            for part in line.split()[1:]:
                if part.startswith("cpu_layers="):
                    cpu_layers = int(part.split("=", 1)[1])
        elif line.startswith("trace "):
            raw = bytes.fromhex(line.split()[2])
            if len(raw) % 8 != 0 or not raw:
                raise ValueError("expected 8 experts per layer")
            layers = len(raw) // 8
            if cpu_layers is None:
                cpu_layers = layers
            elif cpu_layers != layers:
                raise ValueError("inconsistent cpu_layers")
            row = [tuple(raw[l * 8 : (l + 1) * 8]) for l in range(layers)]
            for l_exps in row:
                if len(set(l_exps)) != 8:
                    raise ValueError("duplicate expert within a layer")
            rows.append(row)
    if not rows:
        raise ValueError("no trace lines found")
    return cpu_layers, rows


def expert_bytes(layer: int, mode: str) -> int:
    gu = 2 * 512 * 8 * (136 if layer < 8 else 144)
    down = 2048 * 2 * 176
    if mode == "full":
        return gu + down
    if mode == "gate_up":
        return gu
    if mode == "down":
        return down
    raise ValueError(mode)


def threshold(width: int, cost: float):
    if cost >= width:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sum(mid**i for i in range(width)) < cost:
            lo = mid
        else:
            hi = mid
    return hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--learn", type=int, default=32, help="causal warmup steps for static cache")
    parser.add_argument("--q4k-only", action="store_true", help="restrict cache candidates to layers >= 8")
    args = parser.parse_args()

    cpu_layers, rows = load_trace(args.path)
    n_steps = len(rows)
    sha = hashlib.sha256(args.path.read_bytes()).hexdigest()[:16]
    print(f"Trace: {args.path.name} (sha256={sha}) | {n_steps} decode steps | {cpu_layers} CPU layers")

    # 1. Bytes by tensor kind per step
    iq4_layers = min(8, cpu_layers)
    q4k_layers = max(0, cpu_layers - 8)
    iq4_b = iq4_layers * 8 * 2 * 512 * 8 * 136
    q4k_b = q4k_layers * 8 * 2 * 512 * 8 * 144
    q5k_b = cpu_layers * 8 * 2048 * 2 * 176
    tot_b = iq4_b + q4k_b + q5k_b
    print(
        f"Logical CPU bytes/step: total {tot_b / 1048576:.2f} MiB | "
        f"IQ4_XS (0..{iq4_layers}) {iq4_b / 1048576:.2f} MiB ({iq4_b / tot_b:.1%}) | "
        f"Q4_K ({iq4_layers}..{cpu_layers}) {q4k_b / 1048576:.2f} MiB ({q4k_b / tot_b:.1%}) | "
        f"Q5_K down {q5k_b / 1048576:.2f} MiB ({q5k_b / tot_b:.1%})"
    )

    # 2. Per-layer reuse and concentration
    per_layer = [Counter() for _ in range(cpu_layers)]
    for row in rows:
        for l, exps in enumerate(row):
            per_layer[l].update(exps)

    def top_share(counter: Counter, k: int) -> float:
        return sum(c for _, c in counter.most_common(k)) / (n_steps * 8)

    print("\nPer-layer concentration (mean across layers):")
    for label, idxs in [
        ("all CPU", range(cpu_layers)),
        ("0..8 (IQ4_XS)", range(iq4_layers)),
        ("8..cpu (Q4_K)", range(iq4_layers, cpu_layers)),
    ]:
        if not list(idxs):
            continue
        uniq = mean(len(per_layer[l]) for l in idxs)
        t8 = mean(top_share(per_layer[l], 8) for l in idxs)
        t16 = mean(top_share(per_layer[l], 16) for l in idxs)
        t32 = mean(top_share(per_layer[l], 32) for l in idxs)
        t64 = mean(top_share(per_layer[l], 64) for l in idxs)
        print(
            f"  {label:14s}: uniq {uniq:5.1f}/256 | top8 {t8:5.1%} | top16 {t16:5.1%} | top32 {t32:5.1%} | top64 {t64:5.1%}"
        )

    # Show top-16 share for every layer compactly
    shares16 = [f"L{l:02d}:{top_share(per_layer[l], 16):.0%}" for l in range(cpu_layers)]
    print("  top-16 by layer:", " ".join(shares16[:16]))
    if len(shares16) > 16:
        print("                  ", " ".join(shares16[16:]))

    # 3. Inter-token overlap
    sets = [{(l, e) for l, exps in enumerate(row) for e in exps} for row in rows]
    print("\nInter-token overlap (fraction of step t experts seen in previous W steps):")
    for w in [1, 2, 4, 8, 16, 32, 64]:
        if n_steps <= w:
            continue
        ov = []
        for t in range(w, n_steps):
            prev = set().union(*sets[t - w : t])
            ov.append(len(sets[t] & prev) / len(sets[t]))
        print(f"  window {w:2d}: {mean(ov):.2%}")

    # 4. Speculation traffic estimate (real Qwen4 routes)
    print("\nSpeculation distinct-(layer,expert) reads (oracle routing, real Qwen4 trace):")
    print("  draft  reads/step  perfect_reuse_saving  break_even_acceptance")
    for width in range(2, min(n_steps, 5) + 1):
        cost = mean(
            len(set().union(*sets[i : i + width])) / len(sets[0])
            for i in range(n_steps - width + 1)
        )
        p = threshold(width, cost)
        print(
            f"  {width - 1:5d}  {cost:10.4f}  {1 - cost / width:20.2%}  "
            f"{f'{p:.2%}' if p is not None else 'impossible':>21s}"
        )

    # 5. Cache hit rates & CPU MiB/step saved at explicit VRAM budgets
    # Compare:
    #   (a) whole extra GPU layer: 464 MiB -> saves 14.50 MiB/step (3.125% of 464 MiB)
    #   (b) oracle static top-N (global across layers)
    #   (c) causal learn-first-K static cache (like hot.rs), evaluated on steps[learn:]
    #   (d) LRU dynamic cache (evaluated on steps[learn:], ignoring transfer cost)
    budgets_mib = [128, 256, 384, 464, 512, 768, 928, 1024]
    learn = min(args.learn, n_steps // 3)
    eval_rows = rows[learn:]
    if not eval_rows:
        return
    eval_steps = len(eval_rows)
    eval_tot_b = eval_steps * tot_b

    # Gather global counts on all steps (oracle) and on learn steps (causal)
    cand_layers = range(8 if args.q4k_only else 0, cpu_layers)
    oracle_cnt = Counter()
    causal_cnt = Counter()
    for t, row in enumerate(rows):
        for l in cand_layers:
            for e in row[l]:
                oracle_cnt[(l, e)] += 1
                if t < learn:
                    causal_cnt[(l, e)] += 1

    print(
        f"\nHot-expert cache simulation (causal warmup={learn} steps, eval={eval_steps} steps, "
        f"layers={'8..cpu' if args.q4k_only else '0..cpu'}):"
    )
    print(
        "  Note: 1 whole GPU layer (464 MiB) saves 14.50 MiB/step (3.15% of 460 MiB) with 0 extra PCIe traffic."
    )
    for mode in ["full", "gate_up", "down"]:
        print(f"\n  Mode = {mode}:")
        print(
            "  VRAM(MiB)  Slots   Oracle_hit  Oracle_save(MiB/s)  Causal_hit  Causal_save(MiB/s)  Causal_%total  LRU_hit  LRU_save(MiB/s)"
        )
        # Rank candidates by bytes saved per VRAM byte = count * (saved_bytes / vram_bytes) = count
        oracle_order = [k for k, _ in oracle_cnt.most_common()]
        causal_order = [k for k, _ in causal_cnt.most_common()]

        def fill_budget(order, budget_bytes):
            chosen = set()
            used = 0
            for l, e in order:
                sz = expert_bytes(l, mode)
                if used + sz <= budget_bytes:
                    chosen.add((l, e))
                    used += sz
            return chosen

        for mib in budgets_mib:
            b_bytes = mib * 1048576
            o_set = fill_budget(oracle_order, b_bytes)
            c_set = fill_budget(causal_order, b_bytes)

            o_hits = o_saved = c_hits = c_saved = 0
            cand_total_refs = eval_steps * len(list(cand_layers)) * 8
            for row in eval_rows:
                for l in cand_layers:
                    sz = expert_bytes(l, mode)
                    for e in row[l]:
                        if (l, e) in o_set:
                            o_hits += 1
                            o_saved += sz
                        if (l, e) in c_set:
                            c_hits += 1
                            c_saved += sz

            # LRU simulation (slot-budgeted using average expert size)
            avg_sz = mean(expert_bytes(l, mode) for l in cand_layers)
            cap = max(1, int(b_bytes // avg_sz))
            lru = OrderedDict()
            l_hits = l_saved = 0
            for t, row in enumerate(rows):
                for l in cand_layers:
                    sz = expert_bytes(l, mode)
                    for e in row[l]:
                        key = (l, e)
                        if key in lru:
                            lru.move_to_end(key)
                            if t >= learn:
                                l_hits += 1
                                l_saved += sz
                        else:
                            lru[key] = True
                            if len(lru) > cap:
                                lru.popitem(last=False)

            print(
                f"  {mib:9d}  {len(o_set):5d}  "
                f"{o_hits / cand_total_refs:10.2%}  {o_saved / eval_steps / 1048576:18.2f}  "
                f"{c_hits / cand_total_refs:10.2%}  {c_saved / eval_steps / 1048576:18.2f}  "
                f"{c_saved / eval_tot_b:12.2%}  "
                f"{l_hits / cand_total_refs:7.2%}  {l_saved / eval_steps / 1048576:15.2f}"
            )


if __name__ == "__main__":
    main()
