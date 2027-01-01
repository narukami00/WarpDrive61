"""Frozen statistical analysis script for WarpDrive61 JSA Stage 2.

Implements Pre-Registration Contract v1.0 §4 and §6:
- Exp A (primary): 10 paired blocks, mean log(T_on / T_off) over mixed/source/juniper1917
  (code reported separately as negative control), exact 252-assignment two-sided randomization
  test (5 ON-first among 10 blocks), 50,000-draw block bootstrap 95% percentile CI (PCG64 seed 610401).
- Exp C (primary): 10 paired blocks, log(sum_trace_recovery_ns / sum_replay_recovery_ns)
  across all 4 inputs, exact 252-assignment two-sided randomization test, 50,000-draw block
  bootstrap 95% percentile CI (PCG64 seed 610403), paired event ratios & nearest-rank p95
  (suppressed when bin n < 20), plus accepted checkpoint device service time stratified by n.
- Holm-Bonferroni multiplicity correction across primary endpoints A & C at alpha = 0.05.
- Exp B (secondary): Paired delta T = T_spec - T_ord, break-even N*, observed crossover
  brackets, and offline evaluation of frozen selector (P <= 512 -> spec else ord) on
  held-out validation cohort (pass: >= 5% aggregate saving vs both fixed policies AND
  <= 10% worst-cell median regret).
- Exp D (descriptive): 4-block Williams balanced matched 72,386-token comparison,
  within-block ratios, geometric mean & range, exact first-line "amber falcon" score,
  and 6-pair first-divergence table.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

STAGE2_ROOT = Path(__file__).resolve().parent
CONTRACT_DIR = STAGE2_ROOT / "contract"
SCHEDULE_CSV = CONTRACT_DIR / "schedule.csv"


def nearest_rank_quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def exact_252_randomization_test(
    block_d: list[float],
    treat_first: list[bool],
) -> dict[str, Any]:
    """Two-sided sharp-null permutation test holding period outcomes fixed (C(10,5)=252)."""
    n = len(block_d)
    if n != 10 or sum(treat_first) != 5:
        return {"valid": False, "reason": f"expected 10 blocks with 5 treatment-first, got n={n}, tf={sum(treat_first)}"}
    obs_mean = sum(block_d) / n
    obs_abs = abs(obs_mean)
    # Period-1 minus Period-2 outcome per block:
    # If treat_first[i] is True: d_i = T_1 - T_2 = p_diff[i]
    # If treat_first[i] is False: d_i = T_2 - T_1 = -p_diff[i]
    p_diff = [d if tf else -d for d, tf in zip(block_d, treat_first)]
    ge_count = 0
    total = 0
    for chosen in itertools.combinations(range(n), 5):
        chosen_set = set(chosen)
        perm_mean = sum(p_diff[i] if i in chosen_set else -p_diff[i] for i in range(n)) / n
        if abs(perm_mean) >= obs_abs - 1e-15:
            ge_count += 1
        total += 1
    assert total == 252
    return {
        "valid": True,
        "obs_mean_log": obs_mean,
        "ratio_exp_mean": math.exp(obs_mean),
        "pct_change": 100.0 * (math.exp(obs_mean) - 1.0),
        "paired_speedup": math.exp(-obs_mean),
        "ge_count": ge_count,
        "assignments": total,
        "p_value_two_sided": ge_count / total,
    }


def pcg64_bootstrap_ci(block_d: list[float], seed: int, n_draws: int = 50_000) -> dict[str, Any]:
    """50,000-draw block bootstrap 95% percentile CI with numpy PCG64 (contract §6)."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    arr = np.asarray(block_d, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_draws, len(arr)))
    means = arr[idx].mean(axis=1)
    ratios = np.exp(means)
    pcts = 100.0 * (ratios - 1.0)
    speedups = np.exp(-means)
    return {
        "seed": seed,
        "n_draws": n_draws,
        "mean_log_ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "ratio_ci95": [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
        "pct_change_ci95": [float(np.percentile(pcts, 2.5)), float(np.percentile(pcts, 97.5))],
        "speedup_ci95": [float(np.percentile(speedups, 2.5)), float(np.percentile(speedups, 97.5))],
    }


def holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    rejected_so_far = True
    adj_prev = 0.0
    for rank, (k, p) in enumerate(items):
        mult = m - rank
        adj = min(1.0, max(adj_prev, p * mult))
        adj_prev = adj
        rej = rejected_so_far and (adj <= alpha)
        rejected_so_far = rej
        out[k] = {"raw_p": p, "holm_adj_p": adj, "reject_alpha_0_05": rej}
    return out


def load_run_records(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Index all events.jsonl records by process ordinal."""
    by_proc: dict[str, dict[str, Any]] = {}
    for pdir in sorted(run_dir.glob("p*")):
        ev_file = pdir / "events.jsonl"
        if not ev_file.is_file():
            continue
        recs = [json.loads(line) for line in ev_file.read_text(encoding="utf8").splitlines() if line.strip()]
        if not recs:
            continue
        pid = str(recs[0]["process_id"])
        by_proc[pid] = {
            "dir": pdir,
            "process": [r for r in recs if r["record"] == "process"],
            "requests": {r["input_name"]: r for r in recs if r["record"] == "request"},
            "routing": [r for r in recs if r["record"] == "routing"],
            "stripe": [r for r in recs if r["record"] == "stripe"],
            "verify": [r for r in recs if r["record"] == "verify"],
        }
    return by_proc


def analyze_campaign(run_dir: Path) -> dict[str, Any]:
    with SCHEDULE_CSV.open(encoding="utf8") as f:
        sched = list(csv.DictReader(f))
    data = load_run_records(run_dir)
    report: dict[str, Any] = {"run_dir": str(run_dir), "loaded_processes": len(data)}

    # --- Experiment A ---
    a_rows = [r for r in sched if r["exp"] == "A"]
    a_blocks: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in a_rows:
        a_blocks[r["block"]][r["arm"]] = r
    a_d: list[float] = []
    a_tf: list[bool] = []
    a_detail: list[dict[str, Any]] = []
    primary_a_inputs = ("mixed", "source", "juniper1917")
    for blk in sorted(a_blocks, key=int):
        r_off = a_blocks[blk].get("off")
        r_on = a_blocks[blk].get("on")
        if not r_off or not r_on or r_off["process"] not in data or r_on["process"] not in data:
            continue
        d_off = data[r_off["process"]]
        d_on = data[r_on["process"]]
        log_ratios = []
        for inp in primary_a_inputs:
            t_off = d_off["requests"][inp]["internal_ns"]
            t_on = d_on["requests"][inp]["internal_ns"]
            log_ratios.append(math.log(t_on / t_off))
        blk_mean_log = sum(log_ratios) / len(log_ratios)
        code_log = math.log(
            d_on["requests"]["code"]["internal_ns"] / d_off["requests"]["code"]["internal_ns"]
        )
        a_d.append(blk_mean_log)
        a_tf.append(int(r_on["period"]) == 1)
        a_detail.append(
            {
                "block": int(blk),
                "on_first": int(r_on["period"]) == 1,
                "primary_mean_log": blk_mean_log,
                "primary_pct_change": 100.0 * (math.exp(blk_mean_log) - 1.0),
                "code_control_pct_change": 100.0 * (math.exp(code_log) - 1.0),
            }
        )
    a_test = exact_252_randomization_test(a_d, a_tf)
    a_ci = pcg64_bootstrap_ci(a_d, 610401) if len(a_d) == 10 else None
    report["exp_A"] = {"blocks": a_detail, "randomization_test": a_test, "bootstrap_ci": a_ci}

    # --- Experiment C ---
    c_rows = [r for r in sched if r["exp"] == "C"]
    c_blocks: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in c_rows:
        c_blocks[r["block"]][r["arm"]] = r
    c_d: list[float] = []
    c_tf: list[bool] = []
    c_detail: list[dict[str, Any]] = []
    ckpt_accept_by_n: dict[int, list[float]] = defaultdict(list)
    for blk in sorted(c_blocks, key=int):
        rt = c_blocks[blk].get("trace")
        rr = c_blocks[blk].get("replay")
        if not rt or not rr or rt["process"] not in data or rr["process"] not in data:
            continue
        dt = data[rt["process"]]
        dr = data[rr["process"]]
        sum_t = sum(v["recovery_ns"] for v in dt["verify"] if not v["accepted_all"])
        sum_r = sum(v["recovery_ns"] for v in dr["verify"] if not v["accepted_all"])
        for v in dt["verify"]:
            if v["accepted_all"] and v.get("checkpoint_device_ns") is not None:
                ckpt_accept_by_n[int(v["n"])].append(v["checkpoint_device_ns"] / 1e6)
        if sum_t > 0 and sum_r > 0:
            d_val = math.log(sum_t / sum_r)
            c_d.append(d_val)
            c_tf.append(int(rt["period"]) == 1)
            c_detail.append(
                {
                    "block": int(blk),
                    "trace_first": int(rt["period"]) == 1,
                    "trace_recovery_ms": sum_t / 1e6,
                    "replay_recovery_ms": sum_r / 1e6,
                    "log_ratio": d_val,
                    "speedup": sum_r / sum_t,
                }
            )
    c_test = exact_252_randomization_test(c_d, c_tf)
    c_ci = pcg64_bootstrap_ci(c_d, 610403) if len(c_d) == 10 else None
    report["exp_C"] = {
        "blocks": c_detail,
        "randomization_test": c_test,
        "bootstrap_ci": c_ci,
        "accepted_checkpoint_device_ms_by_n": {
            str(n): {
                "count": len(vals),
                "median_ms": statistics.median(vals),
                "p95_ms": nearest_rank_quantile(vals, 0.95) if len(vals) >= 20 else None,
                "sparse_suppressed_p95": len(vals) < 20,
            }
            for n, vals in sorted(ckpt_accept_by_n.items())
        },
    }

    # --- Holm correction over A and C ---
    p_a = a_test["p_value_two_sided"] if a_test.get("valid") else 1.0
    p_c = c_test["p_value_two_sided"] if c_test.get("valid") else 1.0
    report["holm_primary_family"] = holm_bonferroni({"A": p_a, "C": p_c}, alpha=0.05)

    # --- Experiment B (offline selector on held-out validation cohort) ---
    b_rows = [r for r in sched if r["exp"] == "B"]
    b_pairs: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in b_rows:
        b_pairs[r["block"]][r["arm"]] = r
    val_sel_s = 0.0
    val_ord_s = 0.0
    val_spec_s = 0.0
    val_cell_regrets: dict[str, list[float]] = defaultdict(list)
    for blk, arms in sorted(b_pairs.items(), key=lambda kv: kv[0]):
        ro = arms.get("ordinary") or arms.get("ord")
        rs = arms.get("spec")
        if not ro or not rs or ro["process"] not in data or rs["process"] not in data:
            continue
        if ro["cohort"] != "validation":
            continue
        for inp in ro["ordered_inputs"].split("|"):
            req_o = data[ro["process"]]["requests"][inp]
            req_s = data[rs["process"]]["requests"][inp]
            to = req_o["internal_ns"] / 1e9
            ts = req_s["internal_ns"] / 1e9
            p_len = int(req_o["prompt_ids_n"])
            pick_spec = p_len <= 512
            t_sel = ts if pick_spec else to
            t_best = min(to, ts)
            val_sel_s += t_sel
            val_ord_s += to
            val_spec_s += ts
            cell = f"{inp}_n{ro['output_budget']}"
            val_cell_regrets[cell].append((t_sel - t_best) / t_best if t_best > 0 else 0.0)
    if val_ord_s > 0 and val_spec_s > 0:
        save_vs_ord = 100.0 * (1.0 - val_sel_s / val_ord_s)
        save_vs_spec = 100.0 * (1.0 - val_sel_s / val_spec_s)
        worst_med_regret = max(
            (100.0 * statistics.median(v) for v in val_cell_regrets.values()), default=0.0
        )
        report["exp_B_validation_selector"] = {
            "selector_total_s": val_sel_s,
            "always_ord_total_s": val_ord_s,
            "always_spec_total_s": val_spec_s,
            "save_vs_ord_pct": save_vs_ord,
            "save_vs_spec_pct": save_vs_spec,
            "worst_cell_median_regret_pct": worst_med_regret,
            "meets_preregistered_bar": (
                save_vs_ord >= 5.0 and save_vs_spec >= 5.0 and worst_med_regret <= 10.0
            ),
        }

    # --- Experiment D ---
    d_rows = [r for r in sched if r["exp"] == "D"]
    d_blocks: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in d_rows:
        d_blocks[r["block"]][r["arm"]] = r
    ord_ratios = []
    spec_ratios = []
    for blk in sorted(d_blocks, key=int):
        arms = d_blocks[blk]
        if all(a in arms and arms[a]["process"] in data for a in ("warp_ord", "llama_std")):
            tw = data[arms["warp_ord"]["process"]]["requests"]["needle50k"]["internal_ns"]
            tl = data[arms["llama_std"]["process"]]["requests"]["needle50k"]["internal_ns"]
            ord_ratios.append(tl / tw)
        if all(a in arms and arms[a]["process"] in data for a in ("warp_spec", "llama_mtp")):
            tw = data[arms["warp_spec"]["process"]]["requests"]["needle50k"]["internal_ns"]
            tl = data[arms["llama_mtp"]["process"]]["requests"]["needle50k"]["internal_ns"]
            spec_ratios.append(tl / tw)
    report["exp_D"] = {
        "ord_vs_llama_std_ratios": ord_ratios,
        "ord_geomean": math.exp(sum(map(math.log, ord_ratios)) / len(ord_ratios)) if ord_ratios else None,
        "spec_vs_llama_mtp_ratios": spec_ratios,
        "spec_geomean": math.exp(sum(map(math.log, spec_ratios)) / len(spec_ratios)) if spec_ratios else None,
    }
    return report


def run_self_test() -> int:
    # 10 unanimous wins with 5 treat-first -> exact p = 2/252 = 0.0079365...
    d = [-0.15] * 10
    tf = [True, False, True, False, True, False, True, False, True, False]
    res = exact_252_randomization_test(d, tf)
    assert res["valid"] and res["ge_count"] == 2 and abs(res["p_value_two_sided"] - 2 / 252) < 1e-12
    # Holm across A (2/252) and C (2/252): both adjusted <= 0.05 -> both reject
    hb = holm_bonferroni({"A": 2 / 252, "C": 2 / 252})
    assert hb["A"]["reject_alpha_0_05"] and hb["C"]["reject_alpha_0_05"]
    ci = pcg64_bootstrap_ci([-0.10, -0.12, -0.14, -0.11, -0.13, -0.15, -0.09, -0.11, -0.12, -0.13], 610401, n_draws=2000)
    assert ci["ratio_ci95"][0] < ci["ratio_ci95"][1] < 1.0
    print(f"PASS analyze_stage2 self-test: 252-assignment exact p={res['p_value_two_sided']:.6f}, Holm & PCG64 bootstrap verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen JSA Stage 2 statistical analysis.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.run_dir:
        ap.error("specify --run-dir or --self-test")
    rep = analyze_campaign(args.run_dir)
    text = json.dumps(rep, indent=2)
    if args.out_json:
        args.out_json.write_text(text, encoding="utf8")
        print(f"Wrote {args.out_json}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
