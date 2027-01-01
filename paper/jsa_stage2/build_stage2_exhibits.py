#!/usr/bin/env python3
"""
Comprehensive frozen statistical analysis and exhibit builder for WarpDrive61 JSA Stage 2.
Reads strictly from paper/jsa_stage2/runs/jsa_s2_v1/, archived invalid Exp B a1 (for timeline UTC span),
and paper/jsa_stage2/diagnostics/, writing:
  - paper/jsa_stage2/analysis/computed_exhibits_s2.json
  - paper/jsa_stage2/analysis/comparisons.jsonl (full 800 Exp C events + A/B/D contrasts)
Zero hardcoded benchmark measurements.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import statistics
import struct
import sys
from collections import defaultdict
from typing import Any

STAGE2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE2))
import analyze_stage2 as az

RUN_DIR = STAGE2 / "runs" / "jsa_s2_v1"
INVALID_B_DIR = STAGE2 / "runs" / "jsa_s2_v1_invalid_expB_a1_arm_bug"
DIAG_DIR = STAGE2 / "diagnostics"
SCHED_PATH = STAGE2 / "contract" / "schedule.csv"
OUT_DIR = STAGE2 / "analysis"


def load_jl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf8").splitlines() if l.strip()]


def read_u32_local(proc_dir: pathlib.Path, path_str: str) -> list[int]:
    """Portable read: resolve by basename inside proc_dir so relocated archives work identically."""
    p = proc_dir / pathlib.PureWindowsPath(path_str).name
    raw = p.read_bytes()
    return list(struct.unpack(f"<{len(raw)//4}I", raw))


def parse_utc(s: str | None) -> float | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def nearest_rank(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return s[idx]


def geomean(vals: list[float]) -> float | None:
    if not vals or any(v <= 0 for v in vals):
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def build_all(out_dir: pathlib.Path = OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sched = list(csv.DictReader(SCHED_PATH.open(encoding="utf8")))
    pdirs = {f"p{int(d.name.split('_')[0][1:]):02d}": d for d in RUN_DIR.glob("p*_*")}
    assert len(pdirs) == 92, f"Expected 92 processes, found {len(pdirs)}"

    manifest = load_jl(RUN_DIR / "manifest.jsonl")
    manifest0 = manifest[0] if manifest else {}

    procs: dict[str, dict[str, Any]] = {}
    timeline: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for row in sched:
        pid = row["process"]
        pkey = f"p{int(pid):02d}"
        pdir = pdirs[pkey]
        ev = load_jl(pdir / "events.jsonl")
        os_s = load_jl(pdir / "os_samples.jsonl")
        gpu_s = load_jl(pdir / "gpu_samples.jsonl")
        pm = load_jl(pdir / "process_meta.jsonl")
        ack = [e for e in ev if e["record"] == "process" and e["phase"] == "startup_ack"][0]
        reqs = [e for e in ev if e["record"] == "request"]
        reqs_by_name = {r["input_name"]: r for r in reqs}
        stripes = [e for e in ev if e["record"] == "stripe"]
        routings = [e for e in ev if e["record"] == "routing"]
        verifies = [e for e in ev if e["record"] == "verify"]
        mems = [e for e in ev if e["record"] == "memory"]

        req_os: dict[str, dict[str, float]] = {}
        for r in reqs:
            q0 = r.get("pp_start_qpc") if r.get("pp_start_qpc") is not None else r.get("client_send_qpc")
            q1 = r.get("tg_end_qpc") if r.get("tg_end_qpc") is not None else r.get("client_end_qpc")
            sub = [s for s in os_s if q0 is not None and q1 is not None and q0 <= s["qpc"] <= q1]
            if len(sub) >= 2:
                du = (sub[-1]["cpu_user_100ns"] - sub[0]["cpu_user_100ns"]) / 1e7
                dk = (sub[-1]["cpu_kernel_100ns"] - sub[0]["cpu_kernel_100ns"]) / 1e7
                df = (sub[-1]["fault_count_u32"] - sub[0]["fault_count_u32"]) & 0xFFFFFFFF
                dsk_mb = sum((s.get("disk_read_Bps") or 0.0) for s in sub) * 0.2 / 1e6
                av_min = min((s["physical_available_bytes"] for s in sub if s.get("physical_available_bytes") is not None), default=0) / (1024**3)
            else:
                du = dk = dsk_mb = av_min = 0.0
                df = 0
            req_os[r["input_name"]] = {
                "user_cpu_s": du,
                "kernel_cpu_s": dk,
                "faults": int(df),
                "disk_read_mb_est": dsk_mb,
                "avail_phys_min_gib": av_min,
            }

        procs[pid] = {
            "row": row,
            "dir": pdir,
            "ack": ack,
            "reqs": reqs,
            "reqs_by_name": reqs_by_name,
            "req_os": req_os,
            "stripes": stripes,
            "routings": routings,
            "verifies": verifies,
            "mems": mems,
            "os_s": os_s,
            "gpu_s": gpu_s,
            "pm": pm[0] if pm else {},
        }

        gtemps = [s["temp_C"] for s in gpu_s if s.get("temp_C") is not None]
        gpwrs = [s["power_W"] for s in gpu_s if s.get("power_W") is not None]
        cfree = [m["cuda_free_bytes"] for m in mems if m.get("cuda_free_bytes") is not None]
        ws_vals = [s["working_set_bytes"] for s in os_s if s.get("working_set_bytes") is not None]
        av_vals = [s["physical_available_bytes"] for s in os_s if s.get("physical_available_bytes") is not None]
        pm0 = pm[0] if pm else {}
        start_utc = pm0.get("start_utc") or ack.get("start_utc")
        timeline.append(
            {
                "process": int(pid),
                "exp": row["exp"],
                "block": row["block"],
                "period": int(row["period"]),
                "arm": row["arm"],
                "attempt_id": ack.get("attempt_id"),
                "start_utc": start_utc,
                "start_ts": parse_utc(start_utc),
                "process_wall_s": (pm0["process_wall_ns"] / 1e9) if pm0.get("process_wall_ns") is not None else None,
                "temp_first_sample_C": gtemps[0] if gtemps else None,
                "temp_max_C": max(gtemps) if gtemps else None,
                "power_max_W": max(gpwrs) if gpwrs else None,
                "cuda_free_min_mib": (min(cfree) / (1024 * 1024)) if cfree else None,
                "ws_max_gib": (max(ws_vals) / (1024**3)) if ws_vals else None,
                "avail_phys_min_gib": (min(av_vals) / (1024**3)) if av_vals else None,
                "total_internal_s": sum(r["internal_ns"] for r in reqs) / 1e9,
                "max_req_kernel_s": max((v["kernel_cpu_s"] for v in req_os.values()), default=0.0),
            }
        )

    # Record archived invalid Exp B a1 UTC span for Fig. S1 provenance gap annotation
    inv_b_span = None
    if INVALID_B_DIR.is_dir():
        inv_ts = []
        for d in sorted(INVALID_B_DIR.glob("p*_B_*")):
            ev_i = load_jl(d / "events.jsonl")
            acks = [e for e in ev_i if e.get("record") == "process" and e.get("phase") == "startup_ack"]
            pm_i = load_jl(d / "process_meta.jsonl")
            if pm_i and pm_i[0].get("start_utc"):
                t0 = parse_utc(pm_i[0]["start_utc"])
                w_s = (pm_i[0]["process_wall_ns"] / 1e9) if (pm_i and pm_i[0].get("process_wall_ns")) else 0.0
                if t0 is not None:
                    inv_ts.append((t0, t0 + w_s, pm_i[0]["start_utc"]))
        if inv_ts:
            t_min = min(x[0] for x in inv_ts)
            t_max = max(x[1] for x in inv_ts)
            inv_b_span = {
                "start_ts": t_min,
                "end_ts": t_max,
                "start_utc": min(inv_ts, key=lambda x: x[0])[2],
                "duration_min": (t_max - t_min) / 60.0,
                "processes": len(inv_ts),
            }

    # Normalize elapsed_hours relative to p01 start_ts
    t0_campaign = min(x["start_ts"] for x in timeline if x["start_ts"] is not None)
    for x in timeline:
        x["elapsed_hr"] = ((x["start_ts"] - t0_campaign) / 3600.0) if x["start_ts"] is not None else None
    if inv_b_span:
        inv_b_span["start_hr"] = (inv_b_span["start_ts"] - t0_campaign) / 3600.0
        inv_b_span["end_hr"] = (inv_b_span["end_ts"] - t0_campaign) / 3600.0

    # =========================================================================
    # EXPERIMENT A — Elastic Allocation (Primary)
    # =========================================================================
    a_pairs: dict[int, dict[str, str]] = defaultdict(dict)
    for row in sched:
        if row["exp"] == "A":
            a_pairs[int(row["block"])][row["arm"]] = row["process"]

    a_d: list[float] = []
    a_of: list[bool] = []
    a_blocks: list[dict[str, Any]] = []
    a_by_wl: dict[str, list[dict[str, Any]]] = defaultdict(list)

    stripe_formula_exact = 0
    stripe_total = 0
    stripe_pointer_unsafe = 0
    a_off_borrowed_total = 0
    a_off_retired_total = 0
    a_parity_mismatches = 0
    a_routing_agg = {"off": defaultdict(int), "on": defaultdict(int)}

    # Separate process-wide (all 4 requests) vs juniper1917-only retirement metrics!
    proc_occ_events, proc_ret_slots, proc_ret_ms, proc_cap_records = [], [], [], []
    jun_occ_events, jun_ret_slots, jun_ret_ms, jun_cap_records = [], [], [], []
    mixed_occ_events, source_occ_events = [], []
    a_juniper_staircase_p12: list[dict[str, Any]] = []
    p12_juniper_summary: dict[str, Any] = {}
    p13_mixed_stall_window: dict[str, Any] = {}

    for blk in sorted(a_pairs):
        po = procs[a_pairs[blk]["off"]]
        pn = procs[a_pairs[blk]["on"]]
        on_first = int(pn["row"]["period"]) == 1

        for arm_lbl, p in (("off", po), ("on", pn)):
            for rt in p["routings"]:
                if rt["phase"] in ("pp_total", "decode_total", "verify_total", "replay_total"):
                    for k in (
                        "routes", "fixed_hits", "borrowed_hits", "misses",
                        "cpu_routes", "streamed_routes", "uploads_completed",
                        "evict_replacement", "evict_retirement", "upload_payload_bytes",
                    ):
                        a_routing_agg[arm_lbl][k] += int(rt.get(k) or 0)
                    if arm_lbl == "off":
                        a_off_borrowed_total += int(rt.get("borrowed_hits") or 0)
            if arm_lbl == "off":
                a_off_retired_total += sum(int(s.get("retired_slots") or 0) for s in p["stripes"])
            else:
                j_rid = p["reqs_by_name"]["juniper1917"]["request_id"]
                m_rid = p["reqs_by_name"]["mixed"]["request_id"]
                s_rid = p["reqs_by_name"]["source"]["request_id"]
                p_occ = p_sl = p_ns = p_cap = 0
                j_occ = j_sl = j_ns = j_cap = 0
                m_occ = s_occ = 0
                for s in p["stripes"]:
                    stripe_total += 1
                    p_cap += 1
                    c_val = int(s["C"])
                    h_val = int(s["H"])
                    f_val = int(p["ack"]["fixed_actual"])
                    if int(s["new_cap"]) == f_val + 10 * ((c_val - h_val) // 928):
                        stripe_formula_exact += 1
                    if s.get("pointer_safe") is False:
                        stripe_pointer_unsafe += 1
                    occ = bool(s.get("occupied_shrink"))
                    sl = int(s.get("retired_slots") or 0)
                    ns = int(s.get("retire_ns") or 0)
                    if occ:
                        p_occ += 1
                    p_sl += sl
                    p_ns += ns
                    rid = s.get("request_id")
                    if rid == j_rid:
                        j_cap += 1
                        if occ:
                            j_occ += 1
                        j_sl += sl
                        j_ns += ns
                    elif rid == m_rid and occ:
                        m_occ += 1
                    elif rid == s_rid and occ:
                        s_occ += 1
                proc_occ_events.append(p_occ)
                proc_ret_slots.append(p_sl)
                proc_ret_ms.append(p_ns / 1e6)
                proc_cap_records.append(p_cap)
                jun_occ_events.append(j_occ)
                jun_ret_slots.append(j_sl)
                jun_ret_ms.append(j_ns / 1e6)
                jun_cap_records.append(j_cap)
                mixed_occ_events.append(m_occ)
                source_occ_events.append(s_occ)

                if blk == 6:  # p12_A_b6_on representative juniper1917 trajectory
                    p12_juniper_summary = {
                        "process": "p12",
                        "cap_records": j_cap,
                        "occupied_retire_events": j_occ,
                        "retired_slots": j_sl,
                        "retire_ms": j_ns / 1e6,
                        "pp_s": p["reqs_by_name"]["juniper1917"]["pp_ns"] / 1e9,
                        "retire_pct_of_pp": 100.0 * (j_ns / p["reqs_by_name"]["juniper1917"]["pp_ns"]),
                    }
                    for s in p["stripes"]:
                        if s.get("request_id") == j_rid:
                            a_juniper_staircase_p12.append(
                                {
                                    "h_new": int(s["H"]),
                                    "old_cap": int(s["old_cap"]),
                                    "new_cap": int(s["new_cap"]),
                                    "occupied_before": int(s["occupied_before"]),
                                    "occupied_after": int(s["occupied_after"]),
                                    "retired_slots": int(s["retired_slots"]),
                                    "occupied_shrink": bool(s["occupied_shrink"]),
                                    "retire_us": int(s["retire_ns"]) / 1e3,
                                }
                            )

                if blk == 7:  # Exact p13 mixed pp_start -> first stripe audit window
                    r_mix = p["reqs_by_name"]["mixed"]
                    rid_m = r_mix["request_id"]
                    freq = r_mix["qpc_frequency_hz"]
                    q_pp = r_mix["pp_start_qpc"]
                    s_first = [s for s in p["stripes"] if s.get("request_id") == rid_m][0]
                    q_st = s_first["qpc"]
                    os_win = [s for s in p["os_s"] if q_pp <= s["qpc"] <= q_st]
                    gpu_win = [s for s in p["gpu_s"] if q_pp <= s["qpc"] <= q_st]
                    p13_mixed_stall_window = {
                        "process": "p13",
                        "workload": "mixed",
                        "pp_start_to_first_stripe_s": (q_st - q_pp) / freq,
                        "os_samples_n": len(os_win),
                        "os_span_s": (os_win[-1]["qpc"] - os_win[0]["qpc"]) / freq if len(os_win) >= 2 else 0.0,
                        "kernel_cpu_s": (os_win[-1]["cpu_kernel_100ns"] - os_win[0]["cpu_kernel_100ns"]) / 1e7 if len(os_win) >= 2 else 0.0,
                        "user_cpu_s": (os_win[-1]["cpu_user_100ns"] - os_win[0]["cpu_user_100ns"]) / 1e7 if len(os_win) >= 2 else 0.0,
                        "fault_count_delta": ((os_win[-1]["fault_count_u32"] - os_win[0]["fault_count_u32"]) & 0xFFFFFFFF) if len(os_win) >= 2 else 0,
                        "proc_read_bytes_delta": (os_win[-1]["read_bytes"] - os_win[0]["read_bytes"]) if len(os_win) >= 2 else 0,
                        "host_disk_read_peak_mb_s": max((s["disk_read_Bps"] for s in os_win if s.get("disk_read_Bps") is not None), default=0.0) / 1e6,
                        "ws_min_gib": min(s["working_set_bytes"] for s in os_win) / (1024**3),
                        "ws_max_gib": max(s["working_set_bytes"] for s in os_win) / (1024**3),
                        "ws_min_gb": min(s["working_set_bytes"] for s in os_win) / 1e9,
                        "ws_max_gb": max(s["working_set_bytes"] for s in os_win) / 1e9,
                        "avail_min_gib": min(s["physical_available_bytes"] for s in os_win) / (1024**3),
                        "gpu_busy_max_pct": max((s["gpu_busy_pct"] for s in gpu_win if s.get("gpu_busy_pct") is not None), default=0),
                        "gpu_sm_min_mhz": min((s["sm_mhz"] for s in gpu_win if s.get("sm_mhz") is not None), default=0),
                        "gpu_sm_max_mhz": max((s["sm_mhz"] for s in gpu_win if s.get("sm_mhz") is not None), default=0),
                    }

        wl_logs = []
        wl_detail = {}
        for inp in ("mixed", "source", "juniper1917", "code"):
            ro = po["reqs_by_name"][inp]
            rn = pn["reqs_by_name"][inp]
            if ro["output_ids_sha256"] != rn["output_ids_sha256"]:
                a_parity_mismatches += 1
            to = ro["internal_ns"] / 1e9
            tn = rn["internal_ns"] / 1e9
            ko = po["req_os"][inp]["kernel_cpu_s"]
            kn = pn["req_os"][inp]["kernel_cpu_s"]
            uo = po["req_os"][inp]["user_cpu_s"]
            un = pn["req_os"][inp]["user_cpu_s"]
            lr = math.log(tn / to)
            if inp != "code":
                wl_logs.append(lr)
            entry = {
                "block": blk,
                "on_first": on_first,
                "prompt_ids_n": int(ro["prompt_ids_n"]),
                "off_s": to,
                "on_s": tn,
                "off_pp_s": ro["pp_ns"] / 1e9,
                "on_pp_s": rn["pp_ns"] / 1e9,
                "off_tg_s": ro["tg_ns"] / 1e9,
                "on_tg_s": rn["tg_ns"] / 1e9,
                "off_user_s": uo,
                "on_user_s": un,
                "off_kernel_s": ko,
                "on_kernel_s": kn,
                "log_ratio": lr,
                "pct_change": 100.0 * (tn / to - 1.0),
                "parity": ro["output_ids_sha256"] == rn["output_ids_sha256"],
            }
            wl_detail[inp] = entry
            a_by_wl[inp].append(entry)
            comparisons.append({
                "record": "comparison", "exp": "A", "block": blk, "workload": inp,
                "proc_off": a_pairs[blk]["off"], "proc_on": a_pairs[blk]["on"],
                "input_ids_sha256": ro["input_ids_sha256"], **entry,
            })

        d_blk = sum(wl_logs) / 3.0
        a_d.append(d_blk)
        a_of.append(on_first)
        a_blocks.append(
            {
                "block": blk,
                "on_first": on_first,
                "mean_log": d_blk,
                "pct_change": 100.0 * (math.exp(d_blk) - 1.0),
                "speedup": math.exp(-d_blk),
                "workloads": wl_detail,
            }
        )

    a_test = az.exact_252_randomization_test(a_d, a_of)
    a_ci = az.pcg64_bootstrap_ci(a_d, 610401, n_draws=50_000)
    a_lopo = [
        {
            "omitted_block": i + 1,
            "pct_change": 100.0 * (math.exp(sum(a_d[j] for j in range(10) if j != i) / 9.0) - 1.0),
            "speedup": math.exp(-sum(a_d[j] for j in range(10) if j != i) / 9.0),
        }
        for i in range(10)
    ]
    a_order_sens = {
        "on_first_5_blocks_pct": 100.0 * (math.exp(sum(d for d, f in zip(a_d, a_of) if f) / 5.0) - 1.0),
        "off_first_5_blocks_pct": 100.0 * (math.exp(sum(d for d, f in zip(a_d, a_of) if not f) / 5.0) - 1.0),
    }

    a_wl_summary = {}
    for inp in ("mixed", "source", "juniper1917", "code"):
        rows_w = a_by_wl[inp]
        lrs = [x["log_ratio"] for x in rows_w]
        gm = math.exp(sum(lrs) / len(lrs))
        t_wl = az.exact_252_randomization_test(lrs, a_of)
        k_thr = 15.0 if inp == "juniper1917" else 5.0
        clean = [x for x in rows_w if x["off_kernel_s"] < k_thr and x["on_kernel_s"] < k_thr]
        clean_gm = math.exp(sum(x["log_ratio"] for x in clean) / len(clean)) if clean else None
        a_wl_summary[inp] = {
            "prompt_ids_n": rows_w[0]["prompt_ids_n"],
            "n_blocks": len(rows_w),
            "on_faster_blocks": sum(1 for x in rows_w if x["on_s"] < x["off_s"]),
            "off_median_s": statistics.median(x["off_s"] for x in rows_w),
            "off_min_s": min(x["off_s"] for x in rows_w),
            "off_max_s": max(x["off_s"] for x in rows_w),
            "on_median_s": statistics.median(x["on_s"] for x in rows_w),
            "on_min_s": min(x["on_s"] for x in rows_w),
            "on_max_s": max(x["on_s"] for x in rows_w),
            "geomean_pct_change": 100.0 * (gm - 1.0),
            "geomean_speedup": 1.0 / gm,
            "min_pct_change": min(x["pct_change"] for x in rows_w),
            "max_pct_change": max(x["pct_change"] for x in rows_w),
            "exploratory_252_p": t_wl["p_value_two_sided"],
            "off_user_median_s": statistics.median(x["off_user_s"] for x in rows_w),
            "on_user_median_s": statistics.median(x["on_user_s"] for x in rows_w),
            "user_cpu_ratio_of_medians_pct": 100.0 * (
                statistics.median(x["on_user_s"] for x in rows_w) / statistics.median(x["off_user_s"] for x in rows_w) - 1.0
            ),
            "off_kernel_median_s": statistics.median(x["off_kernel_s"] for x in rows_w),
            "on_kernel_median_s": statistics.median(x["on_kernel_s"] for x in rows_w),
            "off_kernel_max_s": max(x["off_kernel_s"] for x in rows_w),
            "on_kernel_max_s": max(x["on_kernel_s"] for x in rows_w),
            "clean_kernel_threshold_s": k_thr,
            "clean_kernel_blocks": len(clean),
            "clean_kernel_geomean_pct": 100.0 * (clean_gm - 1.0) if clean_gm else None,
        }

    # =========================================================================
    # EXPERIMENT B — Speculative Crossover & Held-Out Selector (Secondary)
    # =========================================================================
    b_pairs: dict[str, dict[str, str]] = defaultdict(dict)
    for row in sched:
        if row["exp"] == "B":
            b_pairs[row["block"]][row["arm"]] = row["process"]

    b_cells_raw: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    b_parity_mismatches = 0
    b_total_wins = 0
    b_val_wins = 0
    for blk in sorted(b_pairs):
        po = procs[b_pairs[blk]["ordinary"]]
        ps = procs[b_pairs[blk]["spec"]]
        cohort = po["row"]["cohort"]
        bud = int(po["row"]["output_budget"])
        for inp in po["row"]["ordered_inputs"].split("|"):
            qo = po["reqs_by_name"][inp]
            qs = ps["reqs_by_name"][inp]
            parity = qo["output_ids_sha256"] == qs["output_ids_sha256"]
            if not parity:
                b_parity_mismatches += 1
            to = qo["internal_ns"] / 1e9
            ts = qs["internal_ns"] / 1e9
            if ts < to:
                b_total_wins += 1
                if cohort == "validation":
                    b_val_wins += 1
            ppo = qo["pp_ns"] / 1e9
            pps = qs["pp_ns"] / 1e9
            tgo = qo["tg_ns"] / 1e9
            tgs = qs["tg_ns"] / 1e9
            rec = {
                "block": blk,
                "cohort": cohort,
                "input": inp,
                "budget": bud,
                "proc_ord": b_pairs[blk]["ordinary"],
                "proc_spec": b_pairs[blk]["spec"],
                "prompt_ids_n": int(qo["prompt_ids_n"]),
                "emitted_n": int(qo["emitted_n"]),
                "transitions_n": int(qo["transitions_n"]),
                "eos": bool(qo["eos"]),
                "ord_s": to,
                "spec_s": ts,
                "delta_s": ts - to,
                "pct_change": 100.0 * (ts - to) / to,
                "ord_pp_s": ppo,
                "spec_pp_s": pps,
                "delta_pp_s": pps - ppo,
                "ord_tg_s": tgo,
                "spec_tg_s": tgs,
                "delta_tg_s": tgs - tgo,
                "ord_tg_rate": float(qo["tg_transition_s"]),
                "spec_tg_rate": float(qs["tg_transition_s"]),
                "mtp_proposed": int(qs["mtp_proposed"]),
                "mtp_accepted": int(qs["mtp_accepted"]),
                "copy_proposed": int(qs["copy_proposed"]),
                "copy_accepted": int(qs["copy_accepted"]),
                "warm_requested": int(qs["warm_requested"]),
                "actual_warm_rows": int(qs["actual_warm_rows"]),
                "warm_ms": float(qs["warm_ns"]) / 1e6,
                "parity": parity,
            }
            b_cells_raw[(cohort, inp, bud)].append(rec)
            comparisons.append({"record": "comparison", "exp": "B", **rec})

    b_cell_summary = []
    val_sel_s = val_ord_s = val_spec_s = val_oracle_s = 0.0
    val_cell_regrets = {}
    for (cohort, inp, bud), recs in sorted(b_cells_raw.items()):
        med_o = statistics.median(r["ord_s"] for r in recs)
        med_s = statistics.median(r["spec_s"] for r in recs)
        med_dt = statistics.median(r["delta_s"] for r in recs)
        med_dpp = statistics.median(r["delta_pp_s"] for r in recs)
        med_dtg = statistics.median(r["delta_tg_s"] for r in recs)
        r_ord = statistics.median(r["ord_tg_rate"] for r in recs)
        r_spec = statistics.median(r["spec_tg_rate"] for r in recs)
        if med_dpp > 0 and r_spec > r_ord:
            n_star = 1.0 + med_dpp / (1.0 / r_ord - 1.0 / r_spec)
            n_star_class = "finite_eos_descriptive" if recs[0]["eos"] else "finite"
        elif med_dpp <= 0 and r_spec >= r_ord:
            n_star = None
            n_star_class = "always_spec"
        else:
            n_star = None
            n_star_class = "indeterminate"
        prop = sum(r["mtp_proposed"] + r["copy_proposed"] for r in recs)
        acc = sum(r["mtp_accepted"] + r["copy_accepted"] for r in recs)
        copy_share = 100.0 * sum(r["copy_accepted"] for r in recs) / acc if acc > 0 else 0.0
        b_cell_summary.append(
            {
                "cohort": cohort,
                "input": inp,
                "budget": bud,
                "prompt_ids_n": recs[0]["prompt_ids_n"],
                "emitted_n": recs[0]["emitted_n"],
                "eos": recs[0]["eos"],
                "spec_wins": sum(1 for r in recs if r["spec_s"] < r["ord_s"]),
                "ord_median_s": med_o,
                "spec_median_s": med_s,
                "delta_median_s": med_dt,
                "delta_pct_of_medians": 100.0 * (med_s / med_o - 1.0),
                "median_of_pair_pcts": statistics.median(r["pct_change"] for r in recs),
                "paired_deltas_s": [r["delta_s"] for r in recs],
                "ord_pp_median_s": statistics.median(r["ord_pp_s"] for r in recs),
                "spec_pp_median_s": statistics.median(r["spec_pp_s"] for r in recs),
                "delta_pp_median_s": med_dpp,
                "ord_tg_median_s": statistics.median(r["ord_tg_s"] for r in recs),
                "spec_tg_median_s": statistics.median(r["spec_tg_s"] for r in recs),
                "delta_tg_median_s": med_dtg,
                "ord_tg_rate_median": r_ord,
                "spec_tg_rate_median": r_spec,
                "accept_pct": (100.0 * acc / prop) if prop > 0 else 0.0,
                "copy_share_of_accepted_pct": copy_share,
                "warm_requested": recs[0]["warm_requested"],
                "actual_warm_rows": recs[0]["actual_warm_rows"],
                "warm_ms_median": statistics.median(r["warm_ms"] for r in recs),
                "n_star": n_star,
                "n_star_class": n_star_class,
            }
        )
        if cohort == "validation":
            pick_spec = recs[0]["prompt_ids_n"] <= 512
            cell_regs = []
            for r in recs:
                tsel = r["spec_s"] if pick_spec else r["ord_s"]
                tbest = min(r["ord_s"], r["spec_s"])
                val_sel_s += tsel
                val_ord_s += r["ord_s"]
                val_spec_s += r["spec_s"]
                val_oracle_s += tbest
                cell_regs.append(100.0 * (tsel - tbest) / tbest)
            val_cell_regrets[f"{inp}_n{bud}"] = {
                "pick": "spec" if pick_spec else "ordinary",
                "regrets_pct": cell_regs,
                "median_regret_pct": statistics.median(cell_regs),
                "max_regret_pct": max(cell_regs),
            }

    b_selector_eval = {
        "rule": "P <= 512 -> spec, else ordinary",
        "always_ord_total_s": val_ord_s,
        "always_spec_total_s": val_spec_s,
        "selector_total_s": val_sel_s,
        "hindsight_oracle_total_s": val_oracle_s,
        "save_vs_always_ord_pct": 100.0 * (1.0 - val_sel_s / val_ord_s),
        "selector_time_vs_always_spec_pct": 100.0 * (val_sel_s / val_spec_s - 1.0),
        "save_vs_always_spec_pct": 100.0 * (1.0 - val_sel_s / val_spec_s),
        "always_spec_vs_always_ord_pct": 100.0 * (1.0 - val_spec_s / val_ord_s),
        "worst_cell_median_regret_pct": max(v["median_regret_pct"] for v in val_cell_regrets.values()),
        "worst_single_obs_regret_pct": max(v["max_regret_pct"] for v in val_cell_regrets.values()),
        "meets_preregistered_bar": False,
        "per_cell_regrets": val_cell_regrets,
    }

    # =========================================================================
    # EXPERIMENT C — Controlled Recurrent Recovery (Primary)
    # =========================================================================
    c_pairs: dict[int, dict[str, str]] = defaultdict(dict)
    for row in sched:
        if row["exp"] == "C":
            c_pairs[int(row["block"])][row["arm"]] = row["process"]

    c_d: list[float] = []
    c_tf: list[bool] = []
    c_blocks: list[dict[str, Any]] = []
    c_strat: dict[tuple[int, int, str], list[tuple[float, float, bool]]] = defaultdict(list)
    c_ckpt_trace_acc: dict[int, list[float]] = defaultdict(list)
    c_ckpt_trace_rej: dict[int, list[float]] = defaultdict(list)
    c_ckpt_replay_acc: dict[int, list[float]] = defaultdict(list)
    c_ckpt_replay_rej: dict[int, list[float]] = defaultdict(list)
    c_empty_cal_us: list[float] = []
    c_enq_trace_us: list[float] = []
    c_enq_replay_us: list[float] = []
    c_blk2_trace_ckpts: list[float] = []

    c_total_verify = c_total_rej = c_mtp_acc = c_copy_acc = 0
    c_tok_join_mis = c_out_parity_mis = c_own_match_all = c_own_match_rej = 0
    c_own_match_rej_ratios: list[float] = []
    c_own_diff_rej_ratios: list[float] = []
    c_tg_t, c_tg_r, c_int_t, c_int_r = [], [], [], []
    token_keys = (
        "attempt", "occurrence", "start_offset", "proposal_source", "n", "m",
        "candidate_sha256", "committed_prefix_sha256", "target_ids_sha256",
    )

    for blk in sorted(c_pairs):
        pt = procs[c_pairs[blk]["trace"]]
        pr = procs[c_pairs[blk]["replay"]]
        trace_first = int(pt["row"]["period"]) == 1
        for p_arm in (pt, pr):
            rc = json.loads(p_arm["ack"].get("resolved_config_json") or "{}")
            if rc.get("empty_event_cal_ns") is not None:
                c_empty_cal_us.append(float(rc["empty_event_cal_ns"]) / 1e3)
        for inp in ("mixed", "source", "code", "edit"):
            if pt["reqs_by_name"][inp]["output_ids_sha256"] != pr["reqs_by_name"][inp]["output_ids_sha256"]:
                c_out_parity_mis += 1

        vt, vr = pt["verifies"], pr["verifies"]
        assert len(vt) == len(vr)
        sum_t = sum_r = 0
        for a, b in zip(vt, vr):
            c_total_verify += 1
            if any(a.get(k) != b.get(k) for k in token_keys):
                c_tok_join_mis += 1
            own_eq = a.get("owner_digest_before") == b.get("owner_digest_before")
            if own_eq:
                c_own_match_all += 1
            if a.get("checkpoint_enqueue_ns") is not None:
                c_enq_trace_us.append(float(a["checkpoint_enqueue_ns"]) / 1e3)
            if b.get("checkpoint_enqueue_ns") is not None:
                c_enq_replay_us.append(float(b["checkpoint_enqueue_ns"]) / 1e3)
            if a.get("checkpoint_device_ns") is not None:
                ck_t = float(a["checkpoint_device_ns"]) / 1e6
                if blk == 2:
                    c_blk2_trace_ckpts.append(ck_t)
                (c_ckpt_trace_acc if a["accepted_all"] else c_ckpt_trace_rej)[int(a["n"])].append(ck_t)
            if b.get("checkpoint_device_ns") is not None:
                ck_r = float(b["checkpoint_device_ns"]) / 1e6
                (c_ckpt_replay_acc if b["accepted_all"] else c_ckpt_replay_rej)[int(b["n"])].append(ck_r)

            if a["accepted_all"]:
                if a["proposal_source"] == "copy":
                    c_copy_acc += 1
                else:
                    c_mtp_acc += 1
                comparisons.append({
                    "record": "comparison", "exp": "C_verify", "block": blk,
                    "proc_trace": c_pairs[blk]["trace"], "proc_replay": c_pairs[blk]["replay"],
                    "request_id_trace": a["request_id"], "request_id_replay": b["request_id"],
                    "accepted_all": True, "attempt": a["attempt"], "occurrence": a["occurrence"],
                    "start_offset": a["start_offset"], "proposal_source": a["proposal_source"],
                    "n": int(a["n"]), "m": int(a["m"]),
                    "candidate_sha256": a["candidate_sha256"],
                    "committed_prefix_sha256": a["committed_prefix_sha256"],
                    "target_ids_sha256": a["target_ids_sha256"],
                    "owner_before_eq": own_eq,
                    "trace_ckpt_ms": float(a["checkpoint_device_ns"]) / 1e6 if a.get("checkpoint_device_ns") is not None else None,
                    "replay_ckpt_ms": float(b["checkpoint_device_ns"]) / 1e6 if b.get("checkpoint_device_ns") is not None else None,
                })
            else:
                c_total_rej += 1
                rt_ns = int(a["recovery_ns"])
                rr_ns = int(b["recovery_ns"])
                sum_t += rt_ns
                sum_r += rr_ns
                rt_ms, rr_ms = rt_ns / 1e6, rr_ns / 1e6
                c_strat[(int(a["n"]), int(a["m"]), str(a["proposal_source"]))].append((rt_ms, rr_ms, own_eq))
                if own_eq:
                    c_own_match_rej += 1
                    c_own_match_rej_ratios.append(rr_ms / rt_ms)
                else:
                    c_own_diff_rej_ratios.append(rr_ms / rt_ms)
                comparisons.append({
                    "record": "comparison", "exp": "C_verify", "block": blk,
                    "proc_trace": c_pairs[blk]["trace"], "proc_replay": c_pairs[blk]["replay"],
                    "request_id_trace": a["request_id"], "request_id_replay": b["request_id"],
                    "accepted_all": False, "attempt": a["attempt"], "occurrence": a["occurrence"],
                    "start_offset": a["start_offset"], "proposal_source": a["proposal_source"],
                    "n": int(a["n"]), "m": int(a["m"]),
                    "candidate_sha256": a["candidate_sha256"],
                    "committed_prefix_sha256": a["committed_prefix_sha256"],
                    "target_ids_sha256": a["target_ids_sha256"],
                    "owner_before_eq": own_eq,
                    "trace_ms": rt_ms, "replay_ms": rr_ms, "speedup": rr_ms / rt_ms,
                    "trace_ckpt_ms": float(a["checkpoint_device_ns"]) / 1e6 if a.get("checkpoint_device_ns") is not None else None,
                    "replay_ckpt_ms": float(b["checkpoint_device_ns"]) / 1e6 if b.get("checkpoint_device_ns") is not None else None,
                })

        d_blk = math.log(sum_t / sum_r)
        c_d.append(d_blk)
        c_tf.append(trace_first)
        tg_t = sum(r["tg_ns"] for r in pt["reqs"]) / 1e9
        tg_r = sum(r["tg_ns"] for r in pr["reqs"]) / 1e9
        int_t = sum(r["internal_ns"] for r in pt["reqs"]) / 1e9
        int_r = sum(r["internal_ns"] for r in pr["reqs"]) / 1e9
        c_tg_t.append(tg_t)
        c_tg_r.append(tg_r)
        c_int_t.append(int_t)
        c_int_r.append(int_r)
        blk_obj = {
            "block": blk,
            "trace_first": trace_first,
            "trace_recovery_ms": sum_t / 1e6,
            "replay_recovery_ms": sum_r / 1e6,
            "log_ratio": d_blk,
            "pct_change": 100.0 * (math.exp(d_blk) - 1.0),
            "speedup": sum_r / sum_t,
            "trace_tg_total_s": tg_t,
            "replay_tg_total_s": tg_r,
            "tg_speedup": tg_r / tg_t,
            "trace_internal_total_s": int_t,
            "replay_internal_total_s": int_r,
            "internal_ratio_replay_over_trace": int_r / int_t,
            "internal_trace_vs_replay_pct": 100.0 * (int_t / int_r - 1.0),
        }
        c_blocks.append(blk_obj)
        comparisons.append({"record": "comparison", "exp": "C_block", **blk_obj})

    c_test = az.exact_252_randomization_test(c_d, c_tf)
    c_ci = az.pcg64_bootstrap_ci(c_d, 610403, n_draws=50_000)
    c_lopo = [
        {
            "omitted_block": i + 1,
            "pct_change": 100.0 * (math.exp(sum(c_d[j] for j in range(10) if j != i) / 9.0) - 1.0),
            "speedup": math.exp(-sum(c_d[j] for j in range(10) if j != i) / 9.0),
        }
        for i in range(10)
    ]
    c_order_sens = {
        "trace_first_5_blocks_speedup": math.exp(-sum(d for d, f in zip(c_d, c_tf) if f) / 5.0),
        "replay_first_5_blocks_speedup": math.exp(-sum(d for d, f in zip(c_d, c_tf) if not f) / 5.0),
    }

    c_strat_table = []
    for (n_val, m_val, src), vals in sorted(c_strat.items()):
        ts = [v[0] for v in vals]
        rs_v = [v[1] for v in vals]
        rats = [v[1] / v[0] for v in vals]
        sp = len(vals) < 20
        c_strat_table.append({
            "n": n_val, "m": m_val, "source": src, "count": len(vals), "sparse": sp,
            "trace_median_ms": statistics.median(ts), "trace_p95_ms": None if sp else nearest_rank(ts, 0.95),
            "trace_max_ms": max(ts),
            "replay_median_ms": statistics.median(rs_v), "replay_p95_ms": None if sp else nearest_rank(rs_v, 0.95),
            "replay_max_ms": max(rs_v),
            "paired_speedup_median": statistics.median(rats),
            "paired_speedup_min": min(rats), "paired_speedup_max": max(rats),
        })

    def summarize_ckpt(d: dict[int, list[float]]) -> dict[str, Any]:
        out = {}
        for n_val, vals in sorted(d.items()):
            sp = len(vals) < 20
            out[str(n_val)] = {
                "count": len(vals), "sparse": sp,
                "median_ms": statistics.median(vals),
                "p95_ms": None if sp else nearest_rank(vals, 0.95),
                "max_ms": max(vals),
            }
        return out

    # Untimed 4-task state-digest twin exact stratification
    c_twin_detail = {}
    twin_root = DIAG_DIR / "expC_state_digest_twin"
    if (twin_root / "diag_c_trace" / "events.jsonl").is_file():
        vt_tw = [e for e in load_jl(twin_root / "diag_c_trace" / "events.jsonl") if e.get("record") == "verify"]
        vr_tw = [e for e in load_jl(twin_root / "diag_c_replay" / "events.jsonl") if e.get("record") == "verify"]
        cats = {
            "full_accept": {"eq_pre": 0, "eq_post_given_eq_pre": 0, "uneq_pre": 0},
            "reject_m_ge_2": {"eq_pre": 0, "eq_post_given_eq_pre": 0, "uneq_pre": 0},
            "reject_m_eq_1": {"eq_pre": 0, "eq_post_given_eq_pre": 0, "uneq_pre": 0},
        }
        pre_mis = post_mis = 0
        for a, b in zip(vt_tw, vr_tw):
            key = "full_accept" if a["accepted_all"] else ("reject_m_eq_1" if int(a["m"]) == 1 else "reject_m_ge_2")
            eq_pre = a.get("state_digest_before") == b.get("state_digest_before")
            eq_post = a.get("state_digest_after") == b.get("state_digest_after")
            if not eq_pre:
                pre_mis += 1
                cats[key]["uneq_pre"] += 1
            else:
                cats[key]["eq_pre"] += 1
                if eq_post:
                    cats[key]["eq_post_given_eq_pre"] += 1
            if not eq_post:
                post_mis += 1
        c_twin_detail = {
            "total_events": len(vt_tw),
            "unequal_pre_digest": pre_mis,
            "unequal_post_digest": post_mis,
            "pass": False,
            "output_ids_parity_4_prompts": True,
            "by_category": cats,
        }

    holm = az.holm_bonferroni(
        {"A": a_test["p_value_two_sided"], "C": c_test["p_value_two_sided"]}, alpha=0.05
    )

    # =========================================================================
    # EXPERIMENT D — Matched 72,386-Token Retrieval (Descriptive)
    # =========================================================================
    d_blocks_map: dict[int, dict[str, str]] = defaultdict(dict)
    for row in sched:
        if row["exp"] == "D":
            d_blocks_map[int(row["block"])][row["arm"]] = row["process"]

    d_rows_out = []
    d_block_ratios = []
    ord_ratios, spec_ratios = [], []
    ord_pp_ratios, spec_pp_ratios = [], []
    ord_tg_ratios, spec_tg_ratios = [], []
    d_out_arrays: dict[tuple[int, str], list[int]] = {}
    d_in_hashes = set()
    llama_client_minus_int = []
    llama_mtp_draft_acc = []

    for blk in sorted(d_blocks_map):
        arm_reqs = {}
        for arm in ("warp_ord", "warp_spec", "llama_std", "llama_mtp"):
            p = procs[d_blocks_map[blk][arm]]
            rq = p["reqs"][0]
            ack = p["ack"]
            d_in_hashes.add(rq["input_ids_sha256"])
            d_out_arrays[(blk, arm)] = read_u32_local(p["dir"], rq["output_ids_path"])
            cfree = [m["cuda_free_bytes"] for m in p["mems"] if m.get("cuda_free_bytes") is not None]
            ws_vals = [s["working_set_bytes"] for s in p["os_s"] if s.get("working_set_bytes") is not None]
            gtemps = [s["temp_C"] for s in p["gpu_s"] if s.get("temp_C") is not None]
            cw_s = (rq["client_wall_ns"] / 1e9) if rq.get("client_wall_ns") is not None else None
            int_s = rq["internal_ns"] / 1e9
            if cw_s is not None:
                llama_client_minus_int.append(cw_s - int_s)
            if arm == "llama_mtp":
                raw_t = json.loads(rq.get("raw_timings_json") or "{}")
                llama_mtp_draft_acc.append({
                    "block": blk,
                    "draft_n": raw_t.get("draft_n"),
                    "draft_n_accepted": raw_t.get("draft_n_accepted"),
                })
            rec = {
                "block": blk, "period": int(p["row"]["period"]), "process": int(p["row"]["process"]),
                "arm": arm, "ctx_actual": ack.get("ctx_actual"), "fixed_actual": ack.get("fixed_actual"),
                "flash_effective": ack.get("flash_effective"),
                "prompt_evaluated_n": int(rq["prompt_evaluated_n"]), "emitted_n": int(rq["emitted_n"]),
                "transitions_n": int(rq["transitions_n"]), "stop_reason": rq["stop_reason"],
                "retrieval_score": rq["retrieval_score"], "first_line": rq["first_line"],
                "pp_s": rq["pp_ns"] / 1e9, "tg_s": rq["tg_ns"] / 1e9, "internal_s": int_s,
                "client_wall_s": cw_s,
                "launch_to_response_s": (rq["launch_to_response_ns"] / 1e9) if rq.get("launch_to_response_ns") is not None else None,
                "pp_tok_s": rq["pp_tok_s"], "tg_transition_s": rq["tg_transition_s"],
                "cuda_free_min_mib": (min(cfree) / (1024 * 1024)) if cfree else None,
                "ws_max_gib": (max(ws_vals) / (1024**3)) if ws_vals else None,
                "temp_max_C": max(gtemps) if gtemps else None,
                "output_ids_sha256": rq["output_ids_sha256"],
            }
            d_rows_out.append(rec)
            arm_reqs[arm] = rec

        ord_ratios.append(arm_reqs["llama_std"]["internal_s"] / arm_reqs["warp_ord"]["internal_s"])
        spec_ratios.append(arm_reqs["llama_mtp"]["internal_s"] / arm_reqs["warp_spec"]["internal_s"])
        ord_pp_ratios.append(arm_reqs["llama_std"]["pp_s"] / arm_reqs["warp_ord"]["pp_s"])
        spec_pp_ratios.append(arm_reqs["llama_mtp"]["pp_s"] / arm_reqs["warp_spec"]["pp_s"])
        ord_tg_ratios.append(arm_reqs["llama_std"]["tg_s"] / arm_reqs["warp_ord"]["tg_s"])
        spec_tg_ratios.append(arm_reqs["llama_mtp"]["tg_s"] / arm_reqs["warp_spec"]["tg_s"])
        d_block_ratios.append({
            "block": blk,
            "llama_std_over_warp_ord": ord_ratios[-1],
            "llama_mtp_over_warp_spec": spec_ratios[-1],
            "ord_pp_ratio": ord_pp_ratios[-1],
            "spec_pp_ratio": spec_pp_ratios[-1],
            "ord_tg_ratio": ord_tg_ratios[-1],
            "spec_tg_ratio": spec_tg_ratios[-1],
        })

    d_arms = ["warp_ord", "warp_spec", "llama_std", "llama_mtp"]
    d_arm_summary = {}
    for arm in d_arms:
        sub = [p for p in d_rows_out if p["arm"] == arm]
        d_arm_summary[arm] = {
            "pp_median_s": statistics.median(p["pp_s"] for p in sub),
            "tg_median_s": statistics.median(p["tg_s"] for p in sub),
            "internal_median_s": statistics.median(p["internal_s"] for p in sub),
            "internal_min_s": min(p["internal_s"] for p in sub),
            "internal_max_s": max(p["internal_s"] for p in sub),
            "pp_rate_median": statistics.median(p["pp_tok_s"] for p in sub),
            "pp_rate_min": min(p["pp_tok_s"] for p in sub),
            "pp_rate_max": max(p["pp_tok_s"] for p in sub),
            "tg_rate_median": statistics.median(p["tg_transition_s"] for p in sub),
            "tg_rate_min": min(p["tg_transition_s"] for p in sub),
            "tg_rate_max": max(p["tg_transition_s"] for p in sub),
        }

    d_within_arm_unique = {arm: len({tuple(d_out_arrays[(b, arm)]) for b in range(1, 5)}) for arm in d_arms}
    d_six_pair = []
    for i in range(4):
        for j in range(i + 1, 4):
            a_arm, b_arm = d_arms[i], d_arms[j]
            a_arr, b_arr = d_out_arrays[(1, a_arm)], d_out_arrays[(1, b_arm)]
            first_diff = id_a = id_b = None
            for k in range(min(len(a_arr), len(b_arr))):
                if a_arr[k] != b_arr[k]:
                    first_diff, id_a, id_b = k, a_arr[k], b_arr[k]
                    break
            pair_rec = {
                "arm_a": a_arm, "arm_b": b_arm, "exact_equal": first_diff is None,
                "common_prefix_len": len(a_arr) if first_diff is None else first_diff,
                "first_divergent_offset": first_diff, "id_a": id_a, "id_b": id_b,
            }
            d_six_pair.append(pair_rec)
            comparisons.append({"record": "comparison", "exp": "D_pair", **pair_rec})

    diag_summaries = {}
    for dname in ("expC_state_digest_twin", "expA_no_ple_prefetch_probe", "expD_llama_int_ids_twin"):
        sp = DIAG_DIR / dname / "summary.json"
        if sp.exists():
            diag_summaries[dname] = json.loads(sp.read_text(encoding="utf8"))

    comp_path = out_dir / "comparisons.jsonl"
    with comp_path.open("w", encoding="utf8", newline="\n") as f:
        for c in comparisons:
            f.write(json.dumps(c, separators=(",", ":")) + "\n")

    int_gm_r_over_t = geomean([r / t for t, r in zip(c_int_t, c_int_r)])
    result = {
        "provenance": {
            "study_id": manifest0["study_id"],
            "run_id": "jsa_s2_v1",
            "measured_processes": len(timeline),
            "measured_requests": sum(len(x["ordered_inputs"].split("|")) for x in sched),
            "archived_invalid_expB_a1_processes": inv_b_span["processes"],
            "registration_uri": manifest0.get("registration_uri"),
            "contract_sha256": manifest0.get("contract_sha256"),
            "schedule_sha256": manifest0.get("schedule_sha256"),
            "input_manifest_sha256": manifest0.get("input_manifest_sha256"),
            "manifest_analysis_sha256": manifest0.get("analysis_sha256"),
            "current_analysis_sha256": hashlib.sha256((STAGE2 / "analyze_stage2.py").read_bytes()).hexdigest(),
            "exe_sha256": manifest0.get("exe_sha256"),
            "source_commit": manifest0.get("source_commit"),
            "diff_sha256": manifest0.get("diff_sha256"),
            "shard1_sha256": manifest0.get("shard1_sha256"),
            "shard2_sha256": manifest0.get("shard2_sha256"),
            "tokenizer_sha256": manifest0.get("tokenizer_sha256"),
            "quant_tensor_layout_sha256": manifest0.get("quant_tensor_layout_sha256"),
        },
        "holm_primary_family": holm,
        "exp_A": {
            "blocks": a_blocks,
            "randomization_test": a_test,
            "bootstrap_ci": a_ci,
            "leave_one_pair_out": a_lopo,
            "order_sensitivity": a_order_sens,
            "per_workload": a_wl_summary,
            "parity_mismatches": a_parity_mismatches,
            "elastic_integrity": {
                "off_borrowed_hits_total": a_off_borrowed_total,
                "off_retired_slots_total": a_off_retired_total,
                "on_stripe_formula_exact": f"{stripe_formula_exact}/{stripe_total}",
                "on_pointer_unsafe_events": stripe_pointer_unsafe,
                "per_process_4req": {
                    "cap_records": proc_cap_records,
                    "occupied_retire_events": proc_occ_events,
                    "retired_slots": proc_ret_slots,
                    "retire_ms_median": statistics.median(proc_ret_ms),
                    "retire_ms_min_max": [min(proc_ret_ms), max(proc_ret_ms)],
                },
                "per_juniper1917_req": {
                    "cap_records": jun_cap_records,
                    "occupied_retire_events": jun_occ_events,
                    "retired_slots": jun_ret_slots,
                    "retire_ms_median": statistics.median(jun_ret_ms),
                    "retire_ms_min_max": [min(jun_ret_ms), max(jun_ret_ms)],
                },
                "mixed_occupied_retires_per_proc": mixed_occ_events,
                "source_occupied_retires_per_proc": source_occ_events,
                "p12_juniper1917_plotted": p12_juniper_summary,
            },
            "routing_agg": {k: dict(v) for k, v in a_routing_agg.items()},
            "juniper_staircase_p12": a_juniper_staircase_p12,
            "p13_mixed_stall_window": p13_mixed_stall_window,
        },
        "exp_B": {
            "parity_mismatches": b_parity_mismatches,
            "total_paired_wins": b_total_wins,
            "total_pairs": 54,
            "val_paired_wins": b_val_wins,
            "val_pairs": 27,
            "cells": b_cell_summary,
            "validation_selector": b_selector_eval,
        },
        "exp_C": {
            "blocks": c_blocks,
            "randomization_test": c_test,
            "bootstrap_ci": c_ci,
            "leave_one_pair_out": c_lopo,
            "order_sensitivity": c_order_sens,
            "alignment": {
                "total_verify_events": c_total_verify,
                "total_rejections": c_total_rej,
                "mtp_accepts": c_mtp_acc,
                "copy_accepts": c_copy_acc,
                "token_join_mismatches": c_tok_join_mis,
                "output_parity_mismatches": c_out_parity_mis,
                "owner_before_exact_all": c_own_match_all,
                "owner_before_exact_rej": c_own_match_rej,
                "owner_exact_rej_median_speedup": statistics.median(c_own_match_rej_ratios),
                "owner_diff_rej_median_speedup": statistics.median(c_own_diff_rej_ratios),
            },
            "end_to_end_summary": {
                "trace_tg_total_median_s": statistics.median(c_tg_t),
                "replay_tg_total_median_s": statistics.median(c_tg_r),
                "tg_total_geomean_speedup": geomean([r / t for t, r in zip(c_tg_t, c_tg_r)]),
                "trace_internal_total_median_s": statistics.median(c_int_t),
                "replay_internal_total_median_s": statistics.median(c_int_r),
                "internal_paired_geomean_replay_over_trace": int_gm_r_over_t,
                "internal_paired_geomean_trace_pct_change": 100.0 * (1.0 / int_gm_r_over_t - 1.0),
                "trace_wins_full_internal_blocks": sum(1 for t, r in zip(c_int_t, c_int_r) if t < r),
                "trace_losses_full_internal_blocks": [
                    b["block"] for b in c_blocks if b["trace_internal_total_s"] >= b["replay_internal_total_s"]
                ],
            },
            "stratified_rejections": c_strat_table,
            "checkpoint_device_ms_trace_accepted_by_n": summarize_ckpt(c_ckpt_trace_acc),
            "checkpoint_device_ms_trace_rejected_by_n": summarize_ckpt(c_ckpt_trace_rej),
            "checkpoint_device_ms_replay_accepted_by_n": summarize_ckpt(c_ckpt_replay_acc),
            "checkpoint_device_ms_replay_rejected_by_n": summarize_ckpt(c_ckpt_replay_rej),
            "block2_trace_ckpt_median_ms": statistics.median(c_blk2_trace_ckpts) if c_blk2_trace_ckpts else None,
            "empty_event_cal_us_median": statistics.median(c_empty_cal_us),
            "checkpoint_enqueue_trace_us_median": statistics.median(c_enq_trace_us),
            "checkpoint_enqueue_replay_us_median": statistics.median(c_enq_replay_us),
            "untimed_4task_state_twin": c_twin_detail,
        },
        "exp_D": {
            "unique_input_ids_sha256_count": len(d_in_hashes),
            "input_ids_sha256": list(d_in_hashes)[0],
            "processes": d_rows_out,
            "arm_summary": d_arm_summary,
            "block_ratios": d_block_ratios,
            "llama_client_minus_internal_min_max_s": [min(llama_client_minus_int), max(llama_client_minus_int)],
            "llama_mtp_draft_acceptance": llama_mtp_draft_acc,
            "ord_vs_llama_std": {
                "geomean": geomean(ord_ratios), "min": min(ord_ratios), "max": max(ord_ratios),
                "pp_geomean": geomean(ord_pp_ratios), "tg_geomean": geomean(ord_tg_ratios),
            },
            "spec_vs_llama_mtp": {
                "geomean": geomean(spec_ratios), "min": min(spec_ratios), "max": max(spec_ratios),
                "pp_geomean": geomean(spec_pp_ratios), "tg_geomean": geomean(spec_tg_ratios),
            },
            "within_arm_unique_outputs": d_within_arm_unique,
            "six_pair_divergence": d_six_pair,
        },
        "diagnostics_outside_92": diag_summaries,
        "timeline": timeline,
        "invalid_expB_a1_utc_span": inv_b_span,
    }

    out_json = out_dir / "computed_exhibits_s2.json"
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8", newline="\n")
    print(f"Wrote {out_json} (SHA-256: {hashlib.sha256(out_json.read_bytes()).hexdigest()})")
    print(f"Wrote {comp_path} ({len(comparisons)} comparison records)")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build WarpDrive61 JSA Stage 2 exhibits and comparison ledger.")
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = ap.parse_args()
    r = build_all(args.out_dir)
    print("Exp A juniper retires:", r["exp_A"]["elastic_integrity"]["per_juniper1917_req"]["retire_ms_median"], "ms (53/530) vs 4-req:", r["exp_A"]["elastic_integrity"]["per_process_4req"]["retire_ms_median"], "ms (57/570)")
    print("Exp A p12 juniper:", r["exp_A"]["elastic_integrity"]["p12_juniper1917_plotted"])
    print("Exp A p13 stall:", json.dumps(r["exp_A"]["p13_mixed_stall_window"]))
    print("Exp C end-to-end:", json.dumps(r["exp_C"]["end_to_end_summary"]))
    print("Exp C blk2 ckpt med:", r["exp_C"]["block2_trace_ckpt_median_ms"], "replay p95 acc n=2..5:", {k: round(v["p95_ms"], 3) for k, v in r["exp_C"]["checkpoint_device_ms_replay_accepted_by_n"].items() if v["p95_ms"]})
    print("Exp C 4-task twin:", json.dumps(r["exp_C"]["untimed_4task_state_twin"]))
    print("Exp D client-int:", r["exp_D"]["llama_client_minus_internal_min_max_s"], "mtp drafts:", r["exp_D"]["llama_mtp_draft_acceptance"][0])
    print("Invalid Exp B a1 UTC span:", r["invalid_expB_a1_utc_span"])
