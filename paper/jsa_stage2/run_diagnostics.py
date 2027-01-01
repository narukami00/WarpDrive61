#!/usr/bin/env python3
"""
Untimed observational & causal diagnostics for WarpDrive61 JSA Stage 2.
All outputs are strictly segregated under paper/jsa_stage2/diagnostics/ and
NEVER mixed into the 92 measured processes in paper/jsa_stage2/runs/jsa_s2_v1/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import time
import urllib.request

STAGE2 = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE2))
import run_stage2 as rs
import telemetry_os as tos
import validate_run as vr

DIAG_ROOT = STAGE2 / "diagnostics"


def run_expc_state_twin() -> int:
    """Contract §4 C: untimed paired trace vs replay with audit_state_digest=true on all 4 Exp C inputs."""
    out_root = DIAG_ROOT / "expC_state_digest_twin"
    out_root.mkdir(parents=True, exist_ok=True)
    rows, inputs = rs.load_and_verify_contract()
    prov = tos.collect_host_provenance(rs.LLAMA_CUDA, rs.WARP_QWEN4)

    # Use Block 1's exact ordered inputs (mixed|source|code|edit) from schedule.csv
    c_b1_trace = [r for r in rows if r["exp"] == "C" and r["block"] == "1" and r["arm"] == "trace"][0]
    c_b1_replay = [r for r in rows if r["exp"] == "C" and r["block"] == "1" and r["arm"] == "replay"][0]

    d_trace = out_root / "diag_c_trace"
    d_replay = out_root / "diag_c_replay"
    for row, pdir in ((c_b1_trace, d_trace), (c_b1_replay, d_replay)):
        print(f"[ExpC state twin] Running {pdir.name} ({row['ordered_inputs']}) with audit_state_digest=True...")
        ok, errs = rs.execute_warp_row(
            row, inputs, "diag_expC_state_twin", "diag1", pdir, prov, idle_ok=True, audit_state_digest=True
        )
        print(f"  done ok={ok} errs={len(errs)}")
        for e in errs[:5]:
            print("   ERR:", e)

    # Compare every single verify event's state_digest_before, state_digest_after, and request outputs
    vt = [json.loads(l) for l in (d_trace / "events.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    vr_ev = [json.loads(l) for l in (d_replay / "events.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
    rt = {e["input_name"]: e["output_ids_sha256"] for e in vt if e["record"] == "request"}
    rr = {e["input_name"]: e["output_ids_sha256"] for e in vr_ev if e["record"] == "request"}
    ver_t = [e for e in vt if e["record"] == "verify"]
    ver_r = [e for e in vr_ev if e["record"] == "verify"]

    assert len(ver_t) == len(ver_r), f"verify count mismatch {len(ver_t)} vs {len(ver_r)}"
    token_keys = (
        "attempt", "occurrence", "start_offset", "proposal_source", "n", "m",
        "candidate_sha256", "committed_prefix_sha256", "target_ids_sha256",
    )
    tok_mis = sb_mis = sa_mis = own_match = rej_n = 0
    for a, b in zip(ver_t, ver_r):
        if not a["accepted_all"]:
            rej_n += 1
        if any(a.get(k) != b.get(k) for k in token_keys):
            tok_mis += 1
        if a.get("state_digest_before") != b.get("state_digest_before") or a.get("state_digest_before") is None:
            sb_mis += 1
        if a.get("state_digest_after") != b.get("state_digest_after") or a.get("state_digest_after") is None:
            sa_mis += 1
        if a.get("owner_digest_before") == b.get("owner_digest_before"):
            own_match += 1

    summary = {
        "total_verify_events": len(ver_t),
        "rejections": rej_n,
        "output_parity_exact": rt == rr,
        "token_join_mismatches": tok_mis,
        "state_digest_before_mismatches": sb_mis,
        "state_digest_after_mismatches": sa_mis,
        "owner_digest_before_exact_matches": own_match,
        "pass": (rt == rr) and tok_mis == 0 and sb_mis == 0 and sa_mis == 0,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("[ExpC state twin] Summary:", json.dumps(summary, indent=2))
    return 0 if summary["pass"] else 1


def run_expa_prefetch_probe() -> int:
    """Single paired OFF/ON probe on Block 1 with WARP_Q4_NO_PLE_PREFETCH=1 to test OS kernel-stall causality."""
    out_root = DIAG_ROOT / "expA_no_ple_prefetch_probe"
    out_root.mkdir(parents=True, exist_ok=True)
    rows, inputs = rs.load_and_verify_contract()
    prov = tos.collect_host_provenance(rs.LLAMA_CUDA, rs.WARP_QWEN4)

    a_b1_off = [r for r in rows if r["exp"] == "A" and r["block"] == "1" and r["arm"] == "off"][0]
    a_b1_on = [r for r in rows if r["exp"] == "A" and r["block"] == "1" and r["arm"] == "on"][0]

    # Temporarily wrap build_warp_spec to inject WARP_Q4_NO_PLE_PREFETCH=1
    orig_build = rs.build_warp_spec

    def build_no_pref(*args, **kwargs):
        argv, env, plan = orig_build(*args, **kwargs)
        env["WARP_Q4_NO_PLE_PREFETCH"] = "1"
        return argv, env, plan

    rs.build_warp_spec = build_no_pref
    results = {}
    try:
        for row, name in ((a_b1_off, "probe_b1_off_nopref"), (a_b1_on, "probe_b1_on_nopref")):
            pdir = out_root / name
            print(f"[ExpA no-prefetch probe] Running {name} ({row['ordered_inputs']})...")
            ok, errs = rs.execute_warp_row(
                row, inputs, "diag_expA_nopref_probe", "diag1", pdir, prov, idle_ok=True
            )
            print(f"  done ok={ok} errs={len(errs)}")
            ev = [json.loads(l) for l in (pdir / "events.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
            os_s = [json.loads(l) for l in (pdir / "os_samples.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
            reqs = {}
            for r in ev:
                if r["record"] == "request":
                    q0, q1 = r["pp_start_qpc"], r["tg_end_qpc"]
                    sub = [s for s in os_s if q0 <= s["qpc"] <= q1]
                    du = (sub[-1]["cpu_user_100ns"] - sub[0]["cpu_user_100ns"]) / 1e7 if len(sub) >= 2 else 0.0
                    dk = (sub[-1]["cpu_kernel_100ns"] - sub[0]["cpu_kernel_100ns"]) / 1e7 if len(sub) >= 2 else 0.0
                    reqs[r["input_name"]] = {
                        "internal_s": r["internal_ns"] / 1e9,
                        "pp_s": r["pp_ns"] / 1e9,
                        "tg_s": r["tg_ns"] / 1e9,
                        "user_cpu_s": du,
                        "kernel_cpu_s": dk,
                        "output_ids_sha256": r["output_ids_sha256"],
                    }
            results[row["arm"]] = reqs
    finally:
        rs.build_warp_spec = orig_build

    comp = {}
    for inp in a_b1_off["ordered_inputs"].split("|"):
        o = results["off"][inp]
        n = results["on"][inp]
        comp[inp] = {
            "off_s": round(o["internal_s"], 3),
            "on_s": round(n["internal_s"], 3),
            "pct_change": round(100.0 * (n["internal_s"] - o["internal_s"]) / o["internal_s"], 2),
            "off_kernel_s": round(o["kernel_cpu_s"], 2),
            "on_kernel_s": round(n["kernel_cpu_s"], 2),
            "parity": o["output_ids_sha256"] == n["output_ids_sha256"],
        }
    (out_root / "summary.json").write_text(json.dumps(comp, indent=2), encoding="utf8")
    print("[ExpA no-prefetch probe] Comparison:", json.dumps(comp, indent=2))
    return 0


def run_expd_int_ids_twin() -> int:
    """Amendment A3: prove stock llama-server.exe b13171 produces identical tokens for string prompt vs exact 72,386 u32 IDs."""
    out_root = DIAG_ROOT / "expD_llama_int_ids_twin"
    out_root.mkdir(parents=True, exist_ok=True)
    rows, inputs = rs.load_and_verify_contract()
    d_row = [r for r in rows if r["exp"] == "D" and r["block"] == "1" and r["arm"] == "llama_std"][0]

    # Exact 72,386 u32 input IDs from p80_D_b1_warp_ord
    warp_ids_bin = STAGE2 / "runs" / "jsa_s2_v1" / "p80_D_b1_warp_ord" / "req01_needle50k_input_ids.bin"
    raw_bytes = warp_ids_bin.read_bytes()
    warp_ids = list(struct.unpack(f"<{len(raw_bytes)//4}I", raw_bytes))
    warp_ids_sha = hashlib.sha256(raw_bytes).hexdigest()

    body = pathlib.Path(inputs["needle50k"]["resolved_path"]).read_text(encoding="utf8")
    framed = rs.format_qwen4_off(body)

    # Also load measured p79_D_b1_llama_std output IDs to cross-check exact match!
    meas_out_bin = STAGE2 / "runs" / "jsa_s2_v1" / "p79_D_b1_llama_std" / "req01_needle50k_output_ids.bin"
    meas_out_bytes = meas_out_bin.read_bytes()
    meas_out_ids = list(struct.unpack(f"<{len(meas_out_bytes)//4}I", meas_out_bytes))

    argv, port = rs.build_llama_spec(d_row)
    stdout_f = open(out_root / "server_stdout.txt", "wb")
    stderr_f = open(out_root / "server_stderr.txt", "wb")
    print(f"[ExpD int-IDs twin] Starting stock llama-server.exe b13171 on port {port}...")
    proc = subprocess.Popen(argv, stdout=stdout_f, stderr=stderr_f, env=rs.clean_base_env())
    try:
        # Wait for /health
        t0 = time.monotonic()
        while time.monotonic() - t0 < 300:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200 and json.loads(r.read()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError("llama-server health timeout")

        def post_comp(prompt_val, label):
            payload = {
                "prompt": prompt_val,
                "n_predict": 97,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": False,
                "stream": False,
                "return_tokens": True,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps(payload).encode("utf8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            ts = time.monotonic()
            with urllib.request.urlopen(req, timeout=1800) as resp:
                obj = json.loads(resp.read().decode("utf8"))
            dt = time.monotonic() - ts
            (out_root / f"resp_{label}.json").write_text(json.dumps(obj, indent=2), encoding="utf8")
            print(
                f"  [{label}] wall={dt:.2f}s tokens_evaluated={obj.get('tokens_evaluated')} "
                f"n_tokens={len(obj.get('tokens', []))} stop={obj.get('stop_type')} "
                f"first_line={obj.get('content', '').splitlines()[0].strip()!r}"
            )
            return obj

        print(f"[ExpD int-IDs twin] Request 1: raw integer token array ({len(warp_ids)} IDs, sha={warp_ids_sha[:16]}...)...")
        r_ids = post_comp(warp_ids, "int_ids")
        print("[ExpD int-IDs twin] Request 2: string framed prompt (exact Exp D payload)...")
        r_str = post_comp(framed, "string_prompt")

        tok_ids = r_ids.get("tokens", [])
        tok_str = r_str.get("tokens", [])
        summary = {
            "warp_input_ids_n": len(warp_ids),
            "warp_input_ids_sha256": warp_ids_sha,
            "int_ids_tokens_evaluated": r_ids.get("tokens_evaluated"),
            "string_tokens_evaluated": r_str.get("tokens_evaluated"),
            "int_ids_emitted_n": len(tok_ids),
            "string_emitted_n": len(tok_str),
            "int_ids_vs_string_exact_match": tok_ids == tok_str,
            "int_ids_vs_measured_p79_exact_match": tok_ids == meas_out_ids,
            "string_vs_measured_p79_exact_match": tok_str == meas_out_ids,
            "int_ids_output_sha256": hashlib.sha256(struct.pack(f"<{len(tok_ids)}I", *tok_ids)).hexdigest(),
            "string_output_sha256": hashlib.sha256(struct.pack(f"<{len(tok_str)}I", *tok_str)).hexdigest(),
            "measured_p79_output_sha256": hashlib.sha256(meas_out_bytes).hexdigest(),
            "pass": (
                r_ids.get("tokens_evaluated") == 72386
                and r_str.get("tokens_evaluated") == 72386
                and tok_ids == tok_str == meas_out_ids
            ),
        }
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        print("[ExpD int-IDs twin] Summary:", json.dumps(summary, indent=2))
        return 0 if summary["pass"] else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except Exception:
            proc.kill()
        stdout_f.close()
        stderr_f.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        choices=["expc-state-twin", "expa-prefetch-probe", "expd-int-ids-twin", "all"],
        required=True,
    )
    args = ap.parse_args()
    rc = 0
    if args.task in ("expc-state-twin", "all"):
        rc |= run_expc_state_twin()
    if args.task in ("expa-prefetch-probe", "all"):
        rc |= run_expa_prefetch_probe()
    if args.task in ("expd-int-ids-twin", "all"):
        rc |= run_expd_int_ids_twin()
    return rc


if __name__ == "__main__":
    sys.exit(main())
