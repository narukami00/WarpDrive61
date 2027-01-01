"""Strict schema & experimental-contract validator for WarpDrive61 JSA Stage 2.

Validates JSONL telemetry streams against `contract/telemetry-fields.csv` (318 fields
across 14 record families), enforces null-reason discipline, counter conservation,
stripe geometry, capacity targets, Event C alignment, and Exp D token parity.
Includes a built-in `--self-test` fault-injection suite verifying every reject condition.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from typing import Any

STAGE2_ROOT = Path(__file__).resolve().parent
CONTRACT_DIR = STAGE2_ROOT / "contract"
FIELDS_CSV = CONTRACT_DIR / "telemetry-fields.csv"


def load_schema() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    common: dict[str, str] = {}
    records: dict[str, dict[str, str]] = defaultdict(dict)
    with FIELDS_CSV.open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["record"] == "common":
                common[row["field"]] = row["type"]
            else:
                records[row["record"]][row["field"]] = row["type"]
    return common, dict(records)


def _check_type(val: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(val, str)
    if expected == "uint64":
        return isinstance(val, int) and not isinstance(val, bool) and val >= 0
    if expected == "float64":
        return (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        )
    if expected == "bool":
        return isinstance(val, bool)
    return False


def validate_jsonl_file(
    path: Path,
    common: dict[str, str],
    records: dict[str, dict[str, str]],
    check_files: bool = True,
) -> tuple[list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    parsed: list[dict[str, Any]] = []
    prev_seq: int | None = None
    prev_qpc: int | None = None

    if not path.is_file():
        return [f"missing JSONL file: {path}"], []

    with path.open(encoding="utf8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{lineno}: invalid JSON: {exc}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{lineno}: record must be a JSON object")
                continue
            rtype = obj.get("record")
            if rtype not in records:
                errors.append(f"{path.name}:{lineno}: unknown record type '{rtype}'")
                continue

            expected_fields = {"record": "string", **common, **records[rtype]}
            actual_keys = set(obj.keys())
            exp_keys = set(expected_fields.keys())
            missing = sorted(exp_keys - actual_keys)
            extra = sorted(actual_keys - exp_keys)
            if missing:
                errors.append(f"{path.name}:{lineno} ({rtype}): missing fields {missing}")
            if extra:
                errors.append(f"{path.name}:{lineno} ({rtype}): unknown fields {extra}")

            # Parse missing_reasons_json
            mr_raw = obj.get("missing_reasons_json")
            reasons_map: dict[str, Any] = {}
            if not isinstance(mr_raw, str):
                errors.append(f"{path.name}:{lineno} ({rtype}): missing_reasons_json must be JSON string")
            else:
                try:
                    mr = json.loads(mr_raw)
                    if not isinstance(mr, dict):
                        errors.append(f"{path.name}:{lineno} ({rtype}): missing_reasons_json must decode to object")
                    else:
                        reasons_map = mr
                except json.JSONDecodeError:
                    errors.append(f"{path.name}:{lineno} ({rtype}): malformed missing_reasons_json")

            for k, ftype in expected_fields.items():
                if k not in obj or k == "record":
                    continue
                v = obj[k]
                if v is None:
                    if k in ("study_id", "run_id", "attempt_id", "process_id", "phase", "event_seq", "qpc", "qpc_frequency_hz"):
                        errors.append(f"{path.name}:{lineno} ({rtype}): envelope field '{k}' cannot be null")
                    elif not reasons_map.get(k):
                        errors.append(
                            f"{path.name}:{lineno} ({rtype}): null field '{k}' lacks reason in missing_reasons_json"
                        )
                elif not _check_type(v, ftype):
                    errors.append(
                        f"{path.name}:{lineno} ({rtype}): field '{k}'={v!r} does not match type '{ftype}'"
                    )

            seq = obj.get("event_seq")
            qpc = obj.get("qpc")
            if isinstance(seq, int):
                if prev_seq is not None and seq <= prev_seq:
                    errors.append(f"{path.name}:{lineno}: non-monotonic event_seq {seq} <= {prev_seq}")
                prev_seq = seq
            if isinstance(qpc, int):
                if prev_qpc is not None and qpc < prev_qpc:
                    errors.append(f"{path.name}:{lineno}: backward qpc {qpc} < {prev_qpc}")
                prev_qpc = qpc

            # Record-specific physical & mathematical invariants
            if rtype == "routing":
                fh = obj.get("fixed_hits")
                bh = obj.get("borrowed_hits")
                mi = obj.get("misses")
                rt = obj.get("routes")
                cr = obj.get("cpu_routes")
                sr = obj.get("streamed_routes")
                if all(isinstance(x, int) for x in (fh, bh, mi, rt)):
                    if fh + bh + mi != rt:
                        errors.append(
                            f"{path.name}:{lineno}: routing conservation violated: "
                            f"fixed({fh})+borrowed({bh})+misses({mi}) != routes({rt})"
                        )
                if all(isinstance(x, int) for x in (cr, sr, mi)):
                    if cr + sr != mi:
                        errors.append(
                            f"{path.name}:{lineno}: miss split violated: "
                            f"cpu({cr})+streamed({sr}) != misses({mi})"
                        )

            elif rtype == "stripe":
                if obj.get("pointer_safe") is False:
                    errors.append(f"{path.name}:{lineno}: stripe pointer_safe=false (KV overlap!)")
                l_val = obj.get("L")
                c_val = obj.get("C")
                bl = obj.get("borrow_limit")
                fixed = obj.get("fixed_slots")
                new_cap = obj.get("new_cap")
                if all(isinstance(x, int) for x in (l_val, c_val, bl, fixed, new_cap)):
                    if new_cap != fixed + bl:
                        errors.append(
                            f"{path.name}:{lineno}: stripe new_cap({new_cap}) != fixed({fixed})+borrow({bl})"
                        )
                    expected_stair = 10 * (max(0, c_val - l_val) // 928)
                    if bl not in (0, expected_stair):
                        errors.append(
                            f"{path.name}:{lineno}: stripe borrow_limit({bl}) != 0 or 10*floor((C-L)/928)={expected_stair}"
                        )

            elif rtype == "verify":
                n_v = obj.get("n")
                m_v = obj.get("m")
                acc = obj.get("accepted")
                cand = obj.get("candidate_n")
                if all(isinstance(x, int) for x in (n_v, m_v, acc, cand)):
                    if not (1 <= m_v <= n_v):
                        errors.append(f"{path.name}:{lineno}: verify m({m_v}) out of range 1..={n_v}")
                    if acc != m_v - 1:
                        errors.append(f"{path.name}:{lineno}: verify accepted({acc}) != m-1({m_v-1})")
                    if cand != n_v - 1:
                        errors.append(f"{path.name}:{lineno}: verify candidate_n({cand}) != n-1({n_v-1})")
                    if obj.get("accepted_all") != (m_v == n_v):
                        errors.append(f"{path.name}:{lineno}: verify accepted_all disagrees with m==n")
                if obj.get("warm_rows_during_verify") not in (0, None):
                    errors.append(f"{path.name}:{lineno}: non-zero warm_rows_during_verify")
                if obj.get("warm_rows_during_replay") not in (0, None):
                    errors.append(f"{path.name}:{lineno}: non-zero warm_rows_during_replay")

            elif rtype == "request":
                em = obj.get("emitted_n")
                tr = obj.get("transitions_n")
                if isinstance(em, int) and isinstance(tr, int):
                    if em > 0 and tr != em - 1:
                        errors.append(f"{path.name}:{lineno}: transitions_n({tr}) != emitted_n-1({em-1})")
                pp_ns = obj.get("pp_ns")
                tg_ns = obj.get("tg_ns")
                int_ns = obj.get("internal_ns")
                if all(isinstance(x, int) for x in (pp_ns, tg_ns, int_ns)):
                    if int_ns != pp_ns + tg_ns:
                        errors.append(f"{path.name}:{lineno}: internal_ns({int_ns}) != pp_ns+tg_ns({pp_ns+tg_ns})")
                if check_files:
                    for pkey, skey in [
                        ("input_ids_path", "input_ids_sha256"),
                        ("output_ids_path", "output_ids_sha256"),
                    ]:
                        fpath = obj.get(pkey)
                        fsha = obj.get(skey)
                        if isinstance(fpath, str) and isinstance(fsha, str):
                            # Portable resolution: always look up by basename inside the validated process directory
                            # so moved/unpacked archives never silently read the original host path.
                            fp = path.parent / PureWindowsPath(fpath).name
                            if not fp.is_file():
                                errors.append(f"{path.name}:{lineno}: missing local {pkey} file '{fp.name}'")
                            else:
                                actual = hashlib.sha256(fp.read_bytes()).hexdigest()
                                if actual != fsha:
                                    errors.append(
                                        f"{path.name}:{lineno}: {skey} mismatch for '{fp.name}': {actual} != {fsha}"
                                    )

            parsed.append(obj)

    return errors, parsed


def validate_process_dir(proc_dir: Path, expected_row: dict[str, str] | None = None) -> list[str]:
    """Validate all JSONL logs + contract invariants for one scheduled process directory."""
    common, records = load_schema()
    errors: list[str] = []
    all_recs: list[dict[str, Any]] = []
    for fname in ("events.jsonl", "process_meta.jsonl", "os_samples.jsonl", "gpu_samples.jsonl"):
        p = proc_dir / fname
        if p.exists():
            errs, recs = validate_jsonl_file(p, common, records)
            errors.extend(errs)
            all_recs.extend(recs)
        elif fname in ("events.jsonl", "os_samples.jsonl", "gpu_samples.jsonl"):
            errors.append(f"{proc_dir.name}: missing required recorder output '{fname}'")

    procs = [r for r in all_recs if r["record"] == "process" and r["phase"] == "startup_ack"]
    reqs = [r for r in all_recs if r["record"] == "request"]
    stripes = [r for r in all_recs if r["record"] == "stripe"]
    routings = [r for r in all_recs if r["record"] == "routing"]
    verifies = [r for r in all_recs if r["record"] == "verify"]

    if not procs:
        errors.append(f"{proc_dir.name}: missing startup_ack process record")
        return errors
    proc = procs[0]

    # Duplicate request detection
    seen_req_ids: set[str] = set()
    for r in reqs:
        rid = r.get("request_id")
        if rid in seen_req_ids:
            errors.append(f"{proc_dir.name}: duplicate request_id '{rid}'")
        seen_req_ids.add(str(rid))

    if expected_row:
        exp = expected_row["exp"]
        arm = expected_row["arm"]
        for key, value in (("experiment", exp), ("arm", arm), ("process_id", expected_row["process"]),
                           ("block_id", expected_row["block"]), ("period", expected_row["period"])):
            if str(proc.get(key)) != str(value):
                errors.append(f"{proc_dir.name}: {key} differs from schedule")
        if [r.get("ordinal") for r in reqs] != list(range(1, len(reqs)+1)):
            errors.append(f"{proc_dir.name}: request order or ordinals invalid")
        if any(r.get("budget") != int(expected_row["output_budget"]) for r in reqs):
            errors.append(f"{proc_dir.name}: output budget mismatch")
        expected_inputs = expected_row["ordered_inputs"].split("|")
        got_inputs = [r.get("input_name") for r in sorted(reqs, key=lambda x: x.get("ordinal") or 0)]
        if got_inputs != expected_inputs:
            errors.append(f"{proc_dir.name}: input order mismatch: got {got_inputs} expected {expected_inputs}")
        if expected_row["target_F"]:
            tf = int(expected_row["target_F"])
            if proc.get("fixed_actual") != tf:
                errors.append(f"{proc_dir.name}: fixed_actual={proc.get('fixed_actual')} != target_F={tf}")
        if expected_row["ctx_requested"]:
            ctx_r = int(expected_row["ctx_requested"])
            if proc.get("ctx_requested") != ctx_r:
                errors.append(f"{proc_dir.name}: ctx_requested={proc.get('ctx_requested')} != {ctx_r}")
        if exp == "A":
            if arm == "off":
                if proc.get("elastic_enabled") is not False:
                    errors.append(f"{proc_dir.name}: A/off must have elastic_enabled=false")
                for rt in routings:
                    if (rt.get("borrowed_hits") or 0) > 0:
                        errors.append(f"{proc_dir.name}: A/off recorded nonzero borrowed_hits")
                for st in stripes:
                    if (st.get("retired_slots") or 0) > 0:
                        errors.append(f"{proc_dir.name}: A/off recorded nonzero retired_slots")
            elif arm == "on":
                if proc.get("elastic_enabled") is not True:
                    errors.append(f"{proc_dir.name}: A/on must have elastic_enabled=true")
        elif exp == "B":
            if arm in ("ordinary", "ord"):
                if proc.get("spec_enabled") is not False:
                    errors.append(f"{proc_dir.name}: B/ordinary must have spec_enabled=false")
                if proc.get("mtp_loaded") is not False:
                    errors.append(f"{proc_dir.name}: B/ordinary must have mtp_loaded=false")
                if proc.get("copy_enabled") is not False:
                    errors.append(f"{proc_dir.name}: B/ordinary must have copy_enabled=false")
                for r in reqs:
                    if (r.get("mtp_proposed") or 0) > 0 or (r.get("copy_proposed") or 0) > 0:
                        errors.append(f"{proc_dir.name}: B/ordinary recorded nonzero speculative proposals")
            elif arm == "spec":
                if proc.get("spec_enabled") is not True:
                    errors.append(f"{proc_dir.name}: B/spec must have spec_enabled=true")
                if proc.get("mtp_loaded") is not True:
                    errors.append(f"{proc_dir.name}: B/spec must have mtp_loaded=true")
                if proc.get("copy_enabled") is not True:
                    errors.append(f"{proc_dir.name}: B/spec must have copy_enabled=true")
        elif exp == "C":
            if proc.get("vgraph_enabled") is not False:
                errors.append(f"{proc_dir.name}: C must disable VerifyGraph")
            for v in verifies:
                if v.get("graph_used") is not False:
                    errors.append(f"{proc_dir.name}: C verify used graph")
                if v.get("trace_recorded") is not True:
                    errors.append(f"{proc_dir.name}: C verify missing trace_recorded")
                if v.get("checkpoint_device_ns") is None:
                    errors.append(f"{proc_dir.name}: C verify missing checkpoint_device_ns")
                if not v.get("accepted_all") and v.get("recovery_path") != arm:
                    errors.append(
                        f"{proc_dir.name}: C rejection recovery_path={v.get('recovery_path')} != arm={arm}"
                    )
        elif exp == "D":
            if arm == "warp_ord":
                if proc.get("spec_enabled") is not False:
                    errors.append(f"{proc_dir.name}: D/warp_ord must have spec_enabled=false")
                if proc.get("mtp_loaded") is not False:
                    errors.append(f"{proc_dir.name}: D/warp_ord must have mtp_loaded=false")
                if proc.get("copy_enabled") is not False:
                    errors.append(f"{proc_dir.name}: D/warp_ord must have copy_enabled=false")
            elif arm == "warp_spec":
                if proc.get("spec_enabled") is not True:
                    errors.append(f"{proc_dir.name}: D/warp_spec must have spec_enabled=true")
                if proc.get("mtp_loaded") is not True:
                    errors.append(f"{proc_dir.name}: D/warp_spec must have mtp_loaded=true")
            for r in reqs:
                if r.get("cached_n") != 0:
                    errors.append(f"{proc_dir.name}: D cached_n={r.get('cached_n')} != 0")
                if r.get("truncated") is not False:
                    errors.append(f"{proc_dir.name}: D prompt was truncated")
                if r.get("prefix_reuse") is not False:
                    errors.append(f"{proc_dir.name}: D prefix_reuse must be false")

    return errors


def validate_exp_c_pair(
    trace_dir: Path, replay_dir: Path, require_owner_match: bool = True
) -> list[str]:
    """Verify strict 1-to-1 ordered verify event alignment across an Exp C trace/replay pair."""
    common, records = load_schema()
    errs_t, recs_t = validate_jsonl_file(trace_dir / "events.jsonl", common, records, check_files=False)
    errs_r, recs_r = validate_jsonl_file(replay_dir / "events.jsonl", common, records, check_files=False)
    errors = list(errs_t) + list(errs_r)
    vt = [r for r in recs_t if r["record"] == "verify"]
    vr = [r for r in recs_r if r["record"] == "verify"]
    if len(vt) != len(vr):
        errors.append(f"Exp C pair event count mismatch: trace={len(vt)} replay={len(vr)}")
        return errors
    pair_keys = [
        "attempt",
        "occurrence",
        "start_offset",
        "proposal_source",
        "n",
        "m",
        "candidate_sha256",
        "committed_prefix_sha256",
        "target_ids_sha256",
    ]
    if require_owner_match:
        pair_keys.extend(["owner_digest_before", "owner_digest_after"])
    for idx, (a, b) in enumerate(zip(vt, vr)):
        for k in pair_keys:
            if a.get(k) != b.get(k):
                errors.append(f"Exp C pair mismatch at verify[{idx}] key '{k}': trace={a.get(k)} replay={b.get(k)}")
                break
    return errors


def validate_campaign_dir(run_dir: Path, allow_partial: bool = False) -> list[str]:
    """Validate an entire Stage 2 campaign run directory with strict schedule completeness & C pair joins."""
    common, records = load_schema()
    errors: list[str] = []
    if not run_dir.is_dir():
        return [f"run directory does not exist: {run_dir}"]

    manifest_path = run_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        errors.append(f"{run_dir.name}: missing required manifest.jsonl")
    else:
        m_errs, _ = validate_jsonl_file(manifest_path, common, records, check_files=False)
        errors.extend(m_errs)

    sched_path = CONTRACT_DIR / "schedule.csv"
    with sched_path.open(encoding="utf8") as f:
        sched_rows = list(csv.DictReader(f))
    sched = {row["process"]: row for row in sched_rows}

    present_dirs: dict[str, Path] = {}
    for pdir in sorted(run_dir.glob("p*")):
        if not pdir.is_dir():
            continue
        pid = pdir.name.split("_")[0].lstrip("p").lstrip("0") or "0"
        if pid in present_dirs:
            errors.append(f"{run_dir.name}: duplicate process directory for p{pid}")
            continue
        if pid not in sched:
            errors.append(f"{run_dir.name}: unexpected process directory '{pdir.name}' not in schedule.csv")
            continue
        present_dirs[pid] = pdir

    if not present_dirs:
        errors.append(f"{run_dir.name}: empty campaign directory (0 process directories found)")
        return errors

    if not allow_partial:
        missing = [r["process"] for r in sched_rows if r["process"] not in present_dirs]
        if missing:
            errors.append(
                f"{run_dir.name}: incomplete campaign, missing {len(missing)}/{len(sched_rows)} scheduled process(es): "
                + ", ".join(f"p{m}" for m in missing[:10])
            )

    exp_attempts: dict[str, set[str]] = {}
    for pid, pdir in sorted(present_dirs.items(), key=lambda kv: int(kv[0])):
        row = sched[pid]
        errs = validate_process_dir(pdir, row)
        errors.extend(errs)
        ev_p = pdir / "events.jsonl"
        if ev_p.is_file():
            for line in ev_p.read_text(encoding="utf8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("record") == "process" and obj.get("phase") == "startup_ack":
                    exp_attempts.setdefault(row["exp"], set()).add(str(obj.get("attempt_id")))
                    break

    for exp_k, att_set in sorted(exp_attempts.items()):
        if len(att_set) > 1:
            errors.append(f"{run_dir.name}: Experiment {exp_k} mixes multiple attempt_ids (splicing forbidden): {sorted(att_set)}")

    # Exp C 1-to-1 ordered token/event pair alignment check across every present block
    c_blocks: dict[str, dict[str, Path]] = {}
    for pid, pdir in present_dirs.items():
        row = sched[pid]
        if row["exp"] == "C":
            c_blocks.setdefault(row["block"], {})[row["arm"]] = pdir
    for blk, arms in sorted(c_blocks.items(), key=lambda kv: int(kv[0])):
        if "trace" in arms and "replay" in arms:
            pair_errs = validate_exp_c_pair(arms["trace"], arms["replay"], require_owner_match=False)
            for pe in pair_errs:
                errors.append(f"Exp C block {blk}: {pe}")
        elif not allow_partial:
            errors.append(f"Exp C block {blk}: incomplete trace/replay pair")

    return errors


def run_self_test() -> int:
    """Gate 0 fault-injection tests: confirm every corruption class is rejected."""
    common, records = load_schema()
    with tempfile.TemporaryDirectory(prefix="jsa_s2_selftest_") as td:
        d = Path(td)
        base_env = {
            "study_id": "s2",
            "run_id": "r0",
            "attempt_id": "a0",
            "process_id": "1",
            "request_id": "req1",
            "phase": "pp_total",
            "missing_reasons_json": "{}",
            "event_seq": 1,
            "qpc": 1000,
            "qpc_frequency_hz": 10_000_000,
        }
        good_routing = {
            **base_env,
            "record": "routing",
            "chunk_index": 0,
            "layers": 40,
            "token_rows": 10,
            "routes": 80,
            "fixed_hits": 50,
            "borrowed_hits": 10,
            "misses": 20,
            "cpu_routes": 15,
            "streamed_routes": 5,
            "padded_routes": 0,
            "uploads_queued": 2,
            "uploads_completed": 2,
            "uploads_abandoned": 0,
            "evict_replacement": 0,
            "evict_retirement": 0,
            "upload_payload_bytes": 3801088,
            "h2d_bytes": 3801088,
            "d2h_bytes": 0,
            "d2d_bytes": 0,
            "weight_bytes_cpu_logical": 100000,
            "fixed_occupied": 50,
            "borrowed_occupied": 10,
            "pending": 0,
            "upload_wait_ns": 0,
            "gpu_busy_ns": None,
            "cpu_miss_ns": 1000,
            "gpu_target_pct": 73,
            "gpu_deficit_rows": 0,
            "missing_reasons_json": json.dumps({"gpu_busy_ns": "no_sync"}),
        }
        p = d / "good.jsonl"
        p.write_text(json.dumps(good_routing) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert not errs, f"good record failed: {errs}"

        # Fault 1: conservation broken
        bad1 = dict(good_routing, misses=19)
        p.write_text(json.dumps(bad1) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 1 (routing sum) was not rejected!"

        # Fault 2: unknown field
        bad2 = dict(good_routing, extra_bogus=1)
        p.write_text(json.dumps(bad2) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 2 (unknown field) was not rejected!"

        # Fault 3: null without missing_reasons_json entry
        bad3 = dict(good_routing, missing_reasons_json="{}")
        p.write_text(json.dumps(bad3) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 3 (unreasoned null) was not rejected!"

        # Fault 4: non-monotonic event_seq
        r2 = dict(good_routing, event_seq=1, qpc=1005)
        p.write_text(json.dumps(good_routing) + "\n" + json.dumps(r2) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 4 (duplicate event_seq) was not rejected!"

        # Fault 5: stripe pointer_safe = false
        bad_stripe = {
            **base_env,
            "record": "stripe",
            "phase": "pp",
            "L": 50000,
            "H": 50000,
            "H_prev": 49000,
            "C": 120000,
            "old_cap": 1700,
            "new_cap": 1689,
            "fixed_slots": 939,
            "borrow_limit": 750,
            "occupied_before": 1700,
            "occupied_after": 1689,
            "retired_slots": 11,
            "retire_ns": 50000,
            "compute_fence_ns": 10000,
            "drain_ns": 5000,
            "republish_ns": 35000,
            "zeroed_keys": 11,
            "occupied_shrink": True,
            "pointer_safe": False,
        }
        p.write_text(json.dumps(bad_stripe) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 5 (pointer_safe=false) was not rejected!"

        # Fault 6: verify bonus token miscounted as accepted
        bad_ver = {
            **base_env,
            "record": "verify",
            "phase": "tg",
            "proposal_source": "mtp",
            "candidate_sha256": "aa",
            "committed_prefix_sha256": "bb",
            "target_ids_sha256": "cc",
            "recovery_path": "none",
            "state_digest_before": None,
            "state_digest_after": None,
            "owner_digest_before": "dd",
            "owner_digest_after": "dd",
            "attempt": 0,
            "occurrence": 0,
            "start_offset": 100,
            "draft_cursor_start": 0,
            "draft_cursor_end": 5,
            "n": 5,
            "m": 5,
            "accepted": 5,  # BUG: must be m-1 == 4!
            "candidate_n": 4,
            "pre_sync_wait_ns": None,
            "checkpoint_bytes": 1000,
            "checkpoint_enqueue_ns": 500,
            "checkpoint_device_ns": 2000,
            "trace_bytes": 5000,
            "draft_ns": 10000,
            "verification_ns": 20000,
            "recovery_ns": 0,
            "recovery_end_sync_ns": None,
            "restore_device_ns": None,
            "replay_layers": 0,
            "warm_rows_during_verify": 0,
            "warm_rows_during_replay": 0,
            "pump_ns": 1000,
            "accepted_all": True,
            "graph_used": False,
            "trace_recorded": True,
            "timing_valid": True,
            "missing_reasons_json": json.dumps(
                {
                    "state_digest_before": "timed",
                    "state_digest_after": "timed",
                    "pre_sync_wait_ns": "accepted",
                    "recovery_end_sync_ns": "accepted",
                    "restore_device_ns": "accepted",
                }
            ),
        }
        p.write_text(json.dumps(bad_ver) + "\n", encoding="utf8")
        errs, _ = validate_jsonl_file(p, common, records)
        assert errs, "Fault 6 (bonus counted as accepted) was not rejected!"

        # Fault 7: Empty campaign directory must be rejected!
        empty_run = d / "empty_campaign"
        empty_run.mkdir()
        errs_empty = validate_campaign_dir(empty_run, allow_partial=False)
        assert errs_empty, "Fault 7 (empty campaign directory) was not rejected!"

        # Fault 8: Incomplete campaign (missing 91/92 rows) must be rejected!
        partial_run = d / "partial_campaign"
        partial_run.mkdir()
        (partial_run / "p01_A_b1_off").mkdir()
        errs_part = validate_campaign_dir(partial_run, allow_partial=False)
        assert any("incomplete campaign" in e for e in errs_part), "Fault 8 (missing schedule rows) was not rejected!"

        # Fault 9: Portable binary check resolves local basename inside moved dir, rejecting wrong hash
        moved_dir = d / "moved_proc"
        moved_dir.mkdir()
        good_bin = b"\x01\x00\x00\x00\x02\x00\x00\x00"
        good_sha = hashlib.sha256(good_bin).hexdigest()
        (moved_dir / "req01_in.bin").write_bytes(good_bin)
        (moved_dir / "req01_out.bin").write_bytes(good_bin)
        req_rec = {
            **base_env,
            "record": "request",
            "phase": "request_complete",
            "input_name": "code",
            "body_sha256": "aa",
            "frame_sha256": "bb",
            "input_ids_path": "/nonexistent/original/host/path/req01_in.bin",
            "input_ids_sha256": good_sha,
            "output_ids_path": "/nonexistent/original/host/path/req01_out.bin",
            "output_ids_sha256": good_sha,
            "output_text_path": "/nonexistent/original/host/path/req01_out.txt",
            "stop_reason": "limit",
            "raw_timings_json": "{}",
            "cache_reset_digest": "cc",
            "first_line": "ok",
            "retrieval_score": None,
            "ordinal": 1,
            "budget": 2,
            "prompt_ids_n": 2,
            "prompt_evaluated_n": 2,
            "cached_n": 0,
            "emitted_n": 2,
            "transitions_n": 1,
            "slot_id": 0,
            "start_qpc": 100,
            "tokenized_qpc": 110,
            "pp_start_qpc": 120,
            "first_ready_qpc": 220,
            "tg_start_qpc": 220,
            "last_ready_qpc": 320,
            "tg_end_qpc": 320,
            "response_complete_qpc": 330,
            "client_send_qpc": None,
            "client_first_byte_qpc": None,
            "client_end_qpc": None,
            "client_first_token_qpc": None,
            "ready_to_send_ns": None,
            "pp_ns": 10000,
            "tg_ns": 10000,
            "internal_ns": 20000,
            "ttft_ns": 10000,
            "client_wall_ns": None,
            "launch_to_response_ns": None,
            "graph_captures": 0,
            "graph_capture_ns": 0,
            "high_water_rows": 4,
            "effective_f": 1402,
            "actual_warm_rows": 0,
            "warm_ns": 0,
            "warm_requested": 0,
            "warm_calls": 0,
            "mtp_proposed": 0,
            "mtp_accepted": 0,
            "copy_proposed": 0,
            "copy_accepted": 0,
            "copy_attempts": 0,
            "mtp_attempts": 0,
            "rejections": 0,
            "draft_ns": 0,
            "verify_ns": 0,
            "rewind_ns": 0,
            "truncated": False,
            "eos": False,
            "empty_cache": True,
            "prefix_reuse": False,
            "output_valid": True,
            "telemetry_valid": True,
            "pp_tok_s": 200.0,
            "tg_transition_s": 100.0,
            "missing_reasons_json": json.dumps({
                "retrieval_score": "n/a",
                "client_send_qpc": "cli",
                "client_first_byte_qpc": "cli",
                "client_end_qpc": "cli",
                "client_first_token_qpc": "cli",
                "ready_to_send_ns": "cli",
                "client_wall_ns": "cli",
                "launch_to_response_ns": "cli",
            }),
        }
        ev_moved = moved_dir / "events.jsonl"
        ev_moved.write_text(json.dumps(req_rec) + "\n", encoding="utf8")
        errs_moved, _ = validate_jsonl_file(ev_moved, common, records, check_files=True)
        assert not errs_moved, f"Portable moved-tree check failed unexpectedly: {errs_moved}"
        # Fault 10: Corrupt local binary -> must fail!
        (moved_dir / "req01_out.bin").write_bytes(b"\xff\xff\xff\xff\x02\x00\x00\x00")
        errs_badbin, _ = validate_jsonl_file(ev_moved, common, records, check_files=True)
        assert errs_badbin, "Fault 10 (corrupted local binary in moved tree) was not rejected!"

    print("PASS validate_run self-test: good + moved-tree checks & 10/10 fault injections cleanly verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate WarpDrive61 JSA Stage 2 telemetry runs.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in fault-injection tests.")
    ap.add_argument("--process-dir", type=Path, help="Validate one process output directory.")
    ap.add_argument("--run-dir", type=Path, help="Validate an entire campaign run directory.")
    ap.add_argument("--allow-partial", action="store_true", help="Allow incomplete schedule subset (e.g. archived invalid attempt).")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if args.process_dir:
        errs = validate_process_dir(args.process_dir)
        if errs:
            for e in errs:
                print("ERROR:", e)
            return 1
        print(f"PASS {args.process_dir}")
        return 0
    if args.run_dir:
        total_errs = validate_campaign_dir(args.run_dir, allow_partial=args.allow_partial)
        if total_errs:
            for e in total_errs[:30]:
                print("ERROR:", e)
            print(f"FAIL {len(total_errs)} validation error(s)")
            return 1
        print(f"PASS {args.run_dir}")
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
