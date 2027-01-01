"""Authoritative Stage 2 JSA campaign orchestrator for WarpDrive61.

Implements Pre-Registration Contract v1.0 (`paper/jsa_stage2/contract/`):
- Verifies frozen `schedule.csv`, `inputs.json`, and all 10 prompt files byte-for-byte.
- NEVER writes into Stage 1 `paper/data/`; writes strictly into fresh run dirs under
  `paper/jsa_stage2/runs/<run_id>/` or `paper/jsa_stage2/pilots/<pilot_id>/`.
- Strips all inherited `WARP_*` environment variables and applies exact contract overrides.
- Enforces the 60 s idle GPU gate, per-phase timeouts, 200 ms OS/process sampling,
  1 Hz persistent GPU sampling, fail-closed recording, and post-process schema validation.
- Supports `--dry-run` (all 92 rows verified with zero GPU activity), `--pilot` (Gate 0
  disposable checks), and measured execution (`--run-id`).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
import re
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STAGE2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = STAGE2_ROOT.parents[1]
CONTRACT_DIR = STAGE2_ROOT / "contract"
SCHEDULE_CSV = CONTRACT_DIR / "schedule.csv"
INPUTS_JSON = CONTRACT_DIR / "inputs.json"
CONTRACT_MD = CONTRACT_DIR / "WarpDrive61-JSA-preregistration.md"

EXPECTED_SCHEDULE_SHA256 = "d0cfa2de38f6dad7644eb02218ac924a66b8b2329857ddfb48964546abae9f8b"
EXPECTED_INPUTS_SHA256 = "16bca4c17a5b059dfc572e58d7ce301d8303b0adff32986f2cdace925ec571e6"

HOME = Path.home()
QWEN_DIR = HOME / ".lmstudio" / "models" / "huihui-ai" / "Huihui-Qwen4-35B-A3B-abliterated-GGUF"
QWEN_SHARD1 = Path(
    os.environ.get(
        "WARP_QWEN_SHARD1",
        str(QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"),
    )
)
QWEN_SHARD2 = Path(
    os.environ.get(
        "WARP_QWEN_SHARD2",
        str(QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"),
    )
)
LLAMA_CUDA = Path(
    os.environ.get(
        "WARP_LLAMA_CUDA_BIN",
        str(HOME / ".lmstudio" / "llamacpp-runtime" / "bin-cuda"),
    )
)
WARP_QWEN4 = REPO_ROOT / "moe" / "target" / "release" / "warp-qwen4.exe"
MTP_OT_REGEX = r"blk\.([3-9]|[1-4][0-9])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"

sys.path.insert(0, str(STAGE2_ROOT))
from telemetry_os import (  # noqa: E402
    PersistentGpuSampler,
    ProcessOsSampler,
    collect_host_provenance,
    qpc_delta_ns,
    qpc_freq,
    qpc_now,
    query_gpu_snapshot_once,
    sha256_file,
    utc_now_iso,
    wait_for_idle_gpu,
)
from validate_run import validate_exp_c_pair, validate_process_dir  # noqa: E402

STUDY_ID = "warpdrive61_jsa_s2"
SCHEMA_VERSION = "jsa_s2_v1"


def format_qwen4_off(user_text: str) -> str:
    return (
        "<|im_start|>system\n"
        "Reasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think>"
    )


def sha256_u32_le(ids: list[int]) -> str:
    h = hashlib.sha256()
    if ids:
        h.update(struct.pack(f"<{len(ids)}I", *ids))
    return h.hexdigest()


def write_u32_le(path: Path, ids: list[int]) -> None:
    path.write_bytes(struct.pack(f"<{len(ids)}I", *ids) if ids else b"")


def load_and_verify_contract() -> tuple[list[dict[str, str]], dict[str, dict[str, Any]]]:
    s_sha = sha256_file(SCHEDULE_CSV)
    if s_sha != EXPECTED_SCHEDULE_SHA256:
        raise RuntimeError(f"schedule.csv SHA-256 mismatch: {s_sha} != {EXPECTED_SCHEDULE_SHA256}")
    i_sha = sha256_file(INPUTS_JSON)
    if i_sha != EXPECTED_INPUTS_SHA256:
        raise RuntimeError(f"inputs.json SHA-256 mismatch: {i_sha} != {EXPECTED_INPUTS_SHA256}")

    with SCHEDULE_CSV.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 92:
        raise RuntimeError(f"expected 92 schedule rows, got {len(rows)}")

    raw_inputs = json.loads(INPUTS_JSON.read_text(encoding="utf8"))
    resolved_inputs: dict[str, dict[str, Any]] = {}
    for name, info in raw_inputs.items():
        p = (REPO_ROOT / info["path"]) if info["path"].startswith("paper/") else (CONTRACT_DIR / info["path"])
        if not p.is_file():
            raise FileNotFoundError(f"missing frozen input '{name}': {p}")
        sz = p.stat().st_size
        sh = sha256_file(p)
        if sz != info["bytes"] or sh != info["sha256"]:
            raise RuntimeError(
                f"frozen input '{name}' integrity failure: size={sz} (exp {info['bytes']}), sha={sh} (exp {info['sha256']})"
            )
        resolved_inputs[name] = {**info, "resolved_path": p}
    return rows, resolved_inputs


def clean_base_env() -> dict[str, str]:
    """Return environment with ALL inherited WARP_* overrides stripped."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("WARP_")}


def build_warp_spec(
    row: dict[str, str],
    inputs: dict[str, dict[str, Any]],
    run_id: str,
    attempt_id: str,
    proc_dir: Path,
    audit_state_digest: bool = False,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    exp = row["exp"]
    arm = row["arm"]
    ctx = int(row["ctx_requested"])
    target_f = int(row["target_F"])
    hot_mib = int(row["WARP_Q4_HOT_MIB"])
    reserve_mib = int(row["WARP_Q4_HOT_RESERVE_MIB"])
    budget = int(row["output_budget"])
    ordered = row["ordered_inputs"].split("|")

    is_ord = arm in ("ordinary", "ord", "warp_ord")
    elastic = not (exp == "A" and arm == "off")
    spec = not is_ord
    mtp_k = 0 if is_ord else 4
    warm = 0 if (is_ord or exp == "C") else 256
    vgraph = spec and (exp != "C")
    recovery_mode = arm if exp == "C" else "none"

    reqs = []
    for idx, name in enumerate(ordered, 1):
        meta = inputs[name]
        reqs.append(
            {
                "request_id": f"p{int(row['process']):02d}_r{idx}_{name}",
                "ordinal": idx,
                "input_name": name,
                "body_path": str(meta["resolved_path"]),
                "body_sha256": meta["sha256"],
                "budget": budget,
            }
        )

    plan_path = proc_dir / "row.json"
    log_path = proc_dir / "events.jsonl"
    plan_obj = {
        "schema_version": SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "process_id": row["process"],
        "experiment": exp,
        "block_id": row["block"],
        "arm": arm,
        "cohort": row["cohort"],
        "period": int(row["period"]),
        "ctx_requested": ctx,
        "reserve_mib": reserve_mib,
        "hot_ceiling_mib": hot_mib,
        "fixed_target": target_f,
        "elastic_expected": elastic,
        "spec_expected": spec,
        "mtp_expected": mtp_k,
        "warm_expected": warm,
        "vgraph_expected": vgraph,
        "recovery_mode": recovery_mode,
        "audit_state_digest": audit_state_digest,
        "output_dir": str(proc_dir),
        "requests": reqs,
    }

    first_body_path = str(inputs[ordered[0]]["resolved_path"])
    argv = [
        str(WARP_QWEN4),
        "--model",
        str(QWEN_SHARD1),
        "--qwen4",
        str(QWEN_SHARD2),
        "--ctx",
        str(ctx),
        "--gpu-layers",
        "0",
        "--threads",
        "8",
        "--batch",
        "512",
        "-n",
        str(budget),
        "--repeat",
        "1",
        "--file",
        first_body_path,
    ]

    env = clean_base_env()
    env.update(
        {
            "WARP_STUDY_PLAN": str(plan_path),
            "WARP_STUDY_LOG": str(log_path),
            "WARP_Q4_HOT_MIB": str(hot_mib),
            "WARP_Q4_HOT_RESERVE_MIB": str(reserve_mib),
            "WARP_Q4_GPU_PCT": "73",
            "WARP_Q4_ADAPTIVE": "1",
            "WARP_Q4_HOT_STATS": "1",
            "WARP_Q4_MEM_LOG": "1",
            "WARP_Q4_COLD_RESET": "1",
            "WARP_Q4_VERIFY_FILL": "128",
            "WARP_Q4_ELASTIC": "1" if elastic else "0",
            "WARP_Q4_SPEC": "1" if spec else "0",
            "WARP_Q4_MTP": str(mtp_k),
            "WARP_Q4_MTP_WARM": str(warm),
            "WARP_Q4_MTP_THRESH": "0.78",
        }
    )
    if exp == "C":
        env["WARP_Q4_NO_VGRAPH"] = "1"
        env["WARP_Q4_REWIND_TIMES"] = "1"
        env["WARP_STUDY_RECOVERY"] = arm

    return argv, env, plan_obj


def build_llama_spec(row: dict[str, str]) -> tuple[list[str], int]:
    arm = row["arm"]
    exe = LLAMA_CUDA / "llama-server.exe"
    ctx = int(row["ctx_requested"])
    if arm == "llama_std":
        port = 8191
        argv = [
            str(exe),
            "-m",
            str(QWEN_SHARD1),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-np",
            "1",
            "-c",
            str(ctx),
            "-b",
            "2048",
            "-ub",
            "512",
            "-t",
            "8",
            "-fa",
            "on",
            "--load-mode",
            "none",
            "--no-warmup",
            "-ncmoe",
            "37",
        ]
        return argv, port
    if arm == "llama_mtp":
        port = 8192
        argv = [
            str(exe),
            "-m",
            str(QWEN_SHARD1),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-np",
            "1",
            "-c",
            str(ctx),
            "-b",
            "2048",
            "-ub",
            "512",
            "-t",
            "8",
            "-fa",
            "on",
            "--load-mode",
            "none",
            "--no-warmup",
            "-ngl",
            "99",
            "--spec-type",
            "draft-mtp",
            "-ot",
            MTP_OT_REGEX,
        ]
        return argv, port
    raise ValueError(f"unsupported llama arm: {arm}")


def row_timeout_s(row: dict[str, str]) -> int:
    exp = row["exp"]
    if exp == "D":
        return 600 + 2400
    ordered = row["ordered_inputs"].split("|")
    total = 600  # ready/load limit
    for name in ordered:
        total += 1800 if name in ("juniper1917", "needle50k") else 300
    return total


def git_info() -> tuple[str, str]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        diff = subprocess.check_output(
            ["git", "diff", "HEAD", "--", "moe/src/qwen4", "paper/jsa_stage2"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        return commit, hashlib.sha256(diff).hexdigest()
    except Exception:
        return "unknown", hashlib.sha256(b"").hexdigest()


def write_manifest_record(
    run_dir: Path,
    run_id: str,
    provenance: dict[str, Any],
    skip_shard_hash: bool = False,
) -> None:
    commit, diff_sha = git_info()
    freq = qpc_freq()
    s1_sha = None if skip_shard_hash or not QWEN_SHARD1.is_file() else sha256_file(QWEN_SHARD1)
    s2_sha = None if skip_shard_hash or not QWEN_SHARD2.is_file() else sha256_file(QWEN_SHARD2)
    reasons: dict[str, str] = {
        "request_id": "campaign_manifest_record",
        "tokenizer_sha256": "embedded_inside_shard1_gguf",
        "quant_tensor_layout_sha256": "embedded_inside_shard1_gguf",
        "registration_uri": "pending_stage2_preregistration_doi",
    }
    if s1_sha is None:
        reasons["shard1_sha256"] = "skipped_in_dry_run_or_missing"
    if s2_sha is None:
        reasons["shard2_sha256"] = "skipped_in_dry_run_or_missing"
    analyze_py = STAGE2_ROOT / "analyze_stage2.py"
    frame_sample = format_qwen4_off("{USER_BODY}")
    rec = {
        "record": "manifest",
        "study_id": STUDY_ID,
        "run_id": run_id,
        "attempt_id": "campaign",
        "process_id": "0",
        "request_id": None,
        "phase": "campaign_init",
        "missing_reasons_json": json.dumps(reasons, sort_keys=True),
        "event_seq": 1,
        "qpc": qpc_now(),
        "qpc_frequency_hz": freq,
        "schema_version": SCHEMA_VERSION,
        "contract_sha256": sha256_file(CONTRACT_MD),
        "schedule_sha256": sha256_file(SCHEDULE_CSV),
        "input_manifest_sha256": sha256_file(INPUTS_JSON),
        "analysis_sha256": sha256_file(analyze_py) if analyze_py.is_file() else hashlib.sha256(b"").hexdigest(),
        "source_commit": commit,
        "diff_sha256": diff_sha,
        "compiler_flags": "cargo +stable-x86_64-pc-windows-gnu build --release --offline --features qwen4",
        "compiler_versions": "rustc-stable-gnu + nvrtc-12.6.85 + clang-22.1.8(llama.cpp b13171)",
        "exe_sha256": sha256_file(WARP_QWEN4) if WARP_QWEN4.is_file() else "missing",
        "loaded_modules_sha256_json": json.dumps(provenance["loaded_modules_sha256"], sort_keys=True),
        "shard1_sha256": s1_sha,
        "shard2_sha256": s2_sha,
        "tokenizer_sha256": None,
        "chat_frame_sha256": hashlib.sha256(frame_sample.encode("utf8")).hexdigest(),
        "quant_tensor_layout_sha256": None,
        "hardware_json": json.dumps(provenance["hardware"], sort_keys=True),
        "os_driver_cuda_json": json.dumps(provenance["os_driver_cuda"], sort_keys=True),
        "affinity_json": json.dumps({"cpu_threads": 8, "priority": "NORMAL_PRIORITY_CLASS"}),
        "power_plan": provenance["power_plan"],
        "sensor_capabilities_json": json.dumps({"os_200ms": True, "gpu_1hz_nvidia_smi": True, "etw": False}),
        "registration_uri": None,
    }
    (run_dir / "manifest.jsonl").write_text(json.dumps(rec, separators=(",", ":")) + "\n", encoding="utf8")


def _emit_process_summary(
    out_path: Path,
    common: dict[str, Any],
    row: dict[str, str],
    provenance: dict[str, Any],
    argv: list[str],
    env_subset: dict[str, str],
    pid: int,
    start_utc: str,
    wall_ns: int,
    exit_qpc: int,
    idle_ok: bool,
    status: str,
    failure_code: str | None,
    exit_code: int | None,
    stdout_path: Path,
    stderr_path: Path,
    extra: dict[str, Any] | None = None,
) -> None:
    extra = extra or {}
    freq = qpc_freq()
    reasons: dict[str, str] = {"request_id": "process_completion_summary"}
    fields: dict[str, Any] = {
        "experiment": row["exp"],
        "block_id": row["block"],
        "arm": row["arm"],
        "cohort": row["cohort"],
        "host_boot_id": provenance["host_boot_id"],
        "argv_json": json.dumps(argv),
        "env_json": json.dumps(env_subset, sort_keys=True),
        "resolved_config_json": extra.get("resolved_config_json", "{}"),
        "gpu_uuid": provenance.get("gpu_uuid"),
        "backend_version": extra.get("backend_version", "warp-qwen4-jsa-s2-v1"),
        "start_utc": start_utc,
        "paths_json": json.dumps(
            {"stdout": str(stdout_path), "stderr": str(stderr_path)}, sort_keys=True
        ),
        "init_warnings_json": json.dumps(extra.get("init_warnings", [])),
        "pid": pid,
        "parent_pid": os.getpid(),
        "period": int(row["period"]),
        "ctx_requested": int(row["ctx_requested"]),
        "ctx_actual": extra.get("ctx_actual"),
        "slots": 1,
        "n_batch": extra.get("n_batch", 512),
        "n_ubatch": extra.get("n_ubatch"),
        "cpu_threads": 8,
        "reserve_mib": int(row["WARP_Q4_HOT_RESERVE_MIB"]) if row["WARP_Q4_HOT_RESERVE_MIB"] else None,
        "hot_ceiling_mib": int(row["WARP_Q4_HOT_MIB"]) if row["WARP_Q4_HOT_MIB"] else None,
        "fixed_target": int(row["target_F"]) if row["target_F"] else None,
        "fixed_actual": extra.get("fixed_actual"),
        "gpu_layers": extra.get("gpu_layers"),
        "expert_cpu_layers": extra.get("expert_cpu_layers"),
        "load_ns": extra.get("load_ns"),
        "health_ready_ns": extra.get("health_ready_ns"),
        "process_wall_ns": wall_ns,
        "process_exit_qpc": exit_qpc,
        "flash_requested": extra.get("flash_requested"),
        "flash_effective": extra.get("flash_effective"),
        "elastic_enabled": extra.get("elastic_enabled"),
        "adaptive_enabled": extra.get("adaptive_enabled"),
        "spec_enabled": extra.get("spec_enabled"),
        "mtp_loaded": extra.get("mtp_loaded"),
        "copy_enabled": extra.get("copy_enabled"),
        "vgraph_enabled": extra.get("vgraph_enabled"),
        "idle_ok": idle_ok,
        "status": status,
        "failure_code": failure_code,
        "exit_code": str(exit_code) if exit_code is not None else None,
        "stderr_sha256": sha256_file(stderr_path) if stderr_path.is_file() else None,
        "stdout_sha256": sha256_file(stdout_path) if stdout_path.is_file() else None,
    }
    for k, v in fields.items():
        if v is None:
            reasons[k] = extra.get("missing_reasons", {}).get(k, "not_applicable_or_in_engine_events")
    rec = {
        "record": "process",
        "study_id": common["study_id"],
        "run_id": common["run_id"],
        "attempt_id": common["attempt_id"],
        "process_id": common["process_id"],
        "request_id": None,
        "phase": "process_exit",
        "missing_reasons_json": json.dumps(reasons, sort_keys=True),
        "event_seq": 1,
        "qpc": qpc_now(),
        "qpc_frequency_hz": freq,
        **fields,
    }
    out_path.write_text(json.dumps(rec, separators=(",", ":")) + "\n", encoding="utf8")


def execute_warp_row(
    row: dict[str, str],
    inputs: dict[str, dict[str, Any]],
    run_id: str,
    attempt_id: str,
    proc_dir: Path,
    provenance: dict[str, Any],
    idle_ok: bool,
    audit_state_digest: bool = False,
) -> tuple[bool, list[str]]:
    proc_dir.mkdir(parents=True, exist_ok=False)
    argv, env, plan_obj = build_warp_spec(
        row, inputs, run_id, attempt_id, proc_dir, audit_state_digest=audit_state_digest
    )
    (proc_dir / "row.json").write_text(json.dumps(plan_obj, indent=2), encoding="utf8")
    common = {
        "study_id": STUDY_ID,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "process_id": row["process"],
    }
    stdout_path = proc_dir / "stdout.txt"
    stderr_path = proc_dir / "stderr.txt"
    freq = qpc_freq()
    start_utc = utc_now_iso()
    t0_qpc = qpc_now()
    timeout_s = row_timeout_s(row)
    status = "ok"
    failure_code = None
    exit_code: int | None = None

    with stdout_path.open("wb") as fout, stderr_path.open("wb") as ferr:
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fout,
            stderr=ferr,
            cwd=str(REPO_ROOT),
        )
        os_sampler = ProcessOsSampler(proc_dir / "os_samples.jsonl", common, proc.pid)
        gpu_sampler = PersistentGpuSampler(proc_dir / "gpu_samples.jsonl", common, proc.pid)
        os_sampler.start()
        gpu_sampler.start()
        try:
            exit_code = proc.wait(timeout=timeout_s)
            if exit_code != 0:
                status = "failed"
                failure_code = f"nonzero_exit_{exit_code}"
        except subprocess.TimeoutExpired:
            status = "timeout"
            failure_code = "process_timeout"
            proc.terminate()
            try:
                exit_code = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                exit_code = proc.wait(timeout=30)
        finally:
            os_sampler.stop()
            gpu_sampler.stop()

    exit_qpc = qpc_now()
    wall_ns = qpc_delta_ns(t0_qpc, exit_qpc, freq)
    warp_env_only = {k: v for k, v in env.items() if k.startswith("WARP_")}
    _emit_process_summary(
        proc_dir / "process_meta.jsonl",
        common,
        row,
        provenance,
        argv,
        warp_env_only,
        proc.pid,
        start_utc,
        wall_ns,
        exit_qpc,
        idle_ok,
        status,
        failure_code,
        exit_code,
        stdout_path,
        stderr_path,
    )
    errs = validate_process_dir(proc_dir, row)
    return (status == "ok" and not errs), errs


def execute_llama_row(
    row: dict[str, str],
    inputs: dict[str, dict[str, Any]],
    run_id: str,
    attempt_id: str,
    proc_dir: Path,
    provenance: dict[str, Any],
    idle_ok: bool,
) -> tuple[bool, list[str]]:
    proc_dir.mkdir(parents=True, exist_ok=False)
    argv, port = build_llama_spec(row)
    env = clean_base_env()
    common = {
        "study_id": STUDY_ID,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "process_id": row["process"],
    }
    input_name = row["ordered_inputs"].split("|")[0]
    budget = int(row["output_budget"])
    meta = inputs[input_name]
    body_text = meta["resolved_path"].read_text(encoding="utf8")
    framed = format_qwen4_off(body_text)
    frame_sha = hashlib.sha256(framed.encode("utf8")).hexdigest()

    stdout_path = proc_dir / "stdout.txt"
    stderr_path = proc_dir / "stderr.txt"
    freq = qpc_freq()
    start_utc = utc_now_iso()
    t0_qpc = qpc_now()
    status = "ok"
    failure_code = None
    exit_code: int | None = None
    health_ready_ns: int | None = None
    events: list[dict[str, Any]] = []
    ev_seq = 0

    with stdout_path.open("wb") as fout, stderr_path.open("wb") as ferr:
        proc = subprocess.Popen(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fout,
            stderr=ferr,
            cwd=str(REPO_ROOT),
        )
        os_sampler = ProcessOsSampler(proc_dir / "os_samples.jsonl", common, proc.pid)
        gpu_sampler = PersistentGpuSampler(proc_dir / "gpu_samples.jsonl", common, proc.pid)
        os_sampler.start()
        gpu_sampler.start()
        try:
            # 1. Wait for /health == 200 (600 s ready limit)
            t_dead = time.monotonic() + 600.0
            ready = False
            while time.monotonic() < t_dead:
                if proc.poll() is not None:
                    status = "failed"
                    failure_code = f"server_exited_before_ready_{proc.returncode}"
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)
            if not ready and status == "ok":
                status = "timeout"
                failure_code = "health_ready_timeout_600s"

            ready_qpc = qpc_now()
            if ready:
                health_ready_ns = qpc_delta_ns(t0_qpc, ready_qpc, freq)

                # 2. Cross-check /tokenize (observational; never substitutes for /completion actuals)
                tok_ids_crosscheck: list[int] | None = None
                try:
                    treq = urllib.request.Request(
                        f"http://127.0.0.1:{port}/tokenize",
                        data=json.dumps(
                            {"content": framed, "add_special": True, "parse_special": True}
                        ).encode("utf8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(treq, timeout=120) as tr:
                        tok_resp = json.loads(tr.read().decode("utf8"))
                        (proc_dir / "http_tokenize_resp.json").write_text(
                            json.dumps(tok_resp), encoding="utf8"
                        )
                        if isinstance(tok_resp.get("tokens"), list):
                            tok_ids_crosscheck = [int(x) for x in tok_resp["tokens"]]
                except Exception as exc:
                    (proc_dir / "http_tokenize_err.txt").write_text(str(exc), encoding="utf8")

                # 3. POST /completion with exact contract parameters
                payload = {
                    "prompt": framed,
                    "n_predict": budget,
                    "temperature": 0.0,
                    "top_k": 1,
                    "seed": 42,
                    "cache_prompt": False,
                    "stream": False,
                    "return_tokens": True,
                }
                (proc_dir / "http_req.json").write_text(json.dumps(payload), encoding="utf8")
                req_obj = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=json.dumps(payload).encode("utf8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                client_send_qpc = qpc_now()
                ready_to_send_ns = qpc_delta_ns(ready_qpc, client_send_qpc, freq)
                with urllib.request.urlopen(req_obj, timeout=2400) as resp:
                    raw_body = resp.read()
                client_end_qpc = qpc_now()
                (proc_dir / "http_resp.json").write_bytes(raw_body)
                data = json.loads(raw_body.decode("utf8"))

                timings = data.get("timings") or {}
                prompt_n = timings.get("prompt_n")
                prompt_ms = timings.get("prompt_ms")
                pred_n = timings.get("predicted_n")
                pred_ms = timings.get("predicted_ms")
                cache_n = timings.get("cache_n", 0)
                tokens_eval = data.get("tokens_evaluated")
                out_tokens = data.get("tokens")
                out_text = data.get("content", "")
                truncated = bool(data.get("truncated", False))
                stopped_eos = bool(data.get("stopped_eos", False))
                stop_type = str(data.get("stop_type") or ("eos" if stopped_eos else "limit"))

                input_ids_path = proc_dir / f"req01_{input_name}_input_ids.bin"
                output_ids_path = proc_dir / f"req01_{input_name}_output_ids.bin"
                output_text_path = proc_dir / f"req01_{input_name}_output.txt"
                output_text_path.write_text(out_text, encoding="utf8")

                in_sha = None
                in_path_str = None
                if tok_ids_crosscheck is not None:
                    write_u32_le(input_ids_path, tok_ids_crosscheck)
                    in_sha = sha256_u32_le(tok_ids_crosscheck)
                    in_path_str = str(input_ids_path)

                out_sha = None
                out_path_str = None
                emitted_n = None
                if isinstance(out_tokens, list):
                    out_ids = [int(x) for x in out_tokens]
                    write_u32_le(output_ids_path, out_ids)
                    out_sha = sha256_u32_le(out_ids)
                    out_path_str = str(output_ids_path)
                    emitted_n = len(out_ids)
                elif isinstance(pred_n, int):
                    emitted_n = pred_n

                pp_ns = int(round(float(prompt_ms) * 1e6)) if prompt_ms is not None else None
                tg_ns = int(round(float(pred_ms) * 1e6)) if pred_ms is not None else None
                internal_ns = (pp_ns + tg_ns) if (pp_ns is not None and tg_ns is not None) else None
                client_wall_ns = qpc_delta_ns(client_send_qpc, client_end_qpc, freq)
                launch_to_resp_ns = qpc_delta_ns(t0_qpc, client_end_qpc, freq)
                transitions_n = (emitted_n - 1) if (emitted_n is not None and emitted_n > 0) else 0
                pp_tok_s = (
                    (float(prompt_n) / (pp_ns / 1e9))
                    if (prompt_n and pp_ns and pp_ns > 0)
                    else None
                )
                tg_trans_s = (
                    (float(transitions_n) / (tg_ns / 1e9))
                    if (transitions_n > 0 and tg_ns and tg_ns > 0)
                    else None
                )
                first_line = (out_text.splitlines()[0] if out_text.splitlines() else "").strip()
                retrieval = (
                    "exact" if first_line.lower() == "amber falcon" else "miss"
                ) if input_name in ("needle50k", "juniper1917") else None

                # Emit startup_ack process record + request record into events.jsonl
                ev_seq += 1
                events.append(
                    {
                        "record": "request",
                        "study_id": STUDY_ID,
                        "run_id": run_id,
                        "attempt_id": attempt_id,
                        "process_id": row["process"],
                        "request_id": f"p{int(row['process']):02d}_r1_{input_name}",
                        "phase": "request_complete",
                        "missing_reasons_json": json.dumps(
                            {
                                k: "llama_cpp_http_non_streaming_unavailable"
                                for k in (
                                    "cache_reset_digest",
                                    "tokenized_qpc",
                                    "pp_start_qpc",
                                    "first_ready_qpc",
                                    "tg_start_qpc",
                                    "last_ready_qpc",
                                    "tg_end_qpc",
                                    "client_first_byte_qpc",
                                    "client_first_token_qpc",
                                    "ttft_ns",
                                    "graph_captures",
                                    "graph_capture_ns",
                                    "high_water_rows",
                                    "effective_f",
                                    "actual_warm_rows",
                                    "warm_ns",
                                    "warm_requested",
                                    "warm_calls",
                                    "mtp_proposed",
                                    "mtp_accepted",
                                    "copy_proposed",
                                    "copy_accepted",
                                    "copy_attempts",
                                    "mtp_attempts",
                                    "rejections",
                                    "draft_ns",
                                    "verify_ns",
                                    "rewind_ns",
                                    *([] if in_path_str else ["input_ids_path", "input_ids_sha256"]),
                                    *([] if out_path_str else ["output_ids_path", "output_ids_sha256"]),
                                    *([] if retrieval is not None else ["retrieval_score"]),
                                )
                            },
                            sort_keys=True,
                        ),
                        "event_seq": ev_seq,
                        "qpc": client_end_qpc,
                        "qpc_frequency_hz": freq,
                        "input_name": input_name,
                        "body_sha256": meta["sha256"],
                        "frame_sha256": frame_sha,
                        "input_ids_path": in_path_str,
                        "input_ids_sha256": in_sha,
                        "output_ids_path": out_path_str,
                        "output_ids_sha256": out_sha,
                        "output_text_path": str(output_text_path),
                        "stop_reason": stop_type,
                        "raw_timings_json": json.dumps(timings, sort_keys=True),
                        "cache_reset_digest": None,
                        "first_line": first_line,
                        "retrieval_score": retrieval,
                        "ordinal": 1,
                        "budget": budget,
                        "prompt_ids_n": len(tok_ids_crosscheck) if tok_ids_crosscheck is not None else tokens_eval,
                        "prompt_evaluated_n": prompt_n if prompt_n is not None else tokens_eval,
                        "cached_n": int(cache_n or 0),
                        "emitted_n": emitted_n,
                        "transitions_n": transitions_n,
                        "slot_id": int(data.get("id_slot", 0) or 0),
                        "start_qpc": client_send_qpc,
                        "tokenized_qpc": None,
                        "pp_start_qpc": None,
                        "first_ready_qpc": None,
                        "tg_start_qpc": None,
                        "last_ready_qpc": None,
                        "tg_end_qpc": None,
                        "response_complete_qpc": client_end_qpc,
                        "client_send_qpc": client_send_qpc,
                        "client_first_byte_qpc": None,
                        "client_end_qpc": client_end_qpc,
                        "client_first_token_qpc": None,
                        "ready_to_send_ns": ready_to_send_ns,
                        "pp_ns": pp_ns,
                        "tg_ns": tg_ns,
                        "internal_ns": internal_ns,
                        "ttft_ns": None,
                        "client_wall_ns": client_wall_ns,
                        "launch_to_response_ns": launch_to_resp_ns,
                        "graph_captures": None,
                        "graph_capture_ns": None,
                        "high_water_rows": None,
                        "effective_f": None,
                        "actual_warm_rows": None,
                        "warm_ns": None,
                        "warm_requested": None,
                        "warm_calls": None,
                        "mtp_proposed": None,
                        "mtp_accepted": None,
                        "copy_proposed": None,
                        "copy_accepted": None,
                        "copy_attempts": None,
                        "mtp_attempts": None,
                        "rejections": None,
                        "draft_ns": None,
                        "verify_ns": None,
                        "rewind_ns": None,
                        "truncated": truncated,
                        "eos": stopped_eos,
                        "empty_cache": int(cache_n or 0) == 0,
                        "prefix_reuse": int(cache_n or 0) > 0,
                        "output_valid": bool(emitted_n and emitted_n > 0),
                        "telemetry_valid": bool(out_path_str and pp_ns is not None and tg_ns is not None),
                        "pp_tok_s": pp_tok_s,
                        "tg_transition_s": tg_trans_s,
                    }
                )
        except Exception as exc:
            status = "failed"
            failure_code = f"http_error_{type(exc).__name__}"
            (proc_dir / "http_error.txt").write_text(str(exc), encoding="utf8")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    exit_code = proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    exit_code = proc.wait(timeout=30)
            else:
                exit_code = proc.returncode
            os_sampler.stop()
            gpu_sampler.stop()

    exit_qpc = qpc_now()
    wall_ns = qpc_delta_ns(t0_qpc, exit_qpc, freq)
    stderr_text = stderr_path.read_text(encoding="utf8", errors="replace") if stderr_path.is_file() else ""
    fa_disabled = "flash attention over k/v rows not supported" in stderr_text.lower()
    mtp_fallback = (
        row["arm"] == "llama_mtp"
        and (
            "speculative decoding not supported" in stderr_text.lower()
            or "failed to initialize speculative" in stderr_text.lower()
            or ("draft-mtp" in " ".join(argv) and "speculative" not in stderr_text.lower() and "draft" not in stderr_text.lower())
        )
    )
    if mtp_fallback and status == "ok":
        status = "failed"
        failure_code = "llama_mtp_fallback_detected"
    m_ctx = re.search(r"n_ctx(?:_slot)?\s*=\s*(\d+)", stderr_text)
    ctx_actual = int(m_ctx.group(1)) if m_ctx else None

    startup_ack = {
        "record": "process",
        "study_id": STUDY_ID,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "process_id": row["process"],
        "request_id": None,
        "phase": "startup_ack",
        "missing_reasons_json": json.dumps(
            {
                k: "not_applicable_to_llama_cpp"
                for k in (
                    "request_id",
                    "reserve_mib",
                    "hot_ceiling_mib",
                    "fixed_target",
                    "fixed_actual",
                    "elastic_enabled",
                    "adaptive_enabled",
                    "copy_enabled",
                    "vgraph_enabled",
                    "load_ns",
                    *([] if ctx_actual is not None else ["ctx_actual"]),
                    *([] if health_ready_ns is not None else ["health_ready_ns"]),
                    *([] if failure_code is not None else ["failure_code"]),
                )
            },
            sort_keys=True,
        ),
        "event_seq": 1,
        "qpc": t0_qpc,
        "qpc_frequency_hz": freq,
        "experiment": row["exp"],
        "block_id": row["block"],
        "arm": row["arm"],
        "cohort": row["cohort"],
        "host_boot_id": provenance["host_boot_id"],
        "argv_json": json.dumps(argv),
        "env_json": "{}",
        "resolved_config_json": json.dumps(
            {"ctx_actual": ctx_actual, "flash_effective": not fa_disabled, "port": port}
        ),
        "gpu_uuid": provenance.get("gpu_uuid"),
        "backend_version": "llama.cpp-b13171-cuda",
        "start_utc": start_utc,
        "paths_json": json.dumps({"stdout": str(stdout_path), "stderr": str(stderr_path)}),
        "init_warnings_json": json.dumps(["flash_attention_disabled_on_qsa"] if fa_disabled else []),
        "pid": proc.pid,
        "parent_pid": os.getpid(),
        "period": int(row["period"]),
        "ctx_requested": int(row["ctx_requested"]),
        "ctx_actual": ctx_actual,
        "slots": 1,
        "n_batch": 2048,
        "n_ubatch": 512,
        "cpu_threads": 8,
        "reserve_mib": None,
        "hot_ceiling_mib": None,
        "fixed_target": None,
        "fixed_actual": None,
        "gpu_layers": 99 if row["arm"] == "llama_mtp" else 40,
        "expert_cpu_layers": 37,
        "load_ns": None,
        "health_ready_ns": health_ready_ns,
        "process_wall_ns": wall_ns,
        "process_exit_qpc": exit_qpc,
        "flash_requested": True,
        "flash_effective": not fa_disabled,
        "elastic_enabled": None,
        "adaptive_enabled": None,
        "spec_enabled": row["arm"] == "llama_mtp",
        "mtp_loaded": row["arm"] == "llama_mtp",
        "copy_enabled": None,
        "vgraph_enabled": None,
        "idle_ok": idle_ok,
        "status": status,
        "failure_code": failure_code,
        "exit_code": str(exit_code),
        "stderr_sha256": sha256_file(stderr_path),
        "stdout_sha256": sha256_file(stdout_path),
    }
    for idx, ev in enumerate(events, 2):
        ev["event_seq"] = idx
    all_lines = [startup_ack] + events
    (proc_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(x, separators=(",", ":")) for x in all_lines) + "\n",
        encoding="utf8",
    )
    errs = validate_process_dir(proc_dir, row)
    return (status == "ok" and not errs), errs


def run_dry_run(rows: list[dict[str, str]], inputs: dict[str, dict[str, Any]]) -> int:
    """Validate all 92 rows, prompt hashes, binary hashes, and generated plans without touching GPU."""
    provenance = collect_host_provenance(LLAMA_CUDA, WARP_QWEN4)
    assert WARP_QWEN4.is_file(), f"missing {WARP_QWEN4}"
    assert (LLAMA_CUDA / "llama-server.exe").is_file(), f"missing llama-server.exe in {LLAMA_CUDA}"
    assert QWEN_SHARD1.is_file(), f"missing shard1: {QWEN_SHARD1}"
    assert QWEN_SHARD2.is_file(), f"missing shard2: {QWEN_SHARD2}"

    with tempfile.TemporaryDirectory(prefix="jsa_s2_dryrun_") as td:
        root = Path(td)
        write_manifest_record(root, "dry_run", provenance, skip_shard_hash=True)
        warp_count = 0
        llama_count = 0
        total_reqs = 0
        for row in rows:
            pdir = root / f"p{int(row['process']):02d}_{row['exp']}_b{row['block']}_{row['arm']}"
            if row["arm"].startswith("llama_"):
                argv, port = build_llama_spec(row)
                assert port in (8191, 8192) and "-np" in argv
                llama_count += 1
                total_reqs += len(row["ordered_inputs"].split("|"))
            else:
                argv, env, plan_obj = build_warp_spec(row, inputs, "dry_run", "a1", pdir)
                assert env["WARP_Q4_HOT_MIB"] == row["WARP_Q4_HOT_MIB"]
                assert env["WARP_Q4_HOT_RESERVE_MIB"] == row["WARP_Q4_HOT_RESERVE_MIB"]
                assert env["WARP_Q4_GPU_PCT"] == "73"
                assert env["WARP_Q4_ADAPTIVE"] == "1"
                assert env["WARP_Q4_COLD_RESET"] == "1"
                assert "WARP_Q4_COPY" not in env
                assert "WARP_Q4_SLOW_REWIND" not in env
                assert "WARP_Q4_VERIFY" not in env
                if row["exp"] == "A":
                    assert env["WARP_Q4_ELASTIC"] == ("0" if row["arm"] == "off" else "1")
                    assert plan_obj["fixed_target"] == 939
                elif row["exp"] == "C":
                    assert env["WARP_Q4_NO_VGRAPH"] == "1"
                    assert env["WARP_Q4_MTP_WARM"] == "0"
                    assert env["WARP_STUDY_RECOVERY"] == row["arm"]
                    assert plan_obj["vgraph_expected"] is False
                elif row["exp"] == "B":
                    assert plan_obj["fixed_target"] == 1402
                warp_count += 1
                total_reqs += len(plan_obj["requests"])
        print(
            f"DRY-RUN PASS: 92 processes ({warp_count} Warp, {llama_count} llama.cpp), "
            f"{total_reqs} requests, 10/10 frozen inputs verified, binaries & shards located."
        )
        print(f"  warp-qwen4.exe SHA-256: {provenance['loaded_modules_sha256'].get('warp-qwen4.exe')}")
        print(f"  llama-server-impl.dll SHA-256: {provenance['loaded_modules_sha256'].get('llama-server-impl.dll')}")
        print(f"  host power plan: {provenance['power_plan']}")
        print(f"  GPU: {provenance['hardware'].get('gpu_name')} ({provenance['hardware'].get('pcie_current')})")
    return 0


def run_pilot(pilot_id: str, inputs: dict[str, dict[str, Any]], skip_idle: bool) -> int:
    """Gate 0 disposable pilot suite (strictly excluded from the 92 measured launches)."""
    pilot_dir = STAGE2_ROOT / "pilots" / pilot_id
    if pilot_dir.exists():
        raise RuntimeError(f"pilot directory already exists: {pilot_dir}")
    pilot_dir.mkdir(parents=True)
    provenance = collect_host_provenance(LLAMA_CUDA, WARP_QWEN4)
    write_manifest_record(pilot_dir, pilot_id, provenance, skip_shard_hash=True)

    # Create strictly disposable prompts (never touch validation prompts!)
    stim_dir = pilot_dir / "disposable_stimuli"
    stim_dir.mkdir()
    short_p = stim_dir / "pilot_short.txt"
    short_p.write_text(
        "Write a concise 5-line Python function to compute Fibonacci numbers iteratively and explain its complexity.\n",
        encoding="utf8",
        newline="\n",
    )
    med_p = stim_dir / "pilot_med.txt"
    med_p.write_text(
        "Explain what the following Python code does and suggest one optimization.\n\n"
        + (
            "def calc(xs):\n"
            "    out = []\n"
            "    for i, x in enumerate(xs):\n"
            "        out.append((x * i + 7) % 97)\n"
            "    return sum(out)\n\n"
        )
        * 12,
        encoding="utf8",
        newline="\n",
    )
    # Synthetic ~38K-token disposable long dummy to verify mid-prefill elastic retirement
    long_lines = ["Synthetic Gate-0 telemetry stress archive. Recovery tag: cobalt owl.\n"]
    for i in range(1800):
        long_lines.append(
            f"Record {i:04d}: node-{(i*7)%19:02d} verified checksum {(i*2654435761) & 0xffff:04x} status nominal.\n"
        )
    long_lines.append("\nRepeat the recovery tag on line one, then write a 3-line Python helper.\n")
    long_p = stim_dir / "pilot_long.txt"
    long_p.write_text("".join(long_lines), encoding="utf8", newline="\n")

    pilot_inputs = dict(inputs)
    for k, p in [("pilot_short", short_p), ("pilot_med", med_p), ("pilot_long", long_p)]:
        pilot_inputs[k] = {
            "resolved_path": p,
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    print(f"=== Gate 0 Pilot ({pilot_id}) starting ===")
    # 1. Experiment C untimed state-digest twin on disposable short prompt
    c_twin_trace = {
        "process": "901", "exp": "C", "block": "0", "period": "1", "arm": "trace",
        "ctx_requested": "80000", "target_F": "1402", "WARP_Q4_HOT_MIB": "2542",
        "WARP_Q4_HOT_RESERVE_MIB": "256", "output_budget": "32",
        "ordered_inputs": "pilot_short|pilot_short", "cohort": "pilot",
    }
    c_twin_replay = dict(c_twin_trace, process="902", period="2", arm="replay")
    ok_t, errs_t = execute_warp_row(
        c_twin_trace, pilot_inputs, pilot_id, "pilot_c_twin", pilot_dir / "p901_c_trace", provenance, True, audit_state_digest=True
    )
    ok_r, errs_r = execute_warp_row(
        c_twin_replay, pilot_inputs, pilot_id, "pilot_c_twin", pilot_dir / "p902_c_replay", provenance, True, audit_state_digest=True
    )
    pair_errs = validate_exp_c_pair(pilot_dir / "p901_c_trace", pilot_dir / "p902_c_replay")
    print(f"  [1/3] Exp C state-digest twin: trace_ok={ok_t} replay_ok={ok_r} pair_errs={len(pair_errs)}")
    for e in errs_t + errs_r + pair_errs:
        print("    ERR:", e)

    # 2. Experiment A elastic ON vs OFF on disposable long dummy + juniper1917 token check
    a_off = {
        "process": "903", "exp": "A", "block": "0", "period": "1", "arm": "off",
        "ctx_requested": "120000", "target_F": "939", "WARP_Q4_HOT_MIB": "1702",
        "WARP_Q4_HOT_RESERVE_MIB": "256", "output_budget": "16",
        "ordered_inputs": "pilot_long", "cohort": "pilot",
    }
    a_on = dict(a_off, process="904", period="2", arm="on")
    ok_off, errs_off = execute_warp_row(
        a_off, pilot_inputs, pilot_id, "pilot_a", pilot_dir / "p903_a_off", provenance, True
    )
    ok_on, errs_on = execute_warp_row(
        a_on, pilot_inputs, pilot_id, "pilot_a", pilot_dir / "p904_a_on", provenance, True
    )
    print(f"  [2/3] Exp A disposable long dummy: off_ok={ok_off} on_ok={ok_on}")
    for e in errs_off + errs_on:
        print("    ERR:", e)

    # 3. llama-server return_tokens & /completion check on disposable short prompt
    d_llama = {
        "process": "905", "exp": "D", "block": "0", "period": "1", "arm": "llama_std",
        "ctx_requested": "80000", "target_F": "", "WARP_Q4_HOT_MIB": "",
        "WARP_Q4_HOT_RESERVE_MIB": "", "output_budget": "16",
        "ordered_inputs": "pilot_short", "cohort": "pilot",
    }
    ok_ll, errs_ll = execute_llama_row(
        d_llama, pilot_inputs, pilot_id, "pilot_d", pilot_dir / "p905_llama_std", provenance, True
    )
    print(f"  [3/4] llama-server return_tokens pilot: ok={ok_ll} errs={len(errs_ll)}")
    for e in errs_ll:
        print("    ERR:", e)

    # 4. Telemetry overhead check: 5 paired smoke runs (minimal stock CLI vs full study telemetry)
    # Uses 553-token disposable `pilot_med` x 2 requests per process (64 gen IDs) so both
    # cold-graph (Req 1) and steady-state (Req 2) overhead are cleanly separated from 1-second
    # P-state wakeup noise. Require exact greedy parity and |median paired delta| <= 3%.
    overhead_pairs: list[dict[str, Any]] = []
    overhead_ok = True
    for rep in range(1, 6):
        study_first = (rep % 2 == 1)
        order = ["study", "minimal"] if study_first else ["minimal", "study"]
        res_pair: dict[str, dict[str, Any]] = {}
        for mode in order:
            pnum = 910 + rep * 2 + (0 if mode == "study" else 1)
            row_ov = {
                "process": str(pnum), "exp": "B", "block": str(rep), "period": "1" if mode == order[0] else "2",
                "arm": "spec", "ctx_requested": "80000", "target_F": "1402",
                "WARP_Q4_HOT_MIB": "2542", "WARP_Q4_HOT_RESERVE_MIB": "256",
                "output_budget": "64", "ordered_inputs": "pilot_med|pilot_med", "cohort": "pilot",
            }
            if mode == "study":
                pdir = pilot_dir / f"p{pnum}_ov_study_r{rep}"
                ok_s, errs_s = execute_warp_row(
                    row_ov, pilot_inputs, pilot_id, f"ov_{rep}", pdir, provenance, True
                )
                recs = [json.loads(l) for l in (pdir / "events.jsonl").read_text(encoding="utf8").splitlines() if l.strip()]
                req_rs = sorted([r for r in recs if r["record"] == "request"], key=lambda x: x["ordinal"])
                res_pair["study"] = {
                    "ok": ok_s and not errs_s and len(req_rs) == 2,
                    "req1_s": req_rs[0]["internal_ns"] / 1e9,
                    "req2_s": req_rs[1]["internal_ns"] / 1e9,
                    "internal_s": sum(r["internal_ns"] for r in req_rs) / 1e9,
                    "output_ids_sha256": req_rs[0]["output_ids_sha256"],
                    "req2_output_ids_sha256": req_rs[1]["output_ids_sha256"],
                }
            else:
                argv_m, env_m, _ = build_warp_spec(
                    row_ov, pilot_inputs, pilot_id, f"ov_{rep}", pilot_dir / f"p{pnum}_ov_min_r{rep}"
                )
                env_m.pop("WARP_STUDY_PLAN", None)
                env_m.pop("WARP_STUDY_LOG", None)
                env_m.pop("WARP_Q4_HOT_STATS", None)
                env_m.pop("WARP_Q4_MEM_LOG", None)
                idx_rep = argv_m.index("--repeat")
                argv_m[idx_rep + 1] = "2"
                proc_m = subprocess.run(
                    argv_m, env=env_m, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, cwd=str(REPO_ROOT)
                )
                (pilot_dir / f"p{pnum}_ov_min_r{rep}.stderr.txt").write_text(proc_m.stderr, encoding="utf8")
                m_ts = re.findall(r"prompt\s+\d+\s+in\s+([\d.]+)s.*decode\s+\d+\s+in\s+([\d.]+)s", proc_m.stderr)
                m_ids_all = re.findall(r"ids=\[([0-9,\s]+)\]", proc_m.stderr)
                ids_1 = [int(x.strip()) for x in m_ids_all[0].split(",") if x.strip()] if len(m_ids_all) >= 1 else []
                ids_2 = [int(x.strip()) for x in m_ids_all[1].split(",") if x.strip()] if len(m_ids_all) >= 2 else []
                r1_s = (float(m_ts[0][0]) + float(m_ts[0][1])) if len(m_ts) >= 1 else float("nan")
                r2_s = (float(m_ts[1][0]) + float(m_ts[1][1])) if len(m_ts) >= 2 else float("nan")
                res_pair["minimal"] = {
                    "ok": proc_m.returncode == 0 and len(m_ts) == 2 and bool(ids_1) and bool(ids_2),
                    "req1_s": r1_s,
                    "req2_s": r2_s,
                    "internal_s": r1_s + r2_s,
                    "output_ids_sha256": sha256_u32_le(ids_1) if ids_1 else "",
                    "req2_output_ids_sha256": sha256_u32_le(ids_2) if ids_2 else "",
                }
        parity = (
            res_pair["study"]["output_ids_sha256"] == res_pair["minimal"]["output_ids_sha256"]
            and res_pair["study"]["req2_output_ids_sha256"] == res_pair["minimal"]["req2_output_ids_sha256"]
        )
        pct_total = 100.0 * (res_pair["study"]["internal_s"] / res_pair["minimal"]["internal_s"] - 1.0)
        pct_req2 = 100.0 * (res_pair["study"]["req2_s"] / res_pair["minimal"]["req2_s"] - 1.0)
        if not (res_pair["study"]["ok"] and res_pair["minimal"]["ok"] and parity):
            overhead_ok = False
        overhead_pairs.append(
            {"rep": rep, "parity": parity, "pct_delta": pct_total, "pct_delta_req2": pct_req2, **res_pair}
        )
    med_pct = statistics.median([x["pct_delta"] for x in overhead_pairs])
    med_pct_req2 = statistics.median([x["pct_delta_req2"] for x in overhead_pairs])
    overhead_pass = overhead_ok and abs(med_pct) <= 3.0
    (pilot_dir / "telemetry_overhead.json").write_text(
        json.dumps(
            {
                "median_pct_delta": med_pct,
                "median_pct_delta_req2": med_pct_req2,
                "pass": overhead_pass,
                "pairs": overhead_pairs,
            },
            indent=2,
        ),
        encoding="utf8",
    )
    print(
        f"  [4/4] Telemetry overhead (5 pairs): median_total={med_pct:+.2f}% median_req2={med_pct_req2:+.2f}% pass={overhead_pass}"
    )

    all_ok = ok_t and ok_r and not pair_errs and ok_off and ok_on and ok_ll and overhead_pass
    print(f"=== Gate 0 Pilot {'PASS' if all_ok else 'FAIL'} ({pilot_dir}) ===")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="WarpDrive61 JSA Stage 2 Campaign Orchestrator")
    ap.add_argument("--dry-run", action="store_true", help="Verify all 92 rows without running GPU.")
    ap.add_argument("--pilot", type=str, metavar="PILOT_ID", help="Run Gate 0 disposable pilot suite.")
    ap.add_argument("--run-id", type=str, help="Measured campaign run ID (writes to paper/jsa_stage2/runs/<id>).")
    ap.add_argument("--exp", choices=["A", "B", "C", "D"], help="Optional single-experiment filter.")
    ap.add_argument("--start-process", type=int, default=1, help="First schedule process ordinal (1..92).")
    ap.add_argument("--end-process", type=int, default=92, help="Last schedule process ordinal (1..92).")
    ap.add_argument("--baseline-temp-c", type=float, default=None, help="Recorded idle GPU baseline temperature (C).")
    ap.add_argument("--attempt-id", type=str, default="a1", help="Attempt ID tag (default a1; bump on full experiment restart).")
    ap.add_argument("--skip-idle-gate", action="store_true", help="Bypass 60 s idle gate (pilots/debug ONLY).")
    args = ap.parse_args()

    rows, inputs = load_and_verify_contract()

    if args.dry_run:
        return run_dry_run(rows, inputs)

    if args.pilot:
        return run_pilot(args.pilot, inputs, args.skip_idle_gate)

    if not args.run_id:
        ap.error("specify --dry-run, --pilot <ID>, or --run-id <ID>")

    run_dir = STAGE2_ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = collect_host_provenance(LLAMA_CUDA, WARP_QWEN4)
    if not (run_dir / "manifest.jsonl").exists():
        print("Hashing model shards and writing campaign manifest...")
        write_manifest_record(run_dir, args.run_id, provenance, skip_shard_hash=False)

    baseline_temp = args.baseline_temp_c
    if baseline_temp is None and not args.skip_idle_gate:
        snap = query_gpu_snapshot_once()
        baseline_temp = snap.get("temp_C")
        print(f"Using current idle GPU temp as baseline: {baseline_temp} C")

    selected = [
        r for r in rows
        if (args.exp is None or r["exp"] == args.exp)
        and args.start_process <= int(r["process"]) <= args.end_process
    ]
    print(f"Launching {len(selected)} scheduled processes into {run_dir}...")
    # Prevent Windows idle sleep during multi-hour unattended campaign (restored in finally).
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:
        pass
    failures = 0
    try:
        for row in selected:
            pnum = int(row["process"])
            pdir = run_dir / f"p{pnum:02d}_{row['exp']}_b{row['block']}_{row['arm']}"
            if pdir.exists():
                print(f"[SKIP existing] {pdir.name}")
                continue
            idle_ok = True
            if not args.skip_idle_gate:
                print(f"[p{pnum:02d}] Waiting for 60s GPU idle gate (baseline={baseline_temp} C)...")
                idle_ok, info = wait_for_idle_gpu(baseline_temp)
                print(f"[p{pnum:02d}] Idle gate ok={idle_ok}: {info}")
                if not idle_ok:
                    print(f"STOP: idle gate exceeded 15 min before p{pnum:02d}; pausing block cleanly.")
                    return 2
            print(f"[p{pnum:02d}] Running exp={row['exp']} block={row['block']} period={row['period']} arm={row['arm']}...")
            if row["arm"].startswith("llama_"):
                ok, errs = execute_llama_row(row, inputs, args.run_id, args.attempt_id, pdir, provenance, idle_ok)
            else:
                ok, errs = execute_warp_row(row, inputs, args.run_id, args.attempt_id, pdir, provenance, idle_ok)
            print(f"[p{pnum:02d}] Done ok={ok} errs={len(errs)}")
            if not ok:
                failures += 1
                for e in errs[:10]:
                    print("  ERR:", e)
    finally:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
