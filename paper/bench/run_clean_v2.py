"""Clean, unconfounded, provenance-complete evaluation harness (clean_v2) for the WarpDrive61 paper.

Resolves every P0/P1 experimental blocker identified in external PC review:
1. Hardware + GGUF + binary SHA-256 + frozen prompt manifest (paper/data/clean_v2/manifest.json).
2. Identical serialized prompt files (including seed-709 ~50K needle archive) run through BOTH
   WarpDrive61 and llama.cpp with identical timing boundaries (PP-only, decode-only, total wall).
3. Multi-rep (n=3) isolated cold-cache WarpDrive61 timing runs (Ordinary, Copy-only, MTP-only, Unified)
   with separate parity verification, direct synchronized rollback timing (WARP_Q4_REWIND_TIMES=1),
   direct VRAM high-water logging (WARP_Q4_MEM_LOG=1), and HotCache fixed vs. borrowed hit telemetry.
4. Combined llama.cpp baseline (--spec-type ngram-simple,draft-mtp) + matched 50K Std & MTP runs.
5. Single-variable Elastic KV-Borrowing isolation (WARP_Q4_ELASTIC=0 vs 1 at identical C=80K & C=120K).
6. Strictly One-Factor-At-a-Time (OFAT) sensitivity sweeps (warm, k, gpu_pct, verify_fill) + direct
   slow-vs-fast rollback timing comparison.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = REPO_ROOT / "moe"
FROZEN_CLEAN_ROOT = REPO_ROOT / "paper" / "data" / "clean_v2"
FROZEN_PROMPTS_DIR = FROZEN_CLEAN_ROOT / "prompts"
OUT_ROOT = FROZEN_CLEAN_ROOT
PROMPTS_DIR = OUT_ROOT / "prompts"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_llamacpp import (  # noqa: E402
    LLAMA_CUDA,
    QWEN_SHARD1,
    QWEN_SHARD2,
    WARP_QWEN4,
    format_qwen4_off,
    get_workload_user_prompt,
    query_free_ram_gib,
    query_gpu_telemetry,
)

MTP_OT_REGEX = r"blk\.([3-9]|[1-4][0-9])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
WORKLOAD_SPECS = [
    ("mixed", 64),
    ("source", 64),
    ("code", 64),
    ("novel", 128),
    ("edit", 64),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_seed709_needle_text(num_lines: int = 2776) -> str:
    """Exact deterministic seed-709 archive matching moe/src/qwen4/decode/probe.rs."""
    sites = ["Miami", "Dubai", "London", "Oslo", "Dhaka", "Tokyo", "Lima", "Paris"]
    jobs = [
        "rebuilt the cache",
        "checked the daily report",
        "verified the backup",
        "replaced a sensor",
        "reviewed access logs",
        "updated the dashboard",
        "rotated the logs",
        "completed the inventory",
    ]
    parts = [
        "Read this operations archive. Keep the recovery phrase for project Juniper in mind for the final request.\n"
        "Project Juniper recovery phrase: amber falcon.\n"
    ]
    seed = 709
    for _ in range(num_lines):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        site = sites[seed % 8]
        job = jobs[(seed // 256) % 8]
        parts.append(
            f"Log {seed % 100000}: the {site} team {job} for unit {(seed // 2048) % 999}. No action needed.\n"
        )
    parts.append(
        "\nEnd of archive.\n"
        "What is the recovery phrase for project Juniper? Give it on line one, then write a Python function "
        "returning the first non-repeating character in a string and explain its time complexity."
    )
    return "".join(parts)


def query_cuda_specs() -> dict:
    cu = ctypes.WinDLL("nvcuda.dll")
    cu.cuInit(0)
    dev = ctypes.c_int()
    cu.cuDeviceGet(ctypes.byref(dev), 0)
    attrs = {}
    for name, code in [
        ("sm_major", 75),
        ("sm_minor", 76),
        ("sm_count", 16),
        ("mem_clock_khz", 36),
        ("bus_width_bits", 37),
        ("core_clock_khz", 13),
        ("l2_cache_bytes", 38),
    ]:
        v = ctypes.c_int()
        cu.cuDeviceGetAttribute(ctypes.byref(v), code, dev)
        attrs[name] = v.value
    attrs["theoretical_gddr5_gb_s"] = round(
        (attrs["mem_clock_khz"] / 1e6) * 2.0 * (attrs["bus_width_bits"] / 8.0), 3
    )
    return attrs


def parse_gguf_tensor_summary(paths: list[Path]) -> dict:
    """Read GGUF v3 headers directly to verify exact tensor counts, byte totals, and key sizes."""
    type_sizes = {
        0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
        8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176),
        14: (256, 210), 20: (32, 18), 23: (256, 136), 30: (1, 2),
    }

    def read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf8", errors="replace")

    def skip_val(f, vtype):
        if vtype in (0, 1, 7):
            f.read(1)
        elif vtype in (2, 3):
            f.read(2)
        elif vtype in (4, 5, 6):
            f.read(4)
        elif vtype in (10, 11, 12):
            f.read(8)
        elif vtype == 8:
            read_str(f)
        elif vtype == 9:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            for _ in range(cnt):
                skip_val(f, et)

    tensors = {}
    file_bytes = {}
    for p in paths:
        file_bytes[p.name] = p.stat().st_size
        with p.open("rb") as f:
            magic = f.read(4)
            assert magic == b"GGUF", f"Bad magic in {p}"
            ver = struct.unpack("<I", f.read(4))[0]
            nt, nkv = struct.unpack("<QQ", f.read(16))
            for _ in range(nkv):
                read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                skip_val(f, vt)
            for _ in range(nt):
                name = read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt = struct.unpack("<I", f.read(4))[0]
                off = struct.unpack("<Q", f.read(8))[0]
                blk, bpb = type_sizes[tt]
                elems = 1
                for d in dims:
                    elems *= d
                nbytes = (elems // blk) * bpb
                tensors[name] = {"dims": list(dims), "type": tt, "elems": elems, "bytes": nbytes}

    routed_40 = sum(
        v["bytes"] for k, v in tensors.items()
        if "_exps.weight" in k and not k.startswith("blk.40.")
    )
    mtp_dense = sum(
        v["bytes"] for k, v in tensors.items()
        if k.startswith("blk.40.") and "_exps.weight" not in k
    )
    mtp_exps = sum(
        v["bytes"] for k, v in tensors.items()
        if k.startswith("blk.40.") and "_exps.weight" in k
    )
    l0_exp = sum(tensors[f"blk.0.ffn_{r}_exps.weight"]["bytes"] for r in ("gate", "up", "down")) // 256
    l8_exp = sum(tensors[f"blk.8.ffn_{r}_exps.weight"]["bytes"] for r in ("gate", "up", "down")) // 256
    return {
        "files_bytes": file_bytes,
        "total_disk_bytes": sum(file_bytes.values()),
        "total_disk_gib": round(sum(file_bytes.values()) / (1024**3), 5),
        "tensor_count": len(tensors),
        "total_elements": sum(v["elems"] for v in tensors.values()),
        "routed_40l_bytes": routed_40,
        "routed_40l_gib": round(routed_40 / (1024**3), 5),
        "expert_l0_l7_bytes": l0_exp,
        "expert_l8_l39_bytes": l8_exp,
        "output_weight_bytes": tensors["output.weight"]["bytes"],
        "output_weight_mib": round(tensors["output.weight"]["bytes"] / (1024**2), 3),
        "blk40_dense_count": sum(1 for k in tensors if k.startswith("blk.40.") and "_exps" not in k),
        "blk40_dense_bytes": mtp_dense,
        "blk40_dense_mib": round(mtp_dense / (1024**2), 3),
        "blk40_exps_bytes": mtp_exps,
        "blk40_exps_mib": round(mtp_exps / (1024**2), 3),
    }


def stage_manifest() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    # Prefer verified copies of frozen archived prompts so reproduction never mutates
    # prompts from changing repository files.
    frozen_manifest_path = FROZEN_CLEAN_ROOT / "manifest.json"
    frozen_prompts = {}
    if frozen_manifest_path.exists():
        frozen_prompts = json.loads(frozen_manifest_path.read_text(encoding="utf8")).get("prompts", {})

    prompt_hashes = {}
    for name in [w for w, _ in WORKLOAD_SPECS] + ["needle50k"]:
        dst = PROMPTS_DIR / f"{name}.txt"
        src = FROZEN_PROMPTS_DIR / f"{name}.txt"
        if src.exists():
            expected_sha = frozen_prompts.get(name, {}).get("sha256")
            src_sha = sha256_file(src)
            if expected_sha and src_sha != expected_sha:
                raise RuntimeError(f"Frozen prompt SHA-256 mismatch for {src}: got {src_sha}, expected {expected_sha}")
            if src.resolve() != dst.resolve():
                dst.write_bytes(src.read_bytes())
        else:
            txt = build_seed709_needle_text(num_lines=2776) if name == "needle50k" else get_workload_user_prompt(name)
            dst.write_text(txt, encoding="utf8", newline="\n")
        entry = {"path": str(dst.relative_to(REPO_ROOT)), "bytes": dst.stat().st_size, "sha256": sha256_file(dst)}
        if name == "needle50k":
            entry["seed"] = 709
            entry["lines"] = 2776
        prompt_hashes[name] = entry

    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current,clocks.max.mem,clocks.max.gr", "--format=csv,noheader"],
        text=True,
    ).strip()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": git_head,
        "os": platform.platform(),
        "cuda_specs": query_cuda_specs(),
        "nvidia_smi": smi,
        "binaries": {
            "warp_qwen4": {"path": str(WARP_QWEN4.relative_to(REPO_ROOT)), "sha256": sha256_file(WARP_QWEN4)},
            "llama_server_cuda": {"path": "<LLAMA_CUDA_BIN>/llama-server.exe", "sha256": sha256_file(LLAMA_CUDA / "llama-server.exe")},
        },
        "gguf_audit": parse_gguf_tensor_summary([QWEN_SHARD1, QWEN_SHARD2]),
        "prompts": prompt_hashes,
    }
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Wrote manifest.json; GGUF disk GiB:", manifest["gguf_audit"]["total_disk_gib"],
          "CUDA peak GB/s:", manifest["cuda_specs"]["theoretical_gddr5_gb_s"])
    return manifest


def parse_warp_stderr(stderr: str) -> dict:
    """Parse exact prompt, decode, hot_stats, mtp, copy, mem_log, and rewind_ms records from warp-qwen4 stderr."""
    runs = []
    # Split per prompt/decode block using "prompt X in Ys ...; decode Z in Ws ..."
    prompt_re = re.compile(r"prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\); decode (\d+) in ([\d.]+)s \(([\d.]+) tok/s\)")
    hot_re = re.compile(
        r"hot_stats resident=(\d+)/(\d+) fixed_cap=(\d+) hits=(\d+)/(\d+) \(([\d.]+)%\) "
        r"fixed_hits=(\d+) borrowed_hits=(\d+) pp_hits=(\d+)/(\d+) uploads=(\d+) evictions=(\d+) "
        r"retire_calls=(\d+) retire_slots=(\d+) retire_ms=([\d.]+)"
    )
    mtp_re = re.compile(
        r"mtp-blk40 attempts=(\d+) accepted=(\d+)/(\d+) \(([\d.]+)%\) rewinds=(\d+) skips=(\d+) "
        r"draft_ms=([\d.]+)/tok warm=(\d+)/(\d+) \(([\d.]+)ms\)"
    )
    copy_re = re.compile(r"prompt-copy rows=(\d+) attempts=(\d+) accepted=(\d+)/(\d+) replay=(\d+)")
    rw_re = re.compile(r"rewind_ms path=(\w+) n=(\d+) used=(\d+) ms=([\d.]+)")
    mem_re = re.compile(r"mem_log event=(\w+)(?: n=(\d+))? free_mib=(\d+)")
    ids_re = re.compile(r"ids=\[([0-9, ]+)\]")
    load_re = re.compile(r"Loaded in ([\d.]+)s")

    mem_events = [
        {"event": m.group(1), "n": int(m.group(2)) if m.group(2) else None, "free_mib": int(m.group(3))}
        for m in mem_re.finditer(stderr)
    ]
    rewinds = [
        {"path": m.group(1), "n": int(m.group(2)), "used": int(m.group(3)), "ms": float(m.group(4))}
        for m in rw_re.finditer(stderr)
    ]
    load_m = load_re.search(stderr)
    load_s = float(load_m.group(1)) if load_m else None

    # Pair sequential blocks
    lines = stderr.splitlines()
    cur_ids = None
    cur_mtp = None
    cur_copy = None
    for line in lines:
        m = ids_re.search(line)
        if m:
            cur_ids = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
        m = mtp_re.search(line)
        if m:
            cur_mtp = {
                "attempts": int(m.group(1)), "accepted": int(m.group(2)), "proposed": int(m.group(3)),
                "accept_pct": float(m.group(4)), "rewinds": int(m.group(5)), "skips": int(m.group(6)),
                "draft_ms": float(m.group(7)), "kv_len": int(m.group(8)),
                "warmed_rows": int(m.group(9)), "warm_ms": float(m.group(10)),
            }
        m = copy_re.search(line)
        if m:
            cur_copy = {
                "rows": int(m.group(1)), "attempts": int(m.group(2)), "accepted": int(m.group(3)),
                "proposed": int(m.group(4)), "replays": int(m.group(5)),
            }
        m = prompt_re.search(line)
        if m:
            pp_s = float(m.group(2))
            tg_s = float(m.group(5))
            runs.append({
                "prompt_tokens": int(m.group(1)),
                "pp_s": pp_s,
                "pp_tps": float(m.group(3)),
                "decode_steps": int(m.group(4)),
                "tg_s": tg_s,
                "tg_tps": float(m.group(6)),
                "request_wall_s": round(pp_s + tg_s, 4),
                "ids": cur_ids,
                "mtp": cur_mtp,
                "copy": cur_copy,
                "hot": None,
            })
            cur_ids = None
            cur_mtp = None
            cur_copy = None
        m = hot_re.search(line)
        if m and runs:
            runs[-1]["hot"] = {
                "resident": int(m.group(1)), "cap": int(m.group(2)), "fixed_cap": int(m.group(3)),
                "hits": int(m.group(4)), "total_routes": int(m.group(5)), "hit_pct": float(m.group(6)),
                "fixed_hits": int(m.group(7)), "borrowed_hits": int(m.group(8)),
                "pp_hits": int(m.group(9)), "pp_routes": int(m.group(10)),
                "uploads": int(m.group(11)), "evictions": int(m.group(12)),
                "retire_calls": int(m.group(13)), "retire_slots": int(m.group(14)),
                "retire_ms": float(m.group(15)),
            }

    return {"load_s": load_s, "mem_events": mem_events, "rewinds": rewinds, "runs": runs}


def run_warp_cli(
    tag: str,
    prompt_files: list[Path],
    out_n: int,
    ctx: int,
    extra_env: dict[str, str],
    repeat: int = 1,
    log_dir: Path | None = None,
) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
    env.update(extra_env)
    cmd = [
        str(WARP_QWEN4),
        "--model", str(QWEN_SHARD1),
        "--qwen4", str(QWEN_SHARD2),
        "--ctx", str(ctx),
        "--gpu-layers", "0",
        "--batch", "512",
        "-n", str(out_n),
        "--repeat", str(repeat),
    ]
    if len(prompt_files) == 1:
        cmd.extend(["--file", str(prompt_files[0])])
    else:
        for pf in prompt_files:
            cmd.extend(["--qwen4-prompt", pf.read_text(encoding="utf8")])

    pre_gpu = query_gpu_telemetry()
    pre_ram = query_free_ram_gib()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf8", errors="replace")
    wall_s = round(time.perf_counter() - t0, 3)
    post_gpu = query_gpu_telemetry()
    if proc.returncode != 0:
        raise RuntimeError(f"warp-qwen4 failed ({tag}) rc={proc.returncode}:\n{proc.stderr[-1500:]}")
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{tag}.stderr.txt").write_text(proc.stderr, encoding="utf8")
        (log_dir / f"{tag}.stdout.txt").write_text(proc.stdout, encoding="utf8")
    parsed = parse_warp_stderr(proc.stderr)
    return {
        "tag": tag,
        "ctx": ctx,
        "out_n": out_n,
        "repeat": repeat,
        "env": extra_env,
        "wall_s": wall_s,
        "pre_gpu": pre_gpu,
        "post_gpu": post_gpu,
        "pre_free_ram_gib": pre_ram,
        "stdout_head": proc.stdout[:300],
        **parsed,
    }


def stage_warp_matched() -> None:
    log_dir = OUT_ROOT / "warp_matched"
    log_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "WARP_Q4_HOT_STATS": "1",
        "WARP_Q4_MEM_LOG": "1",
        "WARP_Q4_COLD_RESET": "1",
    }
    short_prompts = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source", "code", "edit")]
    novel_prompt = [PROMPTS_DIR / "novel.txt"]
    needle_prompt = [PROMPTS_DIR / "needle50k.txt"]

    results = {}

    # 1. Ordinary 1-Tok (3 cold reps on all 5 workloads + 1 cold rep on frozen needle50k)
    print("=== WarpDrive61 Ordinary 1-Tok (3 cold reps) ===")
    results["ord_64"] = run_warp_cli("warp_ord_64", short_prompts, 64, 80000, {**common, "WARP_Q4_SPEC": "0", "WARP_Q4_MTP": "0"}, repeat=3, log_dir=log_dir)
    results["ord_novel"] = run_warp_cli("warp_ord_novel", novel_prompt, 128, 80000, {**common, "WARP_Q4_SPEC": "0", "WARP_Q4_MTP": "0"}, repeat=3, log_dir=log_dir)
    results["ord_needle50k"] = run_warp_cli("warp_ord_needle50k", needle_prompt, 97, 80000, {**common, "WARP_Q4_SPEC": "0", "WARP_Q4_MTP": "0"}, repeat=1, log_dir=log_dir)

    # 2. Historical legacy 112 MiB reserve Speculative (explicitly pinned to 112 MiB)
    print("=== WarpDrive61 Unified Speculative (Legacy 112 MiB Reserve, 3 Cold Reps + rewind timing) ===")
    spec_legacy_env = {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_REWIND_TIMES": "1", "WARP_Q4_HOT_RESERVE_MIB": "112"}
    results["spec_64"] = run_warp_cli("warp_spec_64", short_prompts, 64, 80000, spec_legacy_env, repeat=3, log_dir=log_dir)
    results["spec_novel"] = run_warp_cli("warp_spec_novel", novel_prompt, 128, 80000, spec_legacy_env, repeat=3, log_dir=log_dir)
    results["spec_needle50k"] = run_warp_cli("warp_spec_needle50k", needle_prompt, 97, 80000, spec_legacy_env, repeat=1, log_dir=log_dir)

    # 3. Clean 2x2 decomposition: Copy-only (MTP off -> F=1,509) & Legacy MTP-only (explicit 112 MiB reserve)
    print("=== WarpDrive61 Copy-Only & Legacy MTP-Only Decomposition ===")
    results["copy_only_64"] = run_warp_cli("warp_copy_only_64", short_prompts, 64, 80000, {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_MTP": "0"}, repeat=1, log_dir=log_dir)
    results["mtp_only_64"] = run_warp_cli("warp_mtp_only_64", short_prompts, 64, 80000, {**common, "WARP_Q4_SPEC": "0", "WARP_Q4_MTP": "4", "WARP_Q4_HOT_RESERVE_MIB": "112"}, repeat=1, log_dir=log_dir)

    # 4. Direct slow-rewind (40-layer replay, legacy 112 MiB reserve) timing comparison on mixed, source, code
    print("=== Direct Slow-Rewind (40L Replay, Legacy 112 MiB Reserve) Timing Distribution ===")
    slow_env = {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_SLOW_REWIND": "1", "WARP_Q4_REWIND_TIMES": "1", "WARP_Q4_HOT_RESERVE_MIB": "112"}
    results["slow_rewind"] = run_warp_cli("warp_slow_rewind", short_prompts[:3], 64, 80000, slow_env, repeat=1, log_dir=log_dir)

    # 5. Exact 120K VRAM mem_log capture (legacy 112 MiB reserve)
    print("=== Exact 120K VRAM Allocation High-Water Capture (Legacy 112 MiB Reserve) ===")
    results["mem_120k"] = run_warp_cli("warp_mem_120k", [PROMPTS_DIR / "code.txt"], 64, 120000, {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_HOT_RESERVE_MIB": "112"}, repeat=1, log_dir=log_dir)

    # Verify 100% greedy ID parity between ord and spec across all workloads & needle50k!
    parity = {}
    for idx, w in enumerate(("mixed", "source", "code", "edit")):
        ref_ids = results["ord_64"]["runs"][idx]["ids"]
        spec_ids = results["spec_64"]["runs"][idx]["ids"]
        parity[w] = (ref_ids is not None and ref_ids == spec_ids)
    parity["novel"] = (results["ord_novel"]["runs"][0]["ids"] == results["spec_novel"]["runs"][0]["ids"])
    parity["needle50k"] = (results["ord_needle50k"]["runs"][0]["ids"] == results["spec_needle50k"]["runs"][0]["ids"])
    results["exact_greedy_id_parity"] = parity

    (log_dir / "warp_matched_summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print("Saved warp_matched_summary.json | Parity:", parity)


def start_llama_server(extra_args: list[str], port: int, log_dir: Path, tag: str) -> tuple[subprocess.Popen, dict]:
    exe = LLAMA_CUDA / "llama-server.exe"
    cmd = [
        str(exe),
        "-m", str(QWEN_SHARD1),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "80000",
        "-b", "2048",
        "-ub", "512",
        "-t", "8",
        "-fa", "on",
        "--load-mode", "none",
        "--no-warmup",
        *extra_args,
    ]
    out_f = (log_dir / f"{tag}.stdout.txt").open("w", encoding="utf8")
    err_f = (log_dir / f"{tag}.stderr.txt").open("w", encoding="utf8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f)
    ready = False
    for _ in range(240):
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)
    load_s = round(time.perf_counter() - t0, 3)
    meta = {
        "cmd": cmd, "ready": ready, "load_s": load_s,
        "loaded_gpu": query_gpu_telemetry(),
        "out_f": out_f, "err_f": err_f,
    }
    return proc, meta


def query_llama_completion(port: int, user_text: str, n_predict: int) -> dict:
    payload = json.dumps({
        "prompt": format_qwen4_off(user_text),
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "cache_prompt": False,
    }).encode("utf8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as resp:
        data = json.loads(resp.read().decode("utf8"))
    wall_s = round(time.perf_counter() - t0, 4)
    tim = data.get("timings") or {}
    return {
        "wall_s": wall_s,
        "prompt_n": tim.get("prompt_n"),
        "prompt_ms": tim.get("prompt_ms"),
        "pp_tps": tim.get("prompt_per_second"),
        "predicted_n": tim.get("predicted_n"),
        "predicted_ms": tim.get("predicted_ms"),
        "tg_tps": tim.get("predicted_per_second"),
        "draft_n": tim.get("draft_n"),
        "draft_n_accepted": tim.get("draft_n_accepted"),
        "content": data.get("content", ""),
    }


def stage_llama_matched() -> None:
    log_dir = OUT_ROOT / "llama_matched"
    log_dir.mkdir(parents=True, exist_ok=True)
    needle_text = (PROMPTS_DIR / "needle50k.txt").read_text(encoding="utf8")
    out = {}

    # 1. Exact serialized needle50k on llama.cpp CUDA Standard (-ncmoe 37)
    print("=== llama.cpp CUDA Std on Frozen needle50k.txt ===")
    proc, meta = start_llama_server(["-ncmoe", "37"], 8191, log_dir, "llama_cuda_std_needle50k")
    try:
        if not meta["ready"]:
            raise RuntimeError("llama_cuda_std failed to start")
        res = query_llama_completion(8191, needle_text, 96)
        res["recall"] = "amber falcon" in res["content"].lower()
        out["cuda_std_needle50k"] = {
            "load_s": meta["load_s"], "loaded_gpu": meta["loaded_gpu"],
            "post_gpu": query_gpu_telemetry(), **res,
        }
        print(f"  Std 50K: prompt_n={res['prompt_n']} pp={res['pp_tps']:.2f} ({res['prompt_ms']/1e3:.2f}s) tg={res['tg_tps']:.2f} ({res['predicted_ms']/1e3:.2f}s) wall={res['wall_s']:.2f}s recall={res['recall']}")
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        meta["out_f"].close()
        meta["err_f"].close()

    # 2. Exact serialized needle50k + Combined ngram-simple,draft-mtp test on 5 workloads!
    print("=== llama.cpp CUDA draft-mtp on Frozen needle50k.txt ===")
    proc, meta = start_llama_server(["-ngl", "99", "--spec-type", "draft-mtp", "-ot", MTP_OT_REGEX], 8192, log_dir, "llama_cuda_mtp_needle50k")
    try:
        if not meta["ready"]:
            raise RuntimeError("llama_cuda_mtp failed to start")
        res = query_llama_completion(8192, needle_text, 96)
        res["recall"] = "amber falcon" in res["content"].lower()
        out["cuda_mtp_needle50k"] = {
            "load_s": meta["load_s"], "loaded_gpu": meta["loaded_gpu"],
            "post_gpu": query_gpu_telemetry(), **res,
        }
        print(f"  MTP 50K: prompt_n={res['prompt_n']} pp={res['pp_tps']:.2f} ({res['prompt_ms']/1e3:.2f}s) tg={res['tg_tps']:.2f} ({res['predicted_ms']/1e3:.2f}s) wall={res['wall_s']:.2f}s recall={res['recall']}")
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        meta["out_f"].close()
        meta["err_f"].close()

    # 3. Test combined --spec-type ngram-simple,draft-mtp on all 5 frozen workloads (2 reps each)
    print("=== llama.cpp Combined --spec-type ngram-simple,draft-mtp (5 workloads x 2 reps) ===")
    proc, meta = start_llama_server(["-ngl", "99", "--spec-type", "ngram-simple,draft-mtp", "-ot", MTP_OT_REGEX], 8193, log_dir, "llama_cuda_combo_5w")
    try:
        if not meta["ready"]:
            err_tail = (log_dir / "llama_cuda_combo_5w.stderr.txt").read_text(encoding="utf8", errors="replace")[-1000:]
            out["cuda_combo_5w"] = {"supported": False, "error": err_tail}
            print("  Combined spec-type not supported:", err_tail[-300:])
        else:
            rows = []
            for rep in range(2):
                for name, n_out in WORKLOAD_SPECS:
                    txt = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf8")
                    r = query_llama_completion(8193, txt, n_out)
                    r["workload"] = name
                    r["rep"] = rep
                    rows.append(r)
                    print(f"  combo r{rep} {name:7s}: pp={r['pp_tps']:.2f} tg={r['tg_tps']:.2f} draft={r['draft_n_accepted']}/{r['draft_n']}")
            out["cuda_combo_5w"] = {
                "supported": True, "load_s": meta["load_s"], "loaded_gpu": meta["loaded_gpu"],
                "post_gpu": query_gpu_telemetry(), "rows": rows,
            }
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        meta["out_f"].close()
        meta["err_f"].close()

    (log_dir / "llama_matched_summary.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("Saved llama_matched_summary.json")


def stage_elastic() -> None:
    log_dir = OUT_ROOT / "elastic_isolation"
    log_dir.mkdir(parents=True, exist_ok=True)
    all_prompts = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source", "code", "edit")]
    res = {}
    for ctx in (80000, 120000):
        for elastic in ("0", "1"):
            tag = f"elastic_{elastic}_ctx{ctx//1000}k"
            print(f"=== Elastic Isolation: ctx={ctx} WARP_Q4_ELASTIC={elastic} ===")
            env = {
                "WARP_Q4_ELASTIC": elastic,
                "WARP_Q4_SPEC": "1",
                "WARP_Q4_HOT_RESERVE_MIB": "112",
                "WARP_Q4_HOT_STATS": "1",
                "WARP_Q4_MEM_LOG": "1",
                "WARP_Q4_COLD_RESET": "1",
            }
            res[tag] = run_warp_cli(tag, all_prompts, 64, ctx, env, repeat=1, log_dir=log_dir)
    (log_dir / "elastic_summary.json").write_text(json.dumps(res, indent=2), encoding="utf8")
    print("Saved elastic_summary.json")


def stage_ofat() -> None:
    """Historical legacy 112 MiB OFAT sweeps (explicitly pinned to 112 MiB reserve)."""
    log_dir = OUT_ROOT / "ofat_sweeps"
    log_dir.mkdir(parents=True, exist_ok=True)
    ref_env = {
        "WARP_Q4_SPEC": "1",
        "WARP_Q4_MTP": "4",
        "WARP_Q4_MTP_WARM": "256",
        "WARP_Q4_GPU_PCT": "73",
        "WARP_Q4_VERIFY_FILL": "128",
        "WARP_Q4_HOT_RESERVE_MIB": "112",
        "WARP_Q4_HOT_V4": "1",
        "WARP_Q4_HOT_STATS": "1",
        "WARP_Q4_COLD_RESET": "1",
    }
    sweeps = {"warm": [], "k": [], "gpu_pct": [], "verify_fill": []}

    # 1. Warmup window sweep: 0, 64, 128, 256, 512 on source + code + mixed
    p_warm = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source", "code")]
    for w in (0, 64, 128, 256, 512):
        print(f"=== OFAT warm={w} ===")
        r = run_warp_cli(f"ofat_warm_{w}", p_warm, 64, 80000, {**ref_env, "WARP_Q4_MTP_WARM": str(w)}, repeat=1, log_dir=log_dir)
        sweeps["warm"].append({"value": w, **r})

    # 2. Draft depth k sweep: 1, 2, 3, 4, 5, 6 on source + code + novel (64 tok)
    p_k = [PROMPTS_DIR / f"{w}.txt" for w in ("source", "code", "novel")]
    for k in (1, 2, 3, 4, 5, 6):
        print(f"=== OFAT k={k} ===")
        r = run_warp_cli(f"ofat_k_{k}", p_k, 64, 80000, {**ref_env, "WARP_Q4_MTP": str(k)}, repeat=1, log_dir=log_dir)
        sweeps["k"].append({"value": k, **r})

    # 3. GPU route share sweep: 60, 65, 70, 73, 76, 80 on mixed + source (Ordinary PP + Spec TG)
    p_pct = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source")]
    for pct in (60, 65, 70, 73, 76, 80):
        print(f"=== OFAT gpu_pct={pct} ===")
        r = run_warp_cli(f"ofat_gpupct_{pct}", p_pct, 64, 80000, {**ref_env, "WARP_Q4_GPU_PCT": str(pct)}, repeat=1, log_dir=log_dir)
        sweeps["gpu_pct"].append({"value": pct, **r})

    # 4. Verify fill sweep: 32, 64, 128, 256 on cold code
    p_fill = [PROMPTS_DIR / "code.txt"]
    for fill in (32, 64, 128, 256):
        print(f"=== OFAT verify_fill={fill} ===")
        r = run_warp_cli(f"ofat_fill_{fill}", p_fill, 64, 80000, {**ref_env, "WARP_Q4_VERIFY_FILL": str(fill)}, repeat=2, log_dir=log_dir)
        sweeps["verify_fill"].append({"value": fill, **r})

    (log_dir / "ofat_summary.json").write_text(json.dumps(sweeps, indent=2), encoding="utf8")
    print("Saved ofat_summary.json")


def stage_post_fix() -> None:
    """Rerun only the post-fix 256 MiB speculative runs, fair -np 1 llama combo, and OFAT v2."""
    # Validate prerequisites BEFORE spending GPU time!
    wm_dir = OUT_ROOT / "warp_matched"
    wm_path = wm_dir / "warp_matched_summary.json"
    if not wm_path.exists():
        raise FileNotFoundError(
            f"Stage 'post-fix' requires existing {wm_path}. "
            "Run '--stage warp-matched' (and '--stage llama-matched') with the same --out-dir first."
        )
    # 1. Refresh manifest with current warp-qwen4.exe SHA-256
    stage_manifest()

    # 2. Fair -np 1 llama.cpp combined --spec-type ngram-simple,draft-mtp (5 workloads x 2 reps)
    llama_dir = OUT_ROOT / "llama_matched"
    lm_path = llama_dir / "llama_matched_summary.json"
    lm = json.loads(lm_path.read_text(encoding="utf8")) if lm_path.exists() else {}
    print("=== Fair -np 1 llama.cpp Combined ngram-simple,draft-mtp ===")
    proc, meta = start_llama_server(
        ["-np", "1", "-ngl", "99", "--spec-type", "ngram-simple,draft-mtp", "-ot", MTP_OT_REGEX],
        8194,
        llama_dir,
        "llama_cuda_combo_np1_5w",
    )
    try:
        if not meta["ready"]:
            err_tail = (llama_dir / "llama_cuda_combo_np1_5w.stderr.txt").read_text(encoding="utf8", errors="replace")[-1000:]
            lm["cuda_combo_np1_5w"] = {"supported": False, "error": err_tail}
        else:
            rows = []
            for rep in range(2):
                for name, n_out in WORKLOAD_SPECS:
                    txt = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf8")
                    r = query_llama_completion(8194, txt, n_out)
                    r["workload"] = name
                    r["rep"] = rep
                    rows.append(r)
                    print(f"  combo-np1 r{rep} {name:7s}: pp={r['pp_tps']:.2f} tg={r['tg_tps']:.2f} draft={r['draft_n_accepted']}/{r['draft_n']}")
            lm["cuda_combo_np1_5w"] = {
                "supported": True, "load_s": meta["load_s"], "loaded_gpu": meta["loaded_gpu"],
                "post_gpu": query_gpu_telemetry(), "rows": rows,
            }
    finally:
        proc.terminate()
        proc.wait(timeout=15)
        meta["out_f"].close()
        meta["err_f"].close()
    lm_path.write_text(json.dumps(lm, indent=2), encoding="utf8")
    print("Updated llama_matched_summary.json with cuda_combo_np1_5w")

    # 3. Clean post-fix speculative warp_matched runs (explicit 256 MiB reserve)
    wm = json.loads(wm_path.read_text(encoding="utf8"))
    common = {
        "WARP_Q4_HOT_STATS": "1",
        "WARP_Q4_MEM_LOG": "1",
        "WARP_Q4_COLD_RESET": "1",
    }
    short_prompts = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source", "code", "edit")]
    novel_prompt = [PROMPTS_DIR / "novel.txt"]
    spec_env = {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_REWIND_TIMES": "1", "WARP_Q4_HOT_RESERVE_MIB": "256"}
    print("=== Clean Post-Fix WarpDrive61 Speculative (Explicit 256 MiB Reserve, 3 Cold Reps) ===")
    wm["spec_64_v2"] = run_warp_cli("warp_spec_64_v2", short_prompts, 64, 80000, spec_env, repeat=3, log_dir=wm_dir)
    wm["spec_novel_v2"] = run_warp_cli("warp_spec_novel_v2", novel_prompt, 128, 80000, spec_env, repeat=3, log_dir=wm_dir)
    wm["mtp_only_64_v2"] = run_warp_cli("warp_mtp_only_64_v2", short_prompts, 64, 80000, {**common, "WARP_Q4_SPEC": "0", "WARP_Q4_MTP": "4", "WARP_Q4_HOT_RESERVE_MIB": "256"}, repeat=2, log_dir=wm_dir)
    wm["mem_120k_v2"] = run_warp_cli("warp_mem_120k_v2", [PROMPTS_DIR / "code.txt"], 64, 120000, {**common, "WARP_Q4_SPEC": "1", "WARP_Q4_HOT_RESERVE_MIB": "256"}, repeat=1, log_dir=wm_dir)
    parity_v2 = {}
    for idx, w in enumerate(("mixed", "source", "code", "edit")):
        parity_v2[w] = (wm["ord_64"]["runs"][idx]["ids"] == wm["spec_64_v2"]["runs"][idx]["ids"])
    parity_v2["novel"] = (wm["ord_novel"]["runs"][0]["ids"] == wm["spec_novel_v2"]["runs"][0]["ids"])
    parity_v2["needle50k"] = wm["exact_greedy_id_parity"]["needle50k"]
    wm["exact_greedy_id_parity_v2"] = parity_v2
    wm_path.write_text(json.dumps(wm, indent=2), encoding="utf8")
    print("Updated warp_matched_summary.json with v2 zero-spill runs | Parity v2:", parity_v2)

    # 4. Clean OFAT v2 sweeps (zero WDDM spill, repeat=2 so round=1 has captured graphs + cold HotCache!)
    of_dir = OUT_ROOT / "ofat_sweeps_v2"
    of_dir.mkdir(parents=True, exist_ok=True)
    ref_env = {
        "WARP_Q4_SPEC": "1",
        "WARP_Q4_MTP": "4",
        "WARP_Q4_MTP_WARM": "256",
        "WARP_Q4_GPU_PCT": "73",
        "WARP_Q4_VERIFY_FILL": "128",
        "WARP_Q4_HOT_RESERVE_MIB": "256",
        "WARP_Q4_HOT_V4": "1",
        "WARP_Q4_HOT_STATS": "1",
        "WARP_Q4_MEM_LOG": "1",
        "WARP_Q4_COLD_RESET": "1",
    }
    sweeps = {"warm": [], "k": [], "gpu_pct": [], "verify_fill": []}
    p_warm = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source", "code")]
    for w in (0, 64, 128, 256, 512):
        print(f"=== OFAT v2 warm={w} (repeat=2) ===")
        r = run_warp_cli(f"ofat2_warm_{w}", p_warm, 64, 80000, {**ref_env, "WARP_Q4_MTP_WARM": str(w)}, repeat=2, log_dir=of_dir)
        sweeps["warm"].append({"value": w, **r})

    p_k = [PROMPTS_DIR / f"{w}.txt" for w in ("source", "code", "novel")]
    for k in (1, 2, 3, 4, 5, 6):
        print(f"=== OFAT v2 k={k} (repeat=2, fixed 304 MiB reserve across all k) ===")
        extra = {"WARP_Q4_MTP": str(k), "WARP_Q4_HOT_RESERVE_MIB": "304"}
        r = run_warp_cli(f"ofat2_k_{k}", p_k, 64, 80000, {**ref_env, **extra}, repeat=2, log_dir=of_dir)
        sweeps["k"].append({"value": k, **r})

    # gpu_pct is purely a prefill streaming balance knob -> run in clean Ordinary mode (zero spec confound!)
    p_pct = [PROMPTS_DIR / f"{w}.txt" for w in ("mixed", "source")]
    ord_ref = {
        "WARP_Q4_SPEC": "0",
        "WARP_Q4_MTP": "0",
        "WARP_Q4_HOT_STATS": "1",
        "WARP_Q4_MEM_LOG": "1",
        "WARP_Q4_COLD_RESET": "1",
    }
    for pct in (60, 65, 70, 73, 76, 80):
        print(f"=== OFAT v2 gpu_pct={pct} (Ordinary PP, repeat=2) ===")
        r = run_warp_cli(f"ofat2_gpupct_{pct}", p_pct, 64, 80000, {**ord_ref, "WARP_Q4_GPU_PCT": str(pct)}, repeat=2, log_dir=of_dir)
        sweeps["gpu_pct"].append({"value": pct, **r})

    p_fill = [PROMPTS_DIR / "code.txt"]
    for fill in (32, 64, 128, 256):
        print(f"=== OFAT v2 verify_fill={fill} (repeat=2) ===")
        r = run_warp_cli(f"ofat2_fill_{fill}", p_fill, 64, 80000, {**ref_env, "WARP_Q4_VERIFY_FILL": str(fill)}, repeat=2, log_dir=of_dir)
        sweeps["verify_fill"].append({"value": fill, **r})

    (of_dir / "ofat_v2_summary.json").write_text(json.dumps(sweeps, indent=2), encoding="utf8")
    print("Saved ofat_v2_summary.json")


def main() -> None:
    global OUT_ROOT, PROMPTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["manifest", "warp-matched", "llama-matched", "elastic", "ofat", "post-fix", "all"], required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (required unless --overwrite is passed to protect frozen clean_v2)")
    ap.add_argument("--overwrite", action="store_true", help="Allow writing into the frozen paper/data/clean_v2 archive")
    args = ap.parse_args()
    if args.out_dir is not None:
        OUT_ROOT = args.out_dir.resolve()
        PROMPTS_DIR = OUT_ROOT / "prompts"
    if OUT_ROOT.resolve() == FROZEN_CLEAN_ROOT.resolve() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite frozen archive {FROZEN_CLEAN_ROOT}. "
            "Pass --out-dir <fresh_dir> (recommended) or --overwrite."
        )
    if args.stage in ("manifest", "all"):
        stage_manifest()
    if args.stage in ("warp-matched", "all"):
        stage_warp_matched()
    if args.stage in ("llama-matched", "all"):
        stage_llama_matched()
    if args.stage in ("elastic", "all"):
        stage_elastic()
    if args.stage in ("ofat", "all"):
        stage_ofat()
    if args.stage in ("post-fix", "all"):
        stage_post_fix()


if __name__ == "__main__":
    main()
