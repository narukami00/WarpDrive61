"""Phase 2B: Controlled 9-step cumulative ablation ladder for WarpDrive61 at 80K context.

Isolates each architectural contribution on the exact same promoted binary and exact
same 5 workloads (mixed, source, code, novel, edit), asserting 100% exact greedy token ID
parity across every single ablation step and recording GPU telemetry + MTP statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = REPO_ROOT / "moe"
OUT_DIR = REPO_ROOT / "paper" / "data" / "phase2" / "ablations"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from compare_llamacpp import (  # noqa: E402
    QWEN_SHARD1,
    QWEN_SHARD2,
    WARP_QWEN4,
    WORKLOADS,
    get_workload_user_prompt,
    query_free_ram_gib,
    query_gpu_telemetry,
)

# 9-step cumulative ablation ladder (all on ctx=80000, batch=512, 8 CPU threads)
ABLATIONS = [
    (
        "A0_static_gpu3",
        "Static 3-layer GPU offload (no HotCache, unfused, no pipeline, no stream)",
        3,
        {
            "WARP_Q4_HOT_MIB": "0",
            "WARP_Q4_FAST_PP": "0",
            "WARP_Q4_PIPE_PP": "0",
            "WARP_Q4_STREAM_PP": "0",
            "WARP_Q4_FAST_PP_GPU": "0",
            "WARP_Q4_WIDE": "0",
            "WARP_Q4_UNFUSED": "1",
            "WARP_Q4_MTP": "0",
            "WARP_Q4_SPEC": "0",
        },
    ),
    (
        "A1_fixed_hot",
        "+Fused decode, pipelined prefill, single-pass AVX2 & Fixed HotCache",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_ELASTIC": "0",
            "WARP_Q4_PIPE_PP": "1",
            "WARP_Q4_STREAM_PP": "0",
            "WARP_Q4_FAST_PP_GPU": "0",
            "WARP_Q4_MTP": "0",
            "WARP_Q4_SPEC": "0",
        },
    ),
    (
        "A2_elastic_hot",
        "+Elastic KV-borrowed HotCache",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_ELASTIC": "1",
            "WARP_Q4_PIPE_PP": "1",
            "WARP_Q4_STREAM_PP": "0",
            "WARP_Q4_FAST_PP_GPU": "0",
            "WARP_Q4_MTP": "0",
            "WARP_Q4_SPEC": "0",
        },
    ),
    (
        "A3_splitk_dp4a",
        "+Split-K Pascal DP4A GEMMs (q4_mm8_w4 / exact64_k256)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_ELASTIC": "1",
            "WARP_Q4_PIPE_PP": "1",
            "WARP_Q4_STREAM_PP": "0",
            "WARP_Q4_FAST_PP_GPU": "1",
            "WARP_Q4_MTP": "0",
            "WARP_Q4_SPEC": "0",
        },
    ),
    (
        "A4_full_ordinary",
        "+Balanced 73/27 PCIe expert streaming (Full Ordinary 1-Tok)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_ELASTIC": "1",
            "WARP_Q4_PIPE_PP": "1",
            "WARP_Q4_STREAM_PP": "1",
            "WARP_Q4_FAST_PP_GPU": "1",
            "WARP_Q4_MTP": "0",
            "WARP_Q4_SPEC": "0",
        },
    ),
    (
        "D2_spec_raw",
        "+Speculative blk.40 MTP & Prompt-Copy (no VerifyGraph, full 40L replay rewind, warm=0)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_SPEC": "1",
            "WARP_Q4_NO_VGRAPH": "1",
            "WARP_Q4_SLOW_REWIND": "1",
            "WARP_Q4_MTP_WARM": "0",
            "WARP_Q4_MTP_OLD_HEAD": "1",
        },
    ),
    (
        "D3_spec_rewind",
        "+Sub-2ms bit-exact DeltaNet-only rewind (no VerifyGraph, warm=0)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_SPEC": "1",
            "WARP_Q4_NO_VGRAPH": "1",
            "WARP_Q4_MTP_WARM": "0",
            "WARP_Q4_MTP_OLD_HEAD": "1",
        },
    ),
    (
        "D4_spec_vgraph",
        "+CUDA-graphed VerifyGraph & HOT_V4 (warm=0)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_SPEC": "1",
            "WARP_Q4_MTP_WARM": "0",
            "WARP_Q4_HOT_V4": "1",
        },
    ),
    (
        "D5_full_warp61",
        "+Tail-only CUDA-graphed MTP KV warmup (warm=256) & fused MTP head (Full WarpDrive61)",
        0,
        {
            "WARP_Q4_HOT_MIB": "auto",
            "WARP_Q4_FAST_PP": "1",
            "WARP_Q4_SPEC": "1",
            "WARP_Q4_MTP_WARM": "256",
            "WARP_Q4_HOT_V4": "1",
        },
    ),
]


def parse_warp_log(stderr_text: str, workloads: list[tuple[str, int]]) -> list[dict]:
    # Each prompt emits a `decode fusion=...` block ending with `prompt N in ...s (... tok/s); decode M in ...s (... tok/s)`
    blocks = stderr_text.split("decode fusion=")[1:]
    assert len(blocks) == len(workloads), f"expected {len(workloads)} blocks, got {len(blocks)}"
    rows = []
    for (name, _), blk in zip(workloads, blocks, strict=True):
        m = re.search(
            r"prompt (\d+) in ([\d.]+)s \(([\d.]+) tok/s\); decode (\d+) in ([\d.]+)s \(([\d.]+) tok/s\)",
            blk,
        )
        assert m, f"missing prompt/decode timing in {name}"
        m_ids = re.search(r"^ids=(\[.*\])$", blk, re.MULTILINE)
        ids = json.loads(m_ids.group(1)) if m_ids else None
        m_est = re.search(r"CPU expert weight estimate=([\d.]+) MiB/token", blk)
        m_mtp = re.search(
            r"mtp-blk40 attempts=(\d+) accepted=(\d+)/(\d+) \(([\d.]+)%\) rewinds=(\d+) skips=(\d+) draft_ms=([\d.]+)/tok.*?warm=(\d+)/(\d+) \(([\d.]+)ms\)",
            blk,
        )
        m_copy = re.search(
            r"prompt-copy rows=(\d+) attempts=(\d+) accepted=(\d+)/(\d+) replay=(\d+)",
            blk,
        )
        row = {
            "workload": name,
            "prompt_tokens": int(m.group(1)),
            "prompt_s": float(m.group(2)),
            "pp_tps": float(m.group(3)),
            "decode_tokens": int(m.group(4)),
            "decode_s": float(m.group(5)),
            "tg_tps": float(m.group(6)),
            "cpu_mib_per_tok": float(m_est.group(1)) if m_est else None,
            "ids": ids,
        }
        if m_mtp:
            row["mtp"] = {
                "attempts": int(m_mtp.group(1)),
                "accepted": int(m_mtp.group(2)),
                "proposed": int(m_mtp.group(3)),
                "accept_pct": float(m_mtp.group(4)),
                "rewinds": int(m_mtp.group(5)),
                "skips": int(m_mtp.group(6)),
                "draft_ms": float(m_mtp.group(7)),
                "kv_len": int(m_mtp.group(8)),
                "warmed_tokens": int(m_mtp.group(9)),
                "warm_ms": float(m_mtp.group(10)),
            }
        if m_copy:
            row["copy"] = {
                "rows": int(m_copy.group(1)),
                "attempts": int(m_copy.group(2)),
                "accepted": int(m_copy.group(3)),
                "proposed": int(m_copy.group(4)),
                "replays": int(m_copy.group(5)),
            }
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 9-step cumulative ablation ladder non-destructively.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
        help="Destination directory for ablation logs and summary JSON.",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Required if writing into a directory that already contains ablation_summary.json.",
    )
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    if (out_dir / "ablation_summary.json").exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing {out_dir / 'ablation_summary.json'}. "
            "Pass a fresh --out-dir (recommended) or --overwrite."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    # Run all 5 workloads at -n 64 (matching paper table; novel also uses 64 here for clean single-CLI pass)
    wl = [("mixed", 64), ("source", 64), ("code", 64), ("novel", 64), ("edit", 64)]
    prompts = [get_workload_user_prompt(name) for name, _ in wl]

    reference_ids: dict[str, list[int]] = {}
    summary = []

    for step_id, desc, gpu_layers, extra_env in ABLATIONS:
        env = {k: v for k, v in os.environ.items() if not k.startswith("WARP_Q4_")}
        env.update(extra_env)
        cmd = [
            str(WARP_QWEN4),
            "--model", str(QWEN_SHARD1),
            "--qwen4", str(QWEN_SHARD2),
            "--ctx", "80000",
            "--gpu-layers", str(gpu_layers),
            "--batch", "512",
            "-n", "64",
        ]
        for p in prompts:
            cmd.extend(["--qwen4-prompt", p])

        pre_gpu = query_gpu_telemetry()
        pre_ram = query_free_ram_gib()
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=900,
        )
        wall_s = round(time.perf_counter() - t0, 2)
        post_gpu = query_gpu_telemetry()

        (out_dir / f"{step_id}.stderr.txt").write_text(proc.stderr, encoding="utf8")
        (out_dir / f"{step_id}.stdout.txt").write_text(proc.stdout, encoding="utf8")
        if proc.returncode != 0:
            raise RuntimeError(f"{step_id} failed rc={proc.returncode}:\n{proc.stderr[-1500:]}")

        rows = parse_warp_log(proc.stderr, wl)
        exact_match_all = True
        for r in rows:
            nm = r["workload"]
            if not r.get("ids"):
                raise AssertionError(f"MISSING greedy IDs in {step_id} / {nm}!")
            if nm not in reference_ids:
                reference_ids[nm] = r["ids"]
            elif reference_ids[nm] != r["ids"]:
                exact_match_all = False
                raise AssertionError(f"GREEDY ID MISMATCH in {step_id} / {nm}!")

        m_load = re.search(r"Loaded in ([\d.]+)s", proc.stderr)
        entry = {
            "step_id": step_id,
            "description": desc,
            "gpu_layers": gpu_layers,
            "env": extra_env,
            "wall_s": wall_s,
            "load_s": float(m_load.group(1)) if m_load else None,
            "pre_gpu": pre_gpu,
            "post_gpu": post_gpu,
            "pre_free_ram_gib": pre_ram,
            "exact_greedy_parity": exact_match_all,
            "workloads": [{k: v for k, v in r.items() if k != "ids"} for r in rows],
        }
        summary.append(entry)
        (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

        line = " | ".join(f"{r['workload']}:{r['pp_tps']:.1f}/{r['tg_tps']:.1f}" for r in rows)
        print(f"[{step_id:16s}] parity={exact_match_all} T={post_gpu.get('temp_c')}C | {line}", flush=True)

    print("ALL 9 ABLATION STEPS PASSED WITH 100% EXACT GREEDY PARITY!")


if __name__ == "__main__":
    main()
