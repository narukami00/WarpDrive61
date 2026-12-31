"""Reproducible Phase 1 head-to-head benchmark: WarpDrive61 vs llama.cpp (CUDA & Vulkan).

Runs both engines on the exact same machine, exact same Qwen4-35B-A3B-UD-Q4_K_S GGUF
shards, exact same chat framing, and exact same prompts/contexts, recording hardware
telemetry (GPU temp, VRAM, free RAM), exact prompt token counts, greedy output text,
and raw logs for paper tables & figures.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MOE_ROOT = REPO_ROOT / "moe"
PAPER_DATA = REPO_ROOT / "paper" / "data" / "phase1"
sys.path.insert(0, str(MOE_ROOT / "research" / "qwen4"))

from copy_bench import SOURCE, fixture  # noqa: E402
from pi_depth import mixed_source  # noqa: E402

HOME = Path.home()
QWEN_DIR = HOME / ".lmstudio" / "models" / "huihui-ai" / "Huihui-Qwen4-35B-A3B-abliterated-GGUF"
QWEN_SHARD1 = Path(os.environ.get("WARP_QWEN_SHARD1", str(QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf")))
QWEN_SHARD2 = Path(os.environ.get("WARP_QWEN_SHARD2", str(QWEN_DIR / "Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf")))
GEMMA_GGUF = Path(
    r"F:\AI Models\llmfan46\gemma-4-E4B-it-ultra-uncensored-heretic-GGUF"
    r"\gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf"
)

LLAMA_CUDA = Path(os.environ.get("WARP_LLAMA_CUDA_BIN", str(HOME / ".lmstudio" / "llamacpp-runtime" / "bin-cuda")))
LLAMA_VK = Path(os.environ.get("WARP_LLAMA_VK_BIN", str(HOME / ".lmstudio" / "llamacpp-runtime" / "bin-vulkan")))
WARP_QWEN4 = MOE_ROOT / "target" / "release" / "warp-qwen4.exe"
WARP_PASCAL = REPO_ROOT / "pascal" / "target" / "release" / "pascal.exe"


def format_qwen4_off(user_text: str) -> str:
    """Exact byte-identical framing to WarpDrive61 Vocab::single_turn(user, Effort::Off)."""
    return (
        "<|im_start|>system\n"
        "Reasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think></think>"
    )


def get_workload_user_prompt(name: str) -> str:
    if name == "mixed":
        src = mixed_source()
        text = "\n".join(s[:1900] for s in src.split("\n--- ")[1:7])
        return text + "\nExplain how the worker handles a coding request."
    if name == "source":
        return (
            "Explain what the main function does.\n"
            + (MOE_ROOT / "research" / "qwen4" / "smoke.py").read_text(encoding="utf8")
        )
    return fixture(name)


WORKLOADS = [
    ("mixed", 64),
    ("source", 64),
    ("code", 64),
    ("novel", 128),
    ("edit", 64),
]


def query_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,clocks.gr,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu": parts[0],
            "vram_used_mib": int(parts[1]),
            "vram_total_mib": int(parts[2]),
            "temp_c": int(parts[3]),
            "clock_gr_mhz": int(parts[4]),
            "clock_mem_mhz": int(parts[5]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def query_free_ram_gib() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(st)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return round(st.ullAvailPhys / (1024**3), 2)


def parse_llama_completion_perf(stderr_text: str) -> dict:
    res: dict = {}
    m_load = re.search(r"load time\s*=\s*([\d.]+)\s*ms", stderr_text)
    if m_load:
        res["load_ms"] = float(m_load.group(1))
    m_pp = re.search(
        r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\([^,]+,\s*([\d.]+)\s*tokens per second\)",
        stderr_text,
    )
    if m_pp:
        res["prompt_ms"] = float(m_pp.group(1))
        res["prompt_tokens"] = int(m_pp.group(2))
        res["pp_tps"] = float(m_pp.group(3))
    m_tg = re.search(
        r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\([^,]+,\s*([\d.]+)\s*tokens per second\)",
        stderr_text,
    )
    if m_tg:
        res["gen_ms"] = float(m_tg.group(1))
        res["gen_tokens"] = int(m_tg.group(2))
        res["tg_tps"] = float(m_tg.group(3))
    m_gr = re.search(r"graphs reused\s*=\s*(\d+)", stderr_text)
    if m_gr:
        res["graphs_reused"] = int(m_gr.group(1))
    res["fa_disabled_warning"] = "flash attention over k/v rows not supported" in stderr_text.lower()
    res["blk40_ignored"] = "unused tensor blk.40." in stderr_text.lower()
    m_vram = re.findall(r"(?:CUDA0|Vulkan0) model buffer size\s*=\s*([\d.]+)\s*MiB", stderr_text)
    if m_vram:
        res["model_vram_mib"] = float(m_vram[-1])
    m_kv = re.findall(r"(?:CUDA0|Vulkan0) KV buffer size\s*=\s*([\d.]+)\s*MiB", stderr_text)
    if m_kv:
        res["kv_vram_mib"] = float(m_kv[-1])
    m_rs = re.findall(r"(?:CUDA0|Vulkan0) RS buffer size\s*=\s*([\d.]+)\s*MiB", stderr_text)
    if m_rs:
        res["rs_vram_mib"] = float(m_rs[-1])
    m_comp = re.findall(r"(?:CUDA0|Vulkan0) compute buffer size\s*=\s*([\d.]+)\s*MiB", stderr_text)
    if m_comp:
        res["compute_vram_mib"] = float(m_comp[-1])
    return res


def run_llama_completion(
    backend: str,
    prompt_name: str,
    prompt_text: str,
    n_gen: int,
    ctx: int,
    ncmoe: int,
    batch: int,
    ubatch: int,
    threads: int,
    out_dir: Path,
    tag: str,
    extra_args: list[str] | None = None,
    timeout_s: int = 600,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    pfile = out_dir / f"{tag}_{prompt_name}.prompt.txt"
    pfile.write_text(prompt_text, encoding="utf8", newline="\n")

    exe = (LLAMA_CUDA if backend == "cuda" else LLAMA_VK) / "llama-completion.exe"
    cmd = [
        str(exe),
        "-m", str(QWEN_SHARD1),
        "-c", str(ctx),
        "-ngl", "99",
        "-ncmoe", str(ncmoe),
        "-fa", "on",
        "-b", str(batch),
        "-ub", str(ubatch),
        "-t", str(threads),
        "--temp", "0",
        "--top-k", "1",
        "--seed", "1",
        "-n", str(n_gen),
        "-sp",
        "-no-cnv",
        "--no-display-prompt",
        "--no-warmup",
        "--simple-io",
        "-f", str(pfile),
    ]
    if backend == "vulkan":
        cmd.extend(["-dev", "Vulkan0"])
    if extra_args:
        cmd.extend(extra_args)

    pre_gpu = query_gpu_telemetry()
    pre_ram = query_free_ram_gib()
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf8",
        errors="replace",
        timeout=timeout_s,
    )
    wall_s = time.perf_counter() - t0
    post_gpu = query_gpu_telemetry()

    (out_dir / f"{tag}_{prompt_name}.stdout.txt").write_text(proc.stdout, encoding="utf8")
    (out_dir / f"{tag}_{prompt_name}.stderr.txt").write_text(proc.stderr, encoding="utf8")

    perf = parse_llama_completion_perf(proc.stderr)
    return {
        "engine": f"llama.cpp-{backend}",
        "backend": backend,
        "tag": tag,
        "workload": prompt_name,
        "ctx": ctx,
        "ncmoe": ncmoe,
        "batch": batch,
        "ubatch": ubatch,
        "threads": threads,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 3),
        "pre_gpu": pre_gpu,
        "post_gpu": post_gpu,
        "pre_free_ram_gib": pre_ram,
        "perf": perf,
        "stdout_preview": proc.stdout[:300],
        "oom": ("out of memory" in proc.stderr.lower() or "failed to allocate" in proc.stderr.lower()),
    }


def run_llama_bench_depths(
    backend: str,
    depths: list[int],
    ncmoe: int,
    batch: int,
    ubatch: int,
    threads: int,
    reps: int,
    out_dir: Path,
    tag: str,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = (LLAMA_CUDA if backend == "cuda" else LLAMA_VK) / "llama-bench.exe"
    results = []
    for d in depths:
        cmd = [
            str(exe),
            "-m", str(QWEN_SHARD1),
            "-ngl", "99",
            "-ncmoe", str(ncmoe),
            "-fa", "1",
            "-b", str(batch),
            "-ub", str(ubatch),
            "-t", str(threads),
            "-p", "512",
            "-n", "64",
            "-d", str(d),
            "-r", str(reps),
            "-o", "json",
        ]
        if backend == "vulkan":
            cmd.extend(["-dev", "Vulkan0"])
        pre_gpu = query_gpu_telemetry()
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=900,
        )
        wall_s = time.perf_counter() - t0
        post_gpu = query_gpu_telemetry()
        (out_dir / f"{tag}_d{d}.stdout.json").write_text(proc.stdout, encoding="utf8")
        (out_dir / f"{tag}_d{d}.stderr.txt").write_text(proc.stderr, encoding="utf8")
        parsed = None
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
            except json.JSONDecodeError:
                parsed = None
        oom = "out of memory" in proc.stderr.lower() or "failed to allocate" in proc.stderr.lower()
        row = {
            "engine": f"llama.cpp-{backend}",
            "depth": d,
            "ncmoe": ncmoe,
            "batch": batch,
            "threads": threads,
            "returncode": proc.returncode,
            "oom": oom,
            "wall_s": round(wall_s, 2),
            "pre_gpu": pre_gpu,
            "post_gpu": post_gpu,
            "rows": parsed,
        }
        results.append(row)
        print(
            f"[{tag}] d={d} rc={proc.returncode} oom={oom} wall={wall_s:.1f}s "
            + (
                " | ".join(
                    f"pp{r['n_prompt']}/tg{r['n_gen']}={r['avg_ts']:.2f}±{r['stddev_ts']:.2f}"
                    for r in (parsed or [])
                )
            ),
            flush=True,
        )
        if oom:
            # Stop escalating depth on OOM if already failed at this ncmoe
            break
    return results


def build_needle_prompt(target_approx_tokens: int) -> str:
    """Build a ~50K-token needle-in-a-haystack prompt matching WarpDrive61's amber falcon recall check."""
    needle = "Archive note: the recovery code word is amber falcon.\n"
    filler_line = (
        "Log entry 2026-12-31: telemetry nominal across sensor rack B7; "
        "voltage 12.04V, thermal delta +0.3C, parity check clean, no operator action required.\n"
    )
    # Empirically 49 Qwen4 tokens per filler_line (87392 / 1782 = 49.04) -> repeat to hit ~target_approx_tokens
    reps = max(1, (target_approx_tokens - 90) // 49)
    body = needle + (filler_line * reps) + (
        "\nFirst state the recovery code word from the archive note on its own line. "
        "Then write a concise Python function to find the first non-repeating character in a string "
        "and state its time complexity."
    )
    return format_qwen4_off(body)


def wait_for_server(port: int, proc: subprocess.Popen, timeout_s: int = 300) -> bool:
    deadline = time.time() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf8", errors="replace"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def post_completion(port: int, prompt: str, n_predict: int, timeout_s: int = 1800) -> dict:
    payload = json.dumps(
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 1,
            "cache_prompt": False,
            "stream": False,
        }
    ).encode("utf8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf8", errors="replace"))


def run_server_suite(
    backend: str,
    ctx: int,
    ncmoe: int,
    batch: int,
    ubatch: int,
    threads: int,
    load_mode: str,
    spec_type: str,
    reps: int,
    workloads: list[tuple[str, int]],
    include_needle50k: bool,
    out_dir: Path,
    tag: str,
    port: int = 18089,
    override_tensor: str | None = None,
    ngl: int = 99,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = (LLAMA_CUDA if backend == "cuda" else LLAMA_VK) / "llama-server.exe"
    cmd = [
        str(exe),
        "-m", str(QWEN_SHARD1),
        "-c", str(ctx),
        "-ngl", str(ngl),
        "-fa", "on",
        "-b", str(batch),
        "-ub", str(ubatch),
        "-t", str(threads),
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
    ]
    if override_tensor:
        cmd.extend(["-ot", override_tensor])
    else:
        cmd.extend(["-ncmoe", str(ncmoe)])
    if load_mode != "auto":
        cmd.extend(["--load-mode", load_mode])
    if backend == "vulkan":
        cmd.extend(["-dev", "Vulkan0"])
    if spec_type != "none":
        cmd.extend(["--spec-type", spec_type])

    stderr_path = out_dir / f"{tag}_server.stderr.txt"
    stdout_path = out_dir / f"{tag}_server.stdout.txt"
    pre_gpu = query_gpu_telemetry()
    pre_ram = query_free_ram_gib()
    t_load0 = time.perf_counter()
    with stdout_path.open("w", encoding="utf8") as fout, stderr_path.open("w", encoding="utf8") as ferr:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=fout,
            stderr=ferr,
        )
        try:
            ready = wait_for_server(port, proc, timeout_s=300)
            load_s = round(time.perf_counter() - t_load0, 2)
            loaded_gpu = query_gpu_telemetry()
            loaded_ram = query_free_ram_gib()
            if not ready:
                rc = proc.poll()
                if rc is None:
                    proc.terminate()
                    proc.wait(timeout=15)
                    rc = proc.returncode
                err_txt = stderr_path.read_text(encoding="utf8", errors="replace")
                return {
                    "tag": tag,
                    "backend": backend,
                    "ready": False,
                    "returncode": rc,
                    "load_s": load_s,
                    "oom": ("out of memory" in err_txt.lower() or "failed to allocate" in err_txt.lower()),
                    "stderr_tail": err_txt[-2000:],
                }

            rows = []
            for rep in range(reps):
                for name, n_gen in workloads:
                    prompt = format_qwen4_off(get_workload_user_prompt(name))
                    g0 = query_gpu_telemetry()
                    t0 = time.perf_counter()
                    resp = post_completion(port, prompt, n_gen)
                    wall_s = round(time.perf_counter() - t0, 3)
                    g1 = query_gpu_telemetry()
                    tim = resp.get("timings", {})
                    content = resp.get("content", "")
                    (out_dir / f"{tag}_r{rep}_{name}.txt").write_text(content, encoding="utf8")
                    row = {
                        "rep": rep,
                        "workload": name,
                        "n_gen_req": n_gen,
                        "wall_s": wall_s,
                        "pre_gpu": g0,
                        "post_gpu": g1,
                        "prompt_n": tim.get("prompt_n"),
                        "prompt_ms": tim.get("prompt_ms"),
                        "pp_tps": tim.get("prompt_per_second"),
                        "predicted_n": tim.get("predicted_n"),
                        "predicted_ms": tim.get("predicted_ms"),
                        "tg_tps": tim.get("predicted_per_second"),
                        "draft_n": tim.get("draft_n"),
                        "draft_n_accepted": tim.get("draft_n_accepted"),
                        "content_preview": content[:200],
                    }
                    rows.append(row)
                    print(
                        f"[{tag} r{rep}] {name:6s} ptok={row['prompt_n']} pp={row['pp_tps']:.2f} "
                        f"tg={row['tg_tps']:.2f} (n={row['predicted_n']}, draft={row['draft_n_accepted']}/{row['draft_n']}) "
                        f"VRAM={g1.get('vram_used_mib')}MiB T={g1.get('temp_c')}C",
                        flush=True,
                    )

            needle_row = None
            if include_needle50k:
                prompt = build_needle_prompt(50000)
                g0 = query_gpu_telemetry()
                t0 = time.perf_counter()
                try:
                    resp = post_completion(port, prompt, 96, timeout_s=2400)
                    wall_s = round(time.perf_counter() - t0, 3)
                    g1 = query_gpu_telemetry()
                    tim = resp.get("timings", {})
                    content = resp.get("content", "")
                    (out_dir / f"{tag}_needle50k.txt").write_text(content, encoding="utf8")
                    needle_row = {
                        "workload": "needle50k",
                        "wall_s": wall_s,
                        "pre_gpu": g0,
                        "post_gpu": g1,
                        "prompt_n": tim.get("prompt_n"),
                        "prompt_ms": tim.get("prompt_ms"),
                        "pp_tps": tim.get("prompt_per_second"),
                        "predicted_n": tim.get("predicted_n"),
                        "predicted_ms": tim.get("predicted_ms"),
                        "tg_tps": tim.get("predicted_per_second"),
                        "draft_n": tim.get("draft_n"),
                        "draft_n_accepted": tim.get("draft_n_accepted"),
                        "recall_amber_falcon": "amber falcon" in content.lower(),
                        "content": content,
                    }
                    print(
                        f"[{tag}] needle50k ptok={needle_row['prompt_n']} pp={needle_row['pp_tps']:.2f} "
                        f"tg={needle_row['tg_tps']:.2f} recall={needle_row['recall_amber_falcon']} "
                        f"wall={wall_s:.1f}s VRAM={g1.get('vram_used_mib')}MiB T={g1.get('temp_c')}C",
                        flush=True,
                    )
                except Exception as exc:
                    needle_row = {"workload": "needle50k", "error": str(exc)}
                    print(f"[{tag}] needle50k ERROR: {exc}", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    err_txt = stderr_path.read_text(encoding="utf8", errors="replace")
    result = {
        "tag": tag,
        "engine": f"llama.cpp-{backend}",
        "backend": backend,
        "ctx": ctx,
        "ngl": ngl,
        "ncmoe": ncmoe,
        "override_tensor": override_tensor,
        "batch": batch,
        "ubatch": ubatch,
        "threads": threads,
        "load_mode": load_mode,
        "spec_type": spec_type,
        "ready": True,
        "load_s": load_s,
        "pre_gpu": pre_gpu,
        "loaded_gpu": loaded_gpu,
        "pre_free_ram_gib": pre_ram,
        "loaded_free_ram_gib": loaded_ram,
        "fa_disabled_warning": "flash attention over k/v rows not supported" in err_txt.lower(),
        "blk40_ignored": "unused tensor blk.40." in err_txt.lower(),
        "rows": rows,
        "needle50k": needle_row,
    }
    (out_dir / f"{tag}_summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mode",
        choices=[
            "smoke",
            "workloads-cuda",
            "workloads-vk",
            "depths-cuda",
            "depths-vk",
            "needle50k-cuda",
            "server-suite",
        ],
        required=True,
    )
    ap.add_argument("--backend", default="cuda", choices=["cuda", "vulkan"])
    ap.add_argument("--ctx", type=int, default=80000)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=37)
    ap.add_argument("--ot", default=None)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--load-mode", default="none", choices=["auto", "none", "mmap"])
    ap.add_argument("--spec-type", default="none")
    ap.add_argument("--include-needle50k", action="store_true")
    ap.add_argument("--workloads", default="mixed,source,code,novel,edit")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="Override destination root directory (protects frozen phase1 archive)")
    ap.add_argument("--overwrite", action="store_true", help="Allow writing into an existing destination directory")
    args = ap.parse_args()

    extra = ["--load-mode", args.load_mode] if args.load_mode != "auto" else None
    out_root = args.out_dir.resolve() if args.out_dir is not None else PAPER_DATA
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "server-suite":
        wl_map = dict(WORKLOADS)
        wls = [(w, wl_map[w]) for w in args.workloads.split(",") if w]
        tag = args.tag or f"{args.backend}_c{args.ctx}_nc{args.ncmoe}_{args.load_mode}_{args.spec_type}"
        out_dir = out_root / f"server_{tag}"
        if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
            raise FileExistsError(
                f"Refusing to overwrite non-empty {out_dir}. Pass a fresh --out-dir/--tag or --overwrite."
            )
        res = run_server_suite(
            args.backend, args.ctx, args.ncmoe, args.batch, args.ubatch,
            args.threads, args.load_mode, args.spec_type, args.reps, wls,
            args.include_needle50k, out_dir, tag,
            override_tensor=args.ot, ngl=args.ngl,
        )
        print(f"Done server-suite ready={res.get('ready')} oom={res.get('oom', False)} load_s={res.get('load_s')}")
        if not res.get("ready"):
            print(res.get("stderr_tail", "")[-1000:])
        return

    if args.mode == "smoke":
        prompt = format_qwen4_off(get_workload_user_prompt("code"))
        res = run_llama_completion(
            "cuda", "code", prompt, 64, args.ctx, args.ncmoe,
            args.batch, args.ubatch, args.threads, PAPER_DATA / "smoke",
            f"smoke_cuda_nc{args.ncmoe}_{args.load_mode}", extra_args=extra
        )
        print(json.dumps(res, indent=2))
        return

    if args.mode in ("workloads-cuda", "workloads-vk"):
        backend = "cuda" if args.mode.endswith("cuda") else "vulkan"
        out_dir = PAPER_DATA / f"workloads_{backend}_c{args.ctx}_ncmoe{args.ncmoe}_{args.load_mode}"
        all_rows = []
        for rep in range(args.reps):
            for name, n_gen in WORKLOADS:
                prompt = format_qwen4_off(get_workload_user_prompt(name))
                r = run_llama_completion(
                    backend, name, prompt, n_gen, args.ctx, args.ncmoe,
                    args.batch, args.ubatch, args.threads, out_dir, f"r{rep}_{backend}",
                    extra_args=extra,
                )
                all_rows.append(r)
                p = r["perf"]
                print(
                    f"[{backend} r{rep}] {name:6s} rc={r['returncode']} oom={r['oom']} "
                    f"ptok={p.get('prompt_tokens')} pp={p.get('pp_tps')} tg={p.get('tg_tps')} "
                    f"T={r['post_gpu'].get('temp_c')}C",
                    flush=True,
                )
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(all_rows, indent=2), encoding="utf8")
        print(f"Saved {summary_path}")
        return

    if args.mode in ("depths-cuda", "depths-vk"):
        backend = "cuda" if args.mode.endswith("cuda") else "vulkan"
        out_dir = PAPER_DATA / f"depths_{backend}_ncmoe{args.ncmoe}"
        depths = [0, 4096, 16384, 32768, 50000, 79000, 100000, 119000]
        rows = run_llama_bench_depths(
            backend, depths, args.ncmoe, args.batch, args.ubatch,
            args.threads, args.reps, out_dir, f"depths_{backend}"
        )
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(rows, indent=2), encoding="utf8")
        print(f"Saved {summary_path}")
        return

    if args.mode == "needle50k-cuda":
        out_dir = PAPER_DATA / f"needle50k_cuda_c{args.ctx}_ncmoe{args.ncmoe}"
        prompt = build_needle_prompt(50000)
        r = run_llama_completion(
            "cuda", "needle50k", prompt, 96, args.ctx, args.ncmoe,
            args.batch, args.ubatch, args.threads, out_dir, "needle50k_cuda",
            timeout_s=1800,
        )
        r["recall_amber_falcon"] = "amber falcon" in (out_dir / "needle50k_cuda_needle50k.stdout.txt").read_text(encoding="utf8").lower()
        (out_dir / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf8")
        print(json.dumps(r, indent=2))
        return


if __name__ == "__main__":
    main()
