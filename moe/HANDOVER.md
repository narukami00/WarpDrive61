# WarpDrive61 • Qwen4 & Harness handover

Last checked 26 December 2026 on the local Windows workstation. Start here, then read [the performance queue](research/qwen4/PERF_QUEUE.md), [the Qwen4 experiment log](research/qwen4/PORT.md), and [the server guide](SERVER.md). The local `moe` branch contains work ahead of GitHub (`7a202e1` committed + unstaged Qwen4 performance push, Native Vision, SSD Prefix Caching, Multi-Chat Projects, `ask_user` + `Auto+` Adaptive Reasoning, Academic/Office Engine, Portable `SKILL.md` system, Studio Document Previews, and Chat Inline Visuals & Python Lab). Use this checkout as the source of truth.

## Resume prompt for the next coding agent

> Continue WarpDrive61 on the local moe branch. Read this handover and [PERF_QUEUE.md](research/qwen4/PERF_QUEUE.md), and check `git status --short` and `git diff --stat` first. On the inference side, the promoted `target/release/warp-qwen4.exe` delivers **310–317 tok/s** cold prefill at 10K–50K, **299.1 tok/s** cumulative cold prefill at 80K (**311.6 tok/s** live over HTTP), **286.5 tok/s** cumulative cold prefill at experimental 120K, **27.0–31.9 tok/s** ordinary 1-token decode, and **31–36 tok/s** (code/prose/long-context) to **62–84 tok/s** (edits/echoes) exact speculative decode via CUDA-graphed `VerifyGraph(n=2..8)` + `<2 ms` DeltaNet rewind + graphed native `blk.40` NextN/MTP (`thresh=0.78`) + Prompt-Copy — verified with `WARP_Q4_VERIFY=1` 0 differing bits, multimodal SSD prefix caching, and native `mmproj` vision. On the harness/UI side, Multi-Chat Projects, upgraded Chat Personas, elastic mode transitions, `ask_user` + `Auto+` Adaptive Reasoning, the full Academic/Office Document Engine (`doc_tools.py` + `office_helpers/*`), Portable `SKILL.md` support (7 built-in + 13 local external skills incl. `rrra-slides` & `cs-lab-report-writer`), Studio Office/LaTeX/XLSX/DrawIO previews, and Chat Inline Visuals + local Python Lab are all implemented and verified end-to-end against live Qwen4. The main remaining harness workstream is the **Goal Mode Dedicated Overhaul + Milestone Pause Gate** (and resuming `PERF_QUEUE.md` when requested). Preserve exact greedy IDs, `WARP_Q4_VERIFY=1` parity, `target/release/warp-qwen4.exe.pre-vision.bak`, `../pascal/src/main.rs`, and pre-existing user sessions in `moe/target/workbench/`.

## Current state and boundaries

- Repo root is `F:\__Projects\_Research\Warp Drive 61`. Work from its `moe` subdirectory in PowerShell 7. A new agent may start in the LM Studio models directory. Open the F drive repo as the working folder or use the normal approval flow if the sandbox requires permission for edits there. Keep that directory for weights only.
- The target is a native Rust and CUDA engine built for Quadro P4000 (Pascal SM 6.1, 8 GiB), Core i7-7820HQ (4 cores, 8 logical CPUs, AVX2), 32 GiB RAM. The stretch goal is 50 generated tokens/s in ordinary generation, with faster prefill, useful 8K–100K context and no quality loss. Count speculative results separately. llama.cpp is a comparison point.
- Qwen4 is the active model. Gemma's dense engine is under `../pascal`. Cyber-Tiel uses the other MoE path and shares CPU experts and worker code. Keep their launchers and defaults working.
- Committed head on local `moe` is `7a202e1` (`perf(qwen4): add bit-exact GPU hot-expert cache, Pascal kernels, PLE prefetch and live profiler`). Prior milestones: `78a4f7d` (prefetch benchmark + handover), `c92fc9f` (grouped experts + SSD shards), `0746b10` (Work recovery), `d466792` (server), `d4b6605` (sparse attention), `c138890` (prefill and fused decode). No merge or push in this handover.
- **Unstaged work on `moe`**: Full Web Server, Pi Coding Harness, and Autonomous Goal & Map Engine upgrades across `coding.py`, `projects.py`, `server.py`, `workbench.py`, `warp-pi.mjs`, `webcheck.py`, `ui/index.html`, `ui/work.html`, `ui/work.css`, `ui/work.js`, `test_pi.mjs`, `test_ui.py`, `test_work_ui.py`, `test_workbench.py`, plus new modules `websearch.py`, `runcheck.py`, `research_tools.py`, and `goals.py`. Pre-existing user edit in `../pascal/src/main.rs` remains untouched — leave it intact. Stage only intended files or hunks; avoid reset, clean, broad staging, forced checkout, or restoring whole files.
- Both pinned Huihui Qwen4-35B-A3B abliterated UD-Q4_K_S GGUF shards are on C, verified against [huihui.json](research/qwen4/huihui.json). Shard 1 (`22,655,508,576` B) is the body and shard 2 (`11,520,258,240` B) is the lookup table. Keep builds and logs in `moe/target` on F. Never change mapped weights or commit models, logs, credentials, user conversations or project data.
- Pre-existing user sessions and test sandboxes in `moe/target/workbench/` (`cherry`, `cherry_blossom`, `tetris`, `Sandbox-31c442`, `Sandbox-362580`, `Sandbox-864500`, `Sandbox-9a751c`, `Sandbox-c9b286`, `Sandbox-efc68c`) should be left intact. Always create fresh temporary directories or new sandboxes for tests.
- **Server status**: **Server stopped**. Port 8787 released and GPU idle (`0` active `warp-qwen4` / `warp-moe` workers, 7,974 MiB VRAM free). Promoted `target/release/warp-qwen4.exe` verified across 50K/80K/100K/120K parity probes, 45/45 Rust/GPU `--include-ignored` tests, `smoke.py`, `bench.py`, `prefix_smoke.py`, `prefix_work.py`, `server_smoke.py`, `recovery_smoke.py`, native `mmproj` vision, and 61/61 Python `test_chat`/`test_workbench` tests. Backups preserved at `target/release/warp-qwen4.exe.pre-perf-push.bak` and `target/release/warp-qwen4.exe.pre-vision.bak`. Recheck GPU availability (`nvidia-smi`) before heavy work; run one model process at a time.

## First five minutes

```powershell
Set-Location -LiteralPath 'F:\__Projects\_Research\Warp Drive 61\moe'
git status --short --branch
git log -5 --oneline
git diff --stat
git diff --cached --stat
Get-PSDrive C,F
nvidia-smi
Get-Process -Name warp-qwen4,warp-moe -ErrorAction SilentlyContinue
python -B research/qwen4/status.py
$dir = Join-Path $env:USERPROFILE '.lmstudio\models\huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF'
$env:WARP_TEST_Q4_HEADER = Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
$env:WARP_TEST_Q4_TABLE = Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
Get-Item -LiteralPath $env:WARP_TEST_Q4_HEADER,$env:WARP_TEST_Q4_TABLE | Select-Object Name,Length
```

Check inherited `WARP_Q4_*` overrides before comparing defaults. Leave API credentials private.

### Build and test

From `moe`, `.\build.bat qwen4` compiles CUDA via NVRTC and builds `target/release/warp-qwen4.exe` with zero warnings. Always verify both default (Cyber-Tiel) and Qwen4 builds after shared changes:

```powershell
cargo +stable-x86_64-pc-windows-gnu test --offline
.\build.bat qwen4
if ($LASTEXITCODE) { throw 'Build failed' }
$testArgs = @('+stable-x86_64-pc-windows-gnu','test','--release','--offline','--features','qwen4','--target-dir','target/qwen4-build')
cargo @testArgs -- --test-threads=1
cargo @testArgs -- --ignored --test-threads=1 --nocapture grouped_expert_parity pascal_parity fused_decode_parity batched_projection_parity sparse_pool_boundaries sparse_selection_and_attention pascal_hot_expert_parity
python -B -m unittest test_chat test_workbench
node --test test_pi.mjs
python test_ui.py
python test_work_stream.py
python test_work_ui.py
```

### Runtime flags and reversible controls

- `--profile` or `WARP_Q4_PROFILE=1`: Opt-in CUDA-event + CPU wall-clock profiler on `stderr` (zero extra `cuStreamSynchronize` barriers; stdout pipe protocol stays clean). Measured profiling overhead: **~0.96–2.0%** on decode/prefill.
- `WARP_Q4_ROUTE_TRACE=<path>`: Writes per-step hex top-8 expert IDs (analyzed by [analyze_routes.py](research/qwen4/analyze_routes.py) or [speculation.py](research/qwen4/speculation.py)).
- `WARP_Q4_HOT_MIB`: Global full-expert GPU hot cache budget. Default is `auto` (trades whole GPU layers for global hot-cache VRAM only while CPU experts fit in available Windows RAM with 2 GiB headroom, and leaves 112 MiB VRAM headroom after `Workspace::new`). Set `0` to disable (exact control), `leftover` to use only leftover VRAM with 0 whole GPU layers traded, or a numeric MiB cap. Tunables: `WARP_Q4_HOT_MAX_UP` (default 32), `WARP_Q4_HOT_EVICT_UP` (default 8), `WARP_Q4_HOT_BURST` (default 128), `WARP_Q4_HOT_ADMIT` (default 2), `WARP_Q4_HOT_MIN_LAYER` (default 0).
- `WARP_Q4_NO_HOT_PREFILL=1`: Disables GPU hot-cache batched prefill dispatch (reverts prefill to CPU `batch_exact`).
- `WARP_Q4_NO_PLE_PREFETCH=1`: Disables Windows `PrefetchVirtualMemory` batching on shard-2 PLE lookups.
- `WARP_Q4_OLD_EXPERTS=1`: Reverts whole-GPU FP32 experts to original `ex12`/`ex13`.
- `WARP_Q4_SPLIT_SHARED=1`: Reverts event-merged `segments[i]` back to separate `shared[i]` graph replay.
- `WARP_Q4_COMPACT_HEAD=1`: Reverts tiled `q4_six_head_v2` back to compact `q4_head`.
- `WARP_Q4_SPIN_US=<us>`: Worker-pool spin before `WaitOnAddress` park (default `0`; see negative result below).
- **25 December performance & speculative controls (all verified 0 differing bits)**:
  - Production defaults (enabled automatically outside `sweep`/`compare`/`profile`, reversible via `=0`): `WARP_Q4_SINGLE_PASS`, `WARP_Q4_FAST_PP_GPU`, `WARP_Q4_STREAM_PP`, `WARP_Q4_PIPE_PP`, `WARP_Q4_GROUPED`, `WARP_Q4_TUNED_MV`, `WARP_Q4_STEAL_DECODE`, `WARP_Q4_TIGHT_TILES`, `WARP_Q4_GROUP_ATTN`, `WARP_Q4_ELASTIC`, `WARP_Q4_ADAPTIVE`, `WARP_Q4_WIDE`.
  - `WARP_Q4_GPU_PCT`: Target total GPU route share during streaming prefill (default `73`, range `40..95`).
  - `WARP_Q4_WORK_SPEC`: Enables unified Prompt-Copy (`rows=24`, 8-tok match) + confidence-gated native `blk.40` NextN/MTP (`k=4`, `thresh=0.78`) in `--worker` mode (default ON unless `=0`; automatically bypassed on multimodal turns where `mpos != at`).
  - `WARP_Q4_SPEC=1` / `WARP_Q4_MTP=1..8`: Opt-in unified speculative / `blk.40` MTP decode on standalone CLI (standalone CLI keeps ordinary 1-token decode as default so `smoke.py`/`bench.py` measure ordinary TG cleanly). Tunables: `WARP_Q4_MTP_THRESH` (default `0.78`), `WARP_Q4_MTP_STATIC=1`, `WARP_Q4_NO_VGRAPH=1`, `WARP_Q4_SLOW_REWIND=1`, `WARP_Q4_PROBE_SPEC=1`.

## Measurements that matter

### 1. Live HTTP server (`live_bench.py`, 32,768 ctx, batch 128, 8 threads, 0 KV cache hits)

One warm-up pair then four alternating 901-token manifest retrieval (`sunflower`) and 43-token Python coding (`REFERENCE`, 64 tokens) requests. Output hashes (`8f398886c326b5f8`, `b15912db78a96600`) matched across all runs.

| Run | Load (s) | Cold 901-tok prefill | Warm median 901-tok prefill | Cold Python decode | Warm median Python decode | Log |
|---|---:|---:|---:|---:|---:|---|
| Earlier HDD body (`c92fc9f`) | 296.42 | — | 63.27 tok/s | — | 18.13 tok/s | `target/before-four.log` |
| Baseline SSD (`c92fc9f` / `78a4f7d`) | 65.33 | 63.02 tok/s | 66.96 tok/s | 16.48 tok/s | 18.76 tok/s | `target/after-four.log`, `target/ssd-repeat.log` |
| **Current default (Exp 1–5B, `auto` hot cache)** | **64.90** | **77.66 tok/s** (+23%) | **107.49 tok/s** (+60.5%, peak 115.5) | **23.18 tok/s** (+41%) | **28.25 tok/s** (+50.6%, peak 28.93) | `target/q4-live-exp5b.log` |

- **Pi Work recovery (`recovery_smoke.py --rows 160`, `target/q4-recovery-exp5b.log`)**: Reused `2,300/2,327` tokens in **0.35 s** vs **23.44 s** cold (was 0.72 s vs 35.64 s — **2.06× faster rewind, 1.52× faster cold 2.3K prefill**). Late edit reused `2,075/2,308` tokens in **2.67 s** vs **22.79 s** cold (was 3.75 s vs 34.98 s). Both matched cold replay.
- **Browser & reasoning (`server_smoke.py --browser`, `target/q4-server-smoke-exp5b.log`)**: Passed 2,637-token retrieval (`Turquoise`), 2,639-token follow-up cache hit (`TURQUOISE`), reasoning budget enforcement, reset, and Playwright Chrome streaming.

### 2. Controlled CLI progression at 32,768 ctx (`batch=128`, 8 threads)

All runs verified `64/64` exact `REFERENCE` greedy tokens on `CODE` and `[38211, 37471, 248046]` (`sunflower`) on `inv901`.

| Stage / Config | Placement (CPU/GPU + Hot slots) | `CODE` cold pp / tg | `inv901` cold pp | `CODE` warm pp / tg | `inv901` warm pp | Unseen `novel_code` pp / tg | Domain-switch `novel_prose` pp / tg | Log |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Baseline (`78a4f7d`, OFF/ON) | 32/8 (0 hot) | 38.28 / 16.67 | 59.62 (15.11s) | 62.50 / 18.84 | 68.36 (13.18s) | ~62 / ~18.5 | ~62 / ~18.5 | `target/q4-base-32k-{off,on}.log` |
| Exp 1+2 (`WaitOnAddress` + PLE prefetch, OFF) | 32/8 (0 hot) | 59.09 / 18.51 | 69.93 (12.88s) | 66.2 / 19.27 | 69.98 (12.88s) | — / 19.01 | — | `target/q4-exp12-32k-off.log` |
| Exp 1–3 (+ Pascal kernels & merged graphs, OFF) | 32/8 (0 hot) | 63.0 / 20.44 | 83.78 (10.75s) | 74.11 / 21.01 | 84.38 (10.68s) | — / 20.73 | — | `target/q4-exp3-32k-{off,on}.log` |
| Exp 1–4 control (`HOT_MIB=0`, OFF) | 32/8 (0 hot) | 64.40 / 19.97 | 85.83 (10.50s) | 76.59 / 21.40–21.70 | 84.06 (10.72s) | 76.40 / 21.23 | 75.94 / 21.08 | `target/q4-exp5b_ctrl0_off.log` |
| Exp 5A leftover (`HOT_MIB=leftover`, ON) | 32/8 (99 hot) | 71.72 / 22.13 | 83.68 (10.77s) | 76.63 / 22.88–23.01 | — | 74.27 / 22.85 | 73.51 / 21.43 | `target/q4-exp5-v2_leftover.log` |
| **Exp 1–5B (`HOT_MIB=auto`, OFF)** | **38/2 (1,635 hot)** | **67.56 / 25.13** | **99.78 (9.03s)** | **109.56 / 27.34–28.02** | **101.18 (8.90s)** | **106.52 / 24.51** | **92.82 / 24.18** | `target/q4-exp5b_auto_off.log` |
| **Exp 1–5B (`HOT_MIB=auto`, ON)** | **39/1 (1,891 hot)** | **67.86 / 24.40** | **103.43 (8.71s)** | **117.07 / 28.72** | **111.08 (8.11s)** | **109.48 / 26.78** | **97.49 / 23.60** | `target/q4-exp5b_auto_on.log` |

### 3. Official CLI verification scripts (default `auto` hot cache, `WARP_Q4_VERIFY=1`)

- **`python -B research/qwen4/smoke.py --tokens 64`**: Coding median prefill **135.93 tok/s**, coding median decode **29.39 tok/s** (peak **30.22 tok/s**), **64/64** reference tokens.
- **`python -B research/qwen4/bench.py --batch 1,128 --repeat 1`** (`WARP_Q4_VERIFY=1`, **0 differing bits** across 17M+ state words on all 3 prompts):
  - `batch=1`: prompt 39 = `23.11 tok/s`, prompt 43 = `29.06` pp / `25.24` tg, prompt 901 = **`31.13 tok/s`**
  - `batch=128`: prompt 39 = `142.54 tok/s` (`81.54 MiB/t`), prompt 43 = **`148.65 tok/s`** pp / **`28.51 tok/s`** tg (`71.44 MiB/t`), prompt 901 = **`173.77 tok/s`** (`50.19 MiB/t`, **2.54× baseline**; warm from preceding `batch=1` pass).
- **`python -B research/qwen4/bench.py --batch 128 --paired-code --repeat 6`** (`WARP_Q4_VERIFY=1`, **0 differing bits** post-prompt and post-generation across all 14 alternating runs):
  - `unfused` (pure CPU decode): pooled **18.72 tok/s**, median prompt **141.18 tok/s**.
  - `fused` (fused + bit-exact hot cache): rates `(29.86, 28.76, 29.73, 30.17, 30.36, 30.11)`, pooled **29.82 tok/s** (**+59.3%**), median prompt **141.56 tok/s**.

## Live profiling, hardware ceilings, and route findings

### Where time goes now (`target/q4-exp5b_auto_on.log`, `CODE_warm1`, 39 CPU / 1 GPU + 1,891 hot slots, `34.805 ms/tok = 28.73 tok/s`)

- `g.run(0..39)`: **22.04 ms/tok** (`19.45 ms` GPU events for DeltaNet/Attn/HC + `2.59 ms` sync/shared-overrun wait).
- `pool.eval` (CPU misses, 76.2% hot-cache hit rate, 417 zero-miss layers): **8.91 ms/tok** (down from `23.07 ms/tok` before hot cache — `reduce = 0.000 ms`).
- `shared_gpu` (shared expert + GPU hot-cache experts, overlapped behind `pool.eval`): **7.16 ms/tok** (`1,019` overruns where CPU finished before GPU); `gpu_idle_gap` dropped from `21.62 ms/tok` down to **`4.44 ms/tok`**.
- `gpu_layers(1)`: **0.76 ms/tok** (`0.72 ms` GPU).
- `head` (`q4_six_head_v2`): **2.87 ms/tok** (`2.85 ms` GPU, ~153 GB/s vs ~163 GB/s P4000 GDDR5 ceiling).
- `hot_pump`: **0.10 ms/tok**; `ple_gather`: **0.02 ms/tok** warm (**0.62–0.81 ms/tok** cold, down from `4.49 ms/tok` before `PrefetchVirtualMemory`).
- **Pure P4000 GPU work sum**: `19.45 + 7.16 + 0.72 + 2.85 = 30.18 ms/tok` (**33.1 tok/s** theoretical GPU-only ceiling at current GDDR5 bandwidth). Ordinary decode is now operating at **87–93% of P4000 GDDR5 saturation**.

### Measured hardware ceilings & route trace (`target/q4-routes-mixed-32k.log`, 385 steps across 4 mixed prompts)

- **i7-7820HQ DRAM ceiling** on the exact 460 MiB 32-layer expert slices (`bench_pool_diag`): 1 thr `33.49 ms` (`14.4 GB/s`), 4 thr `19.62 ms` (`24.6 GB/s`), 8 thr **`18.22 ms` (`26.48 GB/s`)**. CPU alone cannot exceed ~25 ms/step without reducing DRAM bytes.
- **P4000 GDDR5 ceiling**: `mv8` achieves `159–163 GB/s`, `delta` `151 GB/s`, `q4_six_head_v2` `153 GB/s`, `UploadStream` PCIe HtoD `5.2–5.4 GB/s` (`0.36 ms/expert`).
- **Bit-exact DP4A GPU hot kernels (`pascal_hot_expert_parity`)**:
  - Layer 0 (`q4_hot_gu23` 4-register `__byte_perm` LUT + `q4_hot_silu_quant` + `q4_hot_down13`, 8 full experts): **124.9–126.0 µs** (5.2× faster than initial shared-mem LUT `659 µs`), **0/2048 differing bits**.
  - Layer 8 (`q4_hot_gu12` + `q4_hot_silu_quant` + `q4_hot_down13`, 8 full experts): **131.9–140.6 µs**, **0/2048 differing bits** (exact FP64 `(float)exp(-(double)g)` avoids `--use_fast_math` `__expf` quantization boundary flips).
  - Mixed 4-hit / 4-miss across layers 0, 8, 32, 39 via `eval_masked` + `q4_finish_ffn_hot` (exact rank order `0..8`): **0/8192 differing bits (`max_abs_err = 0.000e0`)**.
- **Real Qwen4 route statistics (`analyze_routes.py`)**: Top-8 concentration `24.5%`, top-16 `37.8%`, top-32 `56.2%`, top-64 `77.4%`; inter-token overlap W1 `41.15%`, W4 `59.44%`, W16 `78.70%`, W64 `91.25%`. Speculation oracle traffic on real Qwen4 routes: draft-1 `1.5885` reads/step (58.85% break-even), draft-2 `2.0843` (65.51% break-even).

## Negative results and hazards encountered

1. **Busy-spinning on Windows (`WARP_Q4_SPIN_US=1500`)**: Caused severe 15.6 ms timer-quantum scheduler convoying (`bench_qwen4_prefetch` regressed from `24.8 ms` to `49.2 ms` with `71.5 ms` spikes) when 7 workers spun on an 8-logical-CPU machine. Fixed with lock-free `WaitOnAddress`/`WakeByAddressAll` and default `WARP_Q4_SPIN_US=0` (zero idle CPU).
2. **`q4_mv8_4r` (32-thread / 1-warp small-M `mv8`)**: Slightly slower than `mv8` on `8192×260` (`22.61` vs `22.32 µs`) and `2048×64` (`12.82` vs `9.99 µs`) due to Pascal's 32-blocks/SM cap. Removed.
3. **Prefetch distance sweep (`0B, 2K, 4K, 8K, 16K`)**: `4 KiB` (kept) and `8 KiB` tied on IQ4_XS (`0.065 ms`) and Q4_K (`0.051 ms`); `8 KiB` only slightly edged Q5_K (`0.054` vs `0.061 ms`).
4. **Spilling CPU experts past Windows available RAM (`WARP_Q4_HOT_MIB=3800` -> 40 CPU / 0 GPU = 18.7 GiB)**: Exceeded available Windows RAM (`17.9 GiB`), spilling layers 38–39 to SSD and dropping unseen `novel_prose` to `14.11 tok/s`. Fixed by `auto` mode capping CPU layers against `GlobalMemoryStatusEx` with a 2 GiB safety margin.
5. **Aggressive cache staleness (`stale = 16`, `evict_up = 32`)**: Thrashing evicted 960–1,921 slots per 63 tokens (`58 MiB/tok` continuous DMA), starving DDR4 bandwidth (`leftover` regressed on `novel_prose` from `20.55` to `19.33 tok/s`). Fixed with 64-slot clock-LFU, 128-step frequency decay, 96-step staleness, prefill freq cap 24, and `evict_up = 8` (`14.5 MiB/tok`).
6. **Non-rank-order FP32 summation & fast-math `expf` in hot cache**: Initially caused `7.45e-9` (1-ULP) reassociation and rare `1.58e-4` int8 rounding flips that shifted a `0.032` logit tie at token 12 of cold `CODE`. Fixed cleanly by FP64 `exp(-(double)g)` in `q4_hot_silu_quant` and writing CPU miss ranks directly into pinned `staging_cpu_ex` for exact `0..8` rank-order accumulation in `q4_finish_ffn_hot` and `q4_merge_hot_prefill` — achieving **0 differing bits** and actually *reducing* CPU time by eliminating the CPU reduce loop.

## Web Server, Pi Coding Harness & Autonomous Goal Engine (Unstaged on `moe`)

All harness enhancements below are implemented cleanly in `moe/` without altering Qwen4's inference math, OpenAI wire protocol, or KV prefix reuse. Automated verification passes across all 6 test suites: `test_chat` + `test_workbench` (**49/49 OK**), `test_pi.mjs` (**5/5 pass**), `test_ui.py`, `test_work_stream.py`, and `test_work_ui.py`.

### Architecture & Module Map

| File | Role & Key Capabilities |
|---|---|
| `moe/webcheck.py` | Headless/visible Playwright dynamic browser tester (`browser_check`): desktop (`1280×800`) & mobile (`390×844`) viewports, up to 20 scripted actions (`click`, `fill`, `select`, `press`, `wait`, `eval`), DOM/overflow/overlap audit, Canvas 2D pixel color & frame-diff motion %, SVG shape/animation stats, automatic MV3 `chrome.*` API mocking, PNG screenshot capture (`[WarpShot]`), and binary image asset serving (`.png`/`.jpg`/`.gif`/`.webp`/`.ico`). Note: local Qwen4 GGUF has no `mmproj` vision projector, so rich structured visual telemetry is returned to the model while real PNGs render in the UI. |
| `moe/runcheck.py` | Shell-free dynamic code & extension test runner (`run_test`): `python_unittest` (`python -s -E`), `python_script`, `node_test`, `node_script`, and `extension_validate` (Manifest V3 static/service-worker audit). Writes UTF-8 bytes directly to `stdout.buffer` to prevent Windows `cp1252` crashes. |
| `moe/websearch.py` | Live multi-provider web search (`web_search`: DuckDuckGo, MDN, StackOverflow, Wikipedia) + SSRF-safe HTML-to-readable-Markdown fetcher (`web_fetch`, blocks private/loopback/file URLs). Also powers Chat mode's `#chatWeb` toggle and source chips. |
| `moe/research_tools.py` | Multi-source academic & reference search (`research_search`: arXiv Atom API, Wikipedia API, web; emits `[WarpSearch]` cards) + sandboxed local structured document reader (`read_document`: CSV/TSV column stats & samples, JSON schema, Markdown outline & line slicing, PDF text extraction when `pypdf`/`fitz` is installed). |
| `moe/goals.py` | Persistent **Autonomous Goal, Milestone Map & Research Notebook** store (`GoalStore`, atomically persisted at `<session>/goal.json`). Manages dependency-aware Milestone DAGs (`dependsOn`), Acceptance Criteria with enforced verification gates on `finish_goal` (blocks completion if any milestone is incomplete, any criterion lacks evidence, or `p.inspect()` reports failures), persistent Knowledge Notes (`add`/`search`/`list`/`export_report`), Cycle Journal (last 200 cycles), and crash recovery (`running` → `paused` on server restart). |
| `moe/projects.py` | Draft/base isolation, binary image asset tracking (`.png`/`.jpg`/`.jpeg`/`.gif`/`.webp`/`.ico` up to 512 KiB), tracked file deletion & restore, single-file `revert_file(key)`, selective partial `apply(paths=[...])`, turn-level checkpoints (`save_checkpoint`/`restore_checkpoint`), session `allowedPrefixes`, and per-session `GoalStore` attachment. |
| `moe/workbench.py` | Pi process orchestrator, `command_prefix()` extractor, `AGENTS.md`/`WARP.md`/`CLAUDE.md` project-rule loader, deadlock-free blocking `request_command_approval()` (`once`, `prefix`, `allow_all`, `deny`), `pop_steering()` mid-run steering queue, `handle_goal_ipc()` (`goal-map` / `goal-note`), and multi-cycle `_goal_loop()` (supports `maxCycles` 0..1000, `maxHours` 0..168, periodic Pi session context rotation `freshContextEvery`, consecutive-failure strategy reset at 3 / auto-block at 5, interruptible cooldown, optional `autoApplyMilestone`, live pause/resume/stop/directive edit). |
| `moe/server.py` | Serves `/preview/<session>/<path>` (multi-file HTML + binary images + `.shot/` PNGs), `/favicon.ico`, live `<think>` capture for `_harness` runs (`Worker.live_thought` without modifying Pi's SSE stream), and authenticated loopback IPC endpoints (`/internal/ipc/cmd-approve`, `/internal/ipc/steer`, `/internal/ipc/goal-map`, `/internal/ipc/goal-note`, guarded by per-run `X-Warp-IPC` token). |
| `moe/coding.py` | Tightened Pi compaction `keepRecentTokens = min(6144, context // 8)` (safe at 1K..100K ctx). |
| `moe/warp-pi.mjs` | Pi extension registering `delete_file`, `rename_file`, approval-gated `run_command` (stripped secret env vars, Windows `taskkill /T /F` tree cleanup), `browser_check`, `run_test`, `web_search`, `web_fetch`, `research_search`, `read_document`, `goal_map`, `goal_note`, pure-Node `grep` fallback when `rg` is absent, and non-blocking mid-run steering drain in `tool_result`. |
| `moe/ui/index.html`, `work.html`, `work.css`, `work.js` | Icon-first toolbar & inspector, user-bubble prompt actions (`Undo prompt`, `Reuse`, `Copy`) directly under the user's message in both Chat and Work, subtle boxless clickable `Thinking…` / `Thought · N tokens` disclosure, `#approvalBanner`, `#mentionMenu` (`@file` autocomplete), per-file selective Apply checkboxes & Revert buttons, inline PNG preview, `#shotDialog` lightbox, `4096` thinking option, `12,288` default max output, multi-tab `BroadcastChannel` sync, and the Phase 2 **Goal & Map Mission Control UI** (`#goalOpen`, `#goalBanner`, `#goalPanel` with Map / Notes / Journal tabs, Pause/Resume/Stop, live directive input, and `GOAL_REPORT.md` export). |

### Live 100K Context Harness Telemetry (Quadro P4000, `--ctx 102400`)

- **Memory & placement at 100K ctx**: Loads in `61.5–79.1s`, `39 CPU / 1 GPU` (or `38/2`) + `832–1,088` hot-expert VRAM slots (`1,508–1,972 MiB`), leaving comfortable VRAM headroom with **zero compaction thrashing** (vs 32K ctx which compacted 4× on multi-file tasks).
- **4-turn Solar System & Orbital Sandbox (`Sandbox-9a751c`)**: Reached `81.9K` prompt tokens with **98–99.7% KV cache reuse**, `20.0–22.2 tok/s` decode, **0 compactions**, live `web_search` + `run_test` + desktop/mobile `browser_check` screenshots.
- **2-turn Sunny Flappy Bird (`Sandbox-c9b286`)**: Built 6 files including a Node-generated 32×32 `favicon.png`, deleted the temporary script with `delete_file`, verified interactive command approval (`Always allow "node"` → `Allow all` → auto-approved re-runs), 13/13 unit tests, `@file` autocomplete, live mid-run steering (`POST /control/steer`), Turn 2 `browser_check` with binary PNG serving (0 errors), and user-bubble `Undo prompt` (`POST /control/rewind`). Sustained `18.3–23.2 tok/s` with **99.0–99.7% KV cache reuse** up to 22.2K tokens.
- **Live 6-cycle Autonomous Goal (`Sandbox-efc68c`, `Sorting Algorithm Benchmark & Visualizer`, `51.9m`, 88 tool calls across 6 cycles, 2 automatic fresh-context rotations)**:
  - **What succeeded end-to-end**: Cycle 1 planned the 3-milestone dependency map (`M1`→`M2`→`M3`), ran live `research_search` + `web_fetch` (Wikipedia), persisted 2 cited research findings (`N1`, `N2`) in `goal_note`, completed `M1` and verified `C1`. Cycles 2–6 ran completely unattended with `commandPolicy=allow_all` (0 approval interruptions), automatically rotated Pi context on Cycles 3 & 5 (`freshContextEvery=2`), accepted live mid-run human directives via `#goalDirectiveInput` (`POST /control/goal_edit`), built all 5 visualizer/benchmark files (`algos.js`, `bench.mjs`, `index.html`, `styles.css`, `app.js`), ran `node bench.mjs` producing a valid 36-row `bench_results.csv` (all 6 algorithms `correct=yes`), inspected `bench_results.csv` with `read_document`, passed `browser_check` on `index.html` (`🌈 Cheerful Sorting Visualizer`, 0 errors, animated bar chart screenshot), exported `GOAL_REPORT.md` (4,683 chars), and cleanly paused at `maxCycles=6` with `Resume` ready. Sustained `19.1–23.8 tok/s` decode and **97–99.7% KV reuse** up to 35.6K tokens.
  - **Real harness edge cases uncovered & fixed during this live run**:
    1. *Prefixed duplicate criteria*: Pi passed `"C1 Research..."` to `goal_map(set_plan)`, creating duplicate `C4`/`C5`/`C6` rows. Fixed in `goals.py` by stripping leading `C\d+[:.\s-]` prefixes during dedup (covered in `test_workbench`, 29/29 OK).
    2. *Stall detection*: `noProgressStreak` previously treated any `tools > 0` cycle as progress; fixed in `workbench.py` + `goals.py` to track milestone/criterion/note advancement and inject a `RECOVERY / STALL NOTICE` after 2 stagnant cycles.
    3. *Goal cycle call reserve*: stopped withholding 25% of calls in a single-turn repair reserve during Goal cycles (`workbench.py`), since the multi-cycle loop already handles retries across cycles.
    4. *Multi-`<function>` XML batching, typed parameter coercion & Verification Grace Cycle*: Cycle 6 hit `Malformed tool JSON at line 1, column 1` right on `maxCycles=6` when batching `goal_map` calls. Fixed in `chat.py` (supports multiple `<function=...>` blocks inside one `<tool_call>`, accepts case-insensitive `True`/`False` booleans and comma-separated string arrays, and includes the offending parameter name & expected type in errors), `goals.py` + `warp-pi.mjs` (added batch `verify_criterion(items=[...])`), and `workbench.py` (grants **1 automatic Verification & Close-out Grace Cycle** past `maxCycles` when near completion or verifying, stopping cleanly right after verification).

## What to do next, in order

### Track A — Qwen4 Inference Engine (toward 40–50 tok/s)

1. **Rebaseline long context (30K / 50K / 100K) and check sparse attention scaling**:
   Run `..\start-pascal-qwen4.bat --ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97` (budget ~15–20 min with the new 2× faster prefill). Verify `auto` hot-cache VRAM allocation at 100K ctx (~832–1,300 hot slots after KV + sparse) and confirm zero differing replay logits (`diff == 0`) and `recall=true`.
2. **Speculative decoding / MTP / prompt-copy drafting (the path toward 50 tok/s)**:
   Ordinary decode is already at `28–30 tok/s` vs `33.1 tok/s` pure P4000 GDDR5 ceiling, so crossing 40–50 tok/s on P4000 requires multi-token verification (speculative decoding).
   - First inspect shard 1 / shard 2 GGUF metadata for `blk.40.*` MTP tensors (note `resident()` already skips `blk.40.*`, suggesting MTP weights may be present in the GGUF!).
   - Prototype greedy prompt-copy n-gram drafting (huge win on code edits / Pi Work!) and/or MTP-based draft-1 / draft-2 verification using our existing batched prefill/verification kernels, with exact rollback of recurrent, PLE conv, KV, and sparse tail state on rejection. Report ordinary and speculative tok/s separately.
3. **Remaining P4000 GDDR5 / launch overhead (`19.5 ms/tok` DeltaNet/Attn/HC)**:
   - Look at `g.run(0..39)` wall (`22.04 ms`) vs GPU (`19.45 ms`): ~`1.5–2.0 ms/tok` comes from `shared_gpu` overruns (`~1,000`/63 steps when CPU has 0–1 misses) plus `64 KiB` pinned `cpu_ex` upload even on 0-miss layers. Conditionalizing the `cpu_ex` copy (or skipping CPU dispatch/upload on 0-miss layers via a lightweight non-graph fast path or per-miss async copy) could reclaim ~`0.5–1.0 ms/tok`.
   - Profile whether `q4_mv8` / `delta` (`13.7 ms/tok` across 28 DeltaNet layers = `0.49 ms/layer`) can fuse `hc_attn` or `ssm_beta_alpha` with `attn_qkv_gate` to cut kernel launch overhead and intermediate activation traffic.

### Track B — Web Harness & Autonomous Goal Engine Roadmap

1. **Commit the unstaged harness upgrades cleanly** (once the user gives the go-ahead): split into clean logical commits (Dynamic testing + Web Search, Phase 1 UI/Commands/File Ops, Phase 2 Autonomous Goal & Research Engine), keeping `../pascal/src/main.rs` untouched.
2. **Git-aware Work & Autonomous Goal isolation**: add optional `git_status`, `git_diff`, `git_log`, and per-goal isolated branch/worktree checkpointing so multi-day coding goals produce clean milestone commits with trivial rollback.
3. **Independent Critic / Verifier Gate before `finish_goal`**: add an optional fresh-context read-only + test Critic cycle that audits the draft against every acceptance criterion (running tests and inspecting diffs) before accepting `finish_goal`, reducing self-grading bias on week-long runs.
4. **Deeper Research & Data Tooling**:
   - Install `pypdf` or `pymupdf` in the Python environment so `read_document` extracts multi-page PDFs out of the box.
   - Add Semantic Scholar / Crossref DOI citation lookup + BibTeX export to `research_tools.py`, plus a lightweight local SQLite FTS5 cross-session Knowledge Base so multi-week research goals can query findings across multiple sessions.
5. **Unattended Long-Run UX & Notifications**:
   - Add optional Windows desktop notifications / webhook pings when a multi-day goal completes, blocks, or requests command approval.
   - Add interactive milestone editing/reordering (drag or click to add/skip/reopen a milestone) and an interactive SVG DAG view for complex 10+ milestone maps.
6. **True Multimodal Vision, UI Design & 3D Graphics Self-Critique (for ALL Work Projects — both normal Build turns and Autonomous Goals; keep Chat lightweight/out of scope)**:
   Upstream Qwen4-35B-A3B is natively multimodal via a companion `mmproj-*.gguf` vision encoder, but currently no `mmproj` is downloaded locally and `warp-qwen4.exe` / `server.py` are text-only. Because normal Work Build sessions and Autonomous Goals share the same `browser_check` tool (`webcheck.py` + `warp-pi.mjs`), wiring visual inspection at the Work/Project layer enables pixel-level UI design, SVG illustration, and 3D Three.js modeling with iterative visual self-correction in both interactive Work projects and multi-cycle Goals:
   - **Upgrade `webcheck.py` for 3D WebGL & multi-view/component inspection**:
     - Enable SwiftShader software WebGL in headless Chrome (`--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader`) and support local Three.js / asset vendoring (or an opt-in trusted CDN allowlist) so 3D WebGL scenes render reliably in draft checks.
     - Compute color histograms, contrast/blank-region checks, and before/after frame-diff motion directly from the **rendered PNG bytes** rather than `canvas.getContext('2d')` (which returns `null` for WebGL/Three.js canvases), so WebGL, Three.js, SVG, CSS, and 2D Canvas all get full visual telemetry.
     - Add a `screenshot` action type inside `browser_check` supporting `selector` element-crop captures and camera-orbit hooks (`eval` to rotate/pan a Three.js camera → capture `front.png`, `side.png`, `top.png`, `wireframe.png`, `closeup_part.png` in a single inspection pass).
   - **Native `mmproj` Vision in `warp-qwen4.exe` + `server.py` + `warp-pi.mjs` (best unified path)**:
     - Fetch the matching Qwen4 `mmproj` GGUF and verify SHA-256 alongside `huihui.json`.
     - Implement the ViT vision encoder + multimodal projector pass in `warp-qwen4.exe` (run ViT on CPU or reuse temporary GPU scratch before prefill so it does not shrink the `auto` hot-expert VRAM cache) and inject vision patch embeddings at image placeholder positions during prefill.
     - Parse OpenAI `content: [{type: "image_url", ...}]` blocks in `server.py` and return base64 PNG image blocks directly from `browser_check` in `warp-pi.mjs` (preserving KV prefix caching for prior text turns).
   - **Fast Near-Term Vision Critic Sidecar (no CUDA ViT required)**:
     - Add an optional Vision Critic hook inside `browser_check` (toggleable in Work Controls and inherited by Goals) that sends the multi-angle / component-crop PNGs plus the task/Goal aesthetic criteria to a lightweight local VLM sidecar (e.g., `llama-server` with `mmproj` on CPU) or an optional external vision API, returning concrete visual defect critiques (proportions, geometry clipping, lighting/contrast, typography/spacing, alignment) straight back into Pi's next step or Goal cycle.

## Reproduce the important checks

```powershell
# CLI parity & throughput
python -B research/qwen4/smoke.py --tokens 64
python -B research/qwen4/bench.py --batch 1,128 --repeat 1
python -B research/qwen4/bench.py --batch 128 --paired-code --repeat 6
..\start-pascal-qwen4.bat --ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97

# Live HTTP server (from moe, when port 8787 and GPU are free)
$base = 'http://127.0.0.1:8787'
$headers = @{'X-Warp-Control'='shutdown'}
if ($env:WARP_API_KEY) { $headers.Authorization = "Bearer $env:WARP_API_KEY" }
if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains 8787) { throw 'Inspect existing listener first' }
$launcher = (Resolve-Path ..\start-pascal-qwen4-server.bat).Path
$job = Start-Process -FilePath $launcher -ArgumentList '--no-browser' -WindowStyle Hidden -PassThru
# Poll Invoke-RestMethod "$base/health" -Headers $headers until status -eq 'ready', then run:
python -B research/qwen4/live_bench.py
python -B research/qwen4/recovery_smoke.py --rows 160
python -B research/qwen4/server_smoke.py --browser
# Always stop cleanly when done:
$health = Invoke-RestMethod "$base/health" -Headers $headers
if ($health.model -eq 'qwen4' -and $health.status -eq 'ready' -and !$health.working -and !$health.changing -and !$job.HasExited) {
    Invoke-RestMethod "$base/shutdown" -Method Post -Headers $headers
}
```

## Acceptance criteria

- Fix one variable per test; preserve raw logs in `moe/target/` under clear names.
- Never truncate context, reduce top-k, requantize, skip experts, or relax parity checks. Preserve greedy IDs, `WARP_Q4_VERIFY=1` bit-exact state, and Pi Work recovery.
- Keep worker `stdout` strictly for its pipe protocol; put opt-in profiling on `stderr`.
- Keep changes on local `moe`; preserve the user's pre-existing edits; ask before publishing or merging.

## 25 December update — 300 tok/s Cold Prefill & 50K–120K Decode / Native `blk.40` MTP Push

Full benchmark tables, ablation history, and reproduction commands are recorded at the top of [PERF_QUEUE.md](research/qwen4/PERF_QUEUE.md). Key verified results on the promoted `target/release/warp-qwen4.exe` (Quadro P4000 8 GiB, i7-7820HQ 4C/8T, 32 GiB RAM, `WARP_Q4_VERIFY=1` 0 differing bits):

| Context `--ctx` | Probe depth | 10K cold PP | Cumulative cold PP | Ordinary TG | Exact Speculative `spec` TG | Parity |
|---:|---:|---:|---:|---:|---:|---|
| 50,000 | 49,900 | 317.09 tok/s | **310.06 tok/s** | **24.13 tok/s** | **35.30 tok/s** (+46.3%, 70.8% MTP) | `recall=true`, `diff=0`, `exact_match=true` |
| 80,000 | 50,000 | 316.03 tok/s | **309.74 tok/s** | **23.72 tok/s** | **33.32 tok/s** (+40.5%, 67.8% MTP) | `recall=true`, `diff=0`, `exact_match=true` |
| 80,000 | 79,900 | 316.03 tok/s | **299.10 tok/s** | **23.92 tok/s** | **34.14 tok/s** (+42.7%, 70.5% MTP) | `recall=true`, `diff=0`, `exact_match=true` |
| 120,000 | 100,000 | 314.90 tok/s | **294.36 tok/s** | **23.52 tok/s** | **30.30 tok/s** (+28.8%, 64.8% MTP) | `recall=true`, `diff=0`, `exact_match=true` |
| 120,000 | 119,900 | 314.90 tok/s | **286.49 tok/s** | **23.45 tok/s** | **32.60 tok/s** (+39.0%, 68.1% MTP) | `recall=true`, `diff=0`, `exact_match=true` |

- **80K paired short/medium benchmarks** (`t78.log`, `smoke.py`, live HTTP `server.py --ctx 80000`):
  - Cold PP: `mixed` (3.4K) **291.4–293.5 tok/s** (up from 177.2), `source` (1.7K) **280.5–286.0 tok/s** (up from 152.6), live HTTP 3.2K **311.6 tok/s**.
  - Ordinary 1-token TG: `mixed` **27.02**, `source` **27.71**, `echo` **30.66**, `smoke.py` warm coding median **31.91 tok/s** (`64/64` exact reference).
  - Unified `spec` TG (Prompt-Copy + confidence-gated `blk.40` MTP, `thresh=0.78`): `code` **36.37**, `novel` **33.54**, `source` **31.54**, `mixed` **30.68**, live HTTP **33.68**, `echo` **61.95–63.38**, `edit` **76.83–84.11 tok/s**.
- **Next**: Return to Web/Pi Harness testing & enhancements (see harness roadmap above and `harness_audit_and_overhaul_plan.md`). Optional future engine win: warm `blk.40` MTP KV on the final 64–128 prompt tokens to lift long-context `source`/`mixed` acceptance from ~58% → ~75%+.

## 22 December continuation after 7a202e1

**Resume performance here** — [paused queue with exact commands, logs and gates](research/qwen4/PERF_QUEUE.md).

Performance work is paused for Pi and Orchard Observatory. Local changes remain unstaged. Use the existing launcher binary (7a202e1) for the live Pi test. Do not overwrite it with an untested build. Earlier headings describe the original handover.

| Tokens | Baseline prefill | Sparse candidate prefill | Baseline decode | Sparse candidate decode |
| ---: | ---: | ---: | ---: | ---: |
| 30,000 | 79.83 | 81.89 | 17.19 | 20.28 |
| 50,000 | 75.43 | 78.56 | 19.80 | 18.56 |
| 100,000 | 68.64 | 76.68 | 18.69 | 18.74 |

Rates in tokens/s. Same context 102400, batch 128, 38 CPU and 2 GPU layers, auto 832 hot slots. Baseline auto selected two layers, candidate pinned two for comparability. Both passed recall and all 248,320 suffix logits matched single-step replay at all three lengths. The 100K prefill took 1,304.166 s versus 1,456.865 s. These are single growing-prefix runs with background CPU load. Decode samples are only 96 steps. Avoid claiming a general decode gain. Logs in `target/q4-7a202e1-100k-auto.log` and `target/q4-tile-100k-auto.log`. Candidate binary in `target/warp-q4-tile.exe`.

See [PORT.md](research/qwen4/PORT.md) for paired results and flags. CLI-only 24-row prompt-copy averaged 65.54 versus 26.04 tok/s on a mostly unchanged edit, no gain on fresh code. 399 audited rows matched all logits. CPU rank-span copies won six pairs at 29.71 versus 28.81 ordinary tok/s. Last ten Pascal tests passed **before** subsequent experimental changes. Source since that binary adds worker prompt-copy (opt-in), selects range upload by default and adds grouped launches (opt-in). These latest changes only passed cargo check. The follow-up build, GPU tests, grouped benchmark and worker smoke were cancelled before starting for the user's priority change. Before enabling any new build, use compile.py --qwen4 and the separate Cargo Qwen4 target above, run both suites and all prior GPU checks plus compare_sparse_selector, compare_sparse_scores, grouped_decode_parity. Run copy_bench.py --grouped, repeat paired copy tests, and run `python -B research/qwen4/copy_worker_smoke.py --browser --recovery` against the candidate with the server stopped. Never run a second model concurrently. Native MTP remains future work.

Work additions are described in [SERVER.md](SERVER.md). Real Pi with scripted replies passed the fresh read-only gate and screenshot lightbox. Vision was tested with a protocol fixture only. No real vision service was running. Preserve all prior unstaged changes and sessions.

## 22 December Evening Continuation — Work-Mode Director Overhaul + Native Qwen4-35B-A3B Multimodal Vision ("GOAT Path")

### 1. Work-Mode Overhaul ("Harness-as-Director") & Baseline Benchmarks (COMPLETED)
- Built the 4-pillar Guided Work Mode to give Qwen4 structured upfront direction and deterministic + visual polish loops:
  - [`director.py`](director.py): task domain classifier (`svg`, `3d`, `game`, `extension`, `web_ui`, `code`), `should_guide` (`off | auto | always`), adaptive `phase_reasoning_budget`, domain craft standards, streaming zero-tool Architect Blueprint (`request_blueprint`), native visual critique (`request_visual_critique`), deterministic `audit_visual_report`, and `build_polish_prompt`.
  - [`webcheck.py`](webcheck.py): standalone `.svg` preview rendering (`__warp_svg_preview__.html`); SVG `getBBox()` spatial audit excluding `<defs>/<clipPath>/<mask>` and full-bleed background `<rect>`, naming exact `textOverlapPairs`; 3D `window.__inspect` `auto_views=True` (up to 3 camera angles) + `sceneBounds` clipped/floating detection; SwiftShader/Chrome sandbox noise filtering.
  - [`warp-pi.mjs`](warp-pi.mjs): `.min.js` >64 KiB read/grep non-terminating guard returning extracted `bundled_apis()`; `auto_views` & `.svg` support; **native PNG image attachment** directly in `browser_check` tool results when `WARP_PI_NATIVE_VISION=1`.
  - [`workbench.py`](workbench.py), [`goals.py`](goals.py), [`ui/work.html`](ui/work.html), [`ui/work.css`](ui/work.css), [`ui/work.js`](ui/work.js): `guidedMode`, `polishPasses`, Stage 1 Architect Blueprint + Stage 3 Inspect→Polish loop (with cached Pass-1 check reuse in `self._turn_checks`), paraphrase-aware criterion dedup, boxless collapsible `.piBlueprint` disclosure, standalone `.svg` Live Preview, and `4096` thinking / `16384` max-output controls.
  - Reproducible A/B harness in [`research/harness_bench/`](research/harness_bench/).
- **Archived Before-Native-Vision A/B Baselines** (using the CPU Qwen3.5-2B sidecar):
  - **Benchmark A (`svg_astrolabe`)** (`target/harness-bench/20261222-145117/`): Legacy `70/100` (`1200s`, 16 calls, 4 issues) vs Guided `95/100` (`1178s`, 7 calls, 0 issues; Polish Pass 1 added 60 bezel beads, 12 engraved zodiac glyphs, layered central boss, 8 rhumb lines). Remaining micro-bugs missed by the blind 2B sidecar: bottom inscription sitting on ticks, alidade crossing `30`/`210`.
  - **Benchmark B (`3d_bonsai`)** (`target/harness-bench/20261222-153427/`): Legacy `75/100` (`578s`, 7 calls) vs Guided `93/100` (`1501s`, 33 calls, 0 issues, 10 clean modular `src/*.js` files + `hero/side/closeup` HUD). **Why we pivoted to Native Vision**: the CPU Qwen3.5-2B sidecar repeatedly lied *"No visible defects, richly layered"* while the actual render had an upside-down tapered pot, clipped top canopy, giant rectangular confetti petals, and 4 tight meatball foliage clumps.

### 2. True Native Multimodal Vision in `warp-qwen4.exe` + Full Server/Harness Stack (COMPLETED & VERIFIED)
- **Official Qwen4 Vision Projector**: `F:\AI Models\WarpDrive-Vision\Qwen4-35B-A3B\mmproj-F16.gguf` (`899,283,200` bytes, 334 tensors, 447M params, `qwen3vl_merger`, `patch_size=16`, `spatial_merge_size=2`, `27` ViT blocks, `1152 -> 4608 -> 2048` projection, `is_deepstack_layers = [False]*27` so vision enters purely at the input embedding layer).
- **Backup binary preserved**: `target/release/warp-qwen4.exe.pre-vision.bak` (pre-vision binary before rebuild).
- **CPU PyTorch ViT Encoder ([`qwen4_vision.py`](qwen4_vision.py))**:
  - Loads `mmproj-F16.gguf` directly into RAM (~1.2s load, **0 GiB GPU VRAM** — keeps all 8 GiB P4000 VRAM for KV + hot-expert cache).
  - Exact `qwen3vl` math: `smart_resize` (factor `32`), dual-Conv2D temporal merge (`v.patch_embd.weight + v.patch_embd.weight.1`), `48×48` bilinear `align_corners=True` position embedding interpolation, 2×2 spatial merge permutation, 2D Vision RoPE (`theta=10000`, `mrope_sections=[18,18,18,18]`), 27 pre-LN GELU-tanh ViT blocks, `v.post_ln`, and `mm.0 -> GELU -> mm.2` merger MLP.
  - **Numerically cross-verified against `llama-mtmd-debug.exe`** (`256×256` checkerboard): matched to **4 decimal places (`<= 1e-4`) across all 64 output tokens** on the first run (`1.31s` on 4 physical cores; ~10s for 476-token `28×17` full screenshots, LRU-cached).
- **Native Engine Multimodal Prefill + 3D IMRoPE (`qwen4.cu`, `src/qwen4/decode.rs`, `prefill.rs`, `sparse.rs`, `probe.rs`, `copy.rs`, `src/worker.rs`)**:
  - Added Qwen4 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`, matching `llama.cpp` `GGML_ROPE_TYPE_IMROPE`): `q4_heads_decode`, `q4_heads_mrope`, `qsa_query_mrope`, `qsa_pool_mrope`, `qsa_pool_decode`, plus dual `[at, mpos]` tracking in `q4_expand` / `Runner` / `probe::Checkpoint` / `copy::verify`.
  - Every image token feeds `248056` (`<|image_pad|>`) through the unchanged PLE shard-2 hash table, injects its `2048`-dim FP32 embedding during prefill, uses 3D `(m0, m0+y, m0+x)` RoPE coordinates, and advances logical `mpos` by `max(nx, ny)` while KV slots advance contiguously by `nx * ny`.
  - Backwards-compatible binary worker pipe extension (`seq limit text_bytes requested [n_images]\n`) with content-addressed markers `\x01V\x01I<sha16>,<nx>,<ny>;\x01W` and a 64-image worker cache so follow-up turns hit **KV prefix cache without re-uploading or re-prefilling earlier images**.
- **Server, Chat UI & Work/Goal Integration (`chat.py`, `server.py`, `warp-pi.mjs`, `workbench.py`, `director.py`, `ui/index.html`, `ui/work.js`)**:
  - `chat.prompt_mm()` and `server.py` (24 MiB request limit, `/health` reports `"nativeVision": true`) accept OpenAI `image_url` (`data:image/...;base64,...`) and `image` blocks in `user` and `tool` messages on Qwen4 (while non-Qwen4 stays text-only).
  - **Chat UI (`ui/index.html`)**: full native multimodal support — attach images via `#attach` file picker, drag-and-drop, or `Ctrl+V` clipboard paste (up to 4 images/msg, auto-downscales >1280px cleanly), compact thumbnail chips in `#files`, live multimodal `/v1/token-count`, clickable `.userImgs` thumbnails in user bubbles (opens `#shotDialog` lightbox), Undo prompt restoring attached images back into composer, compaction placeholder handling, and `localStorage` quota fallback.
  - **Work & Goal UI (`workbench.py`, `warp-pi.mjs`, `ui/work.js`)**: sets `"input": ["text", "image"]` in Pi's `models.json`, sets `WARP_PI_NATIVE_VISION=1` (disabling the slow/blind 2B sidecar automatically), updates Work/Goal labels & capability hints to show `Tests + Vision` / Native Qwen4 Vision, and uses `director.request_visual_critique()` for Stage 3 Polish / `complete_views`.
  - `warp-pi.mjs`'s `browser_check` attaches up to 3 rendered PNG screenshots directly as Pi `image` content blocks in its tool result (and Pi's built-in `read` tool can also read local PNG/JPEG files in the project folder as image blocks) — Qwen4-35B-A3B ITSELF inspects every screenshot in Build, Guided Polish, and Autonomous Goal modes without any external vision critic.
- **Verification Results (ALL GREEN)**:
  - `cargo +stable-x86_64-pc-windows-gnu test --offline --features qwen4 --target-dir target\qwen4-build`: **17/17 passed**.
  - Strict text-only parity (`WARP_Q4_VERIFY=1`, `--batch 1,128` on rebuilt `warp-qwen4.exe`): **`Checked 17011200 prompt state words` → 0 differing words**, greedy output exact (`149.3 tok/s` prefill, `28.5 tok/s` decode).
  - Live worker multimodal smoke test (`target/test_native_vision.py`):
    - On `3d_bonsai_guided`: immediately spotted top/bottom cropping, floating pot, rigid geometric frustum, massive flat 2D square petals falling in a vertical column, and on cached follow-up (`812/845` cached tokens, `0.64s` prefill, `22.2 tok/s` decode) answered *"The pot is dark green, and its rim is narrower than its base."*
    - On `svg_astrolabe_guided`: read every degree/cardinal label (`0..330`, `N/E/S/W`), caught *"STROLABUM" (partially cut off)*, and caught the brass pointer crossing `30°` and `210°` (`7.78s` warm prefill = `70.5 tok/s`, `24.4 tok/s` decode).
  - Live HTTP end-to-end `server.py` test (`POST /v1/chat/completions` with base64 PNG): `nativeVision: true`, Turn 1 spotted flat disconnected square petals + shadow mismatch (`526` prompt tok), Turn 2 hit **`611/640` cached tokens** and answered *"Narrower than its base."*
  - Full offline suite: **79/79** Python unit tests (`test_chat`, `test_workbench`, `test_goal_contracts`, `test_visual_review`, `test_work_isolation`, `test_director`), **6/6** `test_pi.mjs`, `test_ui.py`, `test_work_stream.py`, `test_work_ui.py` — ALL PASSED.
  - Server is cleanly stopped; GPU VRAM is free.

### 3. Immediate Next Steps for the Next Agent (User's Active Request!)
1. **Run the user's first Native-Vision Creative SVG Benchmark — "Pelican Riding a Bicycle"**:
   - User's exact request: *"a pretty simple SVG test, but don't make the SVG too geometric. I'm thinking say a pelican riding a bicycle. It has to be really good-looking, really creative, really interesting-looking. May animate it as well, whatever. You should increase the thinking tokens to 4096. 512 is not enough. And output token limit you should increase to 15,000."*
   - Launch `..\start-pascal-qwen4-server.bat --no-browser` (verify `/health` has `"nativeVision": true`), run in Work Mode (`guidedMode="always"`, `polishPasses=1`, `budget="4096"`, `tokens=15000`, `steps=28`, `minutes=25`), inspect the rendered SVG screenshot(s) directly, and evaluate how Qwen4's native eyes catch & fix artistic/anatomical/composition flaws during `browser_check` + Polish Pass 1!
2. **Re-run `3d_bonsai` and `svg_astrolabe` Benchmarks with Native Qwen4-35B Vision** (using `budget="4096"`, `tokens=15000` or comparing directly against the archived 2B-blind baselines in `target/harness-bench/20261222-145117` and `20261222-153427`) to measure the visual quality leap on both 2D vector and 3D Three.js tasks.
3. **Optional Speed Tune for Native Vision**:
   - `WARP_Q4_IMAGE_MAX_TOKENS` defaults to `512` (~10s CPU ViT encode per unique screenshot, cached by SHA-256). Test whether `384` (~6.5s) or `512` (~10s) gives the best detail-vs-latency sweet spot on fine UI/SVG micro-text.
4. **Keep paused perf work & existing edits safe**: Preserve `research/qwen4/PERF_QUEUE.md`, `target/release/warp-qwen4.exe.pre-vision.bak`, and `../pascal/src/main.rs` untouched until perf work resumes.

## 25 December Continuation — 5-Track Harness Overhaul, Multimodal SSD Prefix Caching, Live Mid-Run Reasoning & 4 Feature Packs

### 1. Summary of Completed Upgrades (ALL IMPLEMENTED & VERIFIED)
Based on a full audit of historical workbench sessions (`cherry`, `car` GTA/3D open-world, physics sims, benchmark runs — documented in the audit plan), we executed a 5-track harness + Rust engine overhaul alongside live mid-run reasoning and 4 parallel UI/engine feature packs:

- **Track 1 — Adversarial Visual Craft Standards & Goal Gates** ([`director.py`](director.py), [`goals.py`](goals.py), [`workbench.py`](workbench.py), [`ui/work.html`](ui/work.html), [`ui/work.js`](ui/work.js)):
  - Added `director.visual_craft_rubric(domain)` (5-pillar 1–10 Adversarial Art-Director rubric explicitly rejecting untextured flat planes, primitive `BoxGeometry` cars, lollipop `SphereGeometry` trees, broken joints, and unstyled defaults); wired into `build_polish_prompt()`, `goals.build_cycle_prompt()`, and `_review_goal()`.
  - Updated `goals.default_budget()` (`cycleMinutes: 20 → 45`, `freshContextEvery: 3 → 8`, added `2048` budget option), wired `record_visual(..., native_vision=True)` so Goal cycles record native-vision captures without legacy sidecar critique, and updated `set_plan` to downgrade premature bulk `status="done"` on new/pending milestones to `"in_progress"`.
  - Mid-cycle `steer` during an active Goal now persists directives into `goal.directives`; `_review_goal()` attaches up to 4 latest rendered PNGs via `references` under Native Vision.
- **Track 2 — Zero Browser, Edit & Shell Friction** ([`webcheck.py`](webcheck.py), [`warp-pi.mjs`](warp-pi.mjs), [`research_tools.py`](research_tools.py), [`workbench.py`](workbench.py)):
  - `browser_check`: auto-upgrades `mode="quick"`/omitted → `"deep"` when `actions` includes `screenshot` or `auto_views=true`; normalizes `type: "key" → "press"` and inferred `wait`/`eval`/`hold`; implements real continuous key-hold `type: "hold"` (`keyboard.down` → `wait` → `finally: keyboard.up`); pins `device_scale_factor=1`; adds `warp-tests.json` playtest macros and golden-frame `baseline` pixel diff (`baselineDiffPct`).
  - Added read-only `outline` tool (`research_tools.py --outline` supporting Python AST + JS/TS/HTML/RS/CSS/MD, wired in `warp-pi.mjs` and `workbench.py` non-critic read lists).
  - Added closest-line fuzzy snippet injection (`findClosestSnippet`) on `edit` mismatch in `warp-pi.mjs`, one-time soft wrap-up warning at <=3 min before `WARP_PI_DEADLINE_MS`, `read_document` `limit` alias, and Windows `cmd.exe` hint on failed Unix shell idioms.
  - **Live-benchmark fixes**:
    - Fixed `warp-pi.mjs:syntaxFeedback` so ES-module syntax errors (`Unexpected token ')'`) are no longer masked by the CommonJS fallback (`Cannot use import statement outside a module`).
    - Fixed `workbench.py:command()` so `_load_project_rules` (`WARP.md`/`AGENTS.md`) is frozen per `project.meta["session"]` (`_sessionRules`) — creating/distilling `WARP.md` mid-session no longer mutates `--system-prompt` or invalidates a hot 50K+ KV/SSD prefix cache (reloads cleanly on new/rotated sessions).
    - Fixed `test_pi_edit.py` non-TTY hang (`stdin=subprocess.DEVNULL`).
- **Track 3 — Multimodal SSD Prefix Caching + Slot Pinning** ([`src/worker/cache.rs`](src/worker/cache.rs), [`src/worker.rs`](src/worker.rs), [`src/qwen4/decode/probe.rs`](src/qwen4/decode/probe.rs), [`server.py`](server.py)):
  - Rebuilt `target/release/warp-qwen4.exe` via `.\build.bat qwen4`:
    - `probe.rs`: `Checkpoint::read` validates `mpos > 0 && mpos <= at` (allowing 3D M-RoPE multimodal checkpoints where `mpos < at`).
    - `cache.rs`: bumped cache version tag to `q4-cache-v2/{sparse}` + `WARP_Q4_MMPROJ` canonical path/len/mtime fingerprint; added `tail_digest(ids, tail_images)` hashing `(start, nx, ny, sha)` alongside token IDs so different same-sized images never collide; enabled multimodal slots across `lookup`, `leave`, and `publish`; updated `trim()` to protect pinned slots (`slot-{i}.pin`) unless all remaining slots are pinned.
    - `worker.rs`: upgraded `Anchor.tail_images` to `Vec<(usize, usize, usize, String)>` and populated `tail_images` on `store.restore()`.
    - `server.py`: passes `WARP_Q4_MMPROJ` into `warp-qwen4.exe` env.
- **Track 4 & 5 — Smart Image Aging, Context Breakdown, `WARP.md` Distill, UI Restart & Live Mid-Run Reasoning** ([`warp-pi.mjs`](warp-pi.mjs), [`workbench.py`](workbench.py), [`runtime.py`](runtime.py), [`server.py`](server.py), [`ui/work.html`](ui/work.html), [`ui/work.js`](ui/work.js), [`ui/index.html`](ui/index.html)):
  - `pruneExcessImages(messages, 8, 4)` batch-ages oldest screenshots only above 8 active images (0 KV cache mutation up to 8 images).
  - Added `/control/context_info`, `/control/compact_session` (valid Pi v3 `compaction` JSONL entry), `/control/distill_memory` (drafts `WARP.md`), `/control/restart_server`, expanded `runtime.py` log tail (`36 → 200`), and added `#sessionActions` + Engine Restart UI.
  - **Live Mid-Run Reasoning Override** (`/control/live_budget`, `live_budget_for(run_id)`): changing reasoning level (`#workLevel` in Work, `#reason` in Chat) while a turn is running takes effect on the next streamed thinking loop without mutating the system prompt or losing KV cache; `#workLevel` now stays unlocked mid-run and syncs to the active turn's actual budget.
- **4 Integrated Feature Packs** (bundled inline into `GET /` in [`server.py`](server.py)):
  1. **Chat Mode Overhaul** ([`ui/chat_ext.js`](ui/chat_ext.js), [`ui/chat_ext.css`](ui/chat_ext.css), [`test_chat_ext.py`](test_chat_ext.py)): follow-up message queue (`#chatQueueBar`), user/assistant turn forking + `< Branch 1/N >` switcher, `/search <query>` iterative web search+fetch (`/control/chat_research`, keeping `#chatWeb` on `/control/search` for UI contract parity), pure-JS XSS-safe inline LaTeX math + local `/studio-assets/mermaid.js` diagrams + Canvas *"Send edits to chat"*, 5 built-in + custom prompt presets, and slash commands (`/off`, `/low`, `/medium`, `/high`, `/max`, `/compact`, `/branch`, `/search`, `/preset`, `/clear`).
  2. **Wide Image Lightbox, Interactive Canvas Annotator ("Circle & Steer") & Work Screenshot Steer** ([`ui/annotator.js`](ui/annotator.js), [`ui/annotator.css`](ui/annotator.css), [`test_annotator.py`](test_annotator.py)): tapping attached images opens a wide Lightbox (no accidental delete), subtle edit pencil opens HTML5 Canvas Annotator (Circle, Box, Arrow, Pen, Text pill, 5 colors, stroke sizes, `Ctrl+Z` undo, in-place PNG save), *"Annotate & attach"* inside `#shotDialog`, and mid-run **Screenshot Steer** in Work (`/control/steer` saves up to 2 PNGs via `work_extras.save_steer_images`, injected as Native Vision image blocks on the next tool result by `warp-pi.mjs`).
  3. **Work Prompt Queue & Named Golden Snapshots + Cross-Turn Visual Diff** ([`work_extras.py`](work_extras.py), [`ui/work_queue_snaps.js`](ui/work_queue_snaps.js), [`ui/work_queue_snaps.css`](ui/work_queue_snaps.css), [`test_work_extras.py`](test_work_extras.py)): Next-Turn Work Prompt Queue (`Ctrl+Enter` / `#workQueueBtn` with auto-dispatch on idle), Named Golden Snapshots (`/control/snapshots_list`, `snapshot_save`, `snapshot_restore`, `snapshot_delete`), and cross-turn + snapshot diff gallery inside `#shotDialog`.
  4. **Engine SSD Cache Inspector, Pinning, Alerts & Command Palette** ([`cache_admin.py`](cache_admin.py), [`ui/power_tools.js`](ui/power_tools.js), [`ui/power_tools.css`](ui/power_tools.css), [`test_power_tools.py`](test_power_tools.py)): SSD Prefix Cache slot inspector + Pin/Unpin (`slot-*.pin`) + Clear inside `#engineDialog` (`/control/cache_slots`, `cache_pin`, `cache_evict`), Web Audio completion chimes + native browser notifications (`window.warpAlerts`), and extended `Ctrl+K` Command Palette actions.

### 2. Full Automated Verification Scorecard (ALL GREEN)
- **Rust unit tests**: `17/17` default (`cargo test --offline`) + `21/21` Qwen4 release (`--features qwen4 --target-dir target\qwen4-build`, including `worker::cache::tests::multimodal_ssd_save_restore_and_image_isolation`).
- **Node tests**: `10/10` `test_pi.mjs` + `2/2` `test_capture.mjs`.
- **Python unit/integration tests**: `105/105` core (`test_chat`, `test_workbench`, `test_director`, `test_goal_contracts`, `test_visual_review`, `test_capture`, `test_branch`, `test_work_isolation`, `test_pi_edit`) + `27/27` new pack tests (`test_chat_ext`, `test_annotator`, `test_work_extras`, `test_power_tools`) + `56` Studio tests.
- **Playwright UI E2E tests**: `5/5` (`test_ui.py`, `test_work_ui.py`, `test_work_refs.py`, `test_work_stream.py`, `test_preview.py`).

### 3. Live Visual, Deep-Reasoning & Multimodal SSD Benchmark Results
- **Benchmark A — 3D Coastal Mountain Road & Sculpted Sports Car (`Bench-Visual-3D`, `1024` reasoning, Guided Auto)**:
  - Built 11 modular files (`src/textures.js`, `src/terrain.js`, `src/road.js`, `src/car.js`, `src/vegetation.js`, `src/sky.js`, `src/controls.js`, `src/hud.js`, `src/main.js`, `index.html`, `style.css`) with procedural CanvasTexture PBR asphalt (dashed yellow centerline, white edge stripes, curbs, guardrail), sculpted multi-part red sports car (sloped windshield, wheel arches, LED taillights, dual-strut spoiler), sculpted multi-tier pines, boulders, and HUD.
  - **Self-correction via Native Vision**: Pass 1 render had terrain grass protruding over the road; Qwen4 directly inspected the screenshot, carved the road bed in `src/terrain.js`, and fixed road/car grounding.
  - **Friction metrics**: `0` legacy `browser_check` quick-mode errors, `0` `type:"key"` errors, `0` Windows `ls -la` errors, sustained **99.81% KV cache reuse (`52,917 / 53,016`)** with 6 embedded PNGs. Verified `/control/context_info` (`31,220` est. tok, `39.0%`, 6 images) and `/control/distill_memory` (`WARP.md`, `1,947` chars).
- **Benchmark B — MVCC 2D R-tree + CRC32 WAL (`Bench-Deep-Reasoning`, High `4096` reasoning, `Plan → Build`)**:
  - `Plan` (`42.7s`, 2 calls): used `outline spatial_index.py`, produced complete CRC32 WAL spec at **99.6% KV reuse (`3,669 / 3,684`)**.
  - `Build` (`25 min`, 19 calls): `Plan → Build` transition preserved **99.7% KV reuse (`4,741 / 4,756` → `33,548 / 33,619` → `36,576 / 37,760`)**; wrote **945 lines** (`spatial_index.py` 499 lines, `wal.py` 78 lines, `test_spatial_index.py` 368 lines, 17 tests incl. 700-op oracle fuzz); passed 8/17 incl. WAL torn-tail & committed-only recovery and isolated the final `_quadratic_split` 2-line fix as the 3-min wrap-up warning fired.
- **Benchmark C — Return to `Bench-Visual-3D` (`BenchA-T2`, 11 calls)**:
  - **0 tool errors across all 11 calls**; used `outline src/road.js`, `outline src/main.js`, and `hold` (`KeyW`) driving check; rendered wooden milepost bollards with white reflective collars + warm golden-hour rim light; accelerated car via `hold`.
  - **Live bounded compaction proven**: triggered cleanly at `70,677 → 10,866 est. tokens` (~75s) with **ZERO `"Reasoning needs at least four reply tokens"` failures**.
  - Saved `66,724`-tok multimodal SSD prefix slot (`slot 0`, 1.45 GiB KV) and `15,485`-tok post-compaction slot (`slot 3`) on disk. Caught and fixed the mid-session `WARP.md` cache-invalidation bug immediately afterward.
- **Live Multimodal SSD Prefix Cache Save → RAM Evict → Disk Restore Proof (`verify_mm_ssd_parity.py` on rebuilt `warp-qwen4.exe`)**:
  - Step 1 (cold 2-PNG multimodal turn): `11.14s`, `1,012` prompt tok, `0` cached → *"The sports car is red and wooden mileposts are lined along the left shoulder."*
  - Step 2 (unrelated text turn — evicts RAM KV & seals multimodal SSD slot): `1.03s`, `37` prompt tok.
  - Step 3 (return to 2-PNG multimodal prefix): **`2.54s`**, **`1,004 / 1,057` cached tokens (95.0% hit)**, engine log **`SSD prefix hit: 1004 tokens in 1.694s`**, visually accurate recall → *"The lane markings down the center of the road are yellow."* (`MULTIMODAL_SSD_PREFIX_CACHE_LIVE_VERIFIED_OK`).

### 4. Future Backlog (Remaining)
1. **Goal Mode Dedicated Overhaul + Milestone Pause Gate**: Next dedicated workstream (interactive milestone checkpoints, multi-milestone quality verification, long-horizon memory).
2. **Resuming Paused Performance Queue**: [`research/qwen4/PERF_QUEUE.md`](research/qwen4/PERF_QUEUE.md) remains preserved untouched alongside `target/release/warp-qwen4.exe.pre-vision.bak` and `../pascal/src/main.rs`.

### 5. 26 December Continuation — Multi-Chat Projects, UI/Persona Polish, `ask_user` + `Auto+`, Academic/Office Suite, Portable `SKILL.md` & Chat Visuals (ALL COMPLETED & LIVE-VERIFIED)

1. **Multi-Chat Projects, Chat→Project Bridge & UI Craft Polish**:
   - Multi-thread project workspace (`project_threads.py`, `read_thread` tool, shared `WARP.md` project memory, lightweight Sandbox→Project promotion, `Move to Project` from Chat, redesigned Work toolbar/composer, smooth typewriter-style Work thinking stream with smart auto-scroll unlock, editorial Chat reasoning/prefill progress indicator, and **elastic stretch-and-rebound** `#modePill` + choreographed `Chat ⇄ Work` transitions).
   - **Upgraded Chat Personas** (`ui/chat_ext.js`, `ui/index.html`, benchmarked in `chat_profile_benchmarks.md`): fixed custom profile prompt persistence and overhauled built-in personas (incl. SVG/Design & Coding).
2. **`ask_user` Structured Clarification Tool + `Auto+` Adaptive Reasoning** ([`adaptive_reason.py`](adaptive_reason.py), [`director.py`](director.py), [`workbench.py`](workbench.py), [`server.py`](server.py), [`warp-pi.mjs`](warp-pi.mjs), [`test_ask_and_adaptive.py`](test_ask_and_adaptive.py)):
   - `ask_user` renders structured multi-choice/freeform cards mid-turn in Work/Plan (auto-skipped in autonomous Goal runs) without interrupting KV cache.
   - `Auto+` dynamically tunes per-step reasoning budgets (`512` fast exploration / clean edit momentum / checks passed → `1024` standard → `2048` visual inspect → `2560` deep planning / error recovery → `4096` deep error recovery) with wrap-up locking and `<1 min` deadline awareness.
   - Live Qwen4 benchmarked across 3 tasks: Cozy 2D Game (`ask_user` triggered → built `Fruitfall`), Clay Kinetic UI Animation (`0` `ask_user`), and DAG Priority Scheduler 4-bug fix (`10/10` tests passing in `113.8s`).
3. **Academic & Office Document Engine + Portable `SKILL.md` System + Studio Docs + Chat Visuals & Python Lab**:
   - **Document Engine** ([`doc_tools.py`](doc_tools.py), [`office_helpers/warp_pptx_anim.py`](office_helpers/warp_pptx_anim.py), [`warp_docx_review.py`](office_helpers/warp_docx_review.py), [`warp_xlsx.py`](office_helpers/warp_xlsx.py), [`warp_cite.py`](office_helpers/warp_cite.py), [`test_doc_tools.py`](test_doc_tools.py) — **14/14 passed**):
     - Headless Windows MiKTeX (`pdflatex`/`xelatex`/`lualatex` + `bibtex`, isolated temp compile returning only `.pdf` to `draft/`), Office 16 COM PowerPoint (`POWERPNT.EXE` PDF/PNG + native `c<N>_` click animations, Morph transitions, overlap/overflow audit) and Word (`WINWORD.EXE` PDF/PNG + OOXML Track Changes `w:ins`/`w:del` and margin comments), `openpyxl` live Excel formulas + charts + error detection, and Crossref + OpenAlex DOI/BibTeX resolution (incl. DataCite `10.48550/arXiv.*` fallback) + ISO-4 journal abbreviations + citation audit.
     - Registered `render_document` in `warp-pi.mjs` (emits `[WarpShot]` using unique `shot-<ts>-<hex6>.png` filenames so thumbnails render live in `Captures` and Before/After Compare never overwrites earlier passes, attaches up to 4 rendered PNGs directly into Qwen4 Native Vision, and includes compact compiler/layout diagnostics in tool text) and upgraded `read_document` for `.docx`/`.pptx`/`.xlsx`/visual `.pdf`.
     - Hardened [`projects.py`](projects.py) (`SKIP_EXTS` + `is_scratch_file` for `.aux`/`.bbl`/`.blg`/`.fls`/`.fdb_latexmk`/`.out`/`.toc`/`.synctex.gz`/`~$*` + `.log` in `EXTRA_TEXT`) so raw LaTeX/Office scratch files never poison `p.inspect()` with `"Review copy could not be verified"`; hardened [`warp-pi.mjs`](warp-pi.mjs) so blocked read-only paths outside the project return `{ block: true }` cleanly instead of aborting the whole turn.
   - **Portable `SKILL.md` & Project Templates** ([`skills_engine.py`](skills_engine.py), [`templates_engine.py`](templates_engine.py), `moe/skills/{slides,latex,docx,review-doc,cite,plot,diagram}/SKILL.md`, [`ui/work_skills.js`](ui/work_skills.js), [`ui/work_skills.css`](ui/work_skills.css), [`test_skills_engine.py`](test_skills_engine.py) — **15/15 passed**, [`test_work_skills_ui.py`](test_work_skills_ui.py) — **3/3 Playwright passed**):
     - Discovers all 7 built-in skills + custom skills + local external skills (`~/.gemini/config/skills/`, `~/.agents/skills/` — confirmed importing `rrra-slides`, `cs-lab-report-writer`, etc., 20 total skills), with safe `read_skill` sibling `references/` & `scripts/` access, KV-safe per-turn injection (never mutates `--system-prompt`), explicit `/slug` domain override over pinned generic skills, `/` composer autocomplete, Project Drawer *Skills & Style* tab, 4 Academic/Office project templates (`ieee-paper`, `animated-deck`, `lab-report`, `data-analysis`), and calm Turn Document Artifact rows.
   - **Studio Document Previews** ([`studio_docs.py`](studio_docs.py), [`studio_service.py`](studio_service.py), [`ui/studio/70-artifacts.js`](ui/studio/70-artifacts.js), [`test_studio_docs.py`](test_studio_docs.py) — **7/7 passed**):
     - Hash-cached `.pptx`/`.docx`/`.tex` PDF→PNG Studio preview with animation/warning metadata + Mark-up support, `.xlsx` multi-sheet formula/error inspector, and `.drawio` plain/compressed XSS-safe SVG renderer.
   - **Chat Inline Visuals & Local Python Lab** ([`chat_lab.py`](chat_lab.py), [`ui/chat_visuals.js`](ui/chat_visuals.js), [`ui/chat_visuals.css`](ui/chat_visuals.css), [`test_chat_visuals.py`](test_chat_visuals.py) — **11/11 passed**):
     - Collapsed Chat `Web` + `Python Lab` into a single `⊞` `#chatToolsBtn` popover matching Work mode; added zero-CDN interactive charts & Desmos-style `f(x)` function plotter with sliders, Graphviz DOT via local `/studio-assets/graph.js`, sanitized inline SVG, rich LaTeX math, and sandboxed local Python Lab (`POST /control/chat_python`) with auto-captured Matplotlib PNGs & downloadable Office/data artifacts.
   - **Live End-to-End Qwen4 Verification Scorecard (80K ctx + Native Vision)**:
     - **Step 0 Smoke**: `20` skills discovered (incl. `rrra-slides` & 7 built-ins), `4` templates, Chat Python Lab returned `Integral: pi/2` + 1 auto-captured Matplotlib PNG (`exit: 0`).
     - **Task A (`warpdrive_deck.pptx` via imported `/rrra-slides` skill)**: `394.4s`, `14` calls, `Skills · rrra-slides, plot`, `audit_pptx` caught & fixed 93.8% Slide-2 text overlap → `slides=4, animated_slides=3, total_clicks=7, issues=[]`, `render_document` → `Auto+ 2048 tok (visual inspect)` → Qwen4 visually self-polished Slide 2/3/4 editorial typography & native clustered bar chart → Studio `studio_office` confirmed `{page: 1, total: 4, meta: {kind: "pptx", slideCount: 4, animatedSlides: 3}}`.
     - **Task B (`main.tex` IEEE 2-page paper + `references.bib` + 300-DPI `figures/scaling.png` via `latex, plot`)**: `264.3s`, `14` calls, `audit_citations` `"ok": true`, `render_document` compiled via MiKTeX (`pdflatex` + `bibtex`) with `0` errors / `0` warnings / `0` scratch files in `draft/` → `Auto+ 2048 tok (visual inspect)` → Qwen4 spotted orphaned `Fig. 1` on Page 2 and pulled it cleanly onto Page 1 top-right with `Table I` + `[1]–[3]` References on Page 2 → all 4 Pass 1 & Pass 2 `shot-*.png` thumbnails served HTTP 200 in `Captures` + Studio `studio_office` confirmed `{page: 1, total: 2, meta: {kind: "latex", pageCount: 2, warnings: []}}`.
4. **Chat Web Search Deep Fetch + Python Lab Auto-Run & Inline Visuals Wiring**:
   - Upgraded [`websearch.py`](websearch.py) (`distill_query()` stripping formatting/diagram clauses, Chrome `User-Agent`, table-preserving `_ReadableHTML`, parallel `search_and_fetch(..., fetch_top=3)` skipping 403/JS-challenge stubs) and wired `fetch_top=3` into Chat's `/control/search` ([`workbench.py`](workbench.py), [`ui/work.js`](ui/work.js), [`ui/index.html`](ui/index.html)).
   - Fixed `runPythonLabBlock` auth in [`ui/chat_visuals.js`](ui/chat_visuals.js) to use `window.__warpAsk('chat_python', ...)` (`X-Warp-Session`), added `autoRunLatestReply()` when Python Lab is ON, auto-rendered `mermaid` blocks on stream end in [`ui/chat_ext.js`](ui/chat_ext.js), and injected KV-safe per-turn `user.content` visual/Python Lab capability hints in [`ui/index.html`](ui/index.html) (eliminating ASCII diagrams).
5. **2D Illustration & Sprite Paintover Integration (`rra-paintover` Skill + Native `paintover` Tool + Visual Critique Loop)**:
   - Extended [`skills_engine.py`](skills_engine.py) to discover `~/.codex/skills` & `~/.claude/skills` and read `assets/` safely (`22` total skills incl. `rra-paintover`); installed isolated `sharp 0.35.6` into `moe/target/paint-tools`.
   - Built [`paintover_tools.py`](paintover_tools.py) + [`test_paintover_tools.py`](test_paintover_tools.py) (**3/3 passed**) and registered first-class `paintover` tool (`inspect`, `palette`, `render`, `compare`) in [`warp-pi.mjs`](warp-pi.mjs): full-canvas interior-labeled `x`/`y` crosshair grid + automatic source material swatch extraction (`hex @ x,y`) + explicit opaque-background `lock`-mode warning, bracket-tolerant rect parsing, auto-fresh pass folders, unique `shot-*.png` UI `Captures`, and 2-image Native Vision attachment (`compare.png` + `result.png`) preserving KV cache.
   - Added `paintover` domain, 5-pillar Adversarial 2D Paintover Rubric, source-preservation rule (never overwrite clean source file), blind-blueprint skip, and KV-preserving Stage 3 Paintover Critique & Polish loop in [`director.py`](director.py), [`adaptive_reason.py`](adaptive_reason.py), and [`workbench.py`](workbench.py).
   - **Live Local Qwen4 Benchmarks on 1024×1024 Nano Banana Courier Sprite**:
     - `v1` (baseline before grid/swatch upgrades): 11 calls hunting coords, `border=44`, inverted light side.
     - `v2` (upgraded harness + user live Circle-and-Steer screenshot): nailed forearm & swatches in 4 calls, `border=0`, `alphaChanges=0`, `outsideRect=0`, exact left-shadow cel shading, centered brass buckles + crimson rims, 98.7–99.7% KV reuse through Pass 1 → Pass 2 → Steer → Pass 3.
     - `v3` (pure 29-word `/rra-paintover` minimalistic vibecoder prompt + Stage 3 Polish): auto-discovered `/rra-paintover`, designed an angled riveted leather-and-brass bracer from scratch with exact forearm shading, crisp wrist cast shadow strictly inside skin silhouette, `border=0`, `alphaChanges=0`, 99.7% KV cache reuse across Pass 1 → Pass 2 → Stage 3 Polish Pass 3 (caught and added the `never overwrite source` rule after Pass 2 copied over `courier_source.png`).

6. **Redesigned Screenshot/Image Inspector (`#shotDialog`) & Universal Dialog UX Upgrade** ([`ui/shot_inspector.css`](ui/shot_inspector.css), [`ui/shot_inspector.js`](ui/shot_inspector.js), [`ui/dialogs_ux.css`](ui/dialogs_ux.css), [`ui/dialogs_ux.js`](ui/dialogs_ux.js), [`test_shot_inspector.py`](test_shot_inspector.py), [`test_dialogs_ux.py`](test_dialogs_ux.py)):
   - **Image Inspector & Compare Studio (`#shotDialog`)**: Full viewport-aware stage (`94vw × 90vh`) with `object-fit: contain` (eliminating abrupt cropping on wide `16:9`, square `1:1`, tall portrait, and ultrawide captures), smooth cursor-anchored zoom (`0.25×–8×`, wheel/buttons/`+`/`-`/`0`/`1`/double-click), clamped pointer drag-to-pan, `Single` / `Compare` (direct on-canvas draggable `#shotDividerHandle` wipe synced with `#shotSplit`) / `Side-by-Side` twin-pane mode with automatic aspect-ratio mismatch detection (`#shotAspectHint`), crisp pixel-art rendering toggle (`Px`), 4-state matte backdrop cycler (`Neutral` / `Checker` / `Dark` / `Light`), download button, and Chat inline attachment + Python Lab plot wiring (`window.warpShotInspector.openSingle`).
   - **Universal Dialog UX Upgrade**: Safe drag-resistant backdrop click-to-close across all static and dynamic `<dialog>` modals (ignoring drag-outs and synthetic keyboard clicks, honoring `data-no-backdrop-close="1"`, plus delegated `[data-dismiss]` close fallback), automatic 3-zone flex layout (sticky header with top-right `×` close button, internally scrollable `.warp-dlg-body` without outer scrollbar hunting, and pinned `.warp-dlg-foot` Cancel/Save/Close footer) verified across Clay & Mint themes (`test_shot_inspector` 4/4, `test_dialogs_ux` 5/5, `test_ui.py`, `test_work_ui.py`, `test_annotator`, `test_work_extras`, `test_power_tools`, `test_work_skills_ui` all passing).

7. **Hermes / External OpenAI Agent Protocol Hardening & Zero-LAN WSL2 Loopback Bridge (27 December, Offline Verified)**:
   - Added `**/todos/` to repo root [`.gitignore`](../.gitignore).
   - **Protocol & Tool-Call Hardening** ([`chat.py`](chat.py), [`test_chat.py`](test_chat.py) — **35/35 passed**):
     - Added canonical `calls_key(calls)` so `worker.prior` KV-cache hits survive client key reordering, extra fields like `index`, or JSON argument whitespace differences (with legacy `compact(calls)` fallback).
     - Enforced strict `tool_call_id` validation & call-order reordering on multi-call tool batches (reordering tool results + multimodal `blobs` to exact assistant `tool_calls` order; rejecting unknown, duplicate, missing IDs, and mid-history stray `role: "tool"` messages with clear 400s while preserving legacy single-call histories and truncated leading-tool boundaries).
     - Added `single_call_only(body)` and `parallel_tool_calls: false` prompt directives (`_single_call_strict` for retry).
   - **Server Hardening, Plain `/v1` Prefix Reuse & Backpressure** ([`server.py`](server.py)):
     - Generalized `HarnessHistory` & `prefix_resume` saving to plain `/v1` thinking turns so external OpenAI clients omitting `reasoning_content` retain warm KV/SSD prefix reuse.
     - Enforced `parallel_tool_calls: false` in `Worker.run()` (one strict retry when `sent == 0`, else explicit error; zero silent drops).
     - Fixed `"response_format": null` crash, updated stale 413 message to `24 MiB`, added explicit `wfile.flush()` + structured SSE error types + clean lock release on disconnect, and added bounded queue admission (`WARP_MAX_QUEUE=6`, `WARP_QUEUE_TIMEOUT_S`, `X-Warp-No-Wait: 1` → HTTP `503` + `Retry-After: 5`, `"queued"` counter in `GET /health`).
   - **Zero-LAN WSL2 ↔ Windows 10 Loopback Bridge & Offline HTTP Suite** ([`wsl_bridge.py`](wsl_bridge.py), [`test_hermes.py`](test_hermes.py) — **21/21 passed**, combined regression suite **122/122 Python + 10/10 Node `test_pi.mjs` passed**):
     - Built a zero-dependency persistent multiplexed stdio bridge (`!IBI` framing, Windows `O_BINARY` pipe safety, `127.0.0.1` only, `<1ms` per-request overhead) solving Windows 10 Build 19045 WSL2 NAT without mirrored mode, `sshd`, admin rights, or `wsl --shutdown`.
     - Verified live cross-OS WSL2 Linux → `wsl_bridge.py` → Windows `python.exe` → Windows `127.0.0.1` running `--check`, `/health`, `/v1/models`, `/v1/token-count`, the Roadmap Section 3 `lookup_ticket` nonce round-trip, and live SSE streaming with `reasoning_content` + mid-char split Bengali UTF-8 (`CROSS_OS_WSL2_BRIDGE_PASS`, zero GPU).

   - **Live Qwen4 (80K) × Isolated Hermes `warp61` Verification (27 December)**:
     - Created isolated `warp61` profile (`custom:warp61`, `qwen4`, `80,000` ctx, `fallback_providers: []`, zero cloud/Telegram cloning; `default` & `research` untouched).
     - Live standalone probes (`WSL2 → wsl_bridge.py → Qwen4 80K`) passed 3/3 (`P0-1` exact nonce `0.91s` warm Turn 2; `P0-2` SSE + `thinking=512` canonical `calls_key` `295/321` + plain `/v1` `HarnessHistory` `353/369` cached; `P0-3` reversed `tool_call_id` exact pairing).
     - **Two live-caught fixes in [`chat.py`](chat.py) (+ [`test_chat.py`](test_chat.py) 56/56 green with `test_hermes.py`)**:
       1. Switched `qwen4=True` `# Tools` preamble to Qwen4's exact GGUF `tokenizer.chat_template` wording with native special tokens `\x01C` (`248058` `<tool_call>`) and `\x01D` (`248059` `</tool_call>`), eliminating `<tool_use_name>` format drift after Hermes's 2K-token system prompt.
       2. Made `prior` assistant-prose verification whitespace-tolerant (`head.strip() != text.strip()` around `\x01C`), eliminating Turn-2 KV cache rewinds when Hermes strips trailing newlines before `<tool_call>`.
     - **Live `hermes -p warp61` A/B Battery (`todos/hermes-results.csv`)**: improved from **4/7 → 7/7 PASS** across `H1` nonce `read_file` (`off`), `H2` no-tool control, `H3` missing-file error handling (`65.1s` fail → `15.6s` pass), `H4` two-step chained read (`off`, `15.5s`, 100% T1/T2 KV reuse in `0.60s`/`0.66s`), `H5` two-step chained read (`thinking=1024`, `25.9s`, `32.55 tok/s`, 100% KV reuse), `H6` `-t file,search` needle (`24.5s`, `31.53 tok/s`, 100% KV reuse), and `H7` multi-turn `--continue` recall (`23.1s`, `2,577/2,609` cached via plain `/v1` `HarnessHistory`, `0.30s` prefill).
     - **Local-Beast Upgrade & Live Verification (`B1`–`B5` 6/6 PASS, 0 cloud calls, 0 HTTP 400s)**:
       - Repaired 8 lowercased `torch` NTFS entries (`_c.cp313-win_amd64.pyd` → `_C.cp313-win_amd64.pyd`, `_VF.py`, etc. in Python 3.13 user site-packages) restoring **`torch 2.14.1+cpu` + `mmproj-F16.gguf` (`nativeVision: true`)**.
       - Added OpenAI-standard `reasoning_effort` mapping (`none`/`off`/`False`→`0`, `minimal`→`256`, `low`→`512`, `medium`→`1024`, `high`→`2048`, `xhigh`/`max`→`4096`, `adaptive`) in [`server.py`](server.py) + trailing tool-image/error budget escalation in [`adaptive_reason.py`](adaptive_reason.py) (`69/69` offline tests in `test_ask_and_adaptive` + `test_chat` + `test_hermes`).
       - Tuned `~/.hermes/profiles/warp61/config.yaml` & `SOUL.md` (`agent.image_input_mode: native`, `capabilities.supports_vision: true`, offline `model_overrides`, 100% local `auxiliary.*` with `thinking=off` on `compression`/`approval`/`memory_query_rewrite`, `title_generation.model_upgrade_enabled: false` + `background_review.enabled: false`, `compression` at 70%/56K `lean`, `tool_output.max_bytes: 14000`, `web.extract_char_limit: 10000`), installed 6 compact local skills in `warp61/skills/warpdrive/` (`~116` index tokens), and added [`start-warp61-bridge.sh`](start-warp61-bridge.sh) + [`../start-pascal-qwen4-hermes.bat`](../start-pascal-qwen4-hermes.bat).
       - Live verified `B1` native vision photo (`W68421` + `red circle`, `27.6 tok/s`, 0 cloud), `B2a`/`B2b` `--reasoning none` (`budget=0`) vs `high` (`budget=1365`, `31.42 tok/s`), `B3` parallel `skill_view(windows-workspace)` + Windows `README.md` (`31.99 tok/s`, 100% T1 KV hit), `B4` compact `web_search` (`5,114` max tok vs `8,886` before, `32.29 tok/s`, `0` 400s), and `B5` 100% local `auxiliary.compression` (`budget=0`, preserved `PIN-D79F6B`, `9 → 5` msgs).

### 6. Current Server State
- Qwen4 80K + **Native Vision (`mmproj-F16.gguf`)** (`server.py` + `warp-qwen4.exe`) is **running live on `127.0.0.1:8787`** alongside `wsl_bridge.py` (`WSL2 127.0.0.1:8787 → Windows 127.0.0.1:8787`). Stop cleanly via `POST /shutdown` (`X-Warp-Control: shutdown`) or Settings → Stop server when done.
