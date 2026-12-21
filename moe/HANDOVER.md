# WarpDrive61 • Qwen4 handover

Last checked 21 December 2026 on the local Windows workstation. Start here, then read [the Qwen4 experiment log](research/qwen4/PORT.md) and [the server guide](SERVER.md). The local `moe` branch contains work ahead of GitHub. Use this checkout as the source of truth.

## Resume prompt for the next coding agent

> Continue WarpDrive61 on the local moe branch. Read this handover and check the current Git diff first. Ordinary greedy decode is now ~28–30 tok/s (87–93% of P4000 GDDR5 hardware saturation with the bit-exact global hot-expert cache) and warm prefill is 107–174 tok/s. Preserve exact greedy IDs, bit-exact state parity (`WARP_Q4_VERIFY=1`), Pi Work recovery, and the user's pre-existing edits. Next high-leverage work: (1) rebaseline long context at 30K/50K/100K with the new hot cache + grouped sparse attention; (2) check whether this checkpoint carries usable MTP tensors and prototype greedy single-proposal prompt-copy / speculative verification (counting speculative tok/s separately); (3) investigate whether any further P4000 GDDR5/graph-launch savings exist in DeltaNet/HC/attention (`~19.5 ms/tok` GPU). Update this handover with measurements, commands, next steps and server status before leaving.

## Current state and boundaries

- Repo root is `F:\__Projects\_Research\Warp Drive 61`. Work from its `moe` subdirectory in PowerShell 7. A new agent may start in the LM Studio models directory. Open the F drive repo as the working folder or use the normal approval flow if the sandbox requires permission for edits there. Keep that directory for weights only.
- The target is a native Rust and CUDA engine built for Quadro P4000 (Pascal SM 6.1, 8 GiB), Core i7-7820HQ (4 cores, 8 logical CPUs, AVX2), 32 GiB RAM. The stretch goal is 50 generated tokens/s in ordinary generation, with faster prefill, useful 8K–100K context and no quality loss. Count speculative results separately. llama.cpp is a comparison point.
- Qwen4 is the active model. Gemma's dense engine is under `../pascal`. Cyber-Tiel uses the other MoE path and shares CPU experts and worker code. Keep their launchers and defaults working. The existing Chat and Pi Work UI is usable. Prioritize inference and reliability over redesign.
- Prior runtime baseline was `c92fc9f` / `78a4f7d` (prefetch benchmark + handover). Earlier milestones are `0746b10` (Work recovery), `d466792` (server), `d4b6605` (sparse attention) and `c138890` (prefill and fused decode). The latest commit on local `moe` adds opt-in live profiling/route tracing, zero-alloc lock-free `WaitOnAddress` CPU pool, `PrefetchVirtualMemory` PLE lookup, vectorized Pascal kernels (tiled Q6_K head, 8-lane GPU experts + grouped prefill, GQA grouped sparse attention, event-merged shared graphs), AVX2 Q5_K load hoisting, and a **bit-exact global full-expert GPU hot cache for both decode and batched prefill**. No merge or push in this handover.
- Pre-existing edits at handoff remain untouched and unstaged: `moe/test_work_ui.py`, `moe/ui/work.css`, `moe/ui/work.html`, `moe/ui/work.js` and `pascal/src/main.rs`. Leave those edits intact. Stage only intended files or hunks. Avoid reset, clean, broad staging, forced checkout or restoring whole files over local work.
- Both pinned Huihui Qwen4-35B-A3B abliterated UD-Q4_K_S GGUF shards are on C, verified against [huihui.json](research/qwen4/huihui.json). Shard 1 (`22,655,508,576` B) is the body and shard 2 (`11,520,258,240` B) is the lookup table. About 15.86 GiB remained free on C and 66.44 GiB on F. Keep builds and logs in `moe/target` on F. Never change mapped weights or commit models, logs, credentials, user conversations or project data.
- The unrelated research project transfer is complete. Leave its protected cache remnants alone. Use temporary projects for Work tests. Avoid changes to Cherry or other real sessions.
- **Server stopped** through its idle `/shutdown` endpoint. Port 8787 was released (`listening: False`) and active workers = `0`. Recheck GPU availability (`nvidia-smi`) before heavy work and give the user a heads-up. Do not terminate other GPU jobs. Run one model process at a time.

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

## What to do next, in order

1. **Rebaseline long context (30K / 50K / 100K) and check sparse attention scaling**:
   Run `..\start-pascal-qwen4.bat --ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97` (budget ~15–20 min with the new 2× faster prefill). Verify `auto` hot-cache VRAM allocation at 100K ctx (~1,300 hot slots expected after 2 GiB KV + sparse) and confirm zero differing replay logits (`diff == 0`) and `recall=true`.
2. **Speculative decoding / MTP / prompt-copy drafting (the path toward 50 tok/s)**:
   Ordinary decode is already at `28–30 tok/s` vs `33.1 tok/s` pure P4000 GDDR5 ceiling, so crossing 40–50 tok/s on P4000 requires multi-token verification (speculative decoding).
   - First inspect shard 1 / shard 2 GGUF metadata for `blk.40.*` MTP tensors (note `resident()` already skips `blk.40.*`, suggesting MTP weights may be present in the GGUF!).
   - Prototype greedy prompt-copy n-gram drafting (huge win on code edits / Pi Work!) and/or MTP-based draft-1 / draft-2 verification using our existing batched prefill/verification kernels, with exact rollback of recurrent, PLE conv, KV, and sparse tail state on rejection. Report ordinary and speculative tok/s separately.
3. **Remaining P4000 GDDR5 / launch overhead (`19.5 ms/tok` DeltaNet/Attn/HC)**:
   - Look at `g.run(0..39)` wall (`22.04 ms`) vs GPU (`19.45 ms`): ~`1.5–2.0 ms/tok` comes from `shared_gpu` overruns (`~1,000`/63 steps when CPU has 0–1 misses) plus `64 KiB` pinned `cpu_ex` upload even on 0-miss layers. Conditionalizing the `cpu_ex` copy (or skipping CPU dispatch/upload on 0-miss layers via a lightweight non-graph fast path or per-miss async copy) could reclaim ~`0.5–1.0 ms/tok`.
   - Profile whether `q4_mv8` / `delta` (`13.7 ms/tok` across 28 DeltaNet layers = `0.49 ms/layer`) can fuse `hc_attn` or `ssm_beta_alpha` with `attn_qkv_gate` to cut kernel launch overhead and intermediate activation traffic.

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
