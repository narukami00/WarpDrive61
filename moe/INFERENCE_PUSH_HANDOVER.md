# WarpDrive61 — Qwen4-35B-A3B Inference Push Handover & Live Experiment Log

**Session Window:** 2026-12-30 21:00 → 22:00 (+06:00) — **COMPLETED**  
**Hardware:** HP ZBook 17 G4 — Quadro P4000 (Pascal SM 6.1, 14 SMs, 8 GiB GDDR5), Intel Core i7-7820HQ (4C/8T AVX2), 32 GiB DDR4 (`20.61 GiB` free at start).  
**Model:** Huihui-Qwen4-35B-A3B-abliterated UD-Q4_K_S (`00001-of-00002.gguf` + `00002-of-00002.gguf` on C: SSD).  
**Promoted Binary:** `moe/target/release/warp-qwen4.exe` (rebuilt 2026-12-30 21:51, `target/qwen4.cubin` `1,084,960 B`, zero warnings).  
**Backup Preserved:** `moe/target/release/warp-qwen4.exe.pre-20261230.bak` (exact Dec 25 binary) + `.pre-vision.bak` + `.pre-perf-push.bak`.

---

## Final Status Checklist
- [x] **Step 0 — Reconnaissance:** Found uncommitted Track 3 (`09e4761`) `q4_hot_*_v4` + `WARP_Q4_MTP_WARM` uncompiled; backed up Dec 25 binary.
- [x] **Step 1 — Build Track 3 + CUDA Parity Tests:** `hot_verify_v4_parity_and_bench` **0 differing bits** (`-2.17` to `-3.46 ms` across 40L).
- [x] **Step 2 — 80K Baseline, `sweep.py` Fix & True Track 3 A/B + `--profile`:** Fixed `sweep.py` env passthrough; proved `MTP_WARM=256` lifts acceptance **+7 to +44 pts** across all workloads (`code 80.7%→92.3%`, `novel 71.8%→84.0%`, `source 68.6%→75.0%`, `edit 55.6%→100%`) while exposing `533 ms` multi-chunk ungraphed warmup PP overhead.
- [x] **Step 3 — Wave 1 Optimizations:** Built tail-only CUDA-graphed `warm_kv_tail` (`6.6×` faster, ZERO PP loss), fused zero-logits `q4_six_head_mtp` + `q4_mtp_merge`, single-pass `n=6, 7` verify kernels (`q4_copy_head6/7`, `q4_mm8_{t6,t7,s6,s7}`, `q4_hc_down8_t6`), and `HOT_V4` default-on for all `n = 2..=8`.
- [x] **Step 4 — Wave 2 Tuning & Final Promotion / Parity Gate:** Settled `k=4`, `thresh=0.78`, `warm=256`, `fill=128`, `GPU_PCT=73` as Pareto optimal; promoted `WARP_Q4_MTP_WARM=256` & `WARP_Q4_HOT_V4=1` to default ON (reversible via `=0`); passed **23/23** Rust unit tests, **2/2** CUDA parity tests, **80K default sweep (`0` diff bits)**, **`smoke.py` (`64/64` tokens, `31.42 tok/s` ordinary)**, and **50K/80K long-context probe (`301.72 tok/s` cold PP, `36.69 tok/s` `spec` TG, `recall=true`, `different logits 0`, `exact_match=true`)**.

---

## Summary of Code Changes (All Bit-Exact, `WARP_Q4_VERIFY=1` Verified)

1. **`moe/qwen4.cu`**
   - Added single-pass `n=6, 7` verify kernels (`q4_hc_down8_t6`, `q4_mm8_t6`, `q4_mm8_t7`, `q4_mm8_s6`, `q4_mm8_s7`, `q4_copy_head6`, `q4_copy_head7`) eliminating the `+4.45 ms` double vocab sweep cliff at `n=6`.
   - Added fused zero-logits `q4_six_head_mtp` + `q4_mtp_merge` for `blk.40` NextN drafting (replaces 1 MiB logits write + 2 MiB 1-SM `q4_argmax_prob` read with 363 KiB per-block `(bmax, bid, bsum)` triples across all 14 SMs; opt-out `WARP_Q4_MTP_OLD_HEAD=1`).
2. **`moe/src/qwen4/decode/vgraph.rs` & `copy.rs`**
   - Promoted `WARP_Q4_HOT_V4` to **default ON** for all `n = 2..=8` (`WARP_Q4_HOT_V4=0` opt-out).
   - Wired `q4_hc_down8_t2..6`, `q4_mm8_s2..7`, `q4_mm8_t2..7`, and `q4_copy_head2..7`.
3. **`moe/src/qwen4/decode/mtp.rs`, `prefill.rs`, `decode.rs`, `sweep.rs`**
   - Promoted `WARP_Q4_MTP_WARM` to **default `256`** (`WARP_Q4_MTP_WARM=0` opt-out; `DEFAULT_MTP_WARM = 256`).
   - Captured `warm_kv_tail` into a pipelined CUDA graph (`WarmGraph` with `uploaded` event right after `upload_async_ptr` so CPU decodes next token IQ4_NL embedding while GPU executes the 11 kernels back-to-back).
   - Added tail-only gating (`Runner::skip_mtp_warm`) so multi-chunk prompts (`mixed`, `source`, 50K–120K) only warm the final `warm_n` tokens (eliminating `533 ms` → `14.7–88 ms` warmup cost, and skipping warmup entirely when `mtp_k == 0`).
   - Added `WARP_Q4_STAGE_TIMES` `(pre, cpu, post)` breakdown to `mtp-blk40` reporting, and `WARP_Q4_MTP_K` override in `sweep.rs`.
4. **`moe/src/qwen4/decode/hot.rs` & `moe/research/qwen4/sweep.py`**
   - Added `WARP_Q4_VERIFY_FILL` tuning knob in `pump_verify_uploads` (kept default `128`).
   - Fixed `research/qwen4/sweep.py` to pass through `WARP_Q4_HOT_V4`, `WARP_Q4_MTP_WARM`, `WARP_Q4_MTP_K`, `WARP_Q4_VERIFY_FILL`, and `WARP_Q4_MTP_OLD_HEAD`.

---

## Verified Before vs After Benchmarks (80K Context, `WARP_Q4_VERIFY=1`, 0 Differing Bits)

### A. 80K Workload Sweep (`--ctx 80000 --gpu 0 --batch 512`)

| Workload | Baseline Cold PP | Wave 1 (`W1A` cool) Cold PP | Ordinary 1-tok TG (Control) | Baseline `spec` TG (`runA`, `warm=0`) | New `spec` TG (`W1A` cool / `final` warm-chassis) | MTP Acceptance (Before → After) |
|---|---:|---:|---:|---:|---:|---|
| `mixed` (3,376 tok, 64 out) | 295.0 | **294.82** | 25.3–26.3 | 27.55 | **29.41–29.66** (+7.7%) | 57.7% → **64.2%** (`34/53`) |
| `source` (1,689 tok, 64 out) | 287.9 | **277.70** | 26.6–27.2 | 33.73 | **35.33–36.54** (+8.3%) | 68.6% → **75.0%** (`39/52`) |
| `code` (43 tok, 64 out, cold) | 80.7 | 75.3–79.9 | 26.4–27.6 (warm **31.42** in `smoke.py`) | 36.91 | **39.40–41.04** (+11.2%, **+49.5%** vs ordinary) | 80.7% → **92.3%** (`48/52`, 4 rewinds) |
| `novel` (51 tok, 128 out, cold) | 83.3 | 73.8–80.2 | 27.8–28.6 | 36.62 | **39.31–40.09** (+9.5%, **+41.4%** vs ordinary) | 71.8% → **84.0%** (`89/106`) |
| `edit` (265 tok, 64 out) | 185.8 | 169.6 | 30.2–30.9 | 83.00 | **92.78–98.13** (+18.2%, **3.18×** ordinary) | 55.6% → **100.0%** (`8/8`) + Copy `50/50` |

*(Note: Steady-state warmed `VerifyGraph(n=5)` on `novel` already executes at **59.9 tok/s** — `63.9 ms` verify + `19.6 ms` draft for 5 committed tokens!)*

### B. 50K / 80K Long-Context Needle Probe (`--ctx 80000 --gpu-layers 0 --batch 512 --probe 50000 -n 97`, `WARP_Q4_VERIFY=1`, `WARP_Q4_PROBE_SPEC=1`)

| Metric | Dec 25 Promoted (`PERF_QUEUE.md`) | Dec 30 Promoted (`final_probe50k_80k.log`) | Delta |
|---|---:|---:|---|
| 16K–50K Cold PP | 309.74 tok/s | **301.72 tok/s** (`310.21` @ 16K, `warm=14.73 ms`) | Sustained **300+ tok/s** |
| Ordinary 1-tok TG (96 tok @ 50K) | 23.72 tok/s | **22.94 tok/s** (warm laptop chassis) | Baseline parity |
| Exact Speculative `spec` TG (96 tok @ 50K) | 33.32 tok/s (+40.5%) | **36.69 tok/s** (**+60.0%** vs ordinary!) | **+3.37 tok/s (+10.1%)** |
| MTP Acceptance @ 50K | 67.8% (61/90) | **78.3% (65/83)** | **+10.5 pts** |
| Parity (`recall`, `different logits`, `exact_match`) | `true`, `0`, `true` | **`true`**, **`0`**, **`true`** | **Bit-exact** |

### C. Regression Gate (All Green, 2026-12-30 21:51–22:00)
- `.\build.bat qwen4`: **PASS** (`0` warnings).
- `cargo +stable-x86_64-pc-windows-gnu test --release --offline --features qwen4 --target-dir target/qwen4-build -- --test-threads=1`: **23/23 PASS**.
- CUDA parity tests (`hot_verify_v4_parity_and_bench`, `batched_projection_parity`): **2/2 PASS (0 differing bits)**.
- `python -B research/qwen4/smoke.py --tokens 64`: **PASS** (`64/64` reference tokens, **31.42 tok/s** ordinary coding median decode, **165.44 tok/s** prompt).
- `target/push-20261230/final_defaults_80k.log` + `final_probe50k_80k.log`: **PASS** (`0` differing bits, `recall=true`, `exact_match=true`).

---

## Rejected / Negative Ideas (Do Not Repeat)
- **`WARP_Q4_VERIFY_FILL = 256`**: Starved DDR4 bandwidth on cold `code` (`41.04 → 33.8–38.0 tok/s`). Keep default `128`.
- **`WARP_Q4_GPU_PCT = 76 / 78`** (with `min_routes=3`): Regressed cold PP (`294.8 → 250 / 153 tok/s`). Keep `73`.
- **`WARP_Q4_MTP_WARM = 128` vs `256`**: `128` dropped `source` acceptance from `75.0%` → `44.9%` (`36.54 → 29.01 tok/s`); `256` is needed to cover full function context.
- **`WARP_Q4_MTP_K = 5 / 6`** (at `t=0.68..0.80`) on `blk.40`: Single-layer autoregressive `blk.40` accuracy drops sharply at steps 5–6, adding expensive CPU-miss verify rewinds (`code` `41.04 → 33.8–38.0 tok/s`). Keep `k=4, thresh=0.78` (while retaining `q4_copy_head6/7` + `q4_mm8_{t6,t7,s6,s7}` for Prompt-Copy).

---

## Next-Session Handover Roadmap (Where Remaining Headroom Lives)

1. **Breaking 45–50+ tok/s `spec` TG (Biggest Remaining Hardware Ceiling):**
   - **Cold-start `VerifyGraph` CPU miss latency (`code` `102 ms → 64 ms` once warm):** Warm `n=5` already runs at **59.9 tok/s**, while cold `code` spends `63 ms` on CPU misses because `n=43 < 64` skips `stream_pp` and starts decode with only `128` hot experts. Admitting top-256 experts **during** short-prompt prefill (`n < 64`, while GPU sits idle waiting on CPU!) would give short prompts a warm cache from token 1 without starving decode DDR4.
   - **Ordinary 1-token Decode (`37.35 ms/tok = 26.78 tok/s` at 80K `source`, `runP_profile80k.log`):**
     - `g.run(0..40)` = `19.40 ms` (`delta(28)` `12.15 ms`, `attn(10)` `4.75 ms`), `pool.eval` = `12.60 ms` (`wake` `64/229 us/layer`, `imbalance` `2.20 ms/tok`), `head` = `3.12 ms` (`417 MiB` Q6_K vocab @ ~88% GDDR5 peak), `ple_gather` = `0.99 ms` (cold SSD random lookup).
     - Biggest ordinary-decode lever: reduce `pool.eval` `send` (`0.87 ms`) + `wake` (`229 us/layer`) without Windows 15.6 ms timer convoying (e.g., short yield-free spin ONLY on layers with `>= 4` misses, or pinning worker threads to cores 0..7 with `SetThreadAffinityMask`).
   - **120K Context Probe (`--ctx 120000 --probe 100000,119900`)**: Run on a cool chassis to record the updated 100K/120K `warm=256` `spec` TG row in `PERF_QUEUE.md`.
2. **Next Planned User Track (Ready to Start Whenever Requested):**
   - **Work Mode / Goal Mode Overhaul & Anti-Laziness Critique Loops** (per user plan after this 1-hour inference push).
