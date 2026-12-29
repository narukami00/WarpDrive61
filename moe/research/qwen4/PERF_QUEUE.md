# Qwen4 performance queue

Run from the repository's `moe` directory on the `moe` branch. Keep generated logs and local models out of Git. The UI server and test worker share the GPU. Run only one inference worker at a time.

## 25 December, 300 cold prefill & 50K–120K decode / native blk.40 MTP push

Promoted verified build to `target/release/warp-qwen4.exe` (`target/release/warp-qwen4.exe.pre-perf-push.bak` and `.pre-vision.bak` preserved). All optimizations below preserve exact greedy token IDs, `WARP_Q4_VERIFY=1` 0-differing-bit state/logit parity, native `mmproj` vision, SSD prefix caching, and Pi Work recovery. Ordinary 1-token decode and exact speculative decode (Prompt-Copy + native `blk.40` NextN/MTP) are reported separately.

### What changed (all bit-exact, 0 differing bits)

1. **Cold prefill toward 300+ tok/s (`qwen4.cu`, `src/expert.rs`, `src/qwen4/decode/prefill.rs`, `src/qwen4/decode/hot.rs`)**:
   - **P1 single-pass multi-route CPU kernel** (`apply_many` in `src/expert.rs`, with direct `dot_rows` fast path for `m <= 4`): reads each compressed expert weight block once across up to 64 routed tokens (~37% less CPU DDR4 traffic).
   - **P2 double-buffered pinned HtoD + `grp32` GPU prefill hot tiles**: `q4_hot_gu12/23_grp32` & `q4_hot_down13_grp32` (4-way unrolled), `q4_make_tiles32`, and zero-sync pinned `pinned_miss`/`pinned_map` uploads (`send` dropped `234 → 5.1 ms`).
   - **P3.2 / P3.3 balanced PCIe expert streaming + direct cold `HotCache` admission + split-K Q8 GEMM**:
     - Added bit-exact 32×64 4-group split-K `q4_mm8_w4` (`qkv_gate` 2.18×, `attn_q` 2.27×, `out` 1.70×) and 64×64 2-pass `q4_mm8_exact64_k256` (`hc_up` 1.85×, explicit `__fadd_rn`), plus `q4_mvf_t8` (2.51×), `q4_scan_delta` (2.05×), and `q4_bf16_rows` (6.6×).
     - Added direct cold-start `HotCache::claim_direct_slot` (`STREAM_DIRECT_WAVE=32`) and balanced GPU streaming (`target_gpu_pct=73`, `min_routes=3`, tunable via `WARP_Q4_GPU_PCT`) over a 29 MiB double-buffered `UploadStream` ring overlapped with CPU light misses (`start/finish_masked_ranks_into`).
     - Automatic RAM-aware placement (`auto` prefers `40 CPU / 0 GPU` standalone for maximum hot slots, or `38 CPU / 2 GPU` under `server.py` with `mmproj-F16.gguf` via a 3 GiB worker RAM reserve + single-pass `warm_experts` including `blk.40` so Windows file cache never pages).
2. **Ordinary 1-token decode (`qwen4.cu`, `src/expert.rs`, `src/qwen4/decode/sparse.rs`, `src/qwen4/decode.rs`)**:
   - Added 4-pool-per-warp `q4_qsa_score4` (4× fewer CTAs at 50K–120K, exact `W+32*j` order, 0 differing bits) and used `qsa_score_tile` for all `b >= 2`.
   - Added lock-free 8-thread dynamic work-stealing `steal_decode` (256-row gate/up halves + 512-row down quarters for `count=2..8` misses) and enabled the combined `grouped` (`q4_multi_mv8` + `q4_conv_l2` + `q4_shared_pack`) + `tuned` (`q4_hc_down8` + `q4_mv8_pair`) + `steal_decode` stack by default (`WARP_Q4_*=0` opt-outs).
3. **Exact speculative decode: CUDA-graphed `VerifyGraph(n=2..8)`, `<2 ms` DeltaNet rewind, & graphed native `blk.40` NextN/MTP (`src/qwen4/decode/vgraph.rs`, `mtp.rs`, `copy.rs`, `hot.rs`, `src/expert.rs`, `src/worker.rs`)**:
   - **`<2 ms` bit-exact DeltaNet-only rewind** (`RewindTrace`, `apply_rewind`): captures pre-conv `(qkv, beta, alpha)`, Layer 1 PLE `padded`, and sparse `raw` keys during verify; on rejection, restores checkpoint and rolls only `scan_conv + l2 + scan_delta + ple_state + qsa_tail` forward by `used` tokens (eliminating ~50 ms 40-layer replay).
   - **CUDA-graphed `VerifyGraph(n=2..8)`**: eliminates ~18.5 ms of WDDM `cuLaunchKernel` overhead per verify; uses fused `*_packed_rows`, 4-row `q4_hc_down8_t2..5`, `q4_mm8_s2..5`/`t2..5`, fused `q4_finish_ffn_hot_rows`, and 4 KiB smem `q4_copy_head2..5` (6 blocks/SM vs 1 block/SM with 32 KiB smem).
   - **CPU `StealBatchJob`**: row-split lock-free work-stealing + `_MM_HINT_T0` prefetch for `n <= 8` verify misses (~1.5× lower CPU miss latency).
   - **Native `blk.40` NextN/MTP drafter (`mtp.rs`)**: loads all 27 dense `blk.40.*` tensors (`38.4 MiB`) + 2,048-slot dense KV (`4 MiB`) + `6 MiB` scratch (`48 MiB` VRAM total) and runs `blk.40`'s 256 routed Q5_K experts (`528 MiB`) on CPU. Captured into 2 CUDA graphs (`pre` with fused `q4_mv13_eh4` + overlapped `shared_expert`; `post` with `q4_six_head_v2` + `q4_argmax_prob` exact softmax probability) for **~4.9–5.1 ms/draft**. Confidence-gated early exit (`cum_p < 0.78`, skip verify if `p_0 < 0.25`, tunable via `WARP_Q4_MTP_THRESH`) unified with 8-token-match Prompt-Copy (`spec` mode, default-on in `--worker` with `WARP_Q4_WORK_SPEC=0` opt-out, CLI opt-in via `WARP_Q4_SPEC=1` or `WARP_Q4_MTP=1..8`).
   - **Fixed `HotCache` verify adaptation** (`observe_verify_layer`, `pump_verify_uploads` with bounded cold-fill `<=128` and token-cadence step/decay) and 512-batch worker interior checkpointing (`crossed_checkpoint`).

### Full 50K / 80K / 100K / 120K context parity matrix (promoted binary, `batch=512`, `WARP_Q4_VERIFY=1`, `WARP_Q4_PROBE_SPEC=1`)

Every depth verified **`recall=true`** ("amber falcon"), **`different logits 0, finite=true`** vs 1-token sequential replay of the final 50 tokens, and **`exact_match=true`** (all 97 greedy token IDs identical between ordinary and speculative `spec` decode).

| Context `--ctx` | Probe depth | Placement (CPU/GPU + fixed hot) | 10K cold PP | Cumulative cold PP | Ordinary TG (96 tok) | Speculative `spec` TG (96 tok) | MTP accept | Log |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 50,000 | 49,900 | 40/0 + 1,828 fixed | 317.09 tok/s | **310.06 tok/s** | **24.13 tok/s** | **35.30 tok/s** (+46.3%) | 70.8% (63/89) | `target/perf-step6-matrix-20261225-141000/probe50k.log` |
| 80,000 | 50,000 | 40/0 + 1,481 fixed | 316.03 tok/s | **309.74 tok/s** | **23.72 tok/s** | **33.32 tok/s** (+40.5%) | 67.8% (61/90) | `target/perf-step6-matrix-20261225-141000/probe80k.log` |
| 80,000 | 79,900 | 40/0 + 1,481 fixed | 316.03 tok/s | **299.10 tok/s** | **23.92 tok/s** | **34.14 tok/s** (+42.7%) | 70.5% (62/88) | `target/perf-step6-matrix-20261225-141000/probe80k.log` |
| 120,000 | 100,000 | 40/0 + 1,018 fixed | 314.90 tok/s | **294.36 tok/s** | **23.52 tok/s** | **30.30 tok/s** (+28.8%) | 64.8% (59/91) | `target/perf-step6-matrix-20261225-141000/probe120k.log` |
| 120,000 | 119,900 | 40/0 + 1,018 fixed | 314.90 tok/s | **286.49 tok/s** | **23.45 tok/s** | **32.60 tok/s** (+39.0%) | 68.1% (62/91) | `target/perf-step6-matrix-20261225-141000/probe120k.log` |

### Paired 80K short/medium workload comparison (`--ctx 80000 --gpu 0`, `WARP_Q4_VERIFY=1`, 0 differing bits)

| Workload | Baseline PP (`base80k.log`) | Final Cold PP | Baseline Ordinary TG | Final Ordinary TG (`dec`) | Final Unified `spec` TG (`thresh=0.78`) | Spec Accept | Log |
|---|---:|---:|---:|---:|---:|---:|---|
| `mixed` (3,376 tok, batch 512) | 177.19 tok/s | **291.36–293.54 tok/s** (+65.7%) | 23.76 tok/s | **27.02 tok/s** (+13.7%) | **30.68 tok/s** (+29.1%) | 60.0% (66/110) | `target/perf-step5g-thresh-20261225-135800/t78.log` |
| `source` (1,689 tok, batch 512) | 152.60 tok/s | **280.47–285.98 tok/s** (+87.4%) | 24.95 tok/s | **27.71 tok/s** (+11.1%) | **31.54 tok/s** (+26.4%) | 54.3% (69/127) | `target/perf-step5g-thresh-20261225-135800/t78.log` |
| `code` (43 tok, 64 out, cold cache) | 72.6 tok/s | 79.5 tok/s | 24.52 tok/s | **27.10 tok/s** (warm **31.91** in `smoke.py`) | **36.37 tok/s** (+34.2% vs cold) | 82.1% (46/56) | `target/perf-step5g-thresh-20261225-135800/t78.log` |
| `novel` (51 tok, 128 out, cold cache) | 76.6 tok/s | 79.2 tok/s | 26.36 tok/s | **27.86 tok/s** | **33.54 tok/s** (+20.4%) | 63.1% (82/130) | `target/perf-step5g-thresh-20261225-135800/t78.log` |
| `echo` (244 tok, 64 out) | 106.3 tok/s | 108.8 tok/s | 27.16 tok/s | **30.66 tok/s** (+12.9%) | **61.95–63.38 tok/s** (2.2×) | 95.0% (57/60) | `target/perf-step5g-thresh-20261225-135800/t78.log` |
| `edit` (265 tok, 64 out) | 85.9 tok/s | 98.0 tok/s | 26.83 tok/s | **30.01 tok/s** | **76.83–84.11 tok/s** (2.6–3.1×) | 95.0% (57/60) | `target/perf-step5g-thresh-20261225-135800/t78.log` |

### Regression gate (all green on promoted `target/release/warp-qwen4.exe`)

- `cargo +stable-x86_64-pc-windows-gnu test --offline`: **17/17 passed** (`0` failed).
- `cargo +stable-x86_64-pc-windows-gnu test --release --offline --features qwen4 --target-dir target/qwen4-build -- --include-ignored --test-threads=1`: **45/45 passed** (includes `batched_projection_parity` for `q4_mm8_w4`, `q4_mm8_exact64_k256`, `q4_mm8_s2..5`, `q4_mm8_t2..5`, `q4_hc_down8_t2..5`, plus all sparse, hot, fused, grouped, and multimodal SSD tests).
- `python -B research/qwen4/smoke.py --tokens 64`: **PASS** (`64/64` reference tokens, **31.91 tok/s** ordinary coding median decode, **166.68 tok/s** 43-tok prompt).
- `python -B research/qwen4/bench.py --paired-code --batch 128`: **PASS** (fused **31.58 tok/s** vs unfused 20.44 tok/s, +54.5%, 0 differing bits).
- `python -B research/qwen4/prefix_smoke.py`: **PASS** (297.8–300.8 tok/s worker prefill, SSD prefix hit in 0.051 s, tool call + MTP verified).
- `python -B research/qwen4/prefix_work.py`: **PASS** (`30.2–34.2 tok/s` worker decode with `spec_mtp` during reasoning, SSD prefix + relaunch + follow-up).
- Live HTTP `server.py --ctx 80000 --no-browser` (`38 CPU / 2 GPU` auto with `mmproj-F16.gguf`, zero paging): **`server_smoke.py` PASS**, **`recovery_smoke.py` PASS** (**311.6 tok/s** cold 3.2K HTTP prefill, **33.68 tok/s** HTTP decode, interior rewind at `2,754/3,201`), **native multimodal vision PASS** (`' red'` on 64×64 PNG).
- `python -B -m unittest test_chat test_workbench`: **61/61 passed**.

### Abandoned / negative ideas (do not repeat)

- `q4_mm8_t64`, `q4_mm8_exact64`, `q4_mm8_w8` — superseded & removed by `q4_mm8_w4` + `q4_mm8_exact64_k256`.
- Raising `WARP_Q4_GPU_PCT` > 75% with `min_routes=2` — regressed `284 → 210 tok/s` (streaming 2-route experts wastes PCIe to save tiny CPU work).
- Host pinned bounce buffer for `stream_dma` — double-touched DDR4, regressed `source` `285 → 256 tok/s` (direct pageable `dma.copy_async` won).
- `WARP_Q4_MTP_ROPE_SHIFT=-1` — lowered `code mtp3` acceptance `80.7% → 74.1%` (`rope_shift=0` is exact).
- Cold-fill `fill=512` inside `pump_verify_uploads` — starved DDR4 for 3–4 verify steps before publishing (`fill<=128` won).
- `q4_mm8_s4` (`R=1`) on large `rows >= 2048` — lost 4× activation reuse vs `q4_mm8_t4` (`R=4`); keep `s2..5` for `rows <= 512` and `t2..5` for `rows > 512`.

### Next performance ideas (optional future work)

- **Warm `blk.40` MTP KV on the final 64–128 prompt tokens**: `blk.40` starts decode with `kv_len=0`, giving 82% acceptance on short prompts (`code`) vs 54–60% on long prompt-quoting tasks (`source`, `mixed`). A ~10 ms pre-decode KV fill of `blk.40` on the last 64 prompt tokens (or using `blk.40` batched prefill on the final chunk) could lift `source`/`mixed` acceptance from ~58% → ~75%+, pushing speculative decode into the **40–48+ tok/s** range even on long-context prose/code explanation.
- **Per-token `q4_hot_gu/down` specialization for `n = 2..5` verify**: Currently `VerifyGraph` runs `q4_enqueue_hot` + `q4_make_tiles8` + `q4_hot_gu/down_grp`; on high-hit warmed steps, `hot_expert` overruns CPU by ~4 ms (`wait` rises from 20.1 → 24.3 ms). Adding a 2-way/4-way unrolled `q4_hot_gu/down_grp` for `valid <= 4` could reclaim ~2–3 ms/verify.

## 23 December, sustained mixed-source prefill

The targets are 300 cold input tok/s and 50 ordinary greedy output tok/s. Use one 65,536-position reservation for quick iteration. Only expand the context sweep after a reproducible win. The live test uses the P4000, Huihui Q4_K_S, one permanently resident GPU expert layer, eight CPU threads, automatic hot experts, no vision and an empty prefix cache.

### Worker settings

Automatic text batches start at up to 128 positions while the GPU fills its first 1,536 expert slots, then grow to 512. A fixed 512 from the first token delayed admission and lost to 256 on the short mixed sample (142.51 vs 149.59 tok/s). The two stages now share projection and attention scratch. Only the boundary values and the current expert products need to survive the next route. A 512-row batch still uses a 257 MiB workspace and at most 256 rows of sparse selection scratch. Image positions and non-pipelined execution subdivide batches into stages of at most 256 rows. Explicit batch settings are ceilings.

At 512 the worker also groups up to eight CPU routes through the same expert. Use `WARP_Q4_WIDE=0` to limit groups to four. Batch 256 with `WARP_Q4_RAMP=0` and `WARP_Q4_WIDE=0` reproduces the previous schedule. Set `WARP_Q4_STAGE_TIMES=1` to log host stage times in microseconds. The masked CPU time excludes fully cold layers. The upload column includes waiting on the GPU stream. These are overlapping CPU/GPU operations, so the columns do not measure device utilization.

### Live Pi Build result

Pi 1.8.0 ran one cold task against the local Work extension. It received 55,222 input positions, reused zero, and wrote `cache_stats.py` using the server's OpenAI usage fields. The unedited function passed eight separate input checks after inspection. It covered missing fields, partial hits, a cache count above the prompt count and the real follow-up numbers. These checks were manual bench validation, separate from the script's AST check.

| Step | Prefill | Generated | Ordinary decode |
|---|---:|---:|---:|
| Initial write | 330.848 s, **166.91 tok/s** | 207 | 22.91 tok/s |
| After write | 0.761 s, 55,429 of 55,495 positions reused | 70 | 23.21 tok/s |

The full Pi process took 345.604 s. Loading the model took another 10.8 s on a warm Windows file cache. An idle-priority Rust build overlapped part of the run. The earlier 256-row attempt reached 51,898 of 55,221 positions at the 330-second progress tick, then failed during tool handling. Logging a Unicode arrow to a redirected legacy console masked the tool error. The server now omits private reasoning from this error log and escapes non-ASCII text. The successful run used a 256-token reasoning allowance and 1,024 output limit, increased from 64 and 640. The earlier run lacks a completed prefill record and is excluded from paired comparisons.

Host stage instrumentation covered 309.8 s of the first prompt. Masked CPU expert work occupied 88.7% of those intervals, including time overlapping GPU work. Scheduled CPU expert reads averaged 63.07 MiB per input token. They rose from 57.55 MiB/token at positions 10,036–30,356 to 67.45 at 30,356–50,144. The remaining opportunity is to reduce repeated CPU weight reads across groups of routes, particularly as the KV cache reclaims expert slots. Keep the mixed workload fixed while testing it.

### Short comparisons

Each pass resets expert residency and KV. The sweep checks the live recurrent state, logits, attention keys and values, pooled keys, token history and greedy IDs. Single pairs are directional. Estimated bytes count scheduled compressed weight groups and can differ from actual DRAM reads.

| Input and change | Control → trial input tok/s | Scheduled CPU MiB/token | Greedy tok/s |
|---|---:|---:|---:|
| 3,376 mixed tokens, 256 → 128 then 512, groups of four | 148.92 → 167.81 | 98.07 → 82.84 | 22.39 → 22.31 |
| 1,689 Python tokens, 256 → 128 then 256 | 134.46 → 143.40 | 111.86 → 100.52 | 23.00 → 23.98 |
| 1,689 Python tokens, 256 → 128 then 512, groups of eight, first pair | 126.07 → 141.72 | 111.56 → 75.05 | 23.14 → 23.39 |
| Same Python test, reversed order | 118.39 → 138.68 | 112.10 → 74.96 | 21.66 → 20.81 |
| 1,689 Python tokens, 512, groups of four → eight | 119.87 → 127.84 | 119.69 → 89.11 | 7 steps, omitted |
| 1,689 Python tokens, direct rank packing at 512 | 123.81 → 117.81 | 120.13 → 120.35 | 7 steps, omitted |

Do not add percentages across tests. The microbenchmark for replacing Q5 high-bit comparisons with shifts also failed to improve the four-route kernel. Keep the original unpacking.

The separate `ranks` test distributes up to four uncached experts to pairs of CPU threads during ordinary generation. Each thread quantizes one 256-element block before the pair synchronizes. The pinned code prompt matched the reference 64 IDs. Excluding warmup, two pairs gave 23.75 → 23.85 tok/s over 126 steps per side and one win. Keep `WARP_Q4_PAIR_RANKS=1` experimental. Short decode samples varied in both directions and a low-priority build overlapped some measurements. No demonstrated ordinary generation speedup.

### Reproduce

Set the shard environment variables as below. Use an idle GPU and a new private directory for each live run. `--mixed` concatenates eleven complete Rust, Python, HTML, CSS and JavaScript files from commit `02e8ad7`. Pi attaches the source and writes a Python helper for uncached input counts. Inspect the result separately from the timing. The benchmark parses the file without executing it.

```powershell
$run = "target/mixed-" + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $run | Out-Null
$env:WARP_Q4_CACHE_DIR = Join-Path (Resolve-Path $run) 'cache'
$env:WARP_Q4_CACHE_MIB = '0'
$env:WARP_Q4_HOT_MIB = 'auto'
$env:WARP_Q4_VERIFY = '1'
$env:WARP_Q4_STAGE_TIMES = '1'
python -B research/qwen4/sweep.py --ctx 65536 --gpu 1 --stage-times --log "$run/short.log" mixed:rise:1:48:512 source:ramp:1:40:256
python -B research/qwen4/sweep.py --ctx 65536 --gpu 1 --stage-times --log "$run/ranks.log" code:ranks:3:64:256 source:rise8:2:40:512
python -X utf8 -B -u research/qwen4/pi_depth.py --root "$run/project" --ctx 65536 --gpu 1 --batch 512 --mixed --exe target/qwen4-build/release/warp-moe.exe
```

## 23 December, cold prefill and switch recovery

Qwen4 workers now default to batch 256 when set to automatic. A large text batch runs in two causal halves. While the CPU processes the current expert misses, the GPU prepares the next half's attention and routing. Shared GPU scratch is ordered on a single stream, with separate live activations for the two halves. Small requests, profiling and multimodal position batches retain the single-stage path. Captured single-token decode graphs are unchanged.

- Grouped attention reads one tile for eight query heads. On the P4000, median CUDA timings for 128 rows at 30K, 50K and 100K were 19.197 → 5.312, 18.952 → 5.343 and 19.980 → 5.333 ms per layer. At each depth 17,436,672 temporary FP32 values matched exactly. The dense and sparse boundary tests also passed.
- With automatic hot-expert VRAM, temporarily store additional complete experts in unused KV rows. Retire a stripe, drain transfers and invalidate pointers before attention, decode or disk recovery can overwrite it. At 114,688 allocated positions this can start with up to 1,230 extra slots and returns those bytes progressively. Explicit numeric hot-cache limits stay fixed. Long prefill uses decayed route counts to rank uploads separately from decode, plus a tighter GPU grid.
- The departing text session now saves its completed reply on a project switch if at least 64 positions have accumulated since the checkpoint. This adds work on departure. Skip the extra save when space is tight, images or replacement characters are present, or the incoming lookup depends on the same slot.

### Full model results

Each paired pass resets the expert cache and processes all input positions from scratch. Both sides allocate for batch 256, with 869 fixed slots, one GPU expert layer and 114,688 positions. The control uses 128-row chunks. The candidate uses 256-row chunks and the combined changes above. The sweep uses worker chunk boundaries and excludes disk snapshots, HTTP and tokenization. Both prefill and final state, including logits, matched bit for bit. All greedy IDs matched.

| Cold input | Control tok/s | Candidate tok/s | Scheduled CPU expert MiB/token |
|---|---:|---:|---:|
| 265-token edit, one pair | 71.93 | 85.73 | 154.35 → 174.91 |
| 1,689-token Python file, first pair | 93.35 | 147.03 | 135.34 → 112.18 |
| Same file, reversed order | 96.25 | 141.10 | 135.52 → 112.11 |
| 3,227-token registry, one pair | 108.61 | 184.40 | 104.96 → 62.47 |

For the reversed Python pair, ordinary decode rose from 22.30 to 24.59 tok/s over 39 steps. CPU bytes are estimates of scheduled weights. Registry prefill served 716,639 of 1,006,824 expert routes on the hot path, up from 447,347. This data cannot isolate individual contributions.

The separate server-adapter JavaScript fixture at 32,768 context and one GPU expert layer took 50.558 s for 9,985 cold tokens (197.5 tok/s, zero prefix hits, answer 29), down from 74.489 s earlier on 23 December. That historical comparison used a different build and concurrent load. With zero permanently resident GPU expert layers, automatic expert placement had 2,074 fixed slots and took 50.141 s (199.1 tok/s). The difference is too small to justify changing layer placement. Both passed the 816 answer, restart and 817 follow-up checks.

The latter run added 1,327 new positions in 6.482 s (204.7 tok/s) on the continuation. The separate smoke test replayed 1,812 positions with a changed prefix in 8.154 s (222.2 tok/s, no KV hits). Both had warm expert weights. Do not count those as fresh-worker measurements.

Doubling the prefill upload cap to 128 with zero pinned expert layers took 50.929 s (196.1 tok/s) on the same 9,985 cold positions. Keep 64. Next, measure CPU stalls and expert transfer time on mixed source files, then rerun the full Pi growth sequence with batch 256. Only the 100K revisit used the faster schedule in the live Pi tests.

**100K Pi restart.** The candidate reopened the same Pi CLI session described below with a new Python server and worker, changing from batch 128 to 256. It reused 100,344 of 100,632 tokens with a 4.994 s SSD read, 8.279 s total prefill and 15.071 s complete turn, plus 11.00 s for model load. Pi renamed the function, switched projects, created check.py and returned to undo the rename. The return reused all 100,809 previous positions out of 100,916, spent 1.311 s restoring and 2.360 s total on prefill, generated at 23.50 tok/s and finished in 8.437 s. The final file matched the original exactly. Compare the prior 7.807 s prefill and 13.883 s turn below as different edits at similar depths. Disk and OS cache conditions vary.

Set `WARP_Q4_FAST_PP=0` for the earlier automatic worker schedule and `WARP_Q4_SEAL=0` to turn off departing-session saves. Per-feature worker overrides set to 0 disable `WARP_Q4_PIPE_PP`, `WARP_Q4_GROUP_ATTN`, `WARP_Q4_ELASTIC`, `WARP_Q4_ADAPTIVE` or `WARP_Q4_TIGHT_TILES`. Explicit worker batch sizes below 256 keep the single-stage schedule. Offline CLI controls retain their prior defaults. After building the candidate, reproduce with an idle GPU and the two shard environment variables below.

```powershell
$tc = '+stable-x86_64-pc-windows-gnu'
cargo $tc test --offline --release --features qwen4 --target-dir target/qwen4-build compare_batched_attention -- --ignored --nocapture --test-threads=1
python -B research/qwen4/sweep.py --ctx 114688 --gpu 1 --log target/paired-new.log edit:joint:1:8:256 source:joint:2:40:256 registry:joint:1:16:256
$env:WARP_TEST_BATCH = '256'
$env:WARP_TEST_GPU = '1'
python -B research/qwen4/prefix_work.py
```

## 23 December, real Pi project switches

Local Pi 1.8.0 ran in Build mode against the loopback server with the working-tree Work extension. The inputs are synthetic Python registries attached using Pi's file argument. Each turn ran in a fresh Node process with its project's stable session ID. The registry project grew across all three depths. A second project wrote a Python build marker between each large write and edit. No manual fixes or cache seeding. The script parses the generated files with Python's AST and checks the renamed function's literal return value.

Qwen4 Huihui Q4_K_S on the P4000, installed f8ac8b8, 114,688 positions, eight CPU threads, one GPU expert layer, batch 128, 947 full-expert slots. Isolated 5 GiB SSD limit. The 64-token thinking cap, four-call limit and 640-token output budget were fixed for each test. A low-priority build overlapped parts of the run, so these numbers describe the interactive session. The full model was already loaded. Each line is one sample.

| Pi stage | New positions / prompt | New input tok/s | Return reused / prompt | SSD read | Return prefill incl. read | Return edit tok/s | Whole Pi return |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30K | 27,132 / 30,063 | 80.5 | 30,055 / 30,366 | 0.378 s | 3.792 s | 23.02 | 9.802 s |
| 50K | 19,506 / 50,047 | 80.3 | 50,039 / 50,350 | 0.602 s | 4.012 s | 23.33 | 9.982 s |
| 100K | 49,522 / 100,047 | 84.2 | 99,785 / 100,352 | 1.080 s | 7.807 s | 23.28 | 13.883 s |

All three write and edit pairs passed. Pi retrieved (631, 5376), (588, 2046) and (32, 4408), then renamed each function without changing the tuple. The second project's three writes also succeeded. The initial 2,803-token Pi setup ran cold at 100.0 tok/s. The 30K, 50K and 100K stages took 337.22, 242.89 and 588.43 seconds of prefill respectively. These are incremental measurements. The exact prompt sizes came from the engine after formatting. Whole Pi return includes launching Pi, prompt processing, generation, tools and the final reply.

### Reproduce

With the model shard environment variables from the next section, use fresh directories for both the sessions and store. The scripts require the local Pi CLI and the standard Qwen worker. Never point this benchmark at a real Work project or a shared cache.

```powershell
$env:WARP_Q4_CACHE_DIR = Join-Path $env:LOCALAPPDATA "WarpDrive61\pi-benchmark"
$env:WARP_Q4_CACHE_MIB = '5120'
python -B research/qwen4/pi_depth.py --root target/pi-benchmark
python -B research/qwen4/pi_depth.py --root target/pi-benchmark --revisit 100000 --batch 256
```

Keep the per-project Pi configuration, generated source, logs and metrics private. The default launcher uses the saved server settings and may have a smaller context. Allow Pi extra context for compaction and responses above the target depth.

## 23 December, persistent developer prompts

Qwen4 workers now keep up to 12 text-prefix slots under `%LOCALAPPDATA%\WarpDrive61\prefix-v1`. The worker still tries live state and four RAM checkpoints. A longer SSD match can win after project switches, retries or worker restarts. Check the worker log for `SSD prefix hit` and compare `cached_tokens` with `prompt_tokens`. The worker never hydrates KV for a count. An immediately repeated request can reuse the count's tokenization and plan.

**Tested on the P4000 with Huihui Q4_K_S.** These are individual observations. The Work fixture uses the real server adapter with the Pi envelope, reasoning and two successive Python Worker instances. It does not invoke the Pi CLI. The data below predates the final previous-cut retention change. The fixture uses eight CPU threads, one GPU expert layer, batch 128 and automatic hot experts. Model loading took 11.08 and 11.61 seconds separately. A release build ran concurrently with part of the test. Use the timings to evaluate reuse, not to compare decoding rates.

| JavaScript fixture | Reused / prompt | Worker prefill | Whole request | Answer |
|---|---:|---:|---:|---:|
| Cold read | 0 / 9,985 | 74.489 s | 75.851 s | 29 |
| Add 100 declarations | 10,018 / 11,345 | 10.977 s | 12.062 s | 816 |
| Return after another project | 11,337 / 11,345 | 0.287 s | 1.151 s | 816 |
| Reopen after 32,768 → 49,152 context resize | 11,337 / 11,345 | 0.432 s | 1.806 s | 816 |
| Follow-up after reopen | 11,369 / 11,393 | 0.393 s | 1.402 s | 817 |

The cold read processed 134 tokens/s. Only credit uncached tokens toward prefill throughput. Whole request includes reasoning, generation and adapter overhead. The worker's prefill includes reading a matching checkpoint, and excludes tokenization. The second fixture, `prefix_smoke.py`, times first emitted token from the pipe write. In the initial expanded run, the same 1,788-token prompt took 13.097 s cold, 0.125 s from RAM and 0.168 s returning from another prompt. Two new requests with the same tool definitions reused 778 of 797 and 778 of 796 tokens. An edited tool definition, changed initial message and corrupted KV each forced replay. An uncommitted suffix was ignored after a restart.

The release candidate also restored the earlier branch after the context resize, reusing 1,780 of 1,788 tokens in 0.217 s to first token. The final same-prompt comparison took 12.962 s cold, 0.127 s from RAM and 0.168 s from SSD after switching. These are warm filesystem results. A physical SSD read after a Windows reboot may take longer.

### Storage and controls

- Set `WARP_Q4_CACHE_MIB` before launching. Default 4096, maximum 65536, 0 disables both disk features. No new snapshot is started if the projected write leaves less than 2 GiB free. A temporary state file needs about 63 MiB of headroom. The slot budget covers committed inference files. A 100K text prefix costs roughly 2.1 GiB plus an optional previous state. Older slots are evicted by last use. No time-based expiry.
- `WARP_Q4_CACHE_DIR` overrides the parent directory. Use a private local SSD. Concurrent writers cannot open the same inference store. Model shard canonical paths, sizes and modification times, sparse mode and format version scope matches. Replacement with identical metadata requires clearing the store. Bump the format version when numerical semantics or layouts change.
- Only matching text prefixes are serialized. The engine hashes the generated base bytes and exact input IDs separately. An image can follow the cached text. Checkpoints containing image positions remain in RAM. The server's vision embedding cache is separate.
- The system/tool block can get a separate checkpoint from 512 tokens. Long reads save progress at approximately 8K intervals. Rolling saves require at least 512 tokens of growth, append KV and complete sparse groups, and atomically replace the recurrent-state file. With room and hard-link support, one prior state shares the KV file for late edits. A stop or crash can lose recent unsaved work. Invalid data causes replay. Checksums cover accidental damage.
- The engine stores sensitive, **unencrypted** model state and hashes. The separate `pi-v1.dpapi` file stores Windows-user-encrypted tool and text replay data so Pi can reconstruct exact prompts across restarts. It is capped at 16 MiB before encryption. Set `WARP_Q4_PI_RESUME=0` to disable this file. Pi keeps up to 24 text continuations in RAM. DPAPI failures fall back to memory. These settings do not erase existing files. With the server stopped, remove only the dedicated `prefix-v1` directory and `pi-v1.dpapi` to clear these two caches.

### Reproduction and next tests

From `moe`, set `WARP_TEST_Q4_HEADER` and `WARP_TEST_Q4_TABLE` to the two shard paths, then build the Qwen release into `target/qwen4-build`. With the GPU idle, run the following sequentially. Both use temporary stores.

```powershell
python -B research/qwen4/prefix_smoke.py
python -B research/qwen4/prefix_work.py
```

Use `WARP_Q4_CACHE_MIB=0` on the **server** for cold controls such as `live_bench.py`. Next measure mixed 30K/50K/100K projects, eviction under disk pressure, power-loss recovery, and first reply after real Pi tool chains. Track bytes written per turn and p50/p95 wait time. Test a projector-bound vision checkpoint format before enabling disk reuse past images. Continue cold prefill experiments separately.

## 22 December, deployment notes

The ordinary generation target is 50 tok/s and the prompt target is 200 tok/s. The table covers greedy inference with the Huihui Q4_K_S shards at 80,000 allocated positions, two GPU expert layers, batch 128 and automatic hot cache. Input lengths are actual processed positions. Timing excludes load, repeated branch tests and checkpoint overhead. The initial generation column uses the original projection graph. The last two columns pool 192 ordinary steps per side from two warm paired branches, excluding the first pair. Faster repeated generations benefit from hot experts.

| Actual depth | Prompt seconds | Prompt tok/s | First reply tok/s | Warm original | Warm tuned |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 78.987 | 103.71 | 22.54 | 26.09 | 27.13 |
| 30,000 | 343.066 | 87.45 | 21.73 | 25.59 | 25.18 |

Both depths recalled amber falcon. All 248,320 finite logits matched on a serial replay of the final 50 input tokens. Branch IDs and live state matched. The tuned projection graph won 2/2 warm pairs at 8K and 1/2 at 30K. Keep `WARP_Q4_TUNED_MV=1` experimental. Earlier archive runs reserved 102,400 positions, so the 30K rate here cannot isolate a kernel gain against those results. No new 50K or 100K run was made.

The archive run used the initial 1-output × 8-token PLE kernel. A follow-up 8-output × 8-token tile preserves each warp's accumulation order and improved 128-row key projection time from 30.18 to 3.71 ms against the original scalar kernel. The smallest tested valid tile (8 inputs) took 0.238 vs 1.835 ms. The new kernel is used from eight inputs and supports partial final tiles. Both PLE revisions leave the single-token path unchanged. See `mv-depth.log` and `ple8-gpu.log` in `target/perf-20261222-2010`.

CPU scheduling experiment (`bench_adjacent_groups`, synthetic routes on actual layers 0/8/16/24, two warmups plus eight measured pairs) kept remainders adjacent to other tasks for the same expert. Results matched bit for bit but median layer time rose from 24.681 to 24.926 ms at batch 128 and 42.589 to 43.432 ms at 256. Keep longest-group-first in production.

### Final short-prompt check

The second PLE tile was compared with the original single-token projection in the same process at 32,768 allocated positions, one GPU expert layer and batch 128. Six measured pairs on a repeated 265-token edit pooled at **133.00 → 142.43 prompt tok/s**. Four of six pairs improved. Individual prompt rates varied widely. This effect includes system noise and cache differences. The 8× isolated projection speedup applies to one operation only.

The worker comparison then reset the expert cache for each side. Across two measured pairs on the same input, intermediate uploads and early publication improved prefill **71.21 → 83.64 tok/s** and ordinary generation **22.79 → 27.38 tok/s** (47 steps per pass). Estimated CPU expert reads fell from 191.80 to 150.22 MiB/token. Both sides used the new PLE tile. Do not add the percentages from these experiments. The larger edit-specific speculative result below is a different workload.

```powershell
python -B research/qwen4/sweep.py --audit --ctx 32768 --gpu 1 --log "$run/ple8.log" edit:ple:7:3:128 edit:rapid:3:48:128 code:mv:3:64:128 novel:mv:3:64:128 sparse:copy32:1:224:128
```

The next useful measurements are a paired benchmark at 50K and 100K with the final kernel, a longer varied-source test of the cache policy at the same slot count, and a profile of the serialized GPU work before CPU routing. Run the long control and candidate with identical context reservations, layer counts and background load. Keep the grouped and tuned decode graphs optional until they win across depths.

### Installed build checks

The local launcher binary was replaced with the verified PLE and worker cache build after the isolated server checks. The previous executable was preserved in the local run directory. No model files, UI state or executables are shipped in Git. To rebuild from source on Windows, run `moe\build.bat qwen4` from the repository root with the inference worker stopped. The launcher only builds a missing binary automatically.

* 19 Qwen4 and 16 default backend unit tests, 12 selected Pascal/parity tests and nine planner/benchmark tests passed. The final sparse edit audit matched every logit across 197 verifier rows.
* The development checkout passed 71 API and Work tests, six Pi tests, and the Chat, streaming and Work browser suites. The temporary HTTP server passed the 2,637-token recall check, retained 2,639 tokens on follow-up, streamed in Chrome, and respected stop strings, output limits and the reasoning budget.
* With local native vision support and the companion projector installed, add `--vision` to the worker smoke test. It submits the same caption with a red and then a blue 512 × 512 image. Both image changes required fresh input and both retries reused 288/296 tokens, with the correct color on each request. Only the optional vision check needs the development vision integration.
* In this isolated worker, experimental `WARP_Q4_WORK_COPY=24` reproduced the edited 205-token file at 76.02 and 79.18 tok/s on retries. The first retry reused 257/265 prompt tokens after cancellation. The default launcher still uses ordinary generation. Generated text with little overlap can lose time to rejected drafts.
* A final isolated replay using the installed build and `recovery_smoke.py --rows 150` passed both branch tests. A late edit reused 1,917 of 2,160 input positions. Prefill took 1.75 s versus 12.91 s on a fresh prompt with the same answer. The fresh pass processed 167.3 tok/s. The time saved on rewind comes from skipping previously processed tokens. See `preflight-recovery.log`.

## 22 December, cache and projection experiments

**Web worker finding.** Each HTTP step supplied at most one batch to the runner. The CLI's internal multi-chunk upload hook never ran for intermediate HTTP chunks. On an empty cache this left experts on the CPU for almost the entire prompt. The text and multimodal workers now service uploads between chunks. Once an asynchronous upload is complete, the compute stream can use it at the next existing routing readback. A pending transfer never blocks that readback.

The new schedule admits at most 512 experts into **empty slots** between chunks. It keeps the old budgets after the final batch and when the cache is full. An explicit `WARP_Q4_HOT_BURST` still overrides the initial batch size. Set `WARP_Q4_EARLY_HOT=0` to defer publication and use the old burst size. The worker will still pump between chunks. Neither schedule changes expert ranking, weights or quantization.

First screen on the P4000 with 80,000 positions allocated, two GPU expert layers, 38 CPU layers, 1,090 slots and batch 128. Each side started with empty slots. Timings include prompt lookup and inference with the worker's balanced chunks and eight-token retry suffix. HTTP and snapshot overhead are excluded. Each row pools two measured pairs after one discarded pair. The compiler overlapped the start of the first measured source candidate, so use these as directional measurements.

| Actual input | Prompt tok/s, old → rapid | Ordinary tok/s, old → rapid | Estimated CPU expert MiB/token |
| --- | ---: | ---: | ---: |
| 265-token edit | 75.08 → 85.46 | 23.35 → 25.02 | 186.93 → 146.49 |
| 1,689-token Python source | 77.41 → 92.88 | 23.25 → 23.24 | 174.06 → 124.36 |

The CPU estimate counts scheduled weight bytes, including repeated expert tasks. It does not measure DRAM bus traffic. A 512-slot budget alone slowed the short CLI edit from 79.00 to 72.98 prompt tok/s. Publishing completed copies earlier was important. With the same 512 budget in both worker paths, early publication increased short-edit prefill from 77.20 to 87.97 tok/s with generation unchanged. See `paired-worker.log` and `fill.log` in the local run directory below.

**Initial kernel screen.** The 8192 × 260 Q8 projection parallelizes the integer work across a warp per row, then accumulates the scaled terms in the original eight-lane order. A second kernel shortens the unroll on larger matrices. The first PLE experiment reused each BF16 weight across eight input tokens on batches of at least 16. `WARP_Q4_PLE_TILES=0` restores single-row PLE. In `tuned_projection_parity`, the 260-output projection took 23.56 → 15.15 µs, the 4096 × 2048 projection 65.44 → 59.41 µs, and the 128-token PLE key projection 29.45 → 17.07 ms. Outputs were bit-identical. These are isolated kernel measurements.

**Full-model screen.** At a real 8,192 positions, the initial 96-step reply ran at 22.54 tok/s after 103.71 tok/s prefill and recalled the phrase. A 50-token serial replay matched all 248,320 logits. With warm experts, the two alternating 96-step repeats per side improved from 26.09 to 27.13 tok/s with the tuned graph. The short CODE and BFS screens each improved in three of four pairs, but overlapped UI tests. The isolated PLE change lost both short edit pairs (106.83 → 103.88 prompt tok/s), so repeat on a quiet system before promoting that path.

**Reproduction.** Use the build and preflight below. The `rapid` job compares the previous worker with the new inter-chunk schedule. `worker` tests the hook alone. `early` isolates the publication barrier. `mv` compares the new projection graph with the original one. `ple` compares batched BF16 with scalar PLE. `--probe` optionally follows the short jobs with one growing archive, starting from an empty expert cache. A repeated branch restores the checkpoint, replays the suffix, then times ordinary generation. Verification covers greedy IDs, position and history, all newly appended keys, recurrent state, sparse pools and final logits. Each depth discards one warm-up pair and alternates order. Deep comparisons reuse the common prefix and bound host verification memory by the branch size.

```powershell
python -B research/qwen4/sweep.py --ctx 80000 --gpu 2 --log "$run/worker-pairs.log" edit:worker:3:48:128 edit:rapid:3:48:128 source:rapid:3:40:128 edit:early:3:32:128
python -B research/qwen4/sweep.py --ctx 80000 --gpu 2 --probe 8192,30000 --probe-pairs 2 --log "$run/depth.log" edit:rapid:3:48:128 code:mv:5:64:128 novel:mv:5:80:128 edit:ple:3:3:128
```

## 22 December follow-up, fast iteration on the P4000

Use the separate Cargo candidate from step 2. The launcher executable and user server are unchanged. Local evidence lives in `target/perf-20261222-2010`. The older queue below is retained for reproduction. Recheck GPU ownership before starting another load. The web server can be listening with an offline worker.

After preflight, run several small tests in **one** process. Each job is `fixture:variant:pairs:output-cap:batch`. Use a fresh log name. Add `--analyze` with the same arguments to re-read the saved log and sibling `.out` without running the GPU.

```powershell
python -B research/qwen4/sweep.py --log "$run/screen.log" edit:direct:3:3:128 edit:batch:3:3:256 code:dma:3:64:128 novel:grouped:3:64:128 edit:copy24:3:224:128
python -B research/qwen4/sweep.py --log "$run/confirm.log" source:batch:3:4:256 source:fill512:3:32:128
python -B research/qwen4/sweep.py --audit --log "$run/heads.log" sparse:copy32:1:224:128 echo:copy32:1:224:128
```

* Default reservation is 32,768 tokens with 39 CPU expert layers, one GPU layer and automatic hot cache. Actual prompt length is printed separately. The largest batch in the plan determines the workspace and hence the slot count. Compare within a job. Pair zero warms up, then the order alternates. One pair checks correctness only. Decode timings with caps below 32 are suppressed. Each pass resets inference state, without a reused prompt prefix.
* `direct` skips serial CPU rank compaction. `wide` tests groups up to eight instead of four. `tiles` bounds GPU grids by routed work. `batch` compares against 128. `dma` compares selective rank transfers with full transfers. `grouped` compares grouped projections with split projections. `copyN` compares exact speculative lookup with ordinary greedy. `fillN` empties the expert cache on **both** sides before each pass and compares the initial upload budget with 128. Other jobs keep resident experts across passes.
* Verification checks IDs, history and live bit patterns after prefill and generation, including recurrent state, keys, pooled keys and logits. The CODE fixture adds a pinned ID check. Full edit and echo jobs also check literal output. Audit includes a serial comparison of every proposal row. Exclude audit timings from performance claims.
* The original eight-job `fast.log` used one 62.3 s load. That prototype enabled direct packing and tighter grids on both sides except when comparing those options. The current driver isolates each variant against source defaults. `audit.log` already uses those isolated defaults.

| Test | Control → candidate, tok/s | Decision |
| --- | ---: | --- |
| CODE ordinary, six warm pairs, 63 steps each | 31.11 → 31.73 | Grouped improved CODE, regressed on fresh BFS (29.81 → 29.41). Keep optional. |
| CODE ordinary, three warm pairs | 29.37 → 30.77 | Keep the existing selective rank uploads in candidate source. |
| 265-token edit prefill | 127.55 → 127.67 direct, 123.89 → 119.26 wide | Keep direct packing experimental. No case for wider groups. |
| Smaller GPU launch grids | 149.15 → 146.35 edit, 108.36 → 109.32 profiled source | Preserve as opt-in `WARP_Q4_TIGHT_TILES`. |
| Batch 128 → 256 prefill | 120.89 → 125.65 edit, 103.86 → 110.82 source | Both warm source pairs won at 1,689 tokens. Slot count held at 1,818 for both. Check lost cache capacity at real serving context before changing defaults. |
| Copy24, one warm pair | 28.57 → 80.52 edit, 29.72 → 27.41 fresh BFS | Accepted 186/196 vs 0/14 proposals. All four edit outputs matched. Keep optional. |
| Two-row echo | 28.93 → 33.46 | Even perfect pair acceptance (29/29) falls short of 50 on this sample. Budget checkpoint and target verification costs before adding a draft model. |

Profile interpretation changed. Worker time and wake means now use the same per-dispatch weighting as maxima, including hit-only layers. Ignore negative tails in older logs. The source profile spent about 9.4 of 14.7 s in CPU batch work, including about 0.24 s of final compaction. For decode, 50 tok/s requires the **whole** step to fit 20 ms. The serialized GPU stage alone took about 21 ms here. Target it and the output head as well as CPU misses.

Validation passed for 19 Qwen4 tests, 16 default backend tests, 11 selected Pascal/parity tests and 7 model planner tests. The serial head audit matched all logits on 197 sparse and 202 echo rows. The temporary HTTP worker got 257/265 cached tokens on retry after cancellation. Cold replay, stop/length, browser streaming, reasoning cap and late-edit rewind matched the expected behavior. These tests used the development harness checkout and a fresh temporary Work home.

## Completed before the pause

All rates below are tokens per second. Both runs processed a real growing archive with `--ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97`. The baseline auto-selected 38 CPU and two GPU layers. The second run pinned that same split with `--gpu-layers 2`. Both used `WARP_Q4_HOT_MIB=auto` with 832 full hot slots. Each point recalled amber falcon, generated 96 decode steps and replayed a 50-token suffix with zero differences among 248,320 finite final logits.

| Context | Baseline PP | Tiled PP | Baseline decode | Tiled decode |
| ---: | ---: | ---: | ---: | ---: |
| 30K | 79.83 | 81.89 | 17.19 | 20.28 |
| 50K | 75.43 | 78.56 | 19.80 | 18.56 |
| 100K | 68.64 | 76.68 | 18.69 | 18.74 |

At 100K the prompt took 1,304.166 s versus 1,456.865 s (152.699 s saved). The directional change at 50K means ordinary long decode still needs a longer paired control. Background CPU activity differed during these single runs. Loading time is excluded. The long candidate contained the new selector and tiled scores but still used full CPU rank uploads.

| Local log in `target` | Scope and decision |
| --- | --- |
| `q4-7a202e1-100k-auto.log` | Baseline binary still in `target/release/warp-qwen4.exe`. |
| `q4-tile-100k-auto.log` | Sparse candidate preserved as `target/warp-q4-tile.exe`. |
| `q4-pass-gpu2.log` | Ten Pascal checks passed. At 100K × 128 the score kernel fell from 25.7546 to 5.0186 ms per layer, selector from 729.22 to 491.20 µs. These are kernel times. |
| `q4-copy24.log`, `q4-copy24.txt` | Exact CLI edit 26.04 ordinary vs 65.54 speculative, 186/196 accepted. Six literal edits matched. Fresh traversal 24.05 vs 23.93, no accepted drafts. |
| `q4-copy-audit.log` | Sparse and echo, all 399 proposal rows checked against the serial head. Exclude audit overhead from performance claims. |
| `q4-copy-dma.log` | Selective upload 29.71 vs full 28.81 ordinary on CODE. Six warm paired wins, 39 CPU layers and one GPU layer. |

## Historical queue and reproduction commands

The original process waiting on the long probe was stopped before compiling. The follow-up above supersedes that status. Source includes experimental worker prompt-copy, range copies enabled for hot-cache decode, grouped Q8 projections, fused convolution/L2 and shared packing. Check the build used for each result before comparing it with the installed binary.

Open a fresh PowerShell window. Run the sections below in order in that same shell. Stop on errors, keep the logs, and check GPU availability with the user if needed. Never terminate a server you did not start.

### 1. Preflight

```powershell
Set-Location -LiteralPath (Join-Path (git rev-parse --show-toplevel) 'moe')
git status --short --branch
git log -5 --oneline
if ((git branch --show-current) -ne 'moe') { throw 'Wrong branch' }
if (Get-Process warp-qwen4,warp-moe,warp-q4-tile -ErrorAction SilentlyContinue) { throw 'A worker is active' }
if (Get-NetTCPConnection -State Listen -LocalPort 8787 -ErrorAction SilentlyContinue) { throw 'Check the running server' }
nvidia-smi
if (Get-ChildItem Env:WARP_Q4_*) { throw 'Inspect inherited experiment flags. Use a fresh session.' }
$dir=Join-Path $env:USERPROFILE '.lmstudio\models\huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF'
$env:WARP_TEST_Q4_HEADER=Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
$env:WARP_TEST_Q4_TABLE=Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
$env:WARP_Q4_VERIFY='1'
$env:WARP_Q4_HOT_MIB='auto'
if (!(Test-Path -LiteralPath $env:WARP_TEST_Q4_HEADER) -or !(Test-Path -LiteralPath $env:WARP_TEST_Q4_TABLE)) { throw 'Missing shard' }
$run = 'target/resume-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $run -ErrorAction Stop
$toolchain = '+stable-x86_64-pc-windows-gnu'
$flags = @('--release','--offline','--features','qwen4','--target-dir','target/qwen4-build')
function Assert-WarpSuccess { if ($LASTEXITCODE -ne 0) { throw "Failure $LASTEXITCODE. Inspect $run before continuing." } }
```

### 2. Rebuild the candidate only and test both backends

```powershell
python -B compile.py --qwen4 *> "$run/cuda.log"
Assert-WarpSuccess
cargo $toolchain build @flags *> "$run/build.log"
Assert-WarpSuccess
cargo $toolchain test @flags -- --test-threads=1 *> "$run/qwen-cpu.log"
Assert-WarpSuccess
cargo $toolchain test --offline *> "$run/cyber.log"
Assert-WarpSuccess
$checks = @('grouped_decode_parity','grouped_expert_parity','pascal_parity','fused_decode_parity','batched_projection_parity','tuned_projection_parity','sparse_pool_boundaries','sparse_selection_and_attention','pascal_hot_expert_parity','compare_sparse_scores','compare_sparse_selector','pascal_head_benchmark')
cargo $toolchain test @flags -- --ignored --test-threads=1 --nocapture @checks *> "$run/gpu.log"
Assert-WarpSuccess
Get-Content "$run/gpu.log" -Tail 22
```

Expected 12 selected Pascal tests. Require zero mismatches. Do not use the install batch until the candidate passes. Keep old graphs for comparison.

### 3. Test grouped launches in the same resident process

```powershell
python -B -u research/qwen4/copy_bench.py --grouped --tasks code --rounds 7 --tokens 64 --log "$run/grouped.log"
Assert-WarpSuccess
```

This was the next timed experiment. It uses two fused graphs with the same rank-upload strategy, discards one warm-up pair and alternates six warm pairs. Compare pooled ordinary tok/s and the pinned 64 IDs. Keep `WARP_Q4_GROUPED` unset unless the new path passes and improves multiple workloads. If it regresses, isolate QKV + beta/alpha, convolution + L2 and shared gate + packing independently. Check whether CPU misses mask launch savings.

### 4. Test the new server worker in isolation

```powershell
python -B -u research/qwen4/copy_worker_smoke.py --browser --recovery *> "$run/worker.log"
Assert-WarpSuccess
Get-Content "$run/worker.log" -Tail 16
```

This script uses the separate Cargo candidate, a temporary Work home, loopback ephemeral port, and `WARP_Q4_WORK_COPY=24`. Check actual accepted drafts, cancel mid-block, retry exact edit, reused prefix, length and stop sequences, continuation vs cold replay, reasoning cutoff, HTTP/browser streaming, rejection rewind and late edit. Confirm the worker exits. A failed smoke means keep the installed binary untouched.

### 5. Additional validation before promotion

```powershell
python -B -u research/qwen4/copy_bench.py --dma --tasks code --rounds 7 --tokens 64 --log "$run/dma.log"
Assert-WarpSuccess
python -B -u research/qwen4/copy_bench.py --rows 24 --tasks edit novel code --rounds 3 --tokens 224 --log "$run/copy.log" --output "$run/copy.txt"
Assert-WarpSuccess
python -B -u research/qwen4/copy_bench.py --rows 32 --tasks sparse echo --rounds 1 --tokens 224 --audit --log "$run/audit.log"
Assert-WarpSuccess
python -B -m unittest test_chat test_workbench test_goal_contracts test_visual_review test_work_isolation
Assert-WarpSuccess
node --test test_pi.mjs
Assert-WarpSuccess
foreach ($suite in 'test_ui.py','test_work_stream.py','test_work_ui.py') {
    python -B $suite
    Assert-WarpSuccess
}
```

For a long confirmation, budget roughly 23–27 minutes on the P4000. Verify each prompt rate, recall, replay and 96-step answer separately. Consider adding repeated decode branches from one checkpoint to reduce noise. Compare longer samples before drawing conclusions about 50K decode.

```powershell
& .\target\qwen4-build\release\warp-moe.exe --model $env:WARP_TEST_Q4_HEADER --qwen4 $env:WARP_TEST_Q4_TABLE --ctx 102400 --gpu-layers 2 --batch 128 --probe '30000,50000,100000' -n 97 *> "$run/long.log"
Assert-WarpSuccess
if ((Select-String 'recall=true' "$run/long.log").Count -ne 3 -or (Select-String 'different logits 0, finite=true' "$run/long.log").Count -ne 3) { throw 'Long parity failed' }
```

Only after review and all checks, preserve the old launcher executable in the new run directory and install the verified candidate. No automatic installation or Git operation is part of this queue.

## After that

* Profile `WARP_Q4_PROFILE=1` on a fixed layer split and compare with full rank uploads (`WARP_Q4_FULL_RANK_COPY=1`). Disable profiling for headline rates. The toggles `WARP_Q4_PLAIN_SCORE=1` and `WARP_Q4_SERIAL_SELECT=1` isolate the sparse kernels.
* Measure `copy_bench.py --rows 2 --tasks echo edit --rounds 3 --tokens 224 --log "$run/pair-cost.log"` as a near-perfect-copy control before spending VRAM on MTP. It includes checkpoint costs. Profile two-row verification and rejection separately. Block 40 has 30 tensors, 593,886,208 bytes, 553,648,128 routed. See [PORT.md](PORT.md). Native MTP is unimplemented.
* Keep ordinary, edit-specific speculative and prompt rates separate. Preserve every target expert, quant, greedy ID, state check and context position. No speculative output before target validation. Abort on any changed IDs or state. Worker stdout remains protocol-only.

## Next Push Prep (Zero-RAM Kernel Micro-Benchmarks & Ready Sweep Queue)

Prepared and verified without loading Qwen4 35B GGUF weights (synthetic VRAM footprint `< 40 MiB`). `target/release/warp-qwen4.exe` is untouched; both features below are opt-in (default off) until paired full-model sweeps confirm end-to-end wins once system RAM clears.

### 1. Specialized `n = 2..5` hot verify kernels (`WARP_Q4_HOT_V4=1`)

- Added `q4_hot_gu12_v4`, `q4_hot_gu23_v4`, and `q4_hot_down13_v4` in `moe/qwen4.cu` (`sm_61` cubin: `994,208` bytes, 0 warnings).
- Uses warp-0 parallel queue loads via `__shfl_sync` (single `__syncthreads()`), compile-time unrolled `valid = 1, 2, 3, 4` fast paths, exact FP32 `__fadd_rn` / `__fsub_rn` / `__fmul_rn` order, and spill-free `default` fallback for `valid = 5..8`.
- `ptxas -v` on `sm_61` (all `0` bytes stack frame / `0` spills):
  - `q4_hot_gu12_v4`: **48 regs** (10 blocks/SM = 62.5% occupancy; baseline `q4_hot_gu12_grp`: 47 regs)
  - `q4_hot_gu23_v4`: **48 regs** (10 blocks/SM = 62.5% occupancy; baseline `q4_hot_gu23_grp`: 48 regs)
  - `q4_hot_down13_v4`: **56 regs** (8 blocks/SM = 50% occupancy; baseline `q4_hot_down13_grp`: 54 regs)
- Wired into `VerifyGraph::capture` (`moe/src/qwen4/decode/vgraph.rs`) behind `WARP_Q4_HOT_V4=1` (active for `n <= 5`).
- Verified in `cuda_tests::hot_verify_v4_parity_and_bench` on **Quadro P4000 `sm_61` (14 SMs)**: **0 differing bits** (`to_bits()`) across all `n = 2, 3, 4, 5, 8` and all 3 routing patterns (`shared`, `spread`, `same`):

| Pattern | `n` | `gu12` (`_grp` -> `_v4`) | `gu23` (`_grp` -> `_v4`) | `down13` (`_grp` -> `_v4`) | Projected 40L (`9*gu23 + 31*gu12 + 40*down13`) |
|---|---:|---:|---:|---:|---:|
| `shared` | 2 | 136.19 -> 123.90 µs (**1.10×**) | 141.31 -> 115.33 µs (**1.23×**) | 83.97 -> 81.92 µs (**1.03×**) | 8.85 -> 8.16 ms (**-0.70 ms**) |
| `shared` | 3 | 195.58 -> 161.79 µs (**1.21×**) | 189.44 -> 142.34 µs (**1.33×**) | 121.86 -> 114.53 µs (**1.06×**) | 12.64 -> 10.88 ms (**-1.76 ms**) |
| `shared` | 4 | 227.01 -> 209.92 µs (**1.08×**) | 216.06 -> 168.83 µs (**1.28×**) | 132.10 -> 135.17 µs (0.98×) | 14.27 -> 13.43 ms (**-0.83 ms**) |
| `shared` | 5 | 283.65 -> 250.88 µs (**1.13×**) | 271.36 -> 214.02 µs (**1.27×**) | 165.89 -> 166.91 µs (0.99×) | 17.87 -> 16.38 ms (**-1.49 ms**) |
| `spread` | 2 | 174.08 -> 140.26 µs (**1.24×**) | 160.77 -> 122.88 µs (**1.31×**) | 103.42 -> 101.38 µs (**1.02×**) | 10.98 -> 9.51 ms (**-1.47 ms**) |
| `spread` | 3 | 227.33 -> 190.46 µs (**1.19×**) | 224.26 -> 168.96 µs (**1.33×**) | 139.07 -> 137.89 µs (**1.01×**) | 14.63 -> 12.94 ms (**-1.69 ms**) |
| `spread` | 4 | 261.12 -> 225.28 µs (**1.16×**) | 258.05 -> 198.66 µs (**1.30×**) | 155.65 -> 155.65 µs (1.00×) | 16.64 -> 15.00 ms (**-1.65 ms**) |
| `spread` | 5 | 303.07 -> 249.86 µs (**1.21×**) | 290.82 -> 215.04 µs (**1.35×**) | 178.18 -> 168.96 µs (**1.05×**) | 19.14 -> 16.44 ms (**-2.70 ms**) |

### 2. Opt-in `blk.40` MTP prompt-tail KV warmup (`WARP_Q4_MTP_WARM=64`)

- Added `warm_plan`, `parse_warm_n`, `prev_stream` (32 KiB inside existing 6 MiB MTP arena — 0 extra VRAM), and `MtpDrafter::warm_kv_tail` in `moe/src/qwen4/decode/mtp.rs`, plus a minimal tail hook in `moe/src/qwen4/decode/prefill.rs` (only active when `WARP_Q4_MTP_WARM > 0`, `pos3.is_none()`, `rewind.is_none()`, and `!prof`).
- Writes `blk.40`'s K/V directly via `q4_heads_decode` (skips `attn_q`, attention read, FFN, CPU experts, 248K vocab head, and `argmax`) — exact mathematical parity with `pre_target`'s K/V write.
- Pure-Rust `warm_plan` guarantees gap-free contiguous KV slots across chunk boundaries (bridges small tail chunks via `prev_stream`; clamps to `MTP_KV_CAP = 2048`; resets on fresh prompt start `self.at == 0`).
- Preserves freshly warmed KV once across `prepare_copy()`'s immediate post-prefill `m.reset()` call without touching `decode.rs` (note: a future `decode.rs` cleanup can split `reset_stats()` from `reset()`).
- Unit tests verified: `mtp_warm_parse_bounds` and `mtp_warm_plan_contiguous_windows` (2/2 passed).

### 3. Ready paired sweep commands (run once system RAM clears)

```powershell
# From moe/ with WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE set, GPU idle:
$run = "target/perf-next-" + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $run | Out-Null

# 0. Rebuild candidate into target/qwen4-build (do NOT overwrite warp-qwen4.exe yet)
python compile.py --qwen4
cargo +stable-x86_64-pc-windows-gnu build --release --offline --features qwen4 --target-dir target/qwen4-build

# 1. Zero-RAM GPU parity + timing check (optional re-check)
cargo +stable-x86_64-pc-windows-gnu test --release --offline --features qwen4 --target-dir target/qwen4-build hot_verify_v4_parity_and_bench -- --ignored --nocapture --test-threads=1

# 2. Baseline vs WARP_Q4_HOT_V4=1 paired speculative sweep (verify exact_match=true, 0 differing bits)
$env:WARP_Q4_VERIFY = '1'
$env:WARP_Q4_SPEC = '1'
$env:WARP_Q4_STAGE_TIMES = '1'
Remove-Item Env:WARP_Q4_HOT_V4, Env:WARP_Q4_MTP_WARM -ErrorAction SilentlyContinue
python -B research/qwen4/sweep.py --ctx 80000 --gpu 0 --log "$run/base.log" mixed:spec:2:96:512 source:spec:2:96:512 code:spec:3:64:512 novel:spec:2:128:512

$env:WARP_Q4_HOT_V4 = '1'
python -B research/qwen4/sweep.py --ctx 80000 --gpu 0 --log "$run/hot-v4.log" mixed:spec:2:96:512 source:spec:2:96:512 code:spec:3:64:512 novel:spec:2:128:512

# 3. MTP prompt-tail KV warmup sweep (64 vs 128 tokens) with HOT_V4=1
$env:WARP_Q4_MTP_WARM = '64'
python -B research/qwen4/sweep.py --ctx 80000 --gpu 0 --log "$run/hot-v4-warm64.log" mixed:spec:2:96:512 source:spec:2:96:512 code:spec:3:64:512 novel:spec:2:128:512

$env:WARP_Q4_MTP_WARM = '128'
python -B research/qwen4/sweep.py --ctx 80000 --gpu 0 --log "$run/hot-v4-warm128.log" mixed:spec:2:96:512 source:spec:2:96:512 code:spec:3:64:512 novel:spec:2:128:512

# 4. Promote only if 50K/80K/120K probe matrix + all regression checks pass with 0 differing bits
```
