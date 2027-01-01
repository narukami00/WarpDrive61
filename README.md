# WarpDrive61

**Native Rust + CUDA local LLM inference, multimodal Agent Studio, and remote Hermes integration engineered for an 8 GiB NVIDIA Quadro P4000 (Pascal SM 6.1).**

[![GPU: Quadro P4000 8 GiB SM 6.1](moe/docs/badges/gpu.svg)](#qwen4-35b-a3b-performance)
[![Engine: Native Rust + CUDA, No llama.cpp](moe/docs/badges/engine.svg)](#pascal--moe-engine-optimizations)
[![Model: Qwen4-35B-A3B + Native Vision](moe/docs/badges/model.svg)](#qwen4-35b-a3b-performance)
[![Context: 80K Default, 120K Exp.](moe/docs/badges/context.svg)](#50k--120k-context-parity-matrix)
[![Hermes: 9/9 Stress, 100% Warm KV](moe/docs/badges/hermes.svg)](#hermes-agent--telegram-integration)
[![Tests: 324 Offline Passed](moe/docs/badges/tests.svg)](#automated-test-suite)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25839284.svg)](https://doi.org/10.5281/zenodo.25839284)

WarpDrive61 runs **Qwen4-35B-A3B** (plus **Cyber-Tiel-Coder 35B A3B** and dense **Gemma 4 E4B**) from scratch on a 2017 Windows laptop (**Quadro P4000 8 GiB**, **Core i7-7820HQ 4C/8T**, **32 GiB RAM**) with **zero `llama.cpp` dependency**. Rust memory-maps GGUF weights directly, lock-free AVX2 workers evaluate offloaded MoE experts, custom NVRTC Pascal CUDA kernels saturate GDDR5 bandwidth, a zero-VRAM CPU ViT runs native `mmproj` vision, and an integrated browser **Agent Studio + OpenAI `/v1` Server + WSL2 Hermes Bridge** turns the machine into a full-stack local coding, research, academic document, and remote Telegram workstation.

[Paper PDF](paper/main.pdf) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25839284) · [Reproducibility Artifact](paper/README.md) · [Highlights](#highlights) · [Qwen4 Performance](#qwen4-35b-a3b-performance) · [Engine Optimizations](#pascal--moe-engine-optimizations) · [Web Harness & Studio](#local-web-harness--agent-studio) · [Hermes & Telegram](#hermes-agent--telegram-integration) · [Quick Start](#quick-start--launchers) · [Repo Map](#repository-map) · [Cyber-Tiel & Gemma](#cyber-tiel-coder--gemma-4-e4b)

> **Systems Preprint & Reproducibility Artifact:** *WarpDrive61: Sharing KV Memory with MoE Experts and Fast Recurrent Rollback on an 8 GiB Pascal Laptop* — **DOI:** [`10.5281/zenodo.25839284`](https://doi.org/10.5281/zenodo.25839284) · read [`paper/main.pdf`](paper/main.pdf), browse [`paper/README.md`](paper/README.md), or cite via [`CITATION.cff`](CITATION.cff). Reproduce figures and PDF non-destructively with `.\paper\reproduce.ps1 -Stage paper`.

**Stage 2 research snapshot** | [Frozen implementation](https://github.com/narukami00/WarpDrive61/tree/v1.1-jsa) | [Data and code](https://doi.org/10.5281/zenodo.25868539) | [Verification instructions](paper/jsa_stage2/README.md)

For development, see [WarpBench61 cache and Pi benchmarks](moe/warpbench61/README.md), [Pi painting](moe/ART_PIPELINE.md), [anatomy tools](moe/ANATOMY.md) and [December inference experiments](moe/INFERENCE_PUSH_HANDOVER.md). Use the tagged checkout for study replication.

![WarpDrive61 Supernova Mint Dark Hero with Qwen4 80K, Native Vision, 43-Ribbon Wave, and Quadro P4000 Telemetry](moe/docs/screenshots/chat.png)

---

## Highlights

| Capability | Verified Result on Quadro P4000 (8 GiB, SM 6.1) |
|---|---|
| **Cold Prefill (`10K → 120K` ctx)** | **317.1 tok/s** (10K) · **310.1 tok/s** (50K) · **299.1 tok/s** (80K, **311.6 tok/s** live HTTP) · **286.5 tok/s** (120K exp.) — **3.6×–3.8×** over initial port |
| **Exact Greedy Decode (`80K` ctx)** | **27.0–31.9 tok/s** ordinary 1-token · **31.5–36.4 tok/s** native `blk.40` NextN/MTP · **62.0–84.1 tok/s** Prompt-Copy + MTP edits/echoes (`0` differing bits) |
| **KV & Multimodal SSD Prefix Cache** | **98–100%** warm prior-prefix reuse (`0.3–1.5s` warm prefills up to 80K) · **0.23–0.32s** SSD restore for `16K–23K` tok · **1.69s** multimodal 2-PNG SSD restore |
| **True Native Multimodal Vision** | Official `mmproj-F16.gguf` (447M ViT) on CPU (**0 GiB VRAM**) + 3D IMRoPE in `warp-qwen4.exe` across Chat, Work `browser_check`, Paintover, and `/v1` |
| **Local Web Harness & Agent Studio** | Chat (Personas, Branching, Web Deep-Fetch, Inline LaTeX/Mermaid/DOT, Python Lab) + Work (Multi-Chat Projects, Review Copies, `Auto+` Reasoning, `ask_user`, Shot Inspector, Circle-and-Steer Annotator, Portable `SKILL.md`, Office/LaTeX Engine, Autonomous Goals) |
| **Hermes Agent & Remote Telegram** | Private zero-LAN WSL2↔Windows loopback bridge (`10–20 ms`), hardened OpenAI `/v1`, **9/9 (100%)** Easy/Medium/Hard local stress test, live 38-turn `28.7K`-ctx Telegram ops, local Whisper STT + CPU Chatterbox Nano Opus voice notes (`0 VRAM`) |
| **Correctness & Test Coverage** | **`WARP_Q4_VERIFY=1` 0 differing bits** across 17M+ state words · **324 offline tests passing** (42 Python suites + 12 Node + 17 Rust) + 45 CUDA release tests |

---

## Qwen4-35B-A3B Performance

All benchmarks below were measured on the target workstation (**NVIDIA Quadro P4000 8 GiB**, **Intel Core i7-7820HQ 4C/8T**, **32 GiB DDR4**, Windows 10) running pinned **`Huihui-Qwen4-35B-A3B-abliterated-UD-Q4_K_S`** (256 routed experts, top-8 active + shared expert + `blk.40` NextN/MTP head). Ordinary 1-token decode and exact speculative decode are always reported separately. Full logs and exact reproduction commands live in [`moe/research/qwen4/PERF_QUEUE.md`](moe/research/qwen4/PERF_QUEUE.md) and [`moe/HANDOVER.md`](moe/HANDOVER.md).

![Qwen4-35B-A3B Cold Prefill Scaling and Exact Greedy Decode Throughput on Quadro P4000](moe/docs/charts/qwen4-scaling.png)

### 50K – 120K Context Parity Matrix

Every depth was verified with `batch=512`, `WARP_Q4_VERIFY=1`, and `WARP_Q4_PROBE_SPEC=1`: **`recall=true`** ("amber falcon"), **`different logits = 0, finite=true`** against 1-token sequential replay of the final 50 positions, and **`exact_match=true`** (97/97 greedy token IDs identical between ordinary and speculative decode).

| Context (`--ctx`) | Probe Depth | Placement (`CPU/GPU` + Hot Slots) | 10K Cold Prefill | Cumulative Cold Prefill | Ordinary 1-Tok Decode | Exact Speculative (`spec`) Decode | MTP Accept Rate |
|---:|---:|---|---:|---:|---:|---:|---:|
| `50,000` | `49,900` | `40/0` + `1,828` fixed | `317.09 tok/s` | **310.06 tok/s** | **24.13 tok/s** | **35.30 tok/s** (+46.3%) | `70.8%` (63/89) |
| `80,000` | `50,000` | `40/0` + `1,481` fixed | `316.03 tok/s` | **309.74 tok/s** | **23.72 tok/s** | **33.32 tok/s** (+40.5%) | `67.8%` (61/90) |
| `80,000` | `79,900` | `40/0` + `1,481` fixed | `316.03 tok/s` | **299.10 tok/s** | **23.92 tok/s** | **34.14 tok/s** (+42.7%) | `70.5%` (62/88) |
| `120,000` *(exp.)* | `100,000` | `40/0` + `1,018` fixed | `314.90 tok/s` | **294.36 tok/s** | **23.52 tok/s** | **30.30 tok/s** (+28.8%) | `64.8%` (59/91) |
| `120,000` *(exp.)* | `119,900` | `40/0` + `1,018` fixed | `314.90 tok/s` | **286.49 tok/s** | **23.45 tok/s** | **32.60 tok/s** (+39.0%) | `68.1%` (62/91) |

### Paired 80K Workload Comparison (Baseline vs. Promoted Engine)

Measured at `--ctx 80000 --gpu 0` with `WARP_Q4_VERIFY=1` (**0 differing bits**):

| Workload | Baseline Cold PP | Promoted Cold PP | Baseline Ordinary TG | Promoted Ordinary TG | Promoted Exact `spec` TG (`thresh=0.78`) | Spec Accept |
|---|---:|---:|---:|---:|---:|---:|
| `mixed` (3,376 tok, batch 512) | `177.19 tok/s` | **291.4–293.5 tok/s** (+65.7%) | `23.76 tok/s` | **27.02 tok/s** (+13.7%) | **30.68 tok/s** (+29.1%) | `60.0%` |
| `source` (1,689 tok, batch 512) | `152.60 tok/s` | **280.5–286.0 tok/s** (+87.4%) | `24.95 tok/s` | **27.71 tok/s** (+11.1%) | **31.54 tok/s** (+26.4%) | `54.3%` |
| `code` (43 tok, 64 out) | `72.6 tok/s` | **79.5 tok/s** *(warm 166.7)* | `24.52 tok/s` | **27.10 tok/s** *(warm **31.91**)* | **36.37 tok/s** (+34.2%) | `82.1%` |
| `novel` (51 tok, 128 out) | `76.6 tok/s` | **79.2 tok/s** | `26.36 tok/s` | **27.86 tok/s** | **33.54 tok/s** (+20.4%) | `63.1%` |
| `echo` (244 tok, 64 out) | `106.3 tok/s` | **108.8 tok/s** | `27.16 tok/s` | **30.66 tok/s** (+12.9%) | **61.95–63.38 tok/s** (2.2×) | `95.0%` |
| `edit` (265 tok, 64 out) | `85.9 tok/s` | **98.0 tok/s** | `26.83 tok/s` | **30.01 tok/s** | **76.83–84.11 tok/s** (2.6–3.1×) | `95.0%` |

### Live HTTP Server, Pi Work Recovery & Multimodal SSD Prefix Cache

- **Live HTTP `server.py --ctx 80000` (with `mmproj-F16.gguf`)**: **311.6 tok/s** cold 3.2K prefill, **33.68 tok/s** decode, interior rewind reusing `2,754 / 3,201` tokens.
- **Pi Work recovery (`recovery_smoke.py --rows 160`)**: Reused `2,300 / 2,327` tokens in **0.35 s** vs **23.44 s** cold; late edits reused `2,075 / 2,308` in **2.67 s** — matching cold replay bit-for-bit.
- **100K Pi restart recovery**: Reopened a `100,632`-token session from SSD in **4.99 s** (`100,344` tokens restored); project-switch return restored all `100,809` positions in **1.31 s** (`2.36 s` total prefill).
- **Multimodal SSD Prefix Cache (`verify_mm_ssd_parity.py`)**: Cold 2-PNG multimodal turn (`11.14 s`) → evicted by unrelated text turn → returned to the 2-PNG multimodal prefix in **`2.54 s`** with **`1,004 / 1,057` tokens restored from SSD in `1.694 s`** (`95.0%` hit) and exact visual recall.

---

## Pascal & MoE Engine Optimizations

![Engineering Progression and Per-Token Ordinary Decode Time Budget on Quadro P4000](moe/docs/charts/qwen4-progression.png)

Every optimization below preserves exact greedy token IDs and `WARP_Q4_VERIFY=1` zero-differing-bit parity against unfused scalar/sequential baselines.

### 1. Bit-Exact GPU Hot-Expert Cache (`HOT_MIB=auto`)
- **Problem:** On a 4-core i7-7820HQ, host DDR4 peaks at **`26.48 GB/s`** across all 8 threads (`bench_pool_diag`), pinning pure CPU MoE expert evaluation at `~23.1 ms/tok` (~18.7 tok/s). Meanwhile, Qwen4's real route traces show strong locality: top-64 experts capture `77.4%` of selections and 64-step inter-token overlap hits `91.25%`.
- **Solution (`src/qwen4/decode/hot.rs`, `qwen4.cu`):** Automatic RAM-aware placement (`GlobalMemoryStatusEx` with safety reserve so Windows never pages experts to disk) trades whole resident GPU layers for a global **clock-LFU full-expert VRAM hot cache** (up to **`1,891` full-expert slots** at 32K, `1,481` at 80K, `1,018` at 120K), paired with bounded `evict_up=8` async PCIe uploads (`5.4 GB/s`) so DMA never starves DDR4.
- **Bit-exact DP4A hot kernels (`pascal_hot_expert_parity`):** `q4_hot_gu23` (4-register `__byte_perm` LUT) + `q4_hot_silu_quant` (exact FP64 `(float)exp(-(double)g)` avoiding `--use_fast_math` boundary flips) + `q4_hot_down13` evaluate 8 full experts in **`125–132 µs`** (**5.2×** faster than shared-memory LUTs). CPU misses write directly into pinned `staging_cpu_ex` for exact `0..8` rank-order reduction in `q4_finish_ffn_hot` — cutting CPU expert time from **`23.07 ms/tok` → `8.91 ms/tok`** with **0/8,192 differing bits**.

### 2. 300+ tok/s Cold Prefill Pipeline (`P1`–`P3`)
- **P1 Single-Pass Multi-Route CPU Kernel (`src/expert.rs:apply_many`):** Reads each compressed `IQ4_XS` / `Q4_K` / `Q5_K` expert weight block **once** across up to 64 routed tokens (`~37%` less DDR4 traffic).
- **P2 Double-Buffered Pinned HtoD + `grp32` Hot Tiles:** 4-way unrolled `q4_hot_gu12/23_grp32` & `q4_hot_down13_grp32` with zero-sync pinned upload buffers (`send` dropped `234 → 5.1 ms`).
- **P3 Balanced PCIe Streaming + Split-K Q8 GEMMs (`src/qwen4/decode/prefill.rs`, `qwen4.cu`):** Streams high-multiplicity experts (`target_gpu_pct=73`, `min_routes=3`) over a 29 MiB double-buffered `UploadStream` ring directly into GPU hot slots (`claim_direct_slot`) overlapped behind CPU light misses. Custom Pascal split-K kernels accelerate dense projections: `q4_mm8_w4` (`qkv_gate` **2.18×**, `attn_q` **2.27×**, `out` **1.70×**), `q4_mm8_exact64_k256` (`hc_up` **1.85×**, explicit `__fadd_rn`), `q4_mvf_t8` (**2.51×**), `q4_scan_delta` (**2.05×**), `q4_bf16_rows` (**6.6×**), and grouped attention (**3.6×**: `19.2 ms → 5.3 ms` per layer at 30K–100K).
- **Elastic KV-Stripe Sharing & Windows PLE Prefetch:** Temporarily borrows unused KV rows for extra hot experts during early prefill (retiring stripes cleanly before attention/recovery touches them), and batches shard-2 PLE lookups via `PrefetchVirtualMemory` (`4.49 → 0.02 ms/tok` warm).

### 3. Ordinary Decode & Lock-Free CPU Work-Stealing
- **Lock-free `WaitOnAddress` worker pool:** Eliminates Windows 15.6 ms timer-quantum busy-spin convoying (`0%` idle CPU) and uses dynamic row-split work-stealing (`steal_decode`) across all 8 logical threads for `count=2..8` CPU misses.
- **Fused Pascal decode graphs:** Event-merged CUDA graphs combine `q4_multi_mv8`, `q4_conv_l2`, `q4_shared_pack`, `q4_hc_down8`, `q4_mv8_pair`, 4-pool-per-warp `q4_qsa_score4` (4× fewer CTAs at 50K–120K), and tiled `q4_six_head_v2` (**153 GB/s** vs `163 GB/s` P4000 GDDR5 peak).
- **Per-token decode time budget (`CODE_warm1`, `34.81 ms/tok = 28.7 tok/s`):**
  - DeltaNet + Attention + HC (GPU events): `19.45 ms` (`55.9%`)
  - CPU Expert Misses (`pool.eval`, 76.2% hit): `8.91 ms` (`25.6%`, down from `23.07 ms`) — with `shared_gpu` (`7.16 ms`) overlapped behind it
  - LM Head (`q4_six_head_v2`): `2.87 ms` (`8.2%`)
  - Sync / Shared Overrun Wait: `2.59 ms` (`7.4%`)
  - Resident GPU Layer + Hot-Pump + PLE: `0.88 ms` (`2.5%`)
  - Pure GPU sum = **`30.18 ms/tok` (33.1 tok/s GDDR5 ceiling)** — ordinary decode runs at **87–93% of P4000 bandwidth saturation**.

### 4. Exact Speculative Decoding: `VerifyGraph(n=2..8)` + `<2 ms` Rewind + Native `blk.40` NextN/MTP
- **Native `blk.40` NextN/MTP Drafter (`src/qwen4/decode/mtp.rs`):** Loads all 27 dense `blk.40.*` tensors (`38.4 MiB`) + 2,048-slot dense KV (`4 MiB`) + `6 MiB` scratch (**48 MiB VRAM total**) with `blk.40`'s 256 routed Q5_K experts on CPU. Captured into 2 CUDA graphs (`pre` with fused `q4_mv13_eh4` + overlapped shared expert; `post` with `q4_six_head_v2` + exact `q4_argmax_prob`) for **`~4.9–5.1 ms/draft`**, confidence-gated at `cum_p < 0.78`.
- **Unified Prompt-Copy + MTP (`spec` mode, default-on in `--worker`):** Combines 8-token-match Prompt-Copy drafting (`rows=24`, **62–84 tok/s** on edits/echoes) with confidence-gated `blk.40` MTP (**31–36 tok/s** on fresh code/prose/long context).
- **CUDA-Graphed `VerifyGraph(n=2..8)` (`src/qwen4/decode/vgraph.rs`):** Eliminates `~18.5 ms` of Windows WDDM kernel launch overhead per verify step via fused `*_packed_rows` and 4 KiB-smem `q4_copy_head2..5` (6 blocks/SM).
- **`<2 ms` Bit-Exact DeltaNet Rewind (`RewindTrace`):** Captures pre-conv `(qkv, beta, alpha)`, Layer 1 PLE `padded`, and sparse `raw` keys during verify; on draft rejection, restores the checkpoint and rolls only recurrent/conv/tail state forward by `used` tokens — replacing `~50 ms` 40-layer replays with **`<2 ms`** exact rollbacks.

### 5. True Native Multimodal Vision & Content-Addressed Multimodal SSD Prefix Cache
- **Zero-VRAM Vision Encoder (`moe/qwen4_vision.py`):** Loads official `mmproj-F16.gguf` (`447M` params, `27` ViT blocks, `patch_size=16`, `spatial_merge_size=2`, `1152 → 4608 → 2048` merger) into system RAM on CPU (`~1.2 s` load, **0 GiB VRAM** — preserving the full GPU hot-expert cache) and streams patch embeddings into `warp-qwen4.exe` with native **3D IMRoPE** positioning.
- **Multimodal SSD Prefix Cache (`src/worker/cache.rs`, `q4-cache-v2`):** Fingerprints `WARP_Q4_MMPROJ` and computes `tail_digest(ids, tail_images)` hashing `(start, nx, ny, sha)` alongside token IDs so different same-sized images never collide. Supports 12-slot LRU eviction with **user-pinned slots** (`slot-*.pin`) and restores `16K–23K` text prefixes in **`0.23–0.32 s`** or 2-PNG multimodal prefixes in **`1.69 s`**.

<details>
<summary><strong>Reversible Runtime & Diagnostic Controls (<code>WARP_Q4_*</code>)</strong></summary>

| Variable | Default | Purpose |
|---|---|---|
| `WARP_Q4_HOT_MIB` | `auto` | Global GPU hot-expert VRAM budget (`auto`, `leftover`, `0`, or MiB cap) |
| `WARP_Q4_GPU_PCT` | `73` | Target GPU route share during streaming cold prefill (`40..95`) |
| `WARP_Q4_WORK_SPEC` | `1` | Unified Prompt-Copy + native `blk.40` MTP speculative decode in `--worker` (`0` to disable) |
| `WARP_Q4_SPEC` / `WARP_Q4_MTP` | off (CLI) | Opt-in speculative / MTP decoding on standalone CLI (`WARP_Q4_MTP_THRESH=0.78`) |
| `WARP_Q4_VERIFY` | `0` | Bit-exact state & logit verification against sequential unfused reference (`1` = enable) |
| `WARP_Q4_PROFILE` | `0` | Opt-in CUDA-event + CPU stage profiler on `stderr` (`~1–2%` overhead, clean stdout pipe) |
| `WARP_Q4_MMPROJ` | auto-detected | Path to `mmproj-F16.gguf` for native Qwen4 multimodal vision |
| `WARP_MAX_QUEUE` / `WARP_QUEUE_TIMEOUT_S` | `6` / unset | OpenAI `/v1` bounded queue admission (`X-Warp-No-Wait: 1` → HTTP `503 Retry-After`) |

</details>

---

## Local Web Harness & Agent Studio

WarpDrive61 ships a zero-CDN, loopback-only browser workspace (`moe/server.py` + `moe/ui/`) featuring a bespoke **Supernova** brand identity (`moe/brand_icon.py`, `moe/ui/brand_signature.js`), 6 color palettes (3 dark: **Mint**, **Iris**, **Ember**; 3 light: **Paper**, **Sage**, **Clay**), **elastic stretch-and-rebound** `Chat ⇄ Work` transitions, `Ctrl+K` Command Palette, Web Audio completion alerts, and universal drag-resistant 3-zone dialogs.

- **4 Cosmic Brand Marks & Interactive Hero Wave:** Switch live in the **Color Palette** picker between **Supernova** *(default broken shockwave halo with polar jets)*, **Horizon** *(Event Horizon Kerr black hole)*, **Quasar-61** *(dual plasma spirals)*, and **Eclipse** *(Einstein Ring crescent flare)* — updating the sidebar lockup, bot avatars, SVG favicon, and interactive **43-ribbon silky wave** hero canvas (`#wdWarpCanvas`, zero box edges) alongside the clickable `Quadro P4000 · SM 6.1 · 80K Context · Native Vision` telemetry strip.

### Chat Mode: Native Vision, Branching, Inline Visuals & Local Python Lab

- **Multimodal & Deep Research:** Drag/drop/paste images directly into Native Vision; toggle **Web Search** (`websearch.py` multi-provider search + parallel top-3 readable page deep-fetch) and **Python Lab** (`chat_lab.py` sandboxed local execution that auto-captures Matplotlib PNGs and downloadable Office/data files) from the unified `⊞` Tools popover.
- **Rich Zero-CDN Rendering:** Pure-JS XSS-safe inline **LaTeX math**, local **Mermaid** diagrams, **Graphviz DOT**, Desmos-style interactive `f(x)` sliders, and editable SVG/HTML preview canvas with PNG export.
- **Power-User Ergonomics:** Turn-level **branching/forking** (`< Branch 1/N >`), follow-up message queue, live mid-run reasoning override (`/control/live_budget`), upgraded built-in + custom **Chat Personas**, user-bubble `Undo / Reuse / Copy` actions, subtle boxless clickable `Thought · N tokens` disclosures, and slash commands (`/off`, `/low`, `/medium`, `/high`, `/max`, `/compact`, `/branch`, `/search`, `/preset`, `/clear`).

| Clay Light Theme & Cosmic Brand Mark Picker | Interactive SVG Canvas & HTML Sandbox Preview |
|---|---|
| [![WarpDrive61 Clay Light Theme with Palette and 4 Cosmic Brand Marks modal](moe/docs/screenshots/chat-light.png)](moe/docs/screenshots/chat-light.png) | [![Editable Supernova SVG Canvas Preview](moe/docs/screenshots/svg.png)](moe/docs/screenshots/svg.png)<br>[![Sandboxed Qwen4 Telemetry HTML Preview](moe/docs/screenshots/html.png)](moe/docs/screenshots/html.png) |

### Work Mode: Multi-Chat Projects, Review Copies & `Auto+` Pi Harness

![WarpDrive61 Work Mode with Chevron Project Tree, GFM Table, Blockquote, Before/After Captures, and Frosted Build Popover](moe/docs/screenshots/work.png)

- **Multi-Chat Project Hub (`project_threads.py`):** Organize multiple conversations under one shared project folder with an aligned chevron + folder project tree (zero harsh bar accents), clickable Windows Explorer root path, cross-thread context (`read_thread`), shared `WARP.md` memory distillation (`/control/distill_memory`), lightweight **Sandbox → Project** promotion, **Move to Project** from Chat, and optional **Git Worktree Isolation** (`warp/review-*` branch).
- **Rich Editorial Output & Safe Review Copies (`projects.py`, `workbench.py`):** Renders full **GFM Markdown tables**, blockquotes, syntax-highlighted code blocks, and crisp git-branch SVG controls. A frosted upward **Plan / Build** popover toggles read-only exploration vs. isolated working-copy editing with AST `outline`, fuzzy-snippet `edit` diagnostics, live syntax checking, per-file selective **Apply** checkboxes, single-file **Revert**, one-click **Undo**, and **Named Golden Snapshots**.
- **`Auto+` Adaptive Reasoning & `ask_user` (`adaptive_reason.py`):** Dynamically scales per-step reasoning budgets (`512` fast reads/clean edits → `1024` standard → `2048` visual inspection → `2560–4096` deep planning & error recovery) and renders structured multi-choice `ask_user` clarification cards mid-turn without dropping KV cache.
- **Controlled Execution & Steering:** Interactive command approval (`Once` / `Always allow prefix` / `Allow all` / `Deny`), Next-Turn **Prompt Queue** (`Ctrl+Enter`), and live mid-run **Text + Screenshot Steer** (`/control/steer`) injected directly into the active turn.

### Visual Inspection, Circle-and-Steer Annotator & 2D Paintover

| Redesigned Image Inspector & Compare Studio (`#shotDialog`) | Interactive Canvas Annotator ("Circle & Steer") |
|---|---|
| [![Viewport-aware Image Inspector in Compare wipe mode](moe/docs/screenshots/shot-inspector.png)](moe/docs/screenshots/shot-inspector.png) | [![HTML5 Canvas Annotator circling a render region to steer Native Vision](moe/docs/screenshots/annotator-steer.png)](moe/docs/screenshots/annotator-steer.png) |

- **Image Inspector & Compare Studio (`ui/shot_inspector.js`):** Full viewport-aware (`94vw × 90vh`) `object-fit: contain` stage supporting `Single`, `Compare` (draggable on-canvas wipe slider with **Before** on left / **After** on right), and `Side-by-Side` modes across turns and Golden Snapshots, with `0.25×–8×` cursor-anchored zoom, pointer drag-to-pan, aspect-mismatch hint, crisp pixel-art `Px` mode, and 4-state matte backdrop cycler.
- **Circle-and-Steer Annotator (`ui/annotator.js`):** Click any attached image or capture to draw circles, boxes, arrows, freehand ink, and text pills in-place — then attach or steer Pi mid-run so Qwen4 Native Vision sees the exact marked region.
- **Director Polish Loop & Dynamic Browser Testing (`director.py`, `webcheck.py`):** Classifies task domains (`svg`, `3d`, `game`, `extension`, `web_ui`, `paintover`, `code`), runs Stage 1 Architect Blueprint + Playwright headless desktop/mobile/SwiftShader-WebGL multi-angle captures (`browser_check`) + Stage 3 Native Vision Inspect→Polish passes.
- **2D Illustration & Sprite Paintover (`paintover_tools.py`):** Native `paintover` tool (`inspect`, `palette`, `render`, `compare`) with full-canvas coordinate grids, automatic source material swatch extraction, isolated `sharp` rendering, and 5-pillar adversarial critique loops.

### Portable `SKILL.md` System, Academic/Office Suite & Autonomous Goals

| Portable `SKILL.md` Library & Project Templates | Autonomous Goal & Map Mission Control |
|---|---|
| [![Project Skills Drawer with built-in and imported SKILL.md library](moe/docs/screenshots/skills-popover.png)](moe/docs/screenshots/skills-popover.png) | [![Autonomous Goal Panel showing milestone DAG, acceptance criteria, and notebook](moe/docs/screenshots/goal-mission.png)](moe/docs/screenshots/goal-mission.png) |

- **Portable `SKILL.md` Ecosystem (`skills_engine.py`, `templates_engine.py`):** Ships 7 built-in skills (`slides`, `latex`, `docx`, `review-doc`, `cite`, `plot`, `diagram`) plus auto-discovery of external local skill directories (`~/.gemini/config/skills`, `~/.agents/skills`, `~/.codex/skills`, `~/.claude/skills`), KV-safe per-turn injection, `/` autocomplete, and 4 Academic/Office project templates (`ieee-paper`, `animated-deck`, `lab-report`, `data-analysis`).
- **Academic & Office Document Engine (`doc_tools.py`, `office_helpers/`, `studio_docs.py`):** Compiles headless Windows MiKTeX LaTeX (`pdflatex`/`xelatex`/`lualatex` + `bibtex`), automates Office 16 COM PowerPoint (`c<N>_` click animations, Morph transitions, overlap audit) and Word (OOXML Track Changes + margin comments), verifies Excel formulas/charts (`openpyxl`), resolves Crossref + OpenAlex DOIs / ISO-4 journal abbreviations, and renders `.pptx`/`.docx`/`.tex`/`.xlsx`/`.drawio` live inside Studio Previews + Native Vision (`render_document`).
- **Autonomous Goal & Map Engine (`goals.py`):** Dependency-aware Milestone DAGs (`dependsOn`), enforced Acceptance Criteria verification gates, optional fresh read-only Critic review, persistent Research Notebook (`goal_note`), periodic context rotation (`freshContextEvery`), automatic Verification Grace Cycle, crash recovery, and `GOAL_REPORT.md` export.

### Local Engine Controls & SSD Prefix Cache Manager

![Local Engine Controls and SSD Prefix Cache Slot Inspector](moe/docs/screenshots/engine-cache.png)

Manage context length (`1K–131K`), CPU threads, automatic or manual GPU layers, prefill batch size, live server restart/unload, and inspect, **Pin/Unpin**, or evict individual text & multimodal **SSD Prefix Cache** slots (`cache_admin.py`) without leaving the browser.

### Native Windows System Tray Controller

![Native Windows System Tray showing 5 Supernova icon states, 16x16 Win10 taskbar preview, and context menu](moe/docs/screenshots/tray-states.png)

Launch silently with zero console flash via **[`WarpDrive61-Tray.vbs`](WarpDrive61-Tray.vbs)** (or [`start-warp61-tray.bat`](start-warp61-tray.bat)), powered by [`moe/warp_tray.py`](moe/warp_tray.py) and [`moe/brand_icon.py`](moe/brand_icon.py) using only Python stdlib, Pillow, and `pywin32`:

- **5-State 4×-Supersampled Supernova Icon:** Generates crisp multi-resolution `.ico` assets (`16 / 24 / 32 / 48 / 64 px`) reflecting live stack state: `ready_all` *(green — Qwen4 + Bridge + Sunna ON)*, `ready` *(cyan — Web Harness ready)*, `busy` *(amber — loading / generating)*, `idle` *(slate — stopped / GPU free)*, and `error` *(red — fault)*.
- **One-Click Stack, Low-RAM & Gaming Controls:** Single-instance tray (`Local\WarpDrive61TrayMutex`) with **Start Everything (Web + Bridge + Sunna)**, **Start Light Mode (Gemma 4 E4B)** (`16K` ctx low-RAM launcher via `server.py --gemma4`), **Unload Model (Free VRAM for Gaming)**, **Stop Server (Free GPU & RAM)**, WSL2 Bridge/Sunna controls (restart, CLI, gateway log), live GPU VRAM/temperature/speed/Sunna tooltip, and optional **Start with Windows** registry toggle.

---

## Hermes Agent & Telegram Integration

WarpDrive61 includes full first-class support for external OpenAI-compatible agent harnesses — specifically an isolated local **Hermes Agent (`warp61`)** profile accessible both from WSL2 CLI and remotely from a phone over **Telegram**, with **zero cloud API calls**.

```mermaid
flowchart LR
    Phone["Phone / Telegram Client"] <-->|"Text, Photos, Voice, Files"| GW["WSL2 Hermes Gateway<br/>(multiplexed · warp61 profile)"]
    CLI["WSL2 Terminal<br/>hermes -p warp61"] <--> GW
    GW <-->|"127.0.0.1:8787<br/>OpenAI /v1 SSE + Tools + Vision"| Bridge["Private WSL2↔Win10 Bridge<br/>moe/wsl_bridge.py (10–20 ms, zero LAN)"]
    Bridge <-->|"Multiplexed stdio pipe"| Server["Windows moe/server.py<br/>HarnessHistory · Queue · reasoning_effort"]
    Server <-->|"CPU ViT (0 VRAM)"| ViT["qwen4_vision.py<br/>mmproj-F16.gguf"]
    Server <-->|"CUDA + AVX2 + SSD Cache"| Engine["warp-qwen4.exe<br/>Quadro P4000 8 GiB · 80K ctx"]
    GW -.->|"Local CPU Audio (0 VRAM)"| Audio["Whisper STT +<br/>Chatterbox Nano Opus TTS"]
```

### Server & Protocol Hardening (`moe/chat.py`, `moe/server.py`, `moe/wsl_bridge.py`)
- **Zero-LAN WSL2 ↔ Windows 10 Loopback Bridge (`moe/wsl_bridge.py`):** Windows 10 (Build 19045) lacks WSL2 `networkingMode=mirrored`. Instead of exposing port 8787 on the LAN or configuring `sshd`/firewalls, `wsl_bridge.py` multiplexes loopback TCP connections over a single persistent WSL2-interop stdio pipe (`!IBI` binary framing, `10–20 ms` latency, `127.0.0.1` only).
- **Exact Qwen4 GGUF `# Tools` Template:** Uses Qwen4's exact GGUF preamble and native special tokens `\x01C` (`248058` `<tool_call>`) / `\x01D` (`248059` `</tool_call>`), eliminating format drift after long agent system prompts (lifted live Hermes `H1`–`H7` battery from `4/7 → 7/7` PASS).
- **KV-Preserving OpenAI `/v1` Semantics:** Canonical `calls_key(calls)` survives client JSON re-serialization; whitespace-tolerant `prior` head matching prevents Turn-2 rewinds; strict `tool_call_id` validation & multimodal blob reordering handles batched tool results cleanly; plain `/v1` `HarnessHistory` + SSD prefix resume preserves warm KV hits even when external clients omit `reasoning_content`.
- **Standard Controls & Backpressure:** Maps OpenAI `reasoning_effort` (`none`→`0`, `minimal`→`256`, `low`→`512`, `medium`→`1024`, `high`→`2048`, `xhigh`/`max`→`4096`, `adaptive`), enforces `parallel_tool_calls: false` via single strict retry (never silently dropping calls), and guards single-GPU serialization with bounded queue admission (`WARP_MAX_QUEUE=6`, `X-Warp-No-Wait: 1` → HTTP `503 Retry-After`).

### 9-Task Day-to-Day Stress Test & Live Telegram Performance

![Hermes warp61 9-Task Stress Test and Live 38-Turn Telegram Telemetry](moe/docs/charts/hermes-stress-benchmark.png)

Tested end-to-end across **Easy (`E1`–`E3`)**, **Medium (`M1`–`M3`)**, and **Hard (`H1`–`H3`)** daily workflows via `hermes -p warp61` over the WSL2 loopback bridge (**9 / 9 PASSED**, `35` turns, `39` tool calls, **`100.0%` warm prior-prefix KV retention**, `4` cross-session SSD prefix hits, **`0` LLM HTTP 400/500 errors**, **`0` format retries**, and only `8.5%` combined tool + bridge overhead):

| Task | Tier & Capabilities | Turns / Calls | Max Prompt | Warm KV % | Decode tok/s | Wall Time | Verified Result |
|---|---|---:|---:|---:|---:|---:|---|
| **`E1`** Disk & repo recon | Easy · `file,terminal` | `2 / 2` | `4,098` | `94.9%` | **30.05** | `58.1s` | Exact `C:`/`F:` free space + top 3 repo files |
| **`E2`** Receipt photo audit | Easy · Native Vision | `3 / 2` *(→ `1 / 0`)* | `5,395` | `98.2%` | `24.43` | `175.2s` *(→ **82.3s**)* | Exact itemization, subtotal/tax check, caught $2.00 overcharge |
| **`E3`** PEP 703 web brief | Easy · `web_search` | `2 / 1` | `7,201` | `44.4%`* | `19.54` | `61.7s` | `686`-char mobile brief on PEP 703 + Python 3.14 PEP 779 |
| **`M1`** Cross-drive code search | Medium · `file,search` | `3 / 7` | `5,247` | `83.8%` | **28.16** | `71.1s` | Batched 6 calls in T1; exact line numbers (`token.rs:5`, `server.py:1408`) + `C:` check |
| **`M2`** CSV stats & chart | Medium · `file,terminal` | `8 / 7` | `7,826` | `94.8%` | **29.59** | `160.7s` | Exact NA-filtered medians (`58.8` vs `42.4`), `2026-12-19` `4820.5 ms` spike, auto-venv + clean Matplotlib PNG |
| **`M3`** UI screenshot bug hunt | Medium · `skills` + Vision | `3 / 2` | `7,776` | `95.0%` | `24.95` | `187.5s` | Loaded `local-vision-inspect`; caught **3/3** planted UI bugs + bonus contrast fix |
| **`H1`** Multi-file bug fix | Hard · `file,search,terminal` | `6 / 10` | `10,826` | `86.1%` | **31.28** *(peak **45.35**)* | `119.6s` | Parallel 4-file read + parallel 3-file patch; **8/8** unit tests pass (`test_ledger.py` SHA untouched) |
| **`H2`** Vision FSM → code + tests | Hard · Vision + `terminal` | `4 / 4` | `8,222` | `96.4%` | `23.76` | `173.5s` | Read 5-state/7-edge diagram, wrote `engine_fsm.py` + 16 tests; **16/16 + 100% oracle pass** |
| **`H3`** Roofline research brief | Hard · `web,file,terminal` | `4 / 4` | `16,389` | `81.1%` | **29.49** | `210.0s` | Combined `HANDOVER.md` + web P4000 specs (`243 GB/s`, `8 GB`, `105 W`) + Python math (`54 GB/s = 22.2%`) → `3.66 KB` brief |

*\*`E3` retained `3,199 / 3,199` (**100%**) of Turn 1 followed by `4,002` new web tokens. Adding the Native Vision `read_file` guard cut `E2` from `3 turns / 175.2s` to `1 turn / 82.3s` cold (`~55s` warm).*

- **Live 38-Turn Telegram Session Telemetry:** Scaled smoothly from `12.0K → 28.7K` tokens across 24 tool calls with **`98.1–99.9%` warm KV reuse** (`28,672 / 28,705` cached in **`0.51 s`**), **`26–35 tok/s`** streaming replies, and **7 SSD prefix cache restores** (`15.9K–23.0K` tokens in **`0.23–0.32 s`**). Follow-up profiling cut the profile skill index by **66%** (`49 → 17` curated Windows/local skills including `pc-status`, `send-to-telegram`, `local-vision-inspect`, and CPU Chatterbox Nano `sunna-voice`) and switched `approvals.mode` from `smart` → `manual` to eliminate all auxiliary smart-approval KV evictions.

---

## Quick Start & Launchers

### Prerequisites
- **Hardware:** NVIDIA Pascal GPU (compute capability `6.1`, e.g., Quadro P4000 8 GiB), AVX2 + F16C x86-64 CPU, 32 GiB RAM recommended for 35B MoE models.
- **Core Toolchain (Windows):** NVIDIA driver, Python 3.11+ (`pip install pillow torch` for native CPU vision), stable GNU Rust toolchain (`stable-x86_64-pc-windows-gnu`), and `w64devkit`. The build script fetches NVRTC 12.6 locally into an ignored directory on first run.
- **Optional Integrations:** Node.js + `@earendil-works/pi-coding-agent` + Playwright/Chrome (for Work Mode & `browser_check`), MiKTeX + Office 16 (for `render_document` PDF/PPTX/DOCX), WSL2 + Hermes Agent (for remote Telegram/CLI).
- **Model Weights (not included in repo):** Place your pinned GGUF files in `%USERPROFILE%\.lmstudio\models\...` or `F:\AI Models\...` (or pass `--model` / `--qwen4` explicitly).

### Launcher Matrix

| Launcher | What It Starts |
|---|---|
| **[`WarpDrive61-Tray.vbs`](WarpDrive61-Tray.vbs)** / [`start-warp61-tray.bat`](start-warp61-tray.bat) | **Zero-console Windows System Tray:** 5-state Supernova taskbar icon, one-click Start Everything, Light Mode (Gemma 4 E4B), Unload VRAM for Gaming, Sunna/WSL2 controls & Start with Windows |
| **[`start-warp61-sunna.bat`](start-warp61-sunna.bat)** | **All-in-one:** Qwen4 80K + Native Vision server → opens **Web Harness** in browser → starts **WSL2 loopback bridge** (`moe/start-warp61-bridge.sh`) → ensures **WSL2 Hermes gateway** (`moe/start-warp61-gateway.sh`) |
| [`start-pascal-qwen4-server.bat`](start-pascal-qwen4-server.bat) | Qwen4 Web Harness (`Chat`, `Work`, `Studio`, OpenAI `/v1` on `http://127.0.0.1:8787/`) |
| [`start-pascal-qwen4-hermes.bat`](start-pascal-qwen4-hermes.bat) | Qwen4 server (`--no-browser` default) + WSL2 loopback bridge for Hermes CLI/agents |
| [`start-pascal-qwen4.bat`](start-pascal-qwen4.bat) | Standalone Qwen4 native CLI & benchmark/probe runner (`--ctx`, `--batch`, `--probe`) |
| [`start-pascal-server.bat`](start-pascal-server.bat) | Cyber-Tiel-Coder 35B A3B Web Harness & OpenAI `/v1` server |
| [`start-pascal-code.bat`](start-pascal-code.bat) | Terminal coding launcher for Pi, OpenCode (`--opencode`), OMP (`--omp`), and Codex (`--codex`) |
| [`start-pascal-gemma.bat`](start-pascal-gemma.bat) / [`start-pascal-long.bat`](start-pascal-long.bat) | Dense Gemma 4 E4B Pascal CLI (`start-pascal-long.bat` reserves 102,400 context) |

### Run Qwen4 Web Harness + Hermes (Windows)

```powershell
# 1. Build the Qwen4 Rust + CUDA worker (first run downloads NVRTC into ignored target/)
.\moe\build.bat qwen4

# 2. Launch Web Harness + WSL2 Bridge + Hermes Gateway in one command (idempotent)
.\start-warp61-sunna.bat

# Or launch just the browser Web Harness (Chat + Work + Studio + /v1 API)
.\start-pascal-qwen4-server.bat
```

### OpenAI-Compatible API Example (`http://127.0.0.1:8787/v1`)

```powershell
$body = @{
    model = "qwen4"
    messages = @(@{ role = "user"; content = "Derive Quadro P4000 memory bandwidth utilization at 30 tok/s." })
    reasoning_effort = "medium"
    max_tokens = 1024
} | ConvertTo-Json -Depth 6

(Invoke-RestMethod http://127.0.0.1:8787/v1/chat/completions `
    -Method Post -ContentType application/json -Body $body).choices[0].message
```

See [`moe/SERVER.md`](moe/SERVER.md) for full API routes (`/health`, `/v1/chat/completions`, `/v1/responses`, `/v1/token-count`, `/v1/models`), streaming `reasoning_content`, multimodal `image_url`, tool calling, and WSL2 bridge usage.

---

## Repository Map

| Path | Purpose |
|---|---|
| [`moe/src/`](moe/src/) | Rust GGUF loader, tokenizer, lock-free AVX2 CPU experts, CUDA driver, worker protocol, and multimodal SSD prefix cache (`worker/cache.rs`) |
| [`moe/src/qwen4/`](moe/src/qwen4/) | Qwen4-35B-A3B decode, `P1`–`P3` prefill, GPU hot-expert cache (`hot.rs`), sparse attention (`sparse.rs`), `VerifyGraph` (`vgraph.rs`), and native `blk.40` NextN/MTP (`mtp.rs`) |
| [`moe/qwen4.cu`](moe/qwen4.cu), [`moe/moe.cu`](moe/moe.cu), [`moe/prefill.cu`](moe/prefill.cu) | Custom Pascal SM 6.1 DP4A, split-K GEMM, DeltaNet scan, grouped attention, hot-expert, and MTP CUDA kernels |
| [`moe/server.py`](moe/server.py), [`moe/chat.py`](moe/chat.py), [`moe/runtime.py`](moe/runtime.py) | Local HTTP/SSE OpenAI server, Qwen4 tool/multimodal protocol, `HarnessHistory`, queue admission, and worker lifecycle |
| [`moe/qwen4_vision.py`](moe/qwen4_vision.py) | Zero-VRAM CPU PyTorch ViT encoder for `mmproj-F16.gguf` |
| [`moe/workbench.py`](moe/workbench.py), [`moe/projects.py`](moe/projects.py), [`moe/project_threads.py`](moe/project_threads.py), [`moe/warp-pi.mjs`](moe/warp-pi.mjs) | Pi Work orchestrator, review-copy isolation, multi-chat threads, selective apply/revert, steering, and Pi extension |
| [`moe/director.py`](moe/director.py), [`moe/adaptive_reason.py`](moe/adaptive_reason.py), [`moe/goals.py`](moe/goals.py) | Guided Architect Blueprint / Inspect→Polish loop, `Auto+` adaptive reasoning, and Autonomous Goal & Map store |
| [`moe/webcheck.py`](moe/webcheck.py), [`moe/runcheck.py`](moe/runcheck.py), [`moe/websearch.py`](moe/websearch.py), [`moe/research_tools.py`](moe/research_tools.py) | Playwright dynamic browser testing, shell-free test runner, web search/deep-fetch, academic search, and `outline` |
| [`moe/doc_tools.py`](moe/doc_tools.py), [`moe/office_helpers/`](moe/office_helpers/), [`moe/paintover_tools.py`](moe/paintover_tools.py), [`moe/skills/`](moe/skills/) | MiKTeX LaTeX, PowerPoint/Word/Excel automation, Crossref/OpenAlex citations, 2D paintover engine, and built-in `SKILL.md` library |
| [`moe/studio_*.py`](moe/STUDIO.md), [`moe/chat_lab.py`](moe/chat_lab.py), [`moe/cache_admin.py`](moe/cache_admin.py) | Studio live previews, bug replay, frame lab, local Chat Python Lab, and SSD prefix cache administration |
| [`moe/warp_tray.py`](moe/warp_tray.py), [`moe/brand_icon.py`](moe/brand_icon.py) | Native Windows system tray controller (zero console, Gemma 4 E4B Light Mode, gaming VRAM unload) and 4 cosmic SVG/favicon/4×-PIL Supernova icon generators |
| [`moe/ui/`](moe/ui/) | Zero-CDN Chat, Work, Studio, Shot Inspector, Canvas Annotator, Goal Mission Control, Skills Drawer, cosmic brand layer (`brand_signature.{js,css}`), and vendored offline assets (`ui/assets/`) |
| [`moe/wsl_bridge.py`](moe/wsl_bridge.py), [`moe/start-warp61-bridge.sh`](moe/start-warp61-bridge.sh), [`moe/start-warp61-gateway.sh`](moe/start-warp61-gateway.sh) | Zero-LAN WSL2↔Windows loopback bridge and idempotent WSL2 Hermes gateway manager |
| [`moe/docs/`](moe/docs/) | UI showcase screenshots (`docs/screenshots/`) and publication-grade benchmark charts (`docs/charts/`) |
| [`moe/SERVER.md`](moe/SERVER.md), [`moe/STUDIO.md`](moe/STUDIO.md), [`moe/CAPTURE.md`](moe/CAPTURE.md), [`moe/HANDOVER.md`](moe/HANDOVER.md) | Detailed server API reference, Studio preview guide, bug-capture guide, and engineering handover |
| [`pascal/`](pascal/) | Dense Gemma 4 E4B Pascal SM 6.1 engine, kernels, and baseline history (`gemma-p4000`) |

---

## Automated Test Suite

Every release merges only after passing the full offline regression gate (zero GPU required for offline suites; CUDA parity tests run standalone against the Quadro P4000):

```powershell
Set-Location moe

# Rust CPU unit tests (17/17 pass)
cargo +stable-x86_64-pc-windows-gnu test --offline

# Rust + CUDA Qwen4 parity suite (45/45 pass when GPU is idle)
cargo +stable-x86_64-pc-windows-gnu test --release --offline --features qwen4 `
    --target-dir target/qwen4-build -- --include-ignored --test-threads=1

# Python unit, integration, Hermes, Studio, and Playwright UI suites (42/42 files · 295 suites pass)
python -B -m unittest test_chat test_hermes test_workbench test_ask_and_adaptive `
    test_director test_doc_tools test_skills_engine test_goal_contracts `
    test_paintover_tools test_shot_inspector test_dialogs_ux test_annotator `
    test_chat_ext test_chat_visuals test_work_extras test_power_tools test_project_threads
python test_ui.py; python test_work_ui.py; python test_work_stream.py; python test_work_refs.py; python test_preview.py

# Node Pi extension & capture suites (12/12 pass)
node --test test_pi.mjs test_capture.mjs
```

---

## Cyber-Tiel-Coder & Gemma 4 E4B

WarpDrive61 preserves both earlier Pascal SM 6.1 engines alongside Qwen4:

### Cyber-Tiel-Coder 35B A3B (`qwen35moe`)
Runs the `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf` MoE model with CUDA graphs, AVX2 routed experts, overlapped weight transfers, and full-context recall through 100K (`start-pascal-server.bat`, `start-pascal-coder.bat`, `start-pascal-code.bat`). See [`moe/README.md`](moe/README.md).

| Context | Cumulative Prompt tok/s | Greedy Decode tok/s |
|---:|---:|---:|
| `30,000` | `406.44` | `18.80` |
| `50,000` | `323.88` | `17.94` |
| `100,006` | `214.09` | `15.07` |

### Gemma 4 E4B (Dense Pascal Baseline — `gemma-p4000`)
Preserved under [`pascal/`](pascal/) with its baseline snapshots (`baseline`, `baseline-v2`, `baseline-v3`), CUDA kernels, and `llama.cpp` comparisons (`start-pascal-gemma.bat`, `start-pascal-long.bat`, `start-pascal-lookup.bat`). See [`pascal/README.md`](pascal/README.md).

| Workload (Speculation Off) | Prompt tok/s | Greedy Decode tok/s |
|---|---:|---:|
| Short, median of three | `607.95` | `40.83` |
| `50,004`-token inventory | `387.54` | `28.50` |
| `99,984`-token inventory | `256.25` | `20.64` |
