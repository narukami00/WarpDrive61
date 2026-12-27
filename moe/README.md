# Cyber-Tiel-Coder 35B A3B

An experimental Windows text runner for the 22,749,880,640-byte `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf` file. It uses Rust, AVX2 and custom CUDA kernels. No model weights or runtime binaries are distributed here. The GGUF identifies its architecture as `qwen35moe`.

For [Huihui Qwen4-35B-A3B UD-Q4_K_S](research/qwen4/PORT.md#browser-and-api), use `.\start-pascal-qwen4-server.bat` (Web Harness), `.\start-pascal-qwen4-hermes.bat` (Server + WSL2 Bridge), or `.\start-warp61-sunna.bat` (Web Harness + WSL2 Bridge + Hermes Gateway) from the repository root. The same Chat, Work and OpenAI-compatible API use model ID `qwen4` with Native Vision (`mmproj-F16.gguf`), exact `blk.40` NextN/MTP speculative decode, and SSD prefix caching. The standalone CLI is `.\start-pascal-qwen4.bat`. The rest of this page describes Cyber-Tiel.

## Quick start

For web chat, the OpenAI-compatible server, Hermes WSL2 integration, and the Pi or OpenCode launchers, see [Local chat and coding](SERVER.md).

[Work preview guide](STUDIO.md) and [Capture guide](CAPTURE.md) cover drawing on a rendered draft for Qwen, inspecting styles, replaying a bug, comparing versions, launching a trusted app and reviewing games, models and documents. Start the server once from the repository root, then use **Work → Preview**.

The test machine is an i7-7820HQ with 32 GiB RAM and an 8 GiB Quadro P4000. The executable requires AVX2, F16C and compute capability 6.1. Build on the target machine because the compiler uses native CPU instructions. Use the Windows NVIDIA driver, the GNU Rust toolchain, w64devkit and Python 3. The build fetches NVIDIA NVRTC 12.6 if absent.

From the repository root in PowerShell, run

```powershell
.\moe\build.bat
.\start-pascal-coder.bat --model "D:\models\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf"
```

The launcher builds on first use. By default it looks for the model under `F:/AI Models/peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP/`. The runner assumes this specific trusted GGUF. Keep the file unchanged while it is mapped. If the file is absent there, it checks the corresponding LM Studio models directory under USERPROFILE. Paths passed to `--model` override the default.

| Option | Behavior |
|---|---|
| `-p "message"` or `--file prompt.txt` | Run once with a prompt or a UTF-8 text file. Omit both for chat. |
| `--ctx 8192` | Total positions including generated replies. The accepted range is 1 through 131,072, subject to RAM and VRAM. Allow 20 KiB per position for the FP16 key/value cache. |
| `-n 128` | Maximum new tokens per reply. Generation also stops at the end of a turn. |
| `--threads 8` | One to eight CPU workers including the calling thread. With a single prompt, a comma-separated list such as `4,8,4,8` runs one fresh conversation per setting. |
| `--gpu-layers 9` | Override automatic placement of the final expert layers. Leave unset for automatic placement. |
| `--lazy` | Skip reading CPU experts at startup. First-use page faults can be expensive. |
| `--raw` | Omit the chat envelope. |
| `--tokens` | Check tokenizer round trips and print prompt IDs without launching CUDA. |
| `--batch 5120` | Maximum tokens per prefill chunk, from 1 to 8,192. Use 1 for the original sequential prompt path. Larger chunks reserve more VRAM. Comma-separated values sweep batch limits on a single prompt with placement fixed for the largest limit. |
| `--probe 30000,50000,75000` | One-shot benchmark. Generate and discard `-n` greedy steps at each listed prefix before continuing the original prompt. Positions must be strictly increasing and inside the prompt. |
| `--profile` | Time prompt stages and CPU expert calls during generation. This adds synchronization and timer overhead. |
| `--expert-cache` | Opt into caching frequently used gate and up weights during decode. Requires eight threads, a batch limit of at least 192 and `-n` of at least 64. Falls back if fewer than 64 positions remain. |
| `--compare-experts` | Compare ordinary and cached decode with the same attention kernel. Uses the same restrictions as both the cache and the attention benchmark. Select only one decode mode. |
| `--compare-pipeline` | Replay each prompt chunk with serial and optimized expert execution. Verify the full recurrent state, new KV entries and last hidden vector bit for bit. Compare three CPU prefetch settings at the probes and final position. Use the same context and generation limits as `--compare-prefetch`. |
| `--compare-prefetch` | Time CPU expert weight prefetch off and on in ABBA order with the same prompt, routes and GPU configuration. Requires a one-shot prompt, context above 8,192 and space for `-n` tokens. Fails on prediction mismatch. |
| `--compare-decode` | Benchmark both long-context attention kernels at each probe and after the full prompt. Requires a one-shot prompt and a context above 8,192. Reserve `-n` free positions after the prompt. |
| `--repeat 2` | Reprocess a one-shot prompt with a fresh model state each time. |

The default batch limit is 5,120 for contexts above 8,192 or one-shot inputs over 512 UTF-8 bytes. Otherwise the limit is 128 to keep room for resident experts. For a large paste into an 8K interactive session, pass `--batch 4096` at startup. The memory planner counts the entire cache, batch workspace and optional checkpoint before placing expert layers.

Use `/context` for position, `/reset` for a fresh conversation, and `/quit` to exit. A reset clears convolution and recurrent state. Subsequent tokens overwrite attention entries in causal order.

## Performance

### Expert transfers and long-context results

On the Quadro P4000 and i7-7820HQ, the 100,006-token inventory took **467.13 s** to process, down from **503.22 s** with serial transfers. Both paths used the same 102,400-position window, four GPU expert layers, eight CPU threads and 5,120-token batch limit. The new path overlaps weight uploads with CUDA compute. It alternates between the normal staging buffer and the unused expert output buffer. Smaller chunks that cannot fit an entire up matrix there use the serial path.

| Position | Serial prompt tok/s | Overlapped prompt tok/s | Decode without prefetch | Decode T0 (default) | Decode T1 |
|---:|---:|---:|---:|---:|---:|
| 30,000 | 354.70 | 406.44 | 17.58 | 18.80 | 18.48 |
| 50,000 | 290.34 | 323.88 | 16.90 | 17.94 | 17.85 |
| 100,006 | 198.73 | 214.09 | 14.67 | 15.07 | 15.09 |

[Prompt rates](results/pipeline-prompt.csv) are cumulative, excluding load, snapshots and generation. Replay order alternated by chunk. All 20 resulting states matched bit for bit. [Decode rates](results/pipeline-decode.csv) pool two 96-step branches per setting in forward and reverse order. Every prediction matched. Both CPU hints look 4 KiB ahead. The alternative T1 hint did not improve consistently over T0, so the default stays T0. At 100K the default averaged 26.63 ms per token in CPU expert calls alone. The final answer recalled the keyword and matched the previous inventory answer byte for byte. This checks one workload.

Reproduce with `python long_benchmark.py --probe 30000,50000 --compare-pipeline`. Check the automatic layer placement in the log. This benchmark replays the entire prompt twice and holds two temporary host snapshots per chunk. The prompt CSV and decode trials are written under `target`. In the pipeline log the labels `previous`, `l1` and `current` denote disabled, T0 and T1 respectively. The one-off final generation is separate from the paired trials.

### Short follow-ups

Chunks of 4–191 tokens use CPU workers for offloaded experts. Each worker now handles three remaining routes for one expert together instead of splitting them into two calls. Singleton routes use the decoder's T0 prefetch loop. Larger groups keep their prior four-route limit. The merge still follows the original route order.

[Seventeen paired chunks](results/short-pipeline.csv) covering 1,807 inventory tokens in a 32,768-position window with seven GPU layers averaged 66.86 → 69.29 prompt tokens/s. All state comparisons passed. The number of compressed weight bytes traversed, estimated from the size and number of expert matrix passes, fell 8.74%. This is a logical byte count, not measured DRAM bandwidth. These are short additions to a growing context, not independent cold launches.

| Chunk tokens | Original tok/s | Updated tok/s | Fewer logical weight bytes |
|---:|---:|---:|---:|
| 32 | 52.87 | 58.06 | 11.18% |
| 80 | 64.53 | 65.71 | 10.96% |
| 144 | 66.95 | 70.65 | 8.20% |
| 191 | 71.58 | 72.84 | 7.34% |

The table pools four trials of each length. The aggregate includes a final 19-token remainder. To reproduce just the timing run, use these commands from `moe`. The single decode step exercises the checkpoint and is too short to estimate generation throughput.

~~~powershell
python inventory.py 65
./target/release/warp-moe.exe --ctx 32768 --batch 5120 --compare-pipeline --probe 32,112,256,447,638,782,862,894,926,1006,1150,1341,1532,1676,1756,1788 --file target/ledger-65.txt -n 1
~~~

### CPU experts and GPU overlap

The CPU decoder requests expert weight cache lines 4 KiB ahead while unpacking the current quantized block. This changes scheduling only. In a [paired run](results/prefetch.csv) on the P4000 with six GPU expert layers, eight CPU threads and a 32,768-token window, pooled decode rose from 19.64 to 20.67 tok/s. Timed CPU expert work fell 9.3%. Each row below combines two 96-step runs per path from the same saved state. All predictions matched. These are short measurements on one machine.

| Input position | Original tok/s | Prefetch tok/s |
|---:|---:|---:|
| 64 | 20.23 | 20.48 |
| 8,192 | 19.67 | 21.39 |
| 14,741 | 19.07 | 20.18 |

To reproduce the workload in PowerShell from this directory, run on an idle GPU after building.

~~~powershell
$lines = 1..780 | ForEach-Object { "Warehouse item $_ has quantity 34 and unit cost 17." }
$lines + 'Write a Python inventory parser with robust validation and five tests. Explain the edge cases.' | Set-Content target/prefetch.txt -Encoding utf8
./target/release/warp-moe.exe --ctx 32768 --gpu-layers 6 --compare-prefetch --profile --probe 64,8192 --file target/prefetch.txt -n 96
~~~

#### Earlier overlap and cache results

The default decoder returns routing choices to the CPU as soon as they are available. The GPU then runs the shared expert while CPU workers compute routed experts. Both branches finish before the next residual update. The AVX2 code unpacks group scales and computes offset corrections in vectors, retaining the original integer products, FP32 ordering and eight expert choices. Neither change requires a cache upload.

On the [100,006-token inventory](results/cpu-102400.csv), the prompt took 484.39 seconds (206.46 tokens/s) and the final 96-token answer ran at 14.84 tokens/s. Its bytes matched the earlier attention run, including the keyword. Large prompt batches still use the same CUDA prefill path. The difference from the prior 199.79 prompt tokens/s includes system variation.

| Positions | Previous tok/s | AVX2 + overlap tok/s | With optional cache tok/s | [CPU weight MiB/token with cache](results/cpu-cache.csv) |
|---:|---:|---:|---:|---:|
| 30,000 | 19.60 | **20.31** | 19.36 | 495.85 |
| 50,000 | 18.25 | **18.79** | 18.67 | 434.00 |
| 75,000 | 16.73 | **17.28** | 16.92 | 486.82 |
| 100,006 | 14.39 | 14.70 | **14.81** | 465.52 |

The [paired timings](results/paired-cpu.csv) came from an instrumented build containing all three paths. It ran each row in forward then reverse order from the same saved state with four GPU expert layers, eight threads and a 102,400-position window. All six 96-step predictions matched at each checkpoint. Only the last row follows the entire prompt. The first column of rates uses the previous CPU math and serialized shared expert. Each rate divides 192 by the combined seconds. The final column counts the upload once per continuation against 526.125 MiB/token uncached. The 0.11 tokens/s advantage for caching at 100K is small compared with variation across runs.

In a [separate coding test](results/expert-coding.csv) with the same placement, a **38-token prompt** and 128 generated steps, the previous path gave 19.78 tokens/s, overlap alone 20.46, AVX2 alone 20.41, both together 20.79 and the cached version 21.21. All ten runs matched. These comparisons used a development binary with switches for the earlier CPU path. The release has the new CPU math, shares one routing graph between modes and skips cached projection transfers on layers without hits. Its `--compare-experts` flag compares the two available modes.

### Earlier attention benchmarks

The P4000 processed the same 3,702-record inventory at each revision with a 102,400-position context. Each runner retrieved `marigold` from the first line. The three attention runs below used a 5,120-token batch limit, four GPU expert layers, eight CPU threads, greedy decoding and the same FP16 cache. The full 96-token answer was byte-for-byte identical across the three attention runs. This checks one example of long-range retrieval. It does not establish general coding quality.

| Runner | Prompt time | Prompt tokens/s | Generation tokens/s |
|---|---:|---:|---:|
| [Tile maxima](results/optimized-102400.csv) | 500.56 s | 199.79 | 14.69 |
| [Before tile maxima](results/attention-102400.csv) | 518.06 s | 193.04 | 14.47 |
| [Previous attention, 52bc3c2](results/long-102400.csv) | 640.31 s | 156.18 | 12.68 |
| [llama.cpp build 13171](results/reference-102400.csv) | 985.99 s | 101.43 | 11.55 |

The llama.cpp result comes from the previous benchmark session. It used `--load-mode none -ngl 41 -ncmoe 38 -fa on -ub 512 -b 2048`, eight threads and the same chat envelope. It counted 95 decode steps for the 96-token answer. WarpDrive61 counted 96. Both disabled draft decoding. The prompt timer excludes startup, tokenization, probe work and state snapshots. The profiled comparison reserved 6,994 MiB on the GPU, including the extra decode graphs and state snapshot. Other workloads and clock speeds can affect the numbers. Some compilation and kernel checks ran during the earlier reference session.

| Input positions | Cumulative prompt tokens/s | Prompt tokens/s since previous row | Previous decode | Current decode |
|---:|---:|---:|---:|---:|
| 30,000 | 355.47 | 355.47 | 17.08 | 17.84 |
| 50,000 | 292.02 | 230.34 | 15.82 | 17.18 |
| 75,000 | 237.16 | 172.39 | 13.84 | 15.81 |
| 100,006 | 199.79 | 135.66 | 12.69 | 14.77 |

The previous and current decode columns are [paired generation rates](results/paired-decode.csv) in tokens/s. The runner saves the recurrent state and executes four 96-step continuations at each position in the order previous, current, current, previous. It restores the same starting state between trials. Every predicted token ID matched across the four runs at each position. Both paths see the same prompt prefix and use the same CPU workers, resident weights, CUDA graph boundaries and vocabulary projection. Rates divide 192 steps by the combined time of two runs. These figures differ from the single actual response above. Only 100,006 positions have a matching llama.cpp reference.

### What changed in attention

- For prompt processing, a transposed copy of the keys sits in temporary workspace when there is room. Short inputs read the native key layout. Queries use the same dimension order in both cases. Alternating shared-memory buffers let the next tile load while the GPU completes the preceding tile.
- Each group of 16 lanes saves its maximum during score calculation. The softmax kernel reduces these maxima and computes a reciprocal sum. The value projection applies the normalization as it reads the scores. This avoids scanning all scores for the peak and writing an entire plane of normalized probabilities.
- For generation above an 8K window, two warps share a 64-key tile across eight query heads. Each lane handles four value columns. The merge kernel divides each head into four blocks, preserving the summation order. The model weights, FP16 keys and values, FP32 score math, causal mask and number of visible positions are unchanged.
- Across the long prompt, [attention time](results/optimized-stages.csv) fell from [460.96 seconds](results/long-stages.csv) to 314.94 seconds. The [intermediate result](results/attention-stages.csv) was 330.32 seconds. In the last 5,001 positions, attention used 30.63 of 39.96 seconds. CPU experts alone averaged 27.03 ms per generated token in the 100K paired run. For comparison, 50 tokens/s allows 20 ms for the entire step.

The [isolated CUDA comparison](results/attention-kernels.csv) checked 745,472 FP32 outputs across six lengths from 1,025 to 131,072 positions. All matched bit-for-bit, including partial tiles, zero queries and high-magnitude queries. At 100,006 positions the median per-layer time went from 2.65 to 1.74 ms for decode, and from 29.86 to 21.47 ms for 32 prompt positions including key packing. These are individual kernel sequences with synthetic inputs. The largest real prompt here contained 100,006 tokens.

### CPU expert cache

Use `--expert-cache` to try the experimental path for long replies. It leaves prompt evaluation and expert placement alone. For example, run from the repository root with

```powershell
.\start-pascal-coder.bat --ctx 102400 --expert-cache --profile -n 256
```

1. During the first 12 decode steps, the runner counts the eight routed experts in each CPU layer. It uploads the most frequent Q4_K gate and up matrices on a separate CUDA stream while ordinary inference continues. It keeps the original matrix data and quantization.
2. The cache borrows the prompt workspace and the unused end of each KV layer beyond the **entire** requested reply. The 5,120-token workspace holds 742 pairs. Extra slots depend on remaining space, up to 1,536 pairs total. Generation waits for the upload at turn end if necessary. The next prompt reclaims the buffers.
3. Once the upload finishes, the GPU computes cached projections and the shared expert while CPU workers process misses. CPU workers apply the original activation and down projection to all eight routes, then sum them in rank order. On the release build the GPU returns 32 KiB per CPU layer with at least one hit. Both paths keep the same FP16 KV entries.

Before the AVX2 change, the [paired inventory test](results/paired-experts.csv) used four resident GPU expert layers and 36 CPU expert layers, with eight CPU threads. Each position used two ordinary and two cached 96-step runs in ABBA order. The table averages [weight traffic](results/expert-traffic.csv) over both cached trials. The uncached path reads 526.125 MiB of CPU expert weights per token.

| Positions | Ordinary tok/s | Cached tok/s | CPU MiB/token including upload | Reduction |
|---:|---:|---:|---:|---:|
| 30,000 | 16.48 | 16.29 | 495.08 | 5.9% |
| 50,000 | 17.51 | 17.18 | 434.95 | 17.3% |
| 75,000 | 16.77 | 16.61 | 486.82 | 7.5% |
| 100,006 | 15.40 | 15.38 | 465.52 | 11.5% |

All four continuations matched token for token at each position. [Full prompt throughput](results/experts-102400.csv) was 202.29 tokens/s. The final 96-token response ran at 14.48 tokens/s, retrieved `marigold` and matched the earlier attention build byte for byte. The 30K trials spent more time in CPU experts than the later ones. System load can affect these rates, so compare the two modes within a row. The cache stays opt-in because lower traffic did not improve paired throughput on this workload.

Each hit skips 1.125 MiB of compressed CPU projection reads. The traffic estimate adds back the full weight upload divided by the number of steps. These are logical weight bytes. Physical DRAM traffic also depends on cache lines, staging, activations and driver behavior. Timings include the 12 initial steps, concurrent uploads, GPU waits and final upload completion. The CPU stage timer includes graph dispatch and any waits for overlapping GPU work.

### Short coding prompt

The [8K release chat test](results/cpu-8192.csv) with ten GPU expert layers averaged **60.56 prompt and 21.34 generated tokens/s** on two coding turns. The [cached chat test](results/cpu-chat-cache.csv) used the same short input with a 102,400-position allocation and four GPU layers. It averaged 21.12 generation tokens/s. Each test passed reset, repeatability, position and recall checks. The cached replies matched the coding comparison above.

The [short chat regression test](results/optimized-8192.csv) on the earlier attention build averaged 21.05 generation tokens/s and 52.16 prompt tokens/s over the two coding turns. Reset, repeated output, conversation position and recall passed. The 8K generation path still uses the original attention kernel.

Before the attention changes, a [same-process sweep](results/final-sweep-8192.csv) used an 8,192-position cache, ten GPU expert layers and eight CPU threads. It evaluated the 38-token coding prompt with batch limits of 1, 128, 128 and 1, resetting between trials. Each response ran for 128 tokens. Rates below divide total token counts by total seconds in each mode.

| Runner | Prompt tokens/s | Generation tokens/s |
|---|---:|---:|
| Serial prefill | 21.44 | 21.07 |
| Batched prefill | 57.62 | 21.00 |
| llama.cpp, preloaded reference | 35.81 | 16.91 |

The 0.3% decode gap is smaller than the run-to-run spread. This small sample cannot establish exact performance parity. Both repetitions within each mode produced identical text, while the two modes phrased the docstring differently. The [initial batched chat run](results/batched-8192.csv) also checked reset, position tracking and recall. An [earlier sweep](results/sweep-8192.csv) after the AVX2 quantizer change, with eight query positions per tile, reached 62.04 prompt and 22.14 generation tokens/s.

### Original serial baseline

The [recorded coding workload](results/coding-8192.csv) used 38 input tokens and two 128-token greedy responses. The P4000 held the routed weights of the final ten layers. Eight CPU workers evaluated routed experts in the first thirty layers. The runner reported 7,040 MiB allocated on device and 180 MiB free with an 8,192-position window. The prompt itself was short.

| Run | Preparation | Prompt tokens/s | Generated tokens/s |
|---|---:|---:|---:|
| WarpDrive61 | 63.54 s | 20.47 | 22.07 |
| WarpDrive61 after reset | Same process | 23.65 | 20.70 |
| llama.cpp, preloaded | 51.64 s | 35.81 | 16.91 |

Together the two responses took 11.984 seconds to generate (21.36 tokens/s). The repeated text matched after reset. The next two turns verified recall of “Juniper” and the final position count. The coding response was capped at 128 tokens. This tests throughput and repeatability. Coding correctness was not scored.

The reference used llama-completion build 13171, 34 CPU expert layers and eight threads. The default memory-mapped run loaded in 19.30 seconds, then measured only 2.64 prompt and 6.60 generation tokens/s while paging in weights. The table uses the separate `--load-mode none` run to reduce loading during evaluation. Each tool times its own stages. The reference reports 127 decode steps because it selects the first token during prompt evaluation. WarpDrive61 measures 128 forward passes including the last one. Run order and Windows file cache state affect both loading and evaluation. The answers differed in wording. This comparison excludes the MTP feature of the model.

The first short test on a different build used nine GPU expert layers, four CPU threads and lazy loading. It generated 18 tokens at 1.51 tokens/s on first use and 17.55 on repeat. With ten GPU layers, remapping and preloading, the same 25-token input produced the same 18-token Python function at 17.86 and 18.05 tokens/s with four threads, and 18.15 and 18.17 with eight. Those are short tuning runs. File cache state, other applications and the thread count affect the results.

### Repeat the tests

From the `moe` folder after building, run

```powershell
cargo +stable-x86_64-pc-windows-gnu test --release --offline -- --include-ignored --test-threads=1
cargo +stable-x86_64-pc-windows-gnu clippy --offline --release --all-targets -- -D warnings
python benchmark.py --layers 10 --threads 8
python benchmark.py --ctx 102400 --layers 4 --threads 8 --expert-cache
python benchmark.py --batch-sweep
.\reference.ps1 -Preload
```

The chat benchmark writes a transcript and timing CSV under `target`. It checks reset repeatability, conversation positions and retrieval of a name from a previous turn. It does not execute generated code. The batch sweep instead runs four independent prompts and writes `target/sweep.csv`. The optional reference script uses llama-completion separately. Omit `-Preload` to use the default loading mode. Set `-Exe` and `-Model` for other locations. Both use greedy sampling with the same user message and chat envelope, with MTP disabled.

### Long-context benchmark

From `moe`, run each command separately on the idle GPU.

```powershell
python long_benchmark.py --profile --compare-decode
python long_benchmark.py --profile --compare-experts
.\long-reference.ps1
```

The generator places a keyword on the first line, adds 3,702 numbered inventory records and asks for the keyword and a Python validator. The runner reads the full document in one conversation. The optional comparison writes `target/our-long-paired.csv` and profiling writes `target/our-long-stages.csv`. The expert comparison also writes per-trial weight estimates to `target/our-long-cache.csv`. Each invocation replaces the shared benchmark outputs. The log, transcript and timing CSV are written to `target/our-long.*`. The test checks the first nonempty answer line after skipping Markdown fences and never runs generated code. To try a shorter document, use `python long_benchmark.py --records 1110 --ctx 32768 --probe none` and `.\long-reference.ps1 -Records 1110 -Context 32768`.

At each probe, the runner saves the convolution and delta state on the GPU. It times a fixed number of greedy steps even if the continuation contains a stop token, restores the state and resumes the original input. Later prompt tokens overwrite the temporary keys and values in causal order. The prompt timer excludes probe generation and state copies. The final response uses normal stopping rules. A probe measures throughput within the inventory, not answer quality at that position.

To repeat the numerical comparison, use a separate checkout of commit `52bc3c2` to build the baseline using `moe/build.bat`. Keep the current checkout built as well. With NumPy installed, run the following from the current `moe` directory, substituting the path to your own trusted baseline.

```powershell
python compare_attention.py "D:\baseline\moe\moe.cubin"
```

The script loads both CUDA modules, uses the same random inputs, warms up each path and takes the median of five timed batches. It writes `target/attention.csv` and fails on non-finite values or any bit difference.

## Implementation notes

- The custom GGUF reader memory-maps the file read-only. It uploads dense and shared weights plus selected routed layers in file order, then remaps the file so GPU upload pages can leave the working set. Preload is capped by a snapshot of available system RAM with a 1.5 GiB allowance for other applications. The OS can still evict pages.
- The GPU runs Q8_0 projections with DP4A, full attention in ten layers, and gated delta recurrence in thirty. At each layer it chooses the eight highest-scoring experts from 256, normalizes their probabilities, and also evaluates a shared expert.
- CPU workers read Q4_K, Q5_K and Q6_K expert blocks directly from the mapped weights. Unit tests compare integer dot products to scalar calculations. Activation quantization, reduction order and FP16 KV storage can change output relative to other runtimes.
- Prompt chunks of at least 192 tokens stream each offloaded projection once per layer. A per-expert queue maps each selection back to its token and rank. CUDA tiles multiply up to 32 selections by 64 output rows via DP4A. The 210 MiB staging area and idle projection buffers double as attention workspace. Shorter chunks use the AVX2 workers for offloaded experts. The workers group up to four selections per expert and merge them in rank order.
- Full attention batches sixteen query positions and eight query heads per KV head, with causal masking and FP32 softmax. The recurrent layers keep each state row in registers while scanning the chunk in order. Both paths populate the same cache used for generation.
- Generation uses CUDA graphs between CPU expert calls. Windows above 8,192 positions use grouped attention to read the same key/value tile once for eight heads. The prompt path uses 32-element activation scales for GPU expert products. Decode retains the original CPU and GPU expert arithmetic. Output text can change with batch size or placement.
- On Cyber-Tiel, the implementation uses a plain non-thinking chat envelope and byte-level BPE (MTP draft execution and multimodal input are implemented on the Qwen4 backend, not on Cyber-Tiel).

Architecture references include [Qwen 3.5 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) and the [GGUF conversion conventions for tiled value heads](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py).
