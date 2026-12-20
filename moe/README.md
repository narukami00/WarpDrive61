# Cyber-Tiel-Coder 35B A3B

An experimental Windows text runner for the 22,749,880,640-byte `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf` file. It uses Rust, AVX2 and custom CUDA kernels. No model weights or runtime binaries are distributed here. The GGUF identifies its architecture as `qwen35moe`.

## Quick start

The test machine is an i7-7820HQ with 32 GiB RAM and an 8 GiB Quadro P4000. The executable requires AVX2, F16C and compute capability 6.1. Build on the target machine because the compiler uses native CPU instructions. Use the Windows NVIDIA driver, the GNU Rust toolchain, w64devkit and Python 3. The build fetches NVIDIA NVRTC 12.6 if absent.

From the repository root in PowerShell, run

```powershell
.\moe\build.bat
.\start-pascal-coder.bat --model "D:\models\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf"
```

The launcher builds on first use. By default it looks for the model under `peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP/` at the repository root. The runner assumes this specific trusted GGUF. Keep the file unchanged while it is mapped. Paths passed to `--model` override the default.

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
| `--profile` | Synchronize at stage boundaries to time prompt work. This adds overhead. |
| `--repeat 2` | Reprocess a one-shot prompt with a fresh model state each time. |

The default batch limit is 5,120 for contexts above 8,192 or one-shot inputs over 512 UTF-8 bytes. Otherwise the limit is 128 to keep room for resident experts. For a large paste into an 8K interactive session, pass `--batch 4096` at startup. The memory planner counts the entire cache, batch workspace and optional checkpoint before placing expert layers.

Use `/context` for position, `/reset` for a fresh conversation, and `/quit` to exit. A reset clears convolution and recurrent state. Subsequent tokens overwrite attention entries in causal order.

## Performance

### A 100,006-token prompt

Both runners read the same inventory with the same non-thinking chat envelope and a 102,400-position context on the P4000. Both returned `marigold` as the first answer line inside a Markdown fence. This tests one retrieval task. It does not measure overall coding quality.

| Runner | Prompt time | Prompt tokens/s | Generation tokens/s |
|---|---:|---:|---:|
| [WarpDrive61](results/long-102400.csv) | 640.31 s | 156.18 | 12.68 |
| [llama.cpp build 13171](results/reference-102400.csv) | 985.99 s | 101.43 | 11.55 |

WarpDrive61 kept four routed layers on the GPU and used a batch cap of 5,120. llama-completion used `--load-mode none -ngl 41 -ncmoe 38 -fa on -ub 512 -b 2048`. Both used eight CPU threads, greedy sampling and no draft model. This compares those configurations and their own timing counters. The reference counted 95 decode steps for 96 output tokens. WarpDrive61 measured 96 forward passes. The reference ran first and spent 78.01 s loading and the final WarpDrive61 run spent 22.84 s preparing with a warm file cache. All rates exclude loading. Some compilation and brief kernel checks took place during the reference run. Windows file caching and other processes can affect the results.

| Input positions | Average prompt tokens/s so far | Prompt tokens/s since previous row | Generation tokens/s |
|---:|---:|---:|---:|
| 30,000 | 320.58 | 320.58 | 18.56 |
| 50,000 | 244.85 | 180.78 | 16.53 |
| 75,000 | 191.59 | 133.51 | 14.76 |
| 100,006 | 156.18 | 100.49 | 12.68 |

The first three generation rates come from 96-step branches at intermediate positions in a single prompt. The last measures the actual answer. Only the complete prompt has a matching llama.cpp reference. See [benchmark method](#long-context-benchmark).

The [first pass](results/long-tile8.csv) used eight query positions per tile, a 6,144-token batch cap and three resident expert layers. It reached 149.54 prompt and 12.97 generation tokens/s at 100K. The final run doubled the query tile width and reduced workspace to keep another layer resident. It improved cumulative prefill at all four positions. Generation improved through 75K and fell by 0.29 tokens/s at 100K in this pair of runs. Several changes landed together, including the AVX2 activation quantizer, so the end-to-end difference cannot be attributed to any one change.

The [stage timings](results/long-stages.csv) show how the bottleneck shifts. In the last 5,001 tokens, attention alone took 45.88 s out of 55.31 s. Weight transfers took 2.58 s. Keeping more experts on the GPU can help generation and shorter prompts. At this depth the largest opportunity for faster prefill is reducing the cost of reading and attending to prior tokens. The cache remained FP16 and all prior positions were available.

### Short coding prompt

A [same-process sweep](results/final-sweep-8192.csv) used an 8,192-position cache, ten GPU expert layers and eight CPU threads. It evaluated the 38-token coding prompt with batch limits of 1, 128, 128 and 1, resetting between trials. Each response ran for 128 tokens. Rates below divide total token counts by total seconds in each mode.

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
python benchmark.py --batch-sweep
.\reference.ps1 -Preload
```

The chat benchmark writes a transcript and timing CSV under `target`. It checks reset repeatability, conversation positions and retrieval of a name from a previous turn. It does not execute generated code. The batch sweep instead runs four independent prompts and writes `target/sweep.csv`. The optional reference script uses llama-completion separately. Omit `-Preload` to use the default loading mode. Set `-Exe` and `-Model` for other locations. Both use greedy sampling with the same user message and chat envelope, with MTP disabled.

### Long-context benchmark

From `moe`, run each command separately on the idle GPU.

```powershell
python long_benchmark.py --profile
.\long-reference.ps1
```

The generator places a keyword on the first line, adds 3,702 numbered inventory records and asks for the keyword and a Python validator. The runner reads the full document in one conversation. Its log, transcript and timing CSV are written to `target/our-long.*`. The test checks the first nonempty answer line after skipping Markdown fences and never runs generated code. To try a shorter document, use `python long_benchmark.py --records 1110 --ctx 32768 --probe none` and `.\long-reference.ps1 -Records 1110 -Context 32768`.

At each probe, the runner saves the convolution and delta state on the GPU. It times a fixed number of greedy steps even if the continuation contains a stop token, restores the state and resumes the original input. Later prompt tokens overwrite the temporary keys and values in causal order. The prompt timer excludes probe generation and state copies. The final response uses normal stopping rules. A probe measures throughput within the inventory, not answer quality at that position.

## Implementation notes

- The custom GGUF reader memory-maps the file read-only. It uploads dense and shared weights plus selected routed layers in file order, then remaps the file so GPU upload pages can leave the working set. Preload is capped by a snapshot of available system RAM with a 1.5 GiB allowance for other applications. The OS can still evict pages.
- The GPU runs Q8_0 projections with DP4A, full attention in ten layers, and gated delta recurrence in thirty. At each layer it chooses the eight highest-scoring experts from 256, normalizes their probabilities, and also evaluates a shared expert.
- CPU workers read Q4_K, Q5_K and Q6_K expert blocks directly from the mapped weights. Unit tests compare integer dot products to scalar calculations. Activation quantization, reduction order and FP16 KV storage can change output relative to other runtimes.
- Prompt chunks of at least 192 tokens stream each offloaded projection once per layer. A per-expert queue maps each selection back to its token and rank. CUDA tiles multiply up to 32 selections by 64 output rows via DP4A. The largest 210 MiB staging area doubles as attention workspace. Shorter chunks use the AVX2 workers for offloaded experts. The workers group up to four selections per expert and merge them in rank order.
- Full attention batches sixteen query positions and eight query heads per KV head, with causal masking and FP32 softmax. The recurrent layers keep each state row in registers while scanning the chunk in order. Both paths populate the same cache used for generation.
- Generation uses CUDA graphs between CPU expert calls. Windows above 8,192 positions use grouped attention to read the same key/value tile once for eight heads. The prompt path uses 32-element activation scales for GPU expert products. Decode retains the original CPU and GPU expert arithmetic. Output text can change with batch size or placement.
- The implementation uses a plain non-thinking chat envelope and byte-level BPE. It does not interpret the complete model template. Unicode segmentation can differ from other tokenizers. There is no MTP draft execution, multimodal processing, tool calling, API server, or web app in this branch.

Architecture references include [Qwen 3.5 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) and the [GGUF conversion conventions for tiled value heads](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py).
