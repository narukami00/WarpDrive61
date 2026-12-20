# Pascal for Gemma 4 E4B

A single-session Rust and CUDA text runner for the Quadro P4000 (sm_61) and the local llmfan46 Gemma 4 E4B IT Ultra Uncensored Heretic Q4_K_M GGUF. It needs the Windows NVIDIA driver. The executable contains the compiled kernels and runs independently of llama.cpp, GGML, cuBLAS and Python.

## Use a long document

Double-click `start-pascal-long.bat` in the models folder. It reserves **102,400 tokens** for the document, chat framing, questions and responses together. Type `/file "C:\path with spaces\notes.txt"` and enter your question when prompted. Press Enter to send the file alone. Use UTF-8 text. Ask follow-up questions in the same window to reuse the document's KV cache.

- `/context` shows remaining space. The runner stops at the context limit and never evicts part of the conversation to make room.
- `/reset` starts a fresh conversation while keeping the weights loaded.
- `/quit` exits. The cache lives only for this process.
- `start-pascal-gemma.bat` keeps the 4,096-token default. A smaller `--ctx` saves memory when the document is shorter. The maximum accepted value is 131,072, subject to VRAM. The longest full-model test here used 99,984 input tokens.

From PowerShell in the models folder, run a single prompt with `--file` or `-p`. To stay in chat, omit both. The response limit defaults to 512 tokens.

```powershell
.\start-pascal-long.bat -n 1024
.\start-pascal-long.bat --file .\prompt.txt -n 1024
.\start-pascal-gemma.bat --ctx 16384 -n 1024
.\start-pascal-gemma.bat -p "Explain the phases of the Moon" -n 200
```

Only use this specific trusted model layout. If the GGUF moves, pass `--model` with its new path. `--tokens` displays the input IDs and `--serial` disables batching. Greedy decoding is the default. The separate `start-pascal-lookup.bat` is for high-overlap edits. All measurements below have lookup disabled.

## 50K results with compact scales

The [50,004-token comparison](results/round4/pascal.csv) used 1,784 inventory records, a 102,400-token context, and ordinary greedy generation. Neither engine ran intermediate probes. Both found “Marigold” on the first line. These are single-run timings excluding model load, with throughput in tokens/s.

| Engine | Prompt time | Prompt rate | Generation rate |
|---|---:|---:|---:|
| Pascal | 129.028 s | 387.54 | 28.50 |
| llama.cpp CUDA | 139.825 s | 357.62 | 21.90 |

Prompt processing finished 10.797 seconds sooner. Throughput increased 8.37% for input and 30.14% for generation relative to llama.cpp. A separate short test used the 131-token CPU question three times, with 256 generated tokens per run and context 4,096. Median generation went from 40.14 to 40.83 tokens/s. The three generated responses matched the old build byte for byte.

### Growing a conversation

The [chat test](benchmark-chat.py) ran the same ten user turns in one session per build. The model had to remember two names from the first turn. Three file-sized messages added inventory records, interleaved with short recall questions. Rates below use only the longer 96-token answers. Position includes the response.

| Position | [Previous generation](results/round4/chat-before.csv) | [Current generation](results/round4/chat-after.csv) |
|---:|---:|---:|
| 149 | 39.73 | 40.75 |
| 7,914 | 36.22 | 38.14 |
| 15,627 | 34.66 | 35.94 |
| 31,305 | 30.77 | 32.07 |
| 31,452 | 30.69 | 32.08 |

The full transcripts matched byte for byte and all four recall checks passed. At position 31,334 a 22-token follow-up took 0.209 seconds to process its input. Earlier messages stayed in the cache. Each generated token still attends to the growing history in the seven global layers, so the generation rate falls as the session grows.

### Memory use and the 50 tokens/s goal

Single-token projections now read the original scale coefficients with a shared FP16 base, restoring the previous FP16 rounding before each dot product. The FP16 key/value cache stays intact. Grouped global attention uses 128 threads instead of 256 per block, sharing reads across four query heads. The older expanded scale layout remains available to prompt batches. This increased the reported allocation from 6,006 to **6,334 MiB** at context 102,400.

[Estimated weight reads](decode-budget.py) dropped from 3.287 GB to 3.059 GB per token, a saving of 228,741,120 bytes (6.96%). This counts packed tensor bytes rather than measured DRAM transactions. Allowing for one read of each layer's keys and values per step, the model would need about 166.5 GB/s at 8,192 positions and 226.4 GB/s at 50,004 positions to sustain 50 tokens/s. That estimate omits temporary buffers, activation traffic and launch overhead. Hardware caching also affects actual traffic. The previous streaming read test reached 173.12 GB/s.

The new and previous kernels produced identical bytes on the seeded projection and global decode checks in [verify-compact.py](verify-compact.py). These include partial attention outputs at 50,004 and 99,984 positions. They do not prove quality parity on every input.

## Previous build measurements

The 100K end-to-end sweep and the separate 8K and 9K comparisons below used the [previous build](baseline-v3/). The current build was measured end to end at 50K.

All rates are tokens per second on the Quadro P4000. A single sweep through one synthetic inventory used a 102,400-token window with a reported allocation of 6,006 MiB. Prompt speeds are cumulative averages starting from an empty session. Generation speeds reflect the history at each checkpoint.

| Input tokens | Time to process input | Prompt rate | Greedy generation rate |
|---:|---:|---:|---:|
| 8,192 | 12.042 s | 680.29 | 37.02 |
| 16,384 | 27.607 s | 593.48 | 34.10 |
| 32,768 | 69.441 s | 471.88 | 30.45 |
| 65,536 | 195.955 s | 334.44 | 24.56 |
| 90,112 | 328.012 s | 274.72 | 21.68 |
| 99,984 | 390.178 s | 256.25 | 20.64 |

Both engines retrieved “Marigold” from the first line at 99,984 tokens. Pascal took 390.178 seconds for prefill, or 401.444 seconds including all five generation probes. The llama.cpp reference took 453.079 seconds. That saves 62.901 seconds and improves throughput by 16.12% for the prompt and 10.08% for generation. The 100K comparison is a single run for each build. Intermediate sweep measurements are Pascal only.

| Matched workload | Pascal prompt | llama.cpp prompt | Pascal generation | llama.cpp generation |
|---|---:|---:|---:|---:|
| 131-token CPU question | 598.52 | 456.57 | 40.14 | 28.61 |
| [8,200-token ledger](results/range-20261220-200011/pascal.csv) | 677.60 | 745.23 | 36.45 | 27.04 |
| 8,948-token repeated text | 699.87 | 748.53 | 36.56 | 26.83 |
| 99,984-token ledger | 256.25 | 220.68 | 20.64 | 18.75 |

At 8,200 tokens, Pascal needed 1.099 seconds more for the prompt. Its faster generation offset that gap by the end of the 128-token response. The CPU question uses the median of three runs with 512 generated tokens at context 4,096. The repeated text uses 256 generated tokens at context 12,288. Both ledger tests request 128 tokens at context 102,400. In the [earlier v2 build](baseline-v2/README.md), short generation was 40.99 tokens/s. The 8,948-token prompt took 18.808 seconds at 475.75 tokens/s with 36.83 tokens/s for generation. That version took 12.785 seconds on that prompt.

## Reproduce the measurements

Run from this folder on an idle GPU. The reference option runs the installed llama-completion binary separately. The paired tests use the same GGUF and chat framing for both engines. The range script writes raw logs and a CSV with the measured rates. Its report checks input counts and the number of generation steps, and flags whether the keyword appeared on its own line. See [100K sweep](results/range-20261220-195313/pascal.csv), [reference and other runs](results/range/).

```powershell
.\benchmark-range.ps1 -Records 1784 -NoProbes -Reference
python benchmark-chat.py --baseline
python benchmark-chat.py
python decode-budget.py
python compile.py --bandwidth
python micro.py bandwidth
python micro.py decode
.\benchmark-range.ps1 -Reference
.\benchmark-range.ps1 -NoProbes
.\benchmark-long.ps1
.\benchmark.ps1 -Reference
```

The chat scripts replace the corresponding chat files in `results/round4`. Add `--large` to both chat commands to extend the conversation to roughly 50K. The default range test generates 3,569 inventory records with `ledger.py`. The first line gives the keyword “marigold”. The final question asks for that word and a spreadsheet validation procedure. Use `-Records 291` for a quick run around 8K. The default sweep processes each input token once. Each checkpoint generates 64 greedy tokens in temporary positions that the next slice overwrites. The cumulative prompt times exclude those probes but include the extra output projection at each checkpoint. The log also gives elapsed time including probes. `-NoProbes` runs straight through to the final response.

The reference uses greedy sampling, full GPU offload, flash attention, eight CPU threads, batch 4,096 and microbatch 1,024. Each engine times its own forward passes. Both exclude model loading. Pascal includes token selection, streaming and the last forward pass for the final response. llama.cpp counts the first selection during prefill and reports one fewer decode step, excluding sampling. These are workload comparisons. GPU clocks, competing workloads and driver caches can affect small differences.

## How it works

- `src/gguf.rs` reads the GGUF, implements ranked BPE merges, byte fallback and chat framing, and holds the 42 per-layer token tables in host memory.
- `src/gpu.rs` calls the NVIDIA driver directly. CUDA graphs capture each supported batch size and the single-token decode path, including pinned input and result transfers during decode.
- `src/engine.rs` batches up to 256 tokens, with smaller graphs for tails. Causal masking keeps padding invisible. The first 24 layers own KV storage. Later layers reuse layer 22 or 23 according to attention type. Local attention has 512 visible positions and 256 spare slots so a batch cannot overwrite a live key.
- `kernels.cu` repacks Q4_K and Q6_K weights with FP16 scales. It quantizes activations in groups of 32, uses DP4A and performs tiled matrix products for prefill. Batched local attention works on 16 positions per tile with a 512-token causal mask. Global attention has a second FP16 key layout for prefill. It uses separate FP32 score, softmax and value kernels. Global slices shrink from 256 to 32 query positions as the configured context grows. Decode still uses the token-major KV layout and a single forward pass per output token.
- The [Gemma 4 architecture](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) and GGUF metadata were used to check layer operations. This implementation is experimental. Rounded scales, activation quantization, fast math and reduction order can change token choices. A keyword check does not establish long-document comprehension or quality parity. There is no server, multimodal input, random sampling or tool calling.

## Build and test

Run from the `pascal` directory. The build uses the installed GNU Rust toolchain, w64devkit, Python 3, and NVIDIA NVRTC 12.6.85. The batch build downloads the compiler into `.toolchain` only if missing. It compiles device code for sm_61 and embeds the resulting cubin into the release executable. There are no external Rust crates.

```powershell
.\build.bat
python compile.py --baseline-v3
python verify-compact.py
python verify-kernels.py
python verify-prefill.py
python verify-attention.py
python verify-local.py
cargo +stable-x86_64-pc-windows-gnu test --release --offline -- --nocapture
cargo +stable-x86_64-pc-windows-gnu clippy --release --offline --all-targets -- -D warnings
```

Re-run the full build after changing CUDA source. The GPU integration test loads the actual model and runs inference. Avoid simultaneous GPU workloads when comparing speeds.
