# Pascal • Gemma 4 E4B

A Windows text inference experiment for the Quadro P4000 (compute capability 6.1). The target is the local llmfan46 Gemma 4 E4B IT Ultra Uncensored Heretic Q4_K_M GGUF. The original GGUF, projector, and existing launchers stay in place.

## Run

Double-click `start-pascal-gemma.bat` in the models folder for normal chat. Choose `start-pascal-lookup.bat` when editing code or rewriting text with substantial overlap. Type one message per line. Chat reuses the KV cache. Use `/reset` for a new conversation or `/quit` to exit. The default context holds 4,096 tokens, with up to 512 generated tokens per response.

From PowerShell in the models folder, try these commands.

```powershell
.\start-pascal-gemma.bat -p "Explain the phases of the Moon" -n 200
.\start-pascal-gemma.bat --ctx 12288 -n 1024
.\start-pascal-gemma.bat --file .\prompt.txt --ctx 12288
.\start-pascal-gemma.bat --lookup --file .\pascal\code-edit.txt -n 600
.\start-pascal-gemma.bat --bench --repeat 3 -n 512
```

Use UTF-8 for prompt files. The executable embeds the compiled GPU kernels and the original default model path. If you move the GGUF, pass `--model` with its new path. Only use this specific trusted model layout. Use `--tokens` to see prompt IDs and `--serial` to disable prompt batching.

## Measurements on this laptop

Each entry is in tokens per second. The first two rows are medians over three 131-token prompts, each followed by 512 generated tokens at context 4,096. The long test uses one 8,948-token synthetic prompt followed by 256 generated tokens at context 12,288. Model loading is excluded. No prompt was reused.

| Workload | Previous Pascal | Updated Pascal | llama.cpp CUDA |
|---|---:|---:|---:|
| Short prompt | 170.45 | 591.54 | 456.57 |
| Short decode | 39.60 | 40.99 | 28.61 |
| Long prompt | 111.28 | 475.75 | 748.53 |
| Long decode | 31.31 | 36.83 | 26.83 |

The updated engine used 3,492 MiB of GPU memory at the default context. For the long test, prompt processing took 18.808 seconds, down from 80.409 seconds. The llama.cpp reference still finished that prompt in 11.95 seconds. The repeated text is a load test and does not measure long-document comprehension.

**Optional prompt lookup.** The [code-edit test](code-edit.txt) asked Gemma to convert timeout units in a Python module. It generated 378 tokens at 39.88 tokens/s ordinarily and 97.46 tokens/s with lookup. The output files matched byte for byte. Gemma accepted 260 of 309 proposed tokens. The ordinary measurements above have lookup disabled. A suffix of at least three tokens proposes up to three continuations from the current prompt and response. The model scores those proposals together and accepts only consecutive matches. This can slow prose that contains few repeated phrases. No second model is loaded.

**Method.** The installed llama-completion executable received the same chat framing and model with greedy sampling, full GPU offload, flash attention, 8 CPU threads, batch 4,096 and microbatch 1,024. The reference used a warm driver cache. Each engine reports its own timing. The reference reports 511 and 255 evaluation steps after selecting the first token during prefill, excluding sampling from its decode timer. Pascal times all 512 or 256 decode steps including selection, streaming and the last forward pass. These are workload comparisons, not claims of numerical equivalence.

From this folder run `.\benchmark.ps1` to repeat the tests. Add `-Reference` to run the installed llama.cpp executable separately. Logs go under `results`. The previous binary, source and logs are preserved under [baseline](baseline/). [Current results](results/20261220-191832/) include all test outputs and reference logs. The short test can vary with compiler caches, thermal state and competing GPU use.

## Implementation

- `src/gguf.rs` reads the GGUF directly and implements ranked BPE merges, byte fallback, and text chat framing. It keeps the 42 per-layer token lookup tables on the host.
- `src/gpu.rs` calls the NVIDIA driver directly. The executable requires the Windows NVIDIA driver, with no dependency on llama.cpp, GGML, cuBLAS or a Python runtime. GPU resources live for the lifetime of the CLI process.
- `src/engine.rs` captures CUDA graphs for 64, 8, 4, and 1 prompt positions, single-token generation and optional verification. Decode graphs include the transfers of input rows and result IDs using pinned host memory. The first 24 layers own KV storage. Later layers read layer 22 or 23 depending on attention type. Local attention keeps 512 visible positions and 64 spare slots for batch writes. The tail of a prompt uses a smaller graph with causal padding. The last real position supplies the first generated token.
- `kernels.cu` repacks Q4_K and Q6_K with FP16 scale factors, quantizes activations in 32-value groups and uses Pascal DP4A instructions. The prompt path shares weights across 64 tokens in GPU shared memory. It reuses keys and values across eight positions and four query heads, and splits global attention into smaller groups at large context sizes. Other kernels handle BF16 projection, per-layer embeddings, RMS normalization, GELU, rotary encoding, tiled causal attention, and greedy selection. The final softcap preserves ordering, so greedy selection skips it.
- The [Gemma 4 reference architecture](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) and the GGUF metadata were used to check the layer operations. All inference code here is custom.

## Limits

This is a single-session text CLI. It has no API server, multimodal input, tool calling, random sampling, or automatic context shifting. It accepts up to 131,072 context positions, subject to free VRAM. The 100K workload has not been validated. Longer contexts increase the cost of global attention. Choose the smallest context that fits your task. For long documents, prompt processing can outweigh the generation speed advantage.

The tests check real generation, tokenizer round trips, multi-turn recall, retrieval across the sliding window, and verification against sequential decoding. The four-token and single-token projection kernels specify the same rounding order. They do not establish quality parity. Rounded scales, activation quantization, fast math and reduction order can change model choices, especially for close logits. Use this engine as an experimental runner.

## Build and test

Run from the `pascal` directory. The build uses the installed GNU Rust toolchain, w64devkit, Python 3, and NVIDIA NVRTC 12.6.85. The batch build downloads the compiler into `.toolchain` only if missing. It compiles device code for sm_61 and embeds the resulting cubin into the release executable. There are no external Rust crates.

```powershell
.\build.bat
python verify-kernels.py
cargo +stable-x86_64-pc-windows-gnu test --release --offline -- --nocapture
cargo +stable-x86_64-pc-windows-gnu clippy --release --offline --all-targets -- -D warnings
```

Re-run the full build after changing CUDA source. The GPU integration test loads the actual model and runs inference. Avoid simultaneous GPU workloads when comparing speeds.
