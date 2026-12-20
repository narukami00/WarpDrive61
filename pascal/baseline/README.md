# Pascal • Gemma 4 E4B

A Windows text inference experiment for the Quadro P4000 (compute capability 6.1). The target is the local llmfan46 Gemma 4 E4B IT Ultra Uncensored Heretic Q4_K_M GGUF. The original GGUF, projector, and existing launchers stay in place.

## Run

Double-click `start-pascal-gemma.bat` in the models folder. Type one message per line. Chat reuses the KV cache. Use `/reset` for a new conversation or `/quit` to exit. The default context holds 4,096 tokens, with up to 512 generated tokens per response.

From PowerShell in the models folder, try these commands.

```powershell
.\start-pascal-gemma.bat -p "Explain the phases of the Moon" -n 200
.\start-pascal-gemma.bat --ctx 12288 -n 1024
.\start-pascal-gemma.bat --file .\prompt.txt --ctx 12288
.\start-pascal-gemma.bat --bench --repeat 3 -n 512
```

Use UTF-8 for prompt files. The executable embeds the compiled GPU kernels and the original default model path. If you move the GGUF, pass `--model` with its new path. Only use this specific trusted model layout. Use `--tokens` to see prompt IDs and `--serial` to disable the eight-token prompt path.

## Measurements on this laptop

The short test uses the built-in 131-token instruction about CPUs with a 4,096-token cache. Each repetition starts at position zero and recomputes the entire prompt. There is no prompt reuse between trials. See [benchmark.log](benchmark.log) for the generated responses.

| Trial | Prompt tokens/s | Decode tokens/s | Time for 512 decode steps |
|---|---:|---:|---:|
| 1 | 167.01 | 39.19 | 13.065 s |
| 2 | 170.45 | 39.84 | 12.853 s |
| 3 | 170.51 | 39.60 | 12.929 s |

The median of 39.60 tokens/s is 38% above the recorded 28.7 tokens/s for a different 140-token prompt in the existing OPTIMAL-CONFIG.md. The existing setup still processes prompts much faster at 420–640 tokens/s on short inputs. These are historical comparisons. The original runner was not used for this experiment. The short test allocated 3,424 MiB on the GPU. The CPU keeps about 2.16 GiB of per-layer embeddings plus the vocabulary and input buffers.

The [long test](long-benchmark.log) used an 8,948-token synthetic prompt and 12,288 cache positions. It processed the prompt in 80.409 s (111.28 tokens/s) and generated 256 tokens in 8.176 s (31.31 tokens/s). The saved 9K measurements were 737 and 26.7 tokens/s respectively. That puts generation 17% ahead, but prompt processing took about 6.6 times as long per token. Reproduce this run with `.\benchmark-long.ps1` from the pascal folder. The repeated text is a load test and does not measure long-document comprehension.

Timing excludes loading the model and tokenizing text. Prompt time includes the forward pass that selects the first output token. Decode counts one complete forward pass per emitted token, including the last one. It includes token transfer, selection, and streaming to stdout. Benchmark mode continues through stop tokens for a fixed amount of work. Normal chat stops at end of turn or EOS. The engine performs greedy selection over the entire 262,144-token vocabulary. No speculative decoding or draft model is involved.

## Implementation

- `src/gguf.rs` reads the GGUF directly and implements ranked BPE merges, byte fallback, and text chat framing. It keeps the 42 per-layer token lookup tables on the host.
- `src/gpu.rs` calls the NVIDIA driver directly. The executable requires the Windows NVIDIA driver, with no dependency on llama.cpp, GGML, cuBLAS or a Python runtime. GPU resources live for the lifetime of the CLI process.
- `src/engine.rs` builds three CUDA graphs for an eight-token prompt batch, one prompt token, and one decode step. The first 24 layers own KV storage. Later layers read layer 22 or 23 depending on attention type. Local attention keeps 512 visible positions and eight spare slots for batch writes.
- `kernels.cu` repacks Q4_K and Q6_K with FP16 scale factors, quantizes activations in 32-value groups and uses Pascal DP4A instructions. Other kernels handle BF16 projection, per-layer embeddings, RMS normalization, GELU, rotary encoding, tiled causal attention, and greedy selection. The final softcap preserves ordering, so greedy selection skips it.
- The [Gemma 4 reference architecture](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gemma4/modeling_gemma4.py) and the GGUF metadata were used to check the layer operations. All inference code here is custom.

## Limits

This is a single-session text CLI. It has no API server, multimodal input, tool calling, random sampling, or automatic context shifting. It accepts up to 131,072 context positions, subject to free VRAM. The 100K workload has not been validated. Longer contexts increase the cost of global attention. Choose the smallest context that fits your task. For long documents, prompt processing can outweigh the generation speed advantage.

The tests check real generation, tokenizer round trips, multi-turn recall and retrieval across the sliding window. They do not establish quality parity. Rounded scales, activation quantization, fast math and reduction order can change model choices, especially for close logits. Use this engine as an experimental runner.

## Build and test

Run from the `pascal` directory. The build uses the installed GNU Rust toolchain, w64devkit, Python 3, and NVIDIA NVRTC 12.6.85. The batch build downloads the compiler into `.toolchain` only if missing. It compiles device code for sm_61 and embeds the resulting cubin into the release executable. There are no external Rust crates.

```powershell
.\build.bat
cargo +stable-x86_64-pc-windows-gnu test --release --offline -- --nocapture
cargo +stable-x86_64-pc-windows-gnu clippy --release --offline --all-targets -- -D warnings
```

Re-run the full build after changing CUDA source. The GPU integration test loads the actual model and runs inference. Avoid simultaneous GPU workloads when comparing speeds.

