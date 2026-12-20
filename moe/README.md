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
| `--ctx 8192` | Total positions including generated replies. The accepted range is 1 through 65,536, subject to RAM and VRAM. Only short prompts have been benchmarked. |
| `-n 128` | Maximum new tokens per reply. Generation also stops at the end of a turn. |
| `--threads 8` | One to eight CPU workers including the calling thread. With a single prompt, a comma-separated list such as `4,8,4,8` runs one fresh conversation per setting. |
| `--gpu-layers 9` | Override automatic placement of the final expert layers. Leave unset for automatic placement. |
| `--lazy` | Skip reading CPU experts at startup. First-use page faults can be expensive. |
| `--raw` | Omit the chat envelope. |
| `--tokens` | Check tokenizer round trips and print prompt IDs without launching CUDA. |
| `--repeat 2` | Reprocess a one-shot prompt with a fresh model state each time. |

Use `/context` for position, `/reset` for a fresh conversation, and `/quit` to exit. A reset clears convolution and recurrent state. Subsequent tokens overwrite attention entries in causal order.

## Performance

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
cargo +stable-x86_64-pc-windows-gnu test --offline
cargo +stable-x86_64-pc-windows-gnu clippy --offline --release --all-targets -- -D warnings
python benchmark.py --layers 10 --threads 8
.\reference.ps1 -Preload
```

The benchmark writes a transcript and timing CSV under `target`. It checks reset repeatability, conversation positions and retrieval of a name from a previous turn. It does not execute generated code. The optional reference script uses llama-completion separately. Omit `-Preload` to use the default loading mode. Set `-Exe` and `-Model` for other locations. Both use greedy sampling with the same user message and chat envelope, with MTP disabled.

## Implementation notes

- The custom GGUF reader memory-maps the file read-only. It uploads dense and shared weights plus selected routed layers in file order, then remaps the file so GPU upload pages can leave the working set. Preload is capped by a snapshot of available system RAM with a 1.5 GiB allowance for other applications. The OS can still evict pages.
- The GPU runs Q8_0 projections with DP4A, full attention in ten layers, and gated delta recurrence in thirty. At each layer it chooses the eight highest-scoring experts from 256, normalizes their probabilities, and also evaluates a shared expert.
- CPU workers read Q4_K, Q5_K and Q6_K expert blocks directly from the mapped weights. Unit tests compare integer dot products to scalar calculations. Activation quantization, reduction order and FP16 KV storage can change output relative to other runtimes.
- A CUDA graph runs between CPU expert calls. The intermediate prompt tokens skip the vocabulary projection. Ingestion still advances one position per forward pass, which makes long prompts slow.
- The implementation uses a plain non-thinking chat envelope and byte-level BPE. It does not interpret the complete model template. Unicode segmentation can differ from other tokenizers. There is no MTP draft execution, multimodal processing, tool calling, API server, or web app in this branch.

Architecture references include [Qwen 3.5 MoE](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py) and the [GGUF conversion conventions for tiled value heads](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py).
