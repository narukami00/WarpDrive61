# WarpDrive61

A Rust and CUDA inference engine for the NVIDIA Quadro P4000. The target is a Windows laptop with 8 GiB of Pascal VRAM, four CPU cores and 32 GiB of RAM. The runner reads GGUF directly and uses the CUDA driver API. It has no runtime dependency on llama.cpp.

## Chat and coding

Double-click `start-pascal-server.bat` for [Chat and Work](http://127.0.0.1:8787/). Choose **Work → Open folder** to use Pi on a review copy of a trusted project. Start with **Plan**, switch to **Build**, then inspect the diff and apply or discard it. **Engine** changes context size, CPU threads, GPU layers and batch size without closing the browser. See the [browser guide](moe/SERVER.md#work-with-pi-in-the-browser) for checks, undo and file limits.

Web chat streams local reasoning with a context-aware budget, offers reversible conversation summaries and includes a canvas for previewing and exporting files. For direct terminal edits, use `start-pascal-code.bat` with Pi or choose `--opencode`, `--omp` or `--codex`. See [setup, API examples and benchmark results](moe/SERVER.md).

For longer Pi projects, use `--session NAME` to resume work, `--plan` for read-only review and `--allow-edit FILE` for each file Pi may change. You can watch prompt reuse and decode speed by clicking the model status in web chat. The [Pi field trials](moe/pilot/README.md) cover an arcade game, an SVG poster, a two-file repair and a decision across 740 records.

## Cyber-Tiel-Coder 35B A3B

This branch contains the [hybrid CPU and CUDA runner](moe/README.md) for the specific Qwen 3.5 MoE UD-Q4_K_XL file. The [dense baseline](https://github.com/narukami00/WarpDrive61/tree/gemma-p4000) remains available separately.

```powershell
.\moe\build.bat
.\start-pascal-coder.bat --model "D:\models\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf"
```

The default 8,192-token chat uses greedy decoding. Expert placement adapts to available device memory when the process starts. For long prompts, try `--ctx 102400 --batch 5120 --file prompt.txt`. The engine uses grouped CPU experts for short inputs and streams expert weights through CUDA for large batches.

| 100,006-token inventory | Prompt tokens/s | Greedy tokens/s |
|---|---:|---:|
| WarpDrive61 with AVX2 and overlapped execution | 206.46 | 14.84 |
| llama.cpp build 13171 | 101.43 | 11.55 |

Both retrieved the first-line keyword. The new default runs the shared GPU expert alongside the CPU workers. A paired test at 100K improved decode from 14.39 to 14.70 tokens/s with identical predicted IDs. See [the 30K–100K measurements, configurations and limitations](moe/README.md#performance) for the interval rates and how to reproduce the comparison.

An optional [CPU expert cache](moe/README.md#cpu-expert-cache) reuses idle GPU memory during generation. It cut estimated CPU weight reads by roughly 6–18% including uploads across the four long-context probes. The speed benefit varied by prompt, so caching is off by default.

## Gemma 4 E4B

The `main` branch preserves the dense-model runner and its experiments. It currently implements one Gemma 4 E4B IT Q4_K_M layout. Other GGUF architectures need their own forward pass.

| Workload | Prompt tokens/s | Greedy tokens/s |
|---|---:|---:|
| Short, median of three | 607.95 | 40.83 |
| 50,004-token inventory | 387.54 | 28.50 |
| 99,984-token inventory, previous build | 256.25 | 20.64 |

See the [Gemma guide](pascal/README.md) for measurement methods, the llama.cpp comparisons, limitations and [recorded results](pascal/results/). All three measurements have speculation disabled.

## Run Gemma on Windows

Use a Pascal GPU with compute capability 6.1, an NVIDIA driver, Python 3, the GNU Rust toolchain and w64devkit. The build installs NVRTC 12.6 into a local ignored directory on first use. Supply your own trusted model. Weights and build products are excluded from this repository.

```powershell
.\pascal\build.bat
.\start-pascal-gemma.bat --model "D:\models\gemma-Q4_K_M.gguf"
.\start-pascal-long.bat --model "D:\models\gemma-Q4_K_M.gguf"
```

Use `/file PATH` for a UTF-8 document, `/context` to check space, `/reset` for a fresh session or `/quit` to exit. The long launcher reserves 102,400 positions for the complete conversation. `start-pascal-lookup.bat` adds optional prompt lookup for repetitive edits.

## Development

- [Engine and CUDA kernels](pascal/) with [build and test commands](pascal/README.md#build-and-test)
- Previous source snapshots in [baseline](pascal/baseline/), [v2](pascal/baseline-v2/) and [v3](pascal/baseline-v3/)
- The `gemma-p4000` tag marks the dense baseline. MoE development lives on the separate `moe` branch.

To reproduce the byte comparison against v3, compile its CUDA snapshot from the `pascal` directory with `python compile.py --baseline-v3` before running `python verify-compact.py`. The chat comparison also uses a locally built baseline executable. Historical logs and executables are local artifacts.
