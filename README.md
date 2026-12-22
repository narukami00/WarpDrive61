# WarpDrive61

Local inference, chat and coding on an **8 GiB NVIDIA Quadro P4000**. This `moe` branch runs Qwen4-35B-A3B and Cyber-Tiel-Coder 35B A3B on a Windows laptop with an i7-7820HQ and 32 GiB of RAM. Rust reads GGUF weights directly, AVX2 workers evaluate CPU experts and custom CUDA kernels handle the GPU work. The runtime is independent of llama.cpp.

[Quick start](#quick-start) · [Work with Pi](#work-with-pi) · [Measurements](#inference-pipeline) · [API and terminal](moe/SERVER.md) · [Gemma](#gemma-4-e4b)

![WarpDrive61 local chat with the reasoning toggle and context meter](moe/docs/screenshots/chat.png)

**Qwen4** · Run [start-pascal-qwen4-server.bat](start-pascal-qwen4-server.bat) for Chat, Work and the local API with [Huihui Qwen4-35B-A3B UD-Q4_K_S](moe/research/qwen4/PORT.md#browser-and-api). Open [127.0.0.1:8787](http://127.0.0.1:8787/) if the browser is already running. The server starts at 32,768 positions on first use and remembers its engine settings.

The Qwen4 worker uses native sparse attention and fills its GPU expert cache during long prompts. On this P4000, an actual 30,000-token archive processed at 87.45 prompt tokens/s. The first 96 decode steps ran at 21.73 tokens/s. The [measurement notes and reproduction commands](moe/research/qwen4/PERF_QUEUE.md) separate first replies, warmed generations and speculative file edits. See the [long-context probes](moe/research/qwen4/PORT.md#long-context-probes) before choosing a larger window.

## Quick start

1. Set up Python 3.11+, the stable GNU Rust toolchain, w64devkit and an NVIDIA driver for Pascal compute capability 6.1. See the [build guide](moe/README.md) for the exact model layout and toolchain. The first build installs NVRTC locally.
2. Supply the supported `Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf`. The model is not included. From the repository root, run the following with your file path.

```powershell
.\moe\build.bat
.\start-pascal-server.bat --model "D:\models\Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf"
```

3. Open [localhost](http://127.0.0.1:8787/) and wait for the ready indicator. **Engine** changes context, CPU threads, GPU layers and batch size. Loading a new configuration restarts the model worker while the browser stays open. With the default model location, double-click `start-pascal-server.bat` for later launches.

For an API client, use `http://127.0.0.1:8787/v1` and model ID `cyber-tiel`. For terminal coding, run `start-pascal-code.bat`. The [server guide](moe/SERVER.md) covers Pi setup, alternative harnesses, streaming, tool calls, access controls and supported API routes.

## Work with Pi

Open a trusted folder or start an empty project. **Plan** can inspect files. **Switch to Build** puts the request in the composer for review. **Build** edits a working copy. Inspect the changes, then apply or discard them. The project menu holds session actions and the full path. Tap the small ring at the top right for the current phase, tokens and cache reuse.

![Work mode with a sample Plan conversation and a two-file change review](moe/docs/screenshots/work.png)

Work needs Node and Pi. To check a trusted web project, install Playwright and Chrome and enter its HTML entry point under **Controls**. For a manual preview, choose **••• → Open draft in Chrome** or select an HTML file in **Files**. Closing the preview ends the temporary browser session. Pi has no general shell access in Work. See [permissions, review and recovery](moe/SERVER.md#work-with-pi-in-the-browser) and [Pi field trials](moe/pilot/README.md).

## Chat and canvas

Attach text, adjust reasoning and reply budgets, or compact a long conversation. Choose **Preview** on a code block to inspect its output alongside the source. HTML scripts start disabled. SVG can be exported as PNG.

| SVG landscape | HTML dashboard |
|---|---|
| [![Landscape preview with editable SVG source](moe/docs/screenshots/svg.png)](moe/docs/screenshots/svg.png) | [![Lunar station dashboard in the HTML canvas](moe/docs/screenshots/html.png)](moe/docs/screenshots/html.png) |

The Work screenshot uses a sample project and scripted conversation. Both canvas examples came from the local model with continuation enabled after the initial response limit.

## Inference pipeline

The runner targets this particular Qwen 3.5 MoE file. Each layer routes to eight of 256 experts and evaluates a shared expert. At startup, the worker places as many expert layers as its VRAM budget allows. For short inputs, CPU workers group tokens by expert. Large batches overlap weight uploads with CUDA computation. During generation, the GPU runs shared work while the CPU evaluates the selected offloaded experts.

| Context | Prompt tokens/s | Greedy decode tokens/s |
|---:|---:|---:|
| 30,000 | 406.44 | 18.80 |
| 50,000 | 323.88 | 17.94 |
| 100,006 | 214.09 | 15.07 |

The 102,400-position inventory test used four GPU expert layers, eight threads and a 5,120-token batch limit. Prompt rates are cumulative. Decode rates combine two 96-step branches at each checkpoint with the default CPU prefetch setting. At 100K, overlapped transfers saved 36 seconds and the model recalled the first-line keyword. All paired prompt states matched bit for bit. See the [benchmark method and limitations](moe/README.md#expert-transfers-and-long-context-results), [raw results](moe/results/) and [optional expert cache](moe/README.md#cpu-expert-cache).

## Repository map

| Path | Purpose |
|---|---|
| [moe/src](moe/src/) | Rust loader, tokenizer, CPU experts, CUDA driver and worker protocol |
| [moe/moe.cu](moe/moe.cu) and [moe/prefill.cu](moe/prefill.cu) | Pascal decode and batched prompt kernels |
| [moe/server.py](moe/server.py) and [moe/runtime.py](moe/runtime.py) | Local HTTP API and worker lifecycle |
| [moe/ui](moe/ui/) | Chat, canvas, Work and engine controls |
| [moe/workbench.py](moe/workbench.py) and [moe/projects.py](moe/projects.py) | Pi sessions, working copies, verification and apply |
| [moe/docs/screenshots](moe/docs/screenshots/) | Browser screenshots with demo data |
| [pascal](pascal/) | Dense Gemma implementation and experiments |

Local builds, working copies and test output stay under ignored `target` directories. Back up playground projects before cleaning build outputs.

### Next directions

The next engine work is reducing CPU expert memory traffic and attention time at long context. For additional models, separate model-specific loading, routing and kernels from the shared worker and browser API. In the UI, keep the transcript central and put optional previews, diagnostics and future permissioned run controls in the side panel.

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
