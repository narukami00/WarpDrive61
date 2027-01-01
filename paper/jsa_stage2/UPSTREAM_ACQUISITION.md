# Reconstructing the Windows experiment environment

Offline verification uses no third-party weights or binaries. These instructions are for new measurements on a separate working copy. Preserve the archived runs and choose new identifiers for any new launches.

## Model

The [upstream revision](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/cd4a6a66a2fa23be677e1fca1a415361aa894ecb/unsloth/UD-Q4_K_S) was matched after collection using both LFS SHA-256 values. This identifies matching contents, without proving the download date. Observe upstream terms. With an installed Hugging Face CLI run

    hf download huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF --revision cd4a6a66a2fa23be677e1fca1a415361aa894ecb --include "unsloth/UD-Q4_K_S/*.gguf" --local-dir weights

| Name | Bytes | SHA-256 |
|---|---:|---|
| Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf | 22655508576 | af3334b3b615437746a18b8cc14e860521ce6c28173a68a0d5edc81947e1df4a |
| Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf | 11520258240 | 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 |

Set WARP_QWEN_SHARD1 and WARP_QWEN_SHARD2 to the two absolute paths.

## Baseline

Use [llama.cpp b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171), revision 88405c1af. Obtain the Windows CUDA 12.4 x64 assets from the release, including the runtime dependencies.

    $url = "https://github.com/ggml-org/llama.cpp/releases/download/b13171"
    Invoke-WebRequest "$url/llama-b13171-bin-win-cuda-12.4-x64.zip" -OutFile llama-win.zip
    Invoke-WebRequest "$url/cudart-llama-bin-win-cuda-12.4-x64.zip" -OutFile cuda-win.zip

Extract into a fresh runtime directory with DLLs beside llama-server.exe, then point WARP_LLAMA_CUDA_BIN at that directory. Check extracted file identities against the original campaign's loaded_modules_sha256_json in runs/jsa_s2_v1/manifest.jsonl. Do not proceed with a mismatched build. Candidate asset names have been verified, but downloaded archives have not been independently executed in preparing this package.

## Engine

On Windows with Python and Rust stable-x86_64-pc-windows-gnu installed, run from the root

    rustup toolchain install stable-x86_64-pc-windows-gnu
    .\moe\build.bat qwen4

The batch file installs NVRTC 12.6.85 if absent, compiles the device code using sm_61 with fast math, and builds the offline Rust target using Cargo. It places the executable at moe/target/release/warp-qwen4.exe. Run the CLI help for paper/jsa_stage2/run_stage2.py before any new experiment. Its Windows telemetry and runner are source for study reproduction, separate from portable verification. These are current source snapshots, including changes outside the registered adapter. Binary-identical rebuilding is not claimed. Check all recorded module hashes and collection settings and record any differences.

