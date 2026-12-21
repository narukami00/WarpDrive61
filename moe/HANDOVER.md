# WarpDrive61 • Qwen4 handover

Last checked 21 December 2026 on the local Windows workstation. Start here, then read [the Qwen4 experiment log](research/qwen4/PORT.md) and [the server guide](SERVER.md). The local `moe` branch contains work ahead of GitHub. Use this checkout as the source of truth.

## Resume prompt for the next coding agent

> Continue WarpDrive61 on the local moe branch. Read this handover and check the current Git diff first. Optimize exact Qwen4 generation and prompt processing on the P4000, keeping Pi Work responsive after interruption. Start by measuring CPU expert time versus GPU and synchronization time on the same loaded model. Run one controlled experiment at a time. Retain a correct baseline, compare greedy IDs and state, measure both prompt and decode, and report negative results. Preserve the user's changes, models and project files. Update this handover with measurements, commands, next steps and server status before leaving.

## Current state and boundaries

- Repo root is `F:\__Projects\_Research\Warp Drive 61`. Work from its `moe` subdirectory in PowerShell 7. A new agent may start in the LM Studio models directory. Open the F drive repo as the working folder or use the normal approval flow if the sandbox requires permission for edits there. Keep that directory for weights only.
- The target is a native Rust and CUDA engine built for Quadro P4000 (Pascal SM 6.1, 8 GiB), Core i7-7820HQ (4 cores, 8 logical CPUs, AVX2), 32 GiB RAM. The stretch goal is 50 generated tokens/s in ordinary generation, with faster prefill, useful 8K–100K context and no quality loss. Count speculative results separately. llama.cpp is a comparison point.
- Qwen4 is the active model. Gemma's dense engine is under `../pascal`. Cyber-Tiel uses the other MoE path and shares CPU experts and worker code. Keep their launchers and defaults working. The existing Chat and Pi Work UI is usable. Prioritize inference and reliability over redesign.
- Runtime baseline is `c92fc9f`. Earlier milestones are `0746b10` (Work recovery), `d466792` (server), `d4b6605` (sparse attention) and `c138890` (prefill and fused decode). No merge or push in this handover.
- Pre-existing edits at handoff are `moe/test_work_ui.py`, `moe/ui/work.css`, `moe/ui/work.html`, `moe/ui/work.js` and `pascal/src/main.rs`. Inspect again. Leave those edits intact. Stage only intended files or hunks. Avoid reset, clean, broad staging, forced checkout or restoring whole files over local work.
- Both pinned Huihui Qwen4-35B-A3B abliterated UD-Q4_K_S GGUF shards are on C, verified against [huihui.json](research/qwen4/huihui.json). Shard 1 is the body and shard 2 is the lookup table. The F body was removed after verification. The launcher retains a fallback path. No download or movement needed. About 16 GiB remained free on C and 67 GiB on F. Keep builds and logs in `moe/target` on F. Never change mapped weights or commit models, logs, credentials, user conversations or project data.
- The unrelated research project transfer is complete. Leave its protected cache remnants alone. Use temporary projects for Work tests. Avoid changes to Cherry or other real sessions.
- **Server stopped** through its idle shutdown endpoint. Port 8787 was released and the benchmark worker exited. No browser tab or GPU session is needed to read or run the CPU tests. Recheck GPU availability before heavy work and give the user a heads-up. Do not terminate other GPU jobs. Run one model process at a time.

## First five minutes

```powershell
Set-Location -LiteralPath 'F:\__Projects\_Research\Warp Drive 61\moe'
git status --short --branch
git log -5 --oneline
git diff --stat
git diff --cached --stat
Get-PSDrive C,F
nvidia-smi
Get-Process -Name warp-qwen4,warp-moe -ErrorAction SilentlyContinue
python -B research/qwen4/status.py
$dir = Join-Path $env:USERPROFILE '.lmstudio\models\huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF'
$env:WARP_TEST_Q4_HEADER = Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
$env:WARP_TEST_Q4_TABLE = Join-Path $dir 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
Get-Item -LiteralPath $env:WARP_TEST_Q4_HEADER,$env:WARP_TEST_Q4_TABLE | Select-Object Name,Length
```

Expect 22,655,508,576 and 11,520,258,240 bytes respectively. Status checks paths and sizes. Use `Get-FileHash -Algorithm SHA256` if integrity is in doubt. Check inherited `WARP_Q4_*` overrides before comparing defaults. Leave API credentials private.

### Build and test

From `moe`, the batch build compiles CUDA via NVRTC and uses the GNU Rust target with native CPU flags. It copies the result to `target/release/warp-qwen4.exe`. Cargo alone leaves the candidate in `target/qwen4-build/release/warp-moe.exe`. Launchers reuse existing binaries, so rebuild after edits. Stop your worker before replacing its executable. Avoid overwriting a known-good build if the candidate fails.

```powershell
.\build.bat qwen4
if ($LASTEXITCODE) { throw 'Build failed' }
$testArgs = @('+stable-x86_64-pc-windows-gnu','test','--release','--offline','--features','qwen4','--target-dir','target/qwen4-build')
cargo @testArgs -- --test-threads=1
cargo @testArgs grouped_expert_parity -- --ignored --nocapture
cargo @testArgs bench_four -- --ignored --nocapture
cargo @testArgs bench_group_width -- --ignored --nocapture
```

The existing checkout is already built. The Cargo tests above can run without starting a GPU model. The full ignored suite includes GPU tests, so select named tests deliberately. For changes to shared Rust code also test the default build with `cargo +stable-x86_64-pc-windows-gnu test --offline`. For Work changes use `python -B -m unittest test_chat test_workbench` and `node --test test_pi.mjs`. Use `python -B test_ui.py` and `python -B test_work_stream.py` for the scripted browser checks. See SERVER.md for Pi prerequisites.

## Measurements that matter

The 32,768-position HTTP worker used 32 CPU and 8 GPU expert layers, 8 CPU threads and batch 128. One warm-up pair then four alternating 901-token retrieval and 43-token Python prompts with a 64-token coding response. All measured inputs had zero cache hits. Each output hash matched across runs.

| Run | Load seconds | Retrieval prefill tok/s | Python decode tok/s |
|---|---:|---:|---:|
| Earlier HDD body | 296.42 | 63.27 | 18.13 |
| Both shards on SSD, new build | 65.33 | 63.02 | 16.48 |
| Same SSD worker, repeat | already loaded | 66.96 | 18.76 |

The startup improvement is a single observation with uncontrolled OS cache warmth. Background CPU activity varied. Steady-state improvement remains unproven. Local logs are `target/before-four.log`, `target/after-four.log`, `target/ssd-repeat.log` and `target/q4-ssd.err`. Preserve raw logs under new names before reruns.

- Work recovery on SSD reused 2,300/2,327 tokens after a rejected reply (0.72 s vs 35.64 s cold). Editing near the end reused 2,075/2,308 (3.75 s vs 34.98 s). Both matched cold responses. A separate live test passed 2,637-token retrieval, 2,639-token follow-up reuse, budget enforcement and browser streaming. A full restart, context change or earlier prompt divergence can still require cold prefill.
- Historical 30K / 50K / 100K prefill was 58.81 / 58.49 / 57.48 tok/s and decode 14.85 / 15.68 / 15.71 tok/s. Those were branches from one growing synthetic archive with 35 CPU and 5 GPU layers, compact head and split disks. All three retrieved the phrase with zero differing replay logits. Rebaseline the current SSD build before claiming long-context gains.
- The old short coding comparison against llama.cpp Vulkan was 9.10 decode tok/s for one warmed reference completion with the same 64 greedy IDs. See PORT.md for different placement and prompt schedules. There is no current matched 100K llama.cpp comparison.
- Four-row AVX2 vector reduction reduced isolated kernel time by about 8–21%. Eight-row grouping (`WARP_Q4_WIDE=1`) saved estimated logical bytes on synthetic routes but won only two of four timings. Keep four by default. Both modes passed CPU parity with real weights at 1, 3, 4 and 8 threads.

## Last experiment • CPU decode prefetch

Reproduce from the first PowerShell session above with `cargo @testArgs bench_qwen4_prefetch -- --ignored --nocapture`. This new test is inside `#[cfg(test)]` in [expert.rs](src/expert.rs). It changes no production defaults. It uses real GGUF weights, eight CPU threads, four deterministic synthetic routing patterns through 32 CPU layers, a warm-up, then 12 rounds with all six orderings twice. Each timed observation covers four simulated steps. Each layer output must be finite and bit-identical to the no-hint reference. The GPU stays idle.

| Median ms per simulated step, lower is better | Run A | Run B | Run C |
|---|---:|---:|---:|
| No hint | 29.784 | 31.283 | 27.044 |
| T0, current 4 KiB lookahead | 24.842 | 27.108 | 23.619 |
| T1, same distance | 25.345 | 29.501 | 24.281 |

Local logs are `target/q4-cpu-prefetch-{a,b,c}.log`. Keep T0. It took about 13–17% less time than disabling hints. This is an **existing benefit**, not a new inference speedup. These runs isolate CPU expert pool work. They exclude real routing decisions, lookup, attention, shared GPU work, PCIe waits and vocabulary projection. Both standard Rust suites passed 16 tests each. The Qwen4 suite has 13 opt-in tests including this one.

At this placement the eight selected experts per layer account for 460 MiB of logical compressed weight reads per step. A target of 50 tok/s implies 20 ms for the entire step and 22.46 GiB/s of logical routed reads at unchanged placement. Actual DRAM traffic depends on caches. The isolated CPU medians exceed 20 ms, so simply hiding everything else behind the same CPU work would fall short on this workload. Validate against actual routes before extrapolating.

## What to do next, in order

1. **Get a live breakdown first.** Add opt-in aggregated timing around `Runner::advance`, `step` and `predict` in [decode.rs](src/qwen4/decode.rs). Separate table gather and embedding, each `g.run` wait, `g.replay` launches, `pool.eval` and the head. Use CPU timestamps and sampled CUDA events where available. Avoid synchronizing every launch. GPU work may overlap CPU work, so do not sum overlapping intervals. Report the timing overhead with profiling off versus on. Qwen4 currently rejects the generic `--profile` and `--compare-prefetch` options. Keep worker stdout reserved for its protocol. Put opt-in counters on stderr.
2. **Measure real routes.** Use a public or generated workload with prose, Python and multi-turn tool results. Aggregate top-eight expert reuse per layer, inter-token overlap, bytes by tensor kind and plausible cache hit rates at explicit VRAM budgets. Retain private traces under ignored `target` only. Compare CPU worker imbalance, wake-up time and allocations in `Pool::eval` and `work_inner`. Trial reusable scratch buffers or another prefetch distance only after profiling. Preserve ordered reductions and avoid busy loops when idle.
3. **Test placement and overlap against that breakdown.** Inspect `build` and `resident` in decode.rs. Automatic placement loads whole expert layers at the end of the network. Shared GPU work already overlaps CPU experts. Estimate the net cost of giving up one resident layer before adding a hot-expert cache. Prototype only if avoided CPU time can beat extra transfers, lost layer residency and synchronization. Compare full-expert versus gate/up-only caching. Consult [Cyber hot-cache code](src/hot.rs) for ideas. Qwen4 has different graphs and no enabled Work cache toggle. Respect actual free VRAM and keep a fallback on allocation pressure.
4. **Protect prefill.** Profile [prefill.rs](src/qwen4/decode/prefill.rs), the grouped CPU queue in expert.rs and the CUDA kernels in `qwen4.cu`. Measure the group-size histogram, worker tail time and transfer stalls at batch 64/128/256. Keep 128 as the control. Compare grouped CPU work with a bounded, double-buffered GPU transfer experiment only if measured idle GPU time allows. Eight-wide can be enabled for a single fresh worker with `$env:WARP_Q4_WIDE='1'`. Restore the original environment afterward. Do not change the default on estimated bytes alone.
5. **Then long context and recovery.** Check attention and head time separately at 30K/50K/100K. Preserve all FP16 KV, native sparse selection and ties, chronology, partial groups and the ten attention layers. Never truncate context, reduce top-k, requantize, skip experts, or relax reference checks to inflate the number. Recheck prompt-only, ordinary decode, and actual Pi turns after edits, Stop, refresh and malformed tool output. Four in-memory anchors share a KV timeline and cost about 253 MiB. [worker.rs](src/worker.rs) matches exact prefixes and invalidates later checkpoints before overwriting KV. Recurrent, convolution, lookup and sparse tail state must rewind together. No guarantee of reuse after a worker restart.
6. **Speculation is a separate experiment.** The estimates in [PORT.md](research/qwen4/PORT.md#speculation-experiment) came from Cyber routes. Measure Qwen4 first. Try greedy single-proposal prompt copying on edits, then assess whether this checkpoint has usable MTP tensors. Verify the target token and roll back all affected state on rejection. Include draft and rollback costs, acceptance, EOS and context boundaries. Keep a plain greedy path and report ordinary and speculative speed separately.

## Reproduce the important checks

When the GPU is free, choose either the CLI or the server. The following CLI commands each load a model. Start with the relevant short check. The long probe historically took about half an hour. Avoid simultaneous builds and inference during timings.

```powershell
python -B research/qwen4/smoke.py --tokens 64
python -B research/qwen4/bench.py --batch 128 --paired-code --repeat 6
python -B research/qwen4/bench.py --batch 1,128,256 --repeat 1
..\start-pascal-qwen4.bat --ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97
```

The paired code script compares fused versus unfused decode within a single process. For a new optimization, add its own reversible A/B path and alternate order from identical state. The batch sweep checks sequential versus batched state. The long probe is one growing archive with separate branches and replay of all 248,320 logits. Capture the actual GPU-layer count. The new default head is lane-major Q6_K. The historical compact control uses `WARP_Q4_COMPACT_HEAD=1`. For this flag and `WARP_Q4_UNFUSED`, presence alone enables the override, even if set to zero. Use a clean process for defaults.

### Browser and Pi Work

From `moe`, run `..\start-pascal-qwen4-server.bat` for the regular browser launcher. For background testing use the following in a free session, then open a new tab at [localhost](http://127.0.0.1:8787/) when ready. Do not start both. Existing browser tabs may need a refresh once after restarting. Context and placement persist under `target/workbench/engine-qwen4.json`. Avoid changing the user's saved configuration for benchmarking.

```powershell
$base = 'http://127.0.0.1:8787'
$headers = @{'X-Warp-Control'='shutdown'}
if ($env:WARP_API_KEY) { $headers.Authorization = "Bearer $env:WARP_API_KEY" }
if ([Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port -contains 8787) { throw 'Inspect existing listener first' }
$launcher = (Resolve-Path ..\start-pascal-qwen4-server.bat).Path
$job = Start-Process -FilePath $launcher -ArgumentList '--no-browser' -WindowStyle Hidden -PassThru
# After startup, repeat this health check until ready.
Invoke-RestMethod "$base/health" -Headers $headers
```

Use the following only on your own idle test worker. Each replaces its cached prefix. The model ID is `qwen4` on the loopback `/v1` API. Server logic is in `server.py`, `runtime.py`, `chat.py` and `workbench.py`. Keep the local authentication and Work review boundaries intact.

```powershell
python -B research/qwen4/live_bench.py
python -B research/qwen4/recovery_smoke.py --rows 160
python -B research/qwen4/server_smoke.py --browser
```

For your own server, stop gracefully after testing unless asked to leave it running. Check the process identity and wait for any active request to finish. If busy, preserve the session.

```powershell
$health = Invoke-RestMethod "$base/health" -Headers $headers
if ($health.model -eq 'qwen4' -and $health.status -eq 'ready' -and !$health.working -and !$health.changing -and !$job.HasExited) {
    Invoke-RestMethod "$base/shutdown" -Method Post -Headers $headers
}
```

## Research and acceptance criteria

- Start with the local implementation, pinned model metadata, existing fixtures and earlier negative results. For external research check upstream source at a named revision and primary NVIDIA documentation for SM 6.1 support. Check Pascal compatibility before adopting newer GPU techniques. Document URLs, assumptions and differences from this model. Never upload private traces or user files.
- Fix one variable per test. Record revision, prompt and output lengths, context allocation, cached tokens, actual placement, threads, batch, load and warm-up, memory usage, background contention and wall time. Use matched A/B pairs and repeat noisy results. Compare prompt, decode and time to first token separately. Never treat a cache hit as raw prefill speed.
- A candidate must preserve greedy IDs and appropriate state and logits, pass interruption and tool tests where affected, and show repeatable gains without meaningful regressions. If results are mixed, keep the existing default and record the finding. A single fixture does not establish general quality.
- End with the exact diff, local commit, reproducible measurements, unresolved issues and server status. Keep new changes on `moe`. Ask before publishing or merging. Update this file so the next agent can resume directly.
