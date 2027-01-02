# WarpBench61

These are development measurements on the Quadro P4000. For the frozen JSA study use [v1.1-jsa](https://github.com/narukami00/WarpDrive61/tree/v1.1-jsa). The following runs are separate from that study.

## Large Pi returns

[Two-project exchange](EXCHANGE.md) measures GPU and host memory reuse, ordinary decode, actual Pi edits, and recovery after an interrupted switch.

[Predictive project prefetch](PREFETCH.md) measures immediate sends, typing delays, worker restarts and cancelled predictions with an 8 GiB cache.

[50K and 100K results, timings and replication steps](LARGE_PROJECTS.md) cover independent projects, matched old/new workers and real Pi Build restarts. The 16K and pressure measurements below predate the large-project optimization.

## Reproduce

Run from `moe` on Windows with Python 3.10+ and the project's usual Python dependencies. The archived comparison and tests need no GPU.

```powershell
python -B warpbench61/test_bench.py
python -B warpbench61/compare.py warpbench61/samples/reference warpbench61/samples/candidate
```

For live measurements use a free GPU, the two UD-Q4_K_S shards and a Qwen4 release worker. Set `WARP_TEST_Q4_HEADER` and `WARP_TEST_Q4_TABLE` to the two GGUF paths if outside the default LM Studio directory. Run one command at a time, with a fresh output directory for each run. For an A/B test, save the two workers separately and use the same benchmark checkout and model files for both.

```powershell
.\build.bat qwen4
python -B warpbench61/bench.py --exe target/reference/warp-qwen4.exe --out target/warpbench61/base
python -B warpbench61/bench.py --out target/warpbench61/new
python -B warpbench61/compare.py target/warpbench61/base target/warpbench61/new
python -B warpbench61/close.py
python -B warpbench61/pi_session.py --out target/warpbench61/full
python -B warpbench61/pi_session.py --out target/warpbench61/lazy --lazy-restart
```

The first live comparison command assumes you saved the old Qwen worker under `target/reference/` **before** rebuilding. The other commands default to `target/release/warp-qwen4.exe`. Each live benchmark accepts `--exe`. Pi requires the installed Pi CLI and Node. Use normal Python with assertions enabled. All runs use temporary SSD stores. Pi starts its own loopback server and uses separate synthetic projects. Local output folders contain diagnostics, Pi transcripts, IDs and drafts. Keep them private. The samples here contain metrics, tool names and hashes from the synthetic workloads. The original carousel script had a CRLF on its final line only. Git normalized that line to LF. Compare archived runs with each other, or generate both sides with the same current checkout.

## Three projects under pressure

One matched run per worker, reference first. The reference uses the Rust source at `4344760`. The candidate isolates the eviction change before the idle-close change in `d5981c7`. Manifests identify the binaries by SHA-256 and the model by shard name and byte count. We used eight threads, zero full GPU expert layers, automatic hot cache, batch 512 and context 32,768. The **332 MiB** SSD budget deliberately forces contention with short inputs.

Start A at 1,492 tokens, repeat A, extend A to 2,239, then introduce B and C at 1,492 each. Rotate A/B/C twice, restart the worker and return to each project once. Only the last nine requests enter the return statistics. A hit means a nonzero reused prefix. Replay counts input tokens minus reused tokens. Time to first token (TTFT) starts before the worker count request and ends at the first raw token. Worker load, later generation and post-response checkpoint drain are separate.

| Return metric | Reference | Eviction change |
|---|---:|---:|
| Live switches with reuse | 5/6 | 6/6 |
| Live switch replay, tokens | 2,279 | 48 |
| Median live TTFT, s | 0.196 | 0.180 |
| Worst live TTFT, s | 7.190 | 0.215 |
| Restart returns with reuse | 3/3 | 3/3 |
| Restart replay, tokens | 24 | 24 |
| Median restart TTFT after ready, s | 0.869 | 1.034 |
| All returns, replayed tokens | 2,303 | 72 |
| All returns, summed TTFT, s | 10.771 | 4.269 |
| Initial / restart readiness, s | 61.73 / 66.71 | 70.24 / 67.32 |

All 14 requests matched on input hashes, token counts, expected answer and output token-piece byte sequences. The worker protocol exposes pieces, so this test cannot certify raw token ID parity. The largest gain came from **one avoided eviction**. When C arrived, releasing A's previous 66,206,900-byte recurrent snapshot kept its newest prefix. A then needed eight tokens of replay. Restart TTFT increased slightly. A single pair with uncontrolled OS file-cache warmth cannot establish a general latency gain.

## Real Pi Build and idle shutdown

Pi 1.8.0, 16K target, 32,768 context, 4,096 MiB store, text only, 64 thinking tokens, 640 output ceiling. Pi writes a config, extracts a tuple from an attached registry, writes a build file in project B, renames the function in A, reopens A after a worker restart, edits B and returns to A. The harness parses the files without executing them. It checks the tuple, renames, assignments, tool outcomes and final restoration. The first request of each turn determines reuse and time to first visible text or tool call. Pi may buffer an entire tool call. This timing differs from raw worker TTFT.

Both seven-turn runs passed. The first return to A reused 16,252 of 16,369 tokens in both runs. [Per-turn metrics](samples/pi.json) include timings for the first request and elapsed time for the entire turn.

| Restart setting | Worker load | Reopened A, reused / prompt | First visible after request | Final A return, reused / prompt | First visible on return |
|---|---:|---:|---:|---:|---:|
| Skip CPU warmup | 7.80 s | 16,533 / 16,649 | 13.731 s | 16,812 / 16,931 | 4.123 s |
| Full warmup | 64.73 s | 16,542 / 16,658 | 4.978 s | 16,832 / 16,951 | 2.334 s |

Both reopens processed just 116 fresh tokens. Skipping warmup reduced load time but pushed work into the first turn. The worker reported 0.902 and 0.946 seconds in its SSD hit path, respectively. These are two independent Pi sessions with slightly different outputs and uncontrolled OS caching. Treat the timing comparison as exploratory. The default warmup policy is unchanged.

The separate `close.py` trial generated a 121-token answer from a 1,343-token prompt. On idle shutdown the published position advanced from 1,335 to 1,464. A new worker reused all 1,464 tokens on the follow-up and answered 130. Retrying the original request reused the previous 1,335-token cut and reproduced the answer. The first graceful stop took 1.55 s.

## Operating limits

- The default stays at 4,096 MiB and 12 slots. A single slot can have two checkpoints sharing KV rows. Each extra recurrent checkpoint costs about 63 MiB. Standard Qwen4 sparse KV takes about 21,760 bytes per token plus framing. Three independent 100K histories exceed the default budget.
- Under byte pressure the worker can reclaim older checkpoints in least-recently-used order when doing so keeps a whole project. Retrying an older edit may therefore require more replay. Active updates are protected. Pins have priority but are best effort when all candidates are pinned. A full slot table still needs a slot eviction. The recorded sizes exclude temporary write overhead.
- To change the live limit in **Engine → SSD prefix cache slots**, select 4, 6, 8, 12 or 16 GiB. This is a cap, with no upfront allocation. A saved selection applies on the next checkpoint and persists across server restarts. An explicit environment override takes priority. For example, set `$env:WARP_Q4_CACHE_MIB = "8192"` in the launching PowerShell if SSD space permits. The worker requires at least 2 GiB free beyond a proposed write. Model path, metadata, vision projection and sparse configuration affect cache compatibility.
- Idle shutdown allows five seconds for a normal close. Sealing requires at least 512 tokens total, 64 beyond the last saved position, enough space for a retry checkpoint, and a matching decoder cursor. Set `WARP_Q4_SEAL=0` to disable reply sealing on departure and shutdown. Forced termination can leave only the earlier prefix.
- For larger Pi trials use e.g. `--depth 50000 --ctx 65536` or `--depth 100000 --ctx 114688`. Keep the cache budget fixed for a comparison and report startup separately. Next test repeated, counterbalanced starts with multiple large independent projects and edits near the beginning of a file.
