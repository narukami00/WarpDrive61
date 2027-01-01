# Large Pi project switching

These are development measurements on the P4000. The JSA snapshot is unchanged.

## Matched worker replays

We started two independent Pi 1.8.0 projects, each with a generated Python registry. Pi retrieved a tuple, wrote a Python function, then alternated projects twice to rename and restore each function. The original worker saved the two complete conversations at 50,833 and 100,826 tokens. The store used 3,715,078,124 bytes including the shared checkpoint and two prior states. We used a 4 GiB budget, 126,976 context, eight CPU threads, batch 512, automatic hot experts and zero fully GPU-resident expert layers.

Each replay run used four fresh workers. Each worker alternated the frozen prompts for four rotations. The first rotation, including deferred CPU weight loading, is stored separately as round zero and excluded from the medians. Project order reverses on odd launches. The same 22-token follow-up asks for the number 130. We check the prefix length, answer, prompt hash, count and emitted token-piece bytes on every request. All 64 requests across two experiments passed. This is a short follow-up test with real Pi prefixes. The longer edits below exercise Pi itself.

| Final BAAB run, median of six per cell | Reference 50K | Final 50K | Reference 100K | Final 100K |
|---|---:|---:|---:|---:|
| Restore diagnostic, ms | 618.5 | 417 | 1,198 | 792.5 |
| Count including pipe, ms | 26.95 | 0.72 | 47.77 | 1.44 |
| Time to first raw token, ms | 874 | 644 | 1,485 | 1,010 |

[Final run](samples/large/final) and [initial pipeline run](samples/large/pipeline) contain worker hashes, launch order, per-request timings and summaries. A denotes the original binary, B the candidate. The initial ABBA comparison used serial checksums and the new transfer and prefix lookup paths. Its restore medians were 600 → 482 ms and 1,159.5 → 911.5 ms. The final candidate also interleaves three independent CRC32C accumulators before joining them in file order. We tested old-format reads and checksum equivalence across block boundaries. Treat the two comparisons separately.

These timings include reads from the **Windows file cache**. They cannot be interpreted as physical SATA throughput. The worker's restore diagnostic starts after planning and ends after the checkpoint and KV have been read, validated and KV uploaded. Reinstating the recurrent state and evaluating the suffix occur later. TTFT runs from submitting the count through the first token. Both clocks exclude loading the worker.

## Real Pi turns

[All 14 turns](samples/large/pi.json) passed. Pi wrote two registry lookup functions and performed twelve renames while preserving their exact return values. Each return processed **103 new input tokens**, with at least 99.79% reuse. Qwen processed 50,105 new tokens in 229.28 s in project A (218.5 tok/s). Project B reused only 3,858 shared tool tokens and processed the remaining 96,251 in 380.91 s (252.7 tok/s). A low-priority build overlapped parts of seeding. These synthetic registries do not represent arbitrary codebases.

| Phase | Worker load | First / second 50K restore | First / second 100K restore | 100K visible edit | 100K full turn |
|---|---:|---:|---:|---:|---:|
| Reference, initial session | 65.54 s | 2.97 / 2.73 s | 5.06 / 5.02 s | 7.96 / 7.25 s | 11.06 / 9.91 s |
| Final, full warmup | 66.54 s | 2.58 / 2.97 s | 5.77 / 5.44 s | 7.36 / 7.19 s | 9.83 / 9.62 s |
| Final, deferred warmup | 7.98 s | 2.58 / 0.83 s | 5.40 / 1.16 s | 9.33 / 3.67 s | 13.39 / 6.87 s |

Each phase starts with A, switches to B, then repeats. Worker load is separate. Pi visible time runs from the first server request to text or a tool call. Turn time includes launching Pi, executing the edit and generating the final reply. The first deferred 50K turn took 18.34 seconds, including 13.37 seconds before visible output. The final store was 3,756,073,992 bytes.

These **sequential** Pi sessions have growing histories, different tool outputs and uncontrolled host memory residency. Their timings illustrate the tradeoff, with only two observations per depth and phase. Full preloading reads about 19 GiB of weights. Under memory pressure the final 100K restores with full warmup were slower than the initial session. A file-backed restore can still require reading over 2 GiB on a SATA SSD. Deferred loading leaves more room initially but can push weight faults into the first turn. No claim of faster physical SSD throughput follows from the warm microbenchmark.

## Reproduce on Windows

From `moe`, with a free GPU, the usual Pi dependencies and both `WARP_TEST_Q4_HEADER` and `WARP_TEST_Q4_TABLE` set to absolute shard paths, save the previous Qwen worker and the candidate separately. The reference is from `ef64df4`. Use a private temporary directory on your SSD. The benchmark leaves the store available for repeated comparisons. Treat the cache, session folders and logs as sensitive.

```powershell
$env:WARP_Q4_CACHE_DIR = Join-Path $env:TEMP ("warpbench61-" + [guid]::NewGuid())
$env:WARP_Q4_CACHE_MIB = '4096'
$env:WARP_Q4_HOT_MIB = 'auto'
$env:WARP_Q4_PI_RESUME = '1'
$root = 'target/warpbench61/large'
$ref = 'target/reference/warp-qwen4.exe'
$new = 'target/release/warp-qwen4.exe'
New-Item -ItemType Directory -Path $root -ErrorAction Stop
$opts = @('--root', $root, '--ctx', '126976', '--batch', '512', '--gpu', '0', '--depths', '50000,100000')
python -B -u research/qwen4/pi_depth.py @opts --exe $ref --multi seed *> "$root/seed.log"
if ($LASTEXITCODE) { throw 'Seed failed' }
python -B -u warpbench61/restore.py --cache $env:WARP_Q4_CACHE_DIR --reference $ref --candidate $new --out "$root/replay" --order BAAB
if ($LASTEXITCODE) { throw 'Replay failed' }
python -B -u research/qwen4/pi_depth.py @opts --exe $new --multi restart *> "$root/restart.log"
if ($LASTEXITCODE) { throw 'Restart failed' }
python -B -u research/qwen4/pi_depth.py @opts --exe $new --multi lazy --lazy *> "$root/lazy.log"
if ($LASTEXITCODE) { throw 'Deferred restart failed' }
python -B warpbench61/pi_report.py $root
python -B warpbench61/test_restore.py
```

Use PowerShell 7 for UTF-8 logs. The optional S replay mode selects the candidate with `WARP_Q4_RESTORE_PIPE=0` for serial transfers. On prefixes of at least 8,192 tokens the default pipeline alternates two pinned 2 MiB host buffers. It falls back to pageable transfers on pinned allocation failure. The cache layout, prefix hash, KV row format and checksum are unchanged.
