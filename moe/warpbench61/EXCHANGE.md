# Alternating two long Pi sessions on a Quadro P4000

## What changes

The worker can keep a second project's exact key/value (KV) rows available between turns. It allocates one pageable buffer for the rows that both projects need at the same device addresses. Switching projects exchanges those rows in 2 MiB blocks. Two CUDA streams overlap a download with the preceding upload. The staging allocation is 6 MiB. A failed pinned allocation falls back to serial transfers.

For example, at 54,057 and 104,042 tokens the worker reserved 56,320 rows in host RAM (1,168.75 MiB). When the shorter session was active, the remaining 47,722 rows of the longer session stayed on the GPU. The expert allocator protected that suffix. Writing across its first row invalidates the shortcut permanently for that switch, including on speculative attempts that subsequently roll back. Completed groups of four pooled sparse keys move with the KV data. The mutable recurrent state and incomplete groups still come from the checked snapshot.

- **Eligibility.** Two different current slots of at least 8,192 tokens, sparse Qwen4 with a hot expert cache, and sufficient available memory. The worker checks the slot, sealed header, model, prefix, tail, byte count and snapshot checksum. Ordinary loads check the full KV checksum. A resident hit trusts the in-process copy of previously validated or freshly generated rows. It does not re-read every byte from disk.
- **Memory.** The default ceiling is 1,536 MiB of host rows. Set `WARP_Q4_RESIDENT_MIB=0` before launch to disable the exchange or raise it to at most 4,096 MiB. This is separate from the 8 GiB SSD setting used here. The worker leaves a 1,536 MiB margin at admission and checks for at least 1,280 MiB free on subsequent requests. These are admission checks, not a reservation on behalf of other applications. If the larger project fits the budget the worker can park it in full, freeing more KV space for experts.
- **Failure behavior.** Cancelling a transfer invalidates the in-flight working copies. The append-only SSD slots remain recoverable. New disk writes already append only the missing KV rows, plus a full mutable snapshot. No changes to the saved format. `WARP_Q4_RESIDENT_VERIFY=1` compares the entire restored GPU prefix with the saved segments and checks their checksum. This diagnostic requires extra reads and deliberately stops on mismatch.
- **Limits.** Only the most recent pair benefits. The initial disk loads still take time and capturing the first outgoing copy adds a one-time cost. In an early zero-GPU-layer prototype leaving too little free memory produced a 20.95 s first 100K restore. That motivated the stricter memory checks. The tests below explicitly use two GPU expert layers. Automatic placement and vision workloads can have different headroom.

## Measurements

Qwen4-35B-A3B UD-Q4_K_S, 126,976 context, eight CPU threads, batch 512, two GPU expert layers and automatic hot experts. These replay tests use text-only histories with vision disabled. These are development results outside the frozen JSA study. All timings are seconds. Windows file-cache residency was uncontrolled. Host reads cover the whole machine and cannot be assigned to one process.

### Frozen project switches

The [short-reply comparison](samples/large/exchange/normal) ran the candidate then the reference with full CPU warmup and normal Work speculation. Each worker alternated the same two frozen Pi histories in opposite orders. The reply was `130`. Medians use the last three returns per depth per worker. The first round is retained in the archive. First token includes the worker count request and prompt processing. This is a direct native replay and excludes browser, Pi and worker startup.

| Cached tokens | Reference restore | Exchange restore | Reference first token | Exchange first token | Median host MiB read, before → after |
|---:|---:|---:|---:|---:|---:|
| 54,057 | 2.818 | 0.363 | 3.073 | 0.606 | 1,186 → 0 |
| 104,042 | 5.367 | 0.322 | 5.640 | 0.561 | 2,237 → 0 |

The candidate's first restores took about 2.8 s and 6.2 s. A median of zero host MiB means the physical read counter was below one MiB in at least two trials. Reads through the Windows file cache still occur. The existing `SSD prefix hit` line times the whole checkpoint operation, including a departure seal if needed. A preceding `Resident KV exchange` line identifies the new path.

### Real Pi Build edits

[12 turns](samples/large/exchange/pi.json) continued the two existing Pi 1.8.0 synthetic registry projects. The worker took 62.59 s to load separately. Every turn invoked the actual edit tool, alternately renaming the function and restoring its name. The benchmark checked the entire resulting file and return tuple. Each first request needed 103 new tokens. The first round initialized both slots. All ten subsequent returns exchanged resident rows, using about 1,190 MiB of host RAM.

| Project | Initial first edit | Resident first edit without hint (n=2) | Immediate hint first edit (n=3) | Full turn with hint (n=3) |
|---|---:|---:|---:|---:|
| 50K | 5.23 | 3.86 | 1.80 | 6.89 |
| 100K | 7.64 | 3.53 | 1.82 | 6.14 |

First edit runs from the first Worker.run to emission of the edit tool call. The full turn includes Pi launch, edit and final response. The benchmark invoked the Work prefetch control directly immediately before Pi launch, adding no typing delay. Browser selection adds a debounce and HTTP latency. The ordinary returns and the hinted returns used alternating rename directions and growing histories, so this is an illustration of interactive latency. Short native replay timings exclude most of this work.

### Ordinary code generation

The [greedy comparison](samples/large/exchange/greedy) disabled Work speculation and MTP, and generated 96 tokens of code per request. It ran the reference followed by the candidate on the grown Pi histories. Medians cover three repeats per depth and worker after the first rotation. Rates are emitted tokens divided by worker decode time, separate from first-token latency. Adjacent browser regression tests overlapped early reference trials. The small differences in generation speed should be treated as descriptive.

| Prefix | First token, reference → exchange | Restore, reference → exchange | Decode tok/s, reference → exchange |
|---|---:|---:|---:|
| 55,668 | 3.388 → 0.742 | 2.917 → 0.343 | 25.70 → 25.36 |
| 105,647 | 5.900 → 0.904 | 5.474 → 0.449 | 24.07 → 25.30 |

The first capture made the candidate's initial 55,668-token return take 5.49 s compared with 2.95 s on the reference. With about 1.5 GiB available after admission, the first resident returns still took 1.09 and 1.00 s. Repeated switches benefited the most.

The [earlier pipeline build](samples/large/exchange/pilot) on the shorter histories demonstrated the risk of reducing expert capacity. With an already warm Windows file cache, median 54K restore improved from 0.469 to 0.365 s but decode fell from 27.88 to 26.06 tok/s. The final build adds memory pressure and cancellation checks. This pilot used a different executable and is excluded from the final medians.

A [separate trial](samples/large/exchange/larger) with deferred weight loading and a 2,560 MiB host ceiling parked all rows using 2,252 MiB. At 55,668 tokens, the median restore took 0.596 s versus 0.466 s on the reference and decode was 26.23 versus 26.38 tok/s. At 105,647 tokens, restore took 0.503 s versus 0.938 s and decode was 24.35 versus 24.71 tok/s. It costs more memory and does not reliably win at both depths. Different startup policies and host residency prevent attributing the differences between these two experiments to buffer size alone.

### Validation and tradeoffs

The [diagnostic run](samples/large/exchange/verify) read back both restored KV prefixes and compared each segment against the on-disk data. Both passed. Each matched replay also checked the native prompt hash, prompt length, prefix length, output token count and hash of the ordered token byte strings. This covers the tested continuations, without a general logits or quality claim. Verification timings include the readback and are excluded from speed comparisons.

In a separate Chrome test the first health response was forced to report loading, followed by real worker health. The Work UI deferred the hint, cancelled a superseded selection, and completed three consecutive warm selections of the linked benchmark sessions (0.36, 0.41, 0.42 s). A different question interrupted a fourth exchange and returned 55 with zero cache reuse. The worker protected this new, unsealed chat from a hint. Actual demand restored 55,668 tokens and produced the expected reply. This test uses temporary project shells and the real saved benchmark session IDs.

### Automatic placement and memory pressure

The [memory-pressure run](samples/large/exchange/pressure) used automatic placement and three GPU expert layers on both workers. Available RAM around 2,600 MiB was below the admission threshold. All six candidate requests recovered from SSD and returned the right output, with no resident exchanges. A build overlapped part of this control, so the run is useful for checking the fallback rather than timing an improvement.

The [automatic retest](samples/large/exchange/auto) used the final worker. Both processes chose three GPU expert layers. For long-context automatic workers with less than 3,584 MiB projected free after warming CPU weights, the new startup path pre-touches the first 32,768 input embedding rows (36 MiB) and reads the rest on demand. It retains all expert weights in the warmup pass and changes no tensor values. Explicit layer counts keep the original warmup. The earlier measurements above used explicit placement and the exchange build before this startup-only adjustment. The final worker and the reference are identified by hashes in the retest manifest.

The final worker had 2,885 MiB available after the initial smaller project. All four repeats used the 1,211 MiB exchange. The first disk loads cost 2.86 and 6.20 s. Subsequent first tokens took 0.61–0.74 s. Median repeat restore fell from 2.86 to 0.42 s at 55,668 tokens and from 5.24 to 0.39 s at 105,647. Median time to first token fell from 3.12 to 0.68 s and from 5.53 to 0.67 s respectively. Two samples per depth show feasibility on this machine. Other applications, vision weights and a different project mix may cause fallback. Startup touches about 237 MiB less data, with a possible first-use page fault for a higher token ID.

### Reproduce

On Windows follow [the Pi prefetch setup](PREFETCH.md) through `reopen`. Keep that private benchmark directory, session paths and SSD cache. Save separate worker executables for `ff7ba0b` and the new build. Use PowerShell 7 in `moe` with the existing shard environment variables, Python psutil and the usual Pi and Chrome dependencies. Each output directory must be new.

```powershell
$old = 'target/reference/warp-qwen4.exe'  # ff7ba0b
$new = 'target/release/warp-qwen4.exe'
$ab = @('--cache', $env:WARP_Q4_CACHE_DIR, '--reference', $old, '--candidate', $new,
        '--mib', '8192', '--gpu-layers', '2', '--monitor')
python -B warpbench61/restore.py @ab --order BA --rounds 1 --greedy 96 --verify-resident --out "$root/verify"
if ($LASTEXITCODE) { throw 'Verification failed' }
python -B warpbench61/restore.py @ab --order BA --rounds 3 --full-warmup --out "$root/normal"
if ($LASTEXITCODE) { throw 'Restore failed' }
python -B -u research/qwen4/pi_depth.py --root $root --exe $new --ctx 126976 --batch 512 --gpu 2 --depths 50000,100000 --multi exchange *> "$root/exchange.log"
if ($LASTEXITCODE) { throw 'Pi failed' }
python -B warpbench61/pi_report.py $root --exchange
python -B warpbench61/restore.py @ab --order BA --rounds 3 --greedy 96 --resident-mib 2560 --out "$root/larger"
if ($LASTEXITCODE) { throw 'Large buffer comparison failed' }
python -B warpbench61/prefetch_ui.py --root $root --exchange
if ($LASTEXITCODE) { throw 'UI recovery failed' }
python -B warpbench61/restore.py @ab --order AB --rounds 3 --greedy 96 --full-warmup --out "$root/greedy"
python -B warpbench61/restore.py --cache $env:WARP_Q4_CACHE_DIR --reference $old --candidate $new --mib 8192 --monitor --gpu-layers -1 --order BA --rounds 2 --full-warmup --out "$root/auto"
python -B warpbench61/test_exchange.py
```

Inspect the `resident` flag on each replay. When host memory is tight, the worker can fall back to SSD. Keep all Pi transcripts, cache data and raw logs private. The archive contains only numerical results, digests and timings. The offline test checks the archived data.
