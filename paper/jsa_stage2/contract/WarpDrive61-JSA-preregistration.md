# WarpDrive61 · Pre-Registration Experimental & Submission Contract

**JSA S2 / 1.0 · 31 December 2026 UTC · Proposed for signature · No Stage 2 observations collected here**

| Control | Value to freeze |
|---|---|
| Target | Elsevier Journal of Systems Architecture, original regular research, subscription, $0 author budget |
| Prior disclosure | [Zenodo version DOI](https://doi.org/10.5281/zenodo.25839284) · [GitHub v1.0-paper](https://github.com/narukami00/WarpDrive61/releases/tag/v1.0-paper) · b9659e1445df0414fc849fb812c41f9d44332d15 |
| Treatment schedule | schedule.csv SHA-256 d0cfa2de38f6dad7644eb02218ac924a66b8b2329857ddfb48964546abae9f8b |
| Input inventory | inputs.json SHA-256 16bca4c17a5b059dfc572e58d7ce301d8303b0adff32986f2cdace925ec571e6 |
| Decision | Commit to the protocol before pilots. Authorize measured runs only after Gate 0. This contract binds the team upon signature. Editorial decisions remain independent. |

## 1 · Scope and decision

A defensible one-host article is possible. Make the research question narrow. **On this 8 GiB CPU–GPU system, when does returning spare KV memory to experts offset retirement work, and when does recurrent rollback make greedy speculation worthwhile?** Estimate treatment effects for this device, checkpoint and workload suite. Repeated starts characterize runtime variation on this machine. They do not sample hardware, tasks or model populations.

The [JSA guide and scope](https://www.sciencedirect.com/journal/journal-of-systems-architecture/publish/guide-for-authors) cover software-led architecture, mobile computing and parallel systems. I found no quantitative minimum for devices, models, quantizations, named competitors or significance. There is real reviewer risk. A paper selling universally superior inference on the basis of this machine alone is a poor bet. This recommendation uses publisher abstracts and available article previews, without inferring unpublished review requirements.

| Published JSA example | Implication for this submission |
|---|---|
| [NGS, June 2024](https://www.sciencedirect.com/science/article/pii/S1383762124000754) | A GPU runtime paper needs to compare a specific resource-management mechanism with a credible alternative. |
| [Shin, Kim and Hong, October 2025](https://doi.org/10.1016/j.sysarc.2025.103508) | A concrete heterogeneous platform can support a scheduling contribution. Its multiple accelerators and theoretical result make it an imperfect precedent for a P4000 alone. |
| [Nightjar, September 2026](https://doi.org/10.1016/j.sysarc.2026.103889) | Adaptive speculation is an existing idea. Our decision is per cold, single-user request with a known budget. Avoid claiming superiority over dynamic load adaptation. |
| [TideKV, December 2026](https://doi.org/10.1016/j.sysarc.2026.104036) | Matched comparisons, memory observations and fidelity checks are relevant precedents. Its multi-platform validation raises the portability bar. It studies KV construction, whereas our intervention changes expert residency. |

**Binding scope.** No second GPU, Gemma, second checkpoint, alternate quantization or external dynamic scheduler is in the primary matrix. A second Qwen checkpoint tests sensitivity to changed weights/routing, not architecture transfer. Dense Gemma lacks the routed-expert treatment. If extra time becomes available, separately preregister A on the other Qwen after checking tensor layouts, router and tokenizer, or a software VRAM-cap sweep. Prioritize these over dense Gemma. To claim that the 73% policy beats adaptive expert scheduling, add a same-runtime causal online competitor and matched tuning budget first. This contract prohibits that claim.

## 2 · Gate 0 — make the measurements possible

**Verified locally.** HEAD b8670d6 adds DOI metadata after the tag. Within paper/ and moe/src/qwen4 the tag comparison showed only paper/README.md. The broader working tree contains unrelated modifications. Build the study in a clean derivative of the tag and include the DOI metadata separately. The archived manifest references 09e4761, so mint a new one. Both current executables match the old manifest SHA-256. The local PDF MD5 matches the Zenodo record. The 10 KB llama-server launcher alone cannot identify all loaded backends. Hash every loaded DLL. Never write into the published data tree.

**Required engineering changes, before measurement.** The commands below specify an interface. The tagged program cannot yet implement the whole protocol. Do not treat a silently ignored option as support.

1. Implement a fail-closed study adapter using the offline Rust runner, with ordered UTF-8 file lists, per-request reset, preallocated event buffers, exact token arrays, readiness and completion messages, and the schema in §5. Require a startup acknowledgement of the study build, every resolved option and actual capacity. Keep the CLI prefill path. A 150 KB prompt exceeds Windows inline arguments. The existing multi-input helper in paper/bench/run_clean_v2.py:369–410 passes raw text in argv, rounds timings, reports process wall including load and loses failed-run output. Record streams even on failure. Bypass its stock stage logic for these experiments.
2. Add a controlled replay branch in moe/src/qwen4/decode/copy.rs:293–479 as specified in C. The old slow flag disables VerifyGraph and changes ingestion, and slow replay calls extend. A comparison obtained by flipping it alone cannot establish isolated recovery time. Add assertions in decode/prefill.rs and decode/mtp.rs for zero incidental warming. Split the prefill counters in decode/hot.rs:437 as well as decode counters. Validate ownership and synchronized suffix retirement in a separate audit build.
3. Export effective input IDs in Warp after Vocab::single_turn(..., Off), before any chunking, and in llama.cpp after server template/BOS processing, immediately before model evaluation. Return actual generated IDs and stop cause. Confirm support on the pinned build. If llama.cpp lacks the needed export, build an observational patch against its exact revision and hash patch, exe and libraries. Validate against the stock executable on short cases. A separate /tokenize call is a cross-check only. No text retokenization as proof.
4. Freeze fingerprints of all prompts, model shards, binary dependencies, data parser and statistics code. Build a machine-readable schema with unknown-field/version checks, ordered keys for joins, UTC and monotonic clock mapping. Dry-run all 92 rows. Reject a dropped hot object, wrong F, missing/swapped event, duplicate request, non-finite time, skipped prompt, wrong stream hash or stale output directory. Archive raw before parsing. Never drop failed pairs from the ledger.
5. Pilot only on a distinct disposable prompt and a synthetic long dummy. Demonstrate reset, forced fallback detection, capacity, first-ID semantics, EOS handling, clock alignment, one accept, one rejection, stripe shrink with occupied slots, and cold-graph classification. Verify speculative versus ordinary greedy arrays and the existing suffix replay checks outside timed runs. Use WARP_Q4_VERIFY=1 only in correctness jobs. Compare minimally instrumented and production-telemetry paths on five paired short smoke runs. Require identical outputs and ≤3% absolute median paired time change for A/B/D. Move intrusive ETW, syncs or per-kernel profiling to a separate diagnostic pass if needed. C explicitly measures synchronized intervals. Pilot results, code and deviations are archived separately, excluded from inference.
6. Run validate.py from the tagged repository root with Python 3.11+ using its absolute path in this packet. It reads the release prompts, checks the frozen inputs, schedule and fields and launches no models. freeze.py is the provenance generator, not a benchmark runner. Do not regenerate signed files in place. Before pilots, timestamp the plan, schedule, inputs and analysis specification in a versioned public or embargoed registration. Before results, append implementation hashes, pilot pass record, exact token counts, telemetry support and locked analysis code. Log later changes prospectively in a dated amendment. Never change a gate based on a disappointing result.

## 3 · Locked platform, workload and command interface

Single HP ZBook, Quadro P4000 mobile 8 GiB SM 6.1, i7-7820HQ, 32 GiB, Windows 10 WDDM. Use the same two Huihui Qwen4-35B-A3B UD-Q4_K_S shards as Stage 1, total 34,175,766,816 bytes. Hash both files, vocabulary, template and quantization metadata before the campaign. Record native, non-overridden driver, CUDA/NVRTC and Rust builds. Use eight inference CPU threads, same power profile, AC and process affinity, fixed display state, no parallel agents/servers or other GPU jobs. Set the same process priority. Keep the OS file cache intact. This is a fresh process with an empty expert cache, not a cold disk. Gate each start on 60 s of idle GPU utilization ≤5% averaged, no other compute process, and temperature within ±3°C of the recorded idle baseline after ten minutes. Where a sensor is unavailable, use a predeclared 120 s quiet interval and log the missing sensor. Wait at most 15 min before pausing a block. Keep thermal and paging outliers in the results.

**Inputs.** Resolve the six prior files relative to the release repository, the four new files relative to this packet. Validate inputs.json before launching. The new mid-depth body preserves the first 1,917 complete seed-709 records and the original query. Count framed tokens before measurement and require 40,000–60,000. Its count has not yet been measured. Do not label it 50K until measured. The old needle50k is 217,749 B and should tokenize to 72,386. Keep all LF bytes, including trailing newlines. No added reasoning, tools, prefix reuse, worker caches, sliding window or concurrent requests.

**Execution.** Each schedule row is one fresh process. Input names separated by | are successive independent requests in that process. Keep order as written, run all periods of a block contiguously. Load once per row. Clear KV, recurrent state, prompt history, draft cursor, copy state, cache owners, frequencies, clocks and counters before each measured request. Drain prior work before reset. Retain captured graphs within a row, log lazy captures and measure their cost. Never represent later requests as fresh process starts. Do not prewarm one arm. Keep file and telemetry I/O outside timed boundaries where possible.

### Warp invocation

Use an argument vector. Braced names denote manifest substitutions. **WARP_STUDY_PLAN, WARP_STUDY_LOG and WARP_STUDY_RECOVERY are proposed, required instrumentation**, not existing v1 options. Provide an ordered request list in each row plan. The first file is supplied to the stock CLI parser once. The adapter replaces its prompt list without duplicating the first request, dispatches in response to the parent and acknowledges the plan digest. Abort if acknowledgements are absent.

```text
warp-qwen4.exe --model "{shard1}" --qwen4 "{shard2}" --ctx {C} --gpu-layers 0 --threads 8 --batch 512 -n {budget} --repeat 1 --file "{first_body_path}"
```

Start with all inherited WARP_* overrides removed and explicitly supply:

```text
WARP_STUDY_PLAN={row.json}
WARP_STUDY_LOG={fresh_process_dir}/events.jsonl
WARP_Q4_HOT_MIB={schedule integer}
WARP_Q4_HOT_RESERVE_MIB={schedule integer}
WARP_Q4_GPU_PCT=73
WARP_Q4_ADAPTIVE=1
WARP_Q4_HOT_STATS=1
WARP_Q4_MEM_LOG=1
WARP_Q4_COLD_RESET=1
WARP_Q4_VERIFY_FILL=128
WARP_Q4_ELASTIC={0 only for A/off, otherwise 1}
WARP_Q4_SPEC={0 for ordinary, otherwise 1}
WARP_Q4_MTP={0 for ordinary, otherwise 4}
WARP_Q4_MTP_WARM={0 for ordinary and C, otherwise 256}
WARP_Q4_MTP_THRESH=0.78
```

Leave COPY unset. The speculative branch selects 24 rows including the current ID, minimum match 8, dynamic MTP with k≤4. Ordinary has no drafter or copy. Leave SLOW_REWIND, VERIFY, profiler, auditing, sweep, worker and REWIND_TIMES variables absent unless specified. Presence tests make a string “0” unsafe for several switches. C adds WARP_Q4_NO_VGRAPH=1, WARP_Q4_REWIND_TIMES=1 and WARP_STUDY_RECOVERY=trace or replay. Both arms must enter the identical non-graph trace-producing verification branch before deciding recovery.

| Experiment | C requested | Reserve MiB | HOT_MIB ceiling | Actual fixed F required |
|---|---:|---:|---:|---:|
| A, both | 120000 | 256 | 1702 | 939 |
| B, C, both | 80000 | 256 | 2542 | 1402 |
| D Warp Spec | 80000 | 256 | 2542 | 1402 |
| D Warp Ordinary | 80000 | 112 | 2736 | 1509 |

These are numeric ceilings, derived from 1,900,544 B per slot. The allocator takes the minimum with free minus reserve. A ceiling cannot force F when free memory is insufficient. Require the observed F, 40 CPU expert layers, explicit elastic mode and effective settings. A fixed MiB cap disables default elasticity without an explicit override. Never use the worker path, which can also override it. If the machine cannot meet F in pilot, stop and amend both paired arms to a common attainable cap before data collection. D compares the calibrated deployment configurations. B intentionally holds F equal, so its rule applies to those two configurations only.

### llama.cpp invocation for D only

Use CUDA build 13171, verify version and DLL identity, one new server and one request per schedule row. Use token IDs from the actual evaluation path. Save the effective runtime after overrides. The Stage 1 logs show Flash Attention requested but disabled and the actual slot context rounded to 80,128. Report any rounding, memory placement and fallback. A fallback out of MTP is not an MTP trial.

```text
llama-server.exe -m "{shard1}" --host 127.0.0.1 --port 8191 -np 1 -c 80000 -b 2048 -ub 512 -t 8 -fa on --load-mode none --no-warmup -ncmoe 37
llama-server.exe -m "{shard1}" --host 127.0.0.1 --port 8192 -np 1 -c 80000 -b 2048 -ub 512 -t 8 -fa on --load-mode none --no-warmup -ngl 99 --spec-type draft-mtp -ot "blk\.([3-9]|[1-4][0-9])\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU"
```

Wait for /health only. POST /completion with a JSON object containing prompt = compare_llamacpp.format_qwen4_off(body), n_predict = 97, temperature = 0.0, top_k = 1, seed = 42, cache_prompt = false, stream = false, return_tokens = true. Do not use the chat endpoint. Do not supply a custom stop or suppress EOS. Require raw IDs in the result or observational trace. The [llama.cpp server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) describes return_tokens. The local pinned build’s tested behavior takes precedence over master.

## 4 · Experiments and locked estimands

### A · Elastic allocation, primary

**10 paired blocks, 20 fresh processes, 80 requests.** Five OFF-first and five ON-first blocks randomly permuted, four inputs rotated identically within each pair. Literal ABAB confounds treatment with period. Use schedule.csv. Each receives 64 IDs maximum. The primary estimand is the mean block log ratio of internal time ON/OFF, with equal weight to mixed, source and juniper1917 inside each block. Code is a signed negative-control workload, reported separately even if it improves. Its short duration may exhibit overhead without useful borrowing.

Require actual F=939, identical model tokens, output sequence and stop, actual 120,000 allocation, no cache carry-over, zero borrowed hits and retirement on OFF. For ON log occupied suffix retirements at every KV high-water change. Require at least one occupied retirement **during PP** and nonzero borrowed hits on each mid-depth ON request before claiming active retirement. Missing exposure is an experimental result, never a reason to resample. This treatment identifies the total effect of enabling extra capacity under the same allocation. It does not separate capacity benefits from a particular placement algorithm. No claim about 120K live depth follows from a 120K allocation.

Analytical model: for guarded high-water H, S(H)=10⌊(C−H)/928⌋ and effective slots F+S(H). S(0)=1,290 at 120K, S(50,000)=750. Validate actual caps and the 10-slot staircase. A shrink need not retire occupied slots. For a measured pair, net savings = T_off − T_on. Model this as avoided **exposed** CPU miss and transfer work less incremental upload, fence and retirement costs. Estimate overlaps from traces. Report component work separately when the critical path is unknown. Do not subtract the sum of overlapping CPU and GPU timers or count a 1.8125 MiB logical hit as that many PCIe bytes saved.

### B · Speculation and policy validation, secondary

**36 processes, 108 requests.** For each of two cohorts and each budget 64, 128, 256, run three independent paired starts, three inputs per process. Pair task order, vary budget order, balance order across the campaign. Development = code, edit, source. Validation = hold_code, hold_edit, hold_source. Three repetitions per cell support descriptive crossover evidence. A different task, including different copyability, is a different workload. Validation is narrow and uses related task types.

- Freeze the primary selector **now**. At the tested budgets choose unified Spec if framed P ≤512 and Ordinary otherwise. Inputs are prompt length and requested budget only. No actual answer length, accepted drafts, task name, test timings or OS outcome enters the decision. This deliberately simple prior uses Stage 1 short-prompt results. It is a routing choice between prepared configurations, not proof of a free in-session switch. The executable does not currently switch these configurations without cost.
- Plot paired ΔT=T_spec−T_ord and PP and TG components on every workload. For identical full-length outputs of N IDs, estimate ΔT≈ΔPP+(N−1)(1/r_spec−1/r_ord), r in transitions/s. If ΔPP>0 and r_spec>r_ord, break-even N*=1+ΔPP/(1/r_ord−1/r_spec). Retain the sign and report always/never/indeterminate within the observed window for other cases. A crossover requires opposite median signs at adjacent measured budgets on the **same prompt** with ≥2/3 pairs agreeing at each endpoint. Report a bracket, not an exact switch token. Multiple changes mean nonmonotonic. No extrapolation past 256.
- Natural EOS is primary. Retain short completions and compute ratios on actual counts. If EOS saturates length, the affected cells measure request caps only. No invented transitions. A fixed-work continuation would need an independent, symmetric preregistration. No pooling repeated EOS-limited prefixes as independent length evidence.
- On validation only, sum selected observed times with equal cell weights and paired repetitions. Compare with both fixed policies and per-cell hindsight oracle. Report total seconds, per-cell regrets, worst slowdown and failures. Recommend the selector only if it saves ≥5% versus **each** fixed policy in aggregate and no validation cell’s median paired regret exceeds 10% versus its faster fixed arm. Otherwise recommend the faster fixed policy for this mix or no conclusion if fidelity fails. Report this as offline paired evaluation. Include measured dispatch, loading and switching costs before claiming deployed latency savings. A fitted development threshold is exploratory only.

### C · Recurrent recovery, primary

**10 paired blocks, 20 processes, 80 requests.** Mixed, source, code and edit, 64 IDs each. Identical F=1,402, k=4, W=0, no VerifyGraph, no drafter warm in verification or replay. Zero warm rows and warm kernels in both arms. These results apply to the controlled path. Keep production graph results separate.

**Technical requirement.** Both arms save the same snapshot, produce the same RewindTrace, grouped predictions and head outputs, and make the acceptance decision from the same forward path. Dispatch only at rejection. Trace restores accepted outputs, restores state and applies the trace. Replay restores the same snapshot and executes the accepted prefix through 40 layers, with no implicit warm, no redundant lookahead, same precision. Ensure history, tail, mpos, sparse state, routing state and draft cursor correspond to the same committed prefix. Keep the same post-event upload policy. Log any replay-induced cache updates. If claiming equal starting cache states, compare per-event ownership digests or restore an identical checkpoint between methods in an additional microbenchmark. Equal F alone is insufficient.

**State comparability.** Measure from the same code path in both processes. For each corresponding rejection additionally compare input, recurrent/PLE/QSA state, prefix, candidate and routing hashes in an untimed twin run. Hash committed slices only, excluding scratch and uninitialized tails. Preserve actual trial candidate hashes. If routing cache events diverge, interpret the effect as the recovery strategy in context, not pure kernel latency.

**Pairing.** Key by block, input-ID digest, request position, committed start offset, occurrence, proposal type, n, m, candidate-ID digest and prefix digest. Here n includes current input, m=a+1, m<n is rejection. Record the entire ordered attempt stream, including accepts. Require one-to-one alignment and identical validated IDs. Do not silently intersect traces. With event drift publish full arm totals but withhold the paired per-event claim. Verify target suffix greedy IDs and terminal state/logit digests on an untimed shadow replay. A logit digest mismatch precludes bit equality even if IDs match.

**Timers.** Before recovery synchronize the affected work, then start QPC before the first arm-specific operation. End after the full corrected state and prediction are ready, including cursor repair and stream synchronization, before common cache pumping. Time the common pump separately. Log host sync wait outside and inside the interval. For every verification, bracket just the recurrent + PLE + QSA save copies at copy.rs:167–182 with CUDA events on the issuing stream. Resolve later, record enqueue cost and empty-event calibration separately. Stratify save duration by subsequent accept/reject and n. Report device save duration on accepted steps. This is not the marginal wall penalty of enabling checkpoints. That stronger claim requires randomized save-versus-skip shadow replays of known accepts with the same prestate.

Primary metric per block = log(sum of trace rejection ns / sum of replay rejection ns), all four inputs, one vote per block. Require positive totals in each arm and complete event pairing. Report counts, median paired event ratios and nearest-rank p95, maxima by n,m and proposal source. Label bins with <20 events as sparse and suppress p95 there. Report accept verification, save, recovery and complete request totals separately. A recovery win alone cannot establish a total latency win.

### D · Matched retrieval, descriptive

**Four complete four-arm blocks, 16 fresh processes.** The supplied Williams order balances periods and immediate predecessors. Warp Ordinary vs llama Std and Warp Spec vs llama MTP are the prespecified comparisons. One frozen needle per process. Globally require identical actual 72,386 input IDs, no prefix reuse, no truncation, one active slot, exact tokenizer framing, and emitted array lengths of 97 for the matched claim. Each must have 96 post-first-ID transitions. Log actual raw and derived denominators. Confirm the server’s timing boundary from code or timestamps. Its native timing label may display 97. Do not divide a time containing 97 post-first transitions by 96.

Compute SHA-256 on contiguous unsigned 32-bit little-endian IDs with no delimiter, count or header. Save arrays too. For all six arm pairs record zero-based first divergent output offset, both IDs or END, common prefix length, and exact equality. Input mismatch voids matched status. Cross-engine output differences are allowed for timing and disclosed as different continuations. Require exact within-engine Ordinary/Spec IDs for greedy parity. Score line one after stripping whitespace and case-folding against exactly “amber falcon”. Archive the raw line. No substring credit, no general long-context quality claim. A natural EOS before 97 is a reported failed fixed-length cell. Keep PP and actual-duration data and drop the equal-97 claim for incomplete contrasts. Do not trim overshoot or rerun until lucky.

Calculate T=PP+TG per request then compare within block. Separately report server native fields, first-token and client wall intervals. With different CLI and HTTP paths, label any remaining boundary differences and avoid end-user speedup language. Report four ratios, their geometric mean and range. Do not call four starts a population confidence guarantee.

## 5 · Telemetry and timing specification

**Normative field inventory:** telemetry-fields.csv, 318 fields across 14 record families including the common envelope. Use JSON Lines, one record per line with `record`, the common envelope and all fields for that type. JSON-suffixed fields are canonical JSON strings. Use unsigned integers for counters, bytes, QPC ticks and ns. Never round before aggregation. Unsupported or inapplicable fields must be null with a field-specific reason in missing_reasons_json. Unknown is not zero. Never invent unavailable values. Process IDs in the schedule are logical ordinals distinct from Windows PIDs. Key all events by campaign, process ordinal, attempt, request, phase and sequence. Hash, timestamp and close files even on interruption.

| Stream | Collection and validation |
|---|---|
| Manifest and process | Machine model, CPU, RAM, GPU UUID, PCIe negotiated link, driver, power settings, OS build, compiler and source hashes, command, effective settings, shard hashes, loaded runtime modules, per-process start/exit, reset and allocation information. Preserve stdout, stderr, HTTP request/response bodies and calibration reports separately. Remove secrets, user paths and unrelated process names in public copies. |
| Request | Stamp QPC at dispatch, tokenized input, after reset, start of PP, first ready ID, start/end of generation, last ready ID and client completion. Preserve raw server timings and a boundary map. PP includes production of first predicted ID. TG starts with that ID available and ends after remaining outputs. Record stdout writes/flush behavior in config. T is PP+TG, not process or HTTP wall. Measure cold launch through response separately. For non-streamed HTTP, first byte is not user-visible first token. Use server-side TTFT and null client token time unless independently observed. |
| Derived values | P=actual evaluated prompt IDs, N=actual emitted IDs, include a produced EOS and log it separately. PP rate=P/PP seconds. TG rate=(N−1)/TG seconds, undefined when N≤1 or duration is zero. Do not count a locally suppressed stop ID on only one side. Require matching definitions before D. Retain native server numerator/denominator. Internal sums exclude startup and request tokenization. |
| OS and process | Sample at launch, ready, PP/TG edges, before exit and 200 ms intervals during execution. Use [GetProcessMemoryInfo](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex), GetProcessTimes, GetProcessIoCounters, GlobalMemoryStatusEx, GetPerformanceInfo and PDH. Track process tree, resident working set/current and lifetime peak, private commit, page faults, CPU time, system physical headroom and commit, file cache, page reads/inputs, disk and process I/O. Difference cumulative counters per PID and creation time. Handle DWORD wrap. Never subtract lifetime peaks to estimate phase peaks. |
| GPU | Use a persistent NVML sampler or one looping nvidia-smi process, 1 Hz and boundary samples. Collect P-state, SM/graphics/memory clocks, thermal and power limits and reasons, utilization, used/free/total, PCIe rate and concurrent load. Separate system-wide VRAM and per-PID Windows GPU Process Memory dedicated/shared readings. WDDM/NV queries can be unavailable. Save sensor failures. A 1 Hz signal cannot explain a 3 ms rewind. See [NVIDIA SMI](https://docs.nvidia.com/deploy/nvidia-smi/index.html). |
| CUDA | Log [cuMemGetInfo](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__MEM.html) in bytes after context, dense load, KV/sparse, workspace, MTP, HotCache, graphs, each lazy capture, PP start/end and TG end. Maintain allocation/free ledger by class including graph captures when observable. Label sampled minima and tracked allocator peaks separately. Global free memory is not process residency. No extra per-token CUDA synchronization in A, B or D. |
| Cache and routing | Phase totals and chunk deltas, separate PP, ordinary decode, candidate verification, replay and drafter. Routes are evaluated target token–layer–expert events. Require fixed hits + borrowed hits + misses = counted routes, with skipped or padded work separate. Confirm the measurement reflects actual execution, not mere presence. Record every cap change, including empty shrinks, L, H, old/new slots, occupied suffixes, clock/owners, waits, uploads and payload bytes. Log committed vs attempted tokens and PCIe payload vs padded bytes. Check live KV nonoverlap before every writer in the audit build. |
| Speculation | Per attempt record candidate and accepted counts, current offset, candidate hash, cursor and history audit, n,m, source, checkpoint, trace, verification, replay, graph path and warm costs. Preserve W requested versus rows actually bridged. Distinguish source/copy attempts from draft tokens. For m=n the bonus output is not another accepted draft. Counts must reconcile with emitted IDs and truncation. |
| Diagnostics | Mark ETW intervals explicitly. Use [hard-fault events](https://learn.microsoft.com/en-us/windows/win32/etw/pagefault-hardfault), file/disk I/O and [GPUView/DxgKrnl](https://learn.microsoft.com/en-us/windows-hardware/drivers/display/using-gpuview) with PID/TID attribution, synchronized QPC and lost-event counters. If enabled, keep the same trace policy within a pair. Any additional diagnostic replay is labeled outside the 92 launches. |

**Mandatory records.** All timed trials require manifest, process, request and comparison identities, effective inputs, emitted outputs, engine-native timings, phase boundaries, wall, stop, load, graph status, CPU process samples and statuses. All Warp arms also require effective F, memory milestones, phase routing totals and cap-change logs. All speculative Warp attempts require source and acceptance accounting. C additionally requires checkpoint and recovery timings and join keys. Restrict invasive C-only counters to C and untimed diagnostic twins. For llama.cpp classify unavailable internal counters as such. Every reported numeric quantity must map to a saved source field or a versioned formula. Log warm and cold rows separately. Capture count of missed samples and collector heartbeat. Mark every external dependency version.

**Causality boundary.** PageFaultCount includes faults without storage reads. Process read bytes do not capture all memory-mapped traffic. Hard-fault backing may be a GGUF file instead of the pagefile. Even time-aligned page-ins are evidence of activity, not a causal estimate. A/B randomization estimates the bundle effect of the configured switch within this test. A claim that host pressure or WDDM eviction caused a slowdown requires a separate controlled pressure/residency intervention with event evidence. Omit such claims here. Missing optional clocks, energy, ETW or queue telemetry withdraws only the corresponding mechanism claim.

## 6 · Statistics, run accounting and stopping

- **Schedule is authoritative.** A and C use independently seeded balanced order from freeze.py. B uses three rotations per cohort/budget and counterbalanced first arms across cohorts. D is period balanced. Finish a pair before moving on. Record actual start order. No time-based reordering, extra repetitions after a weak result or informal tuning. The 92 launches and 284 requests exclude diagnostics, pilots and explicitly logged invalid-infrastructure retries.
- **Independent units.** For A and C use one summary per fresh process and a contrast per pair. Requests, layers and rejection events are nested. A uses the mean log T of the three prespecified workloads in each process. C uses log total rejected recovery time in each process. For both define d_i as treatment minus control on the log scale, ON minus OFF or trace minus replay. Report exp(mean d), percent change 100(exp(mean d)−1), paired speedup exp(−mean d), individual differences, raw seconds and directional consistency. Include all registered cells, median, min/max, and empirical distributions. Use natural logs. No deletion or winsorization.
- **Confirmatory family.** For each primary endpoint compute a two-sided randomization p-value under the sharp null by holding observed period outcomes fixed and enumerating all 252 assignments of five treatment-first pairs among ten. Use absolute mean log contrast, count ties, divide by 252. Apply Holm over A and C at 0.05, retaining an untestable endpoint as p=1. A lower-time claim requires a negative effect and Holm rejection. Call it practically important only at ≥5% lower T for A or ≥2× recovery speedup for C. These are team thresholds, not journal rules. If order or carryover compromises randomization report descriptive estimates. Five pairs cannot support a two-sided 0.05 sign-flip test even with five wins (2/32). Ten pairs improve resolution without guaranteeing power.
- **Uncertainty.** Report descriptive 95% percentile intervals resampling ten complete paired blocks with replacement 50,000 times, PCG64 seed 610401 for A, 610403 for C, recompute transforms per draw. Show leave-one-pair-out and treatment-first vs second sensitivity. Do not use event-level bootstrap or CIs as a replacement for multiplicity control. B and D display all paired observations without significance claims. The first graph capture, OS warmth and temporal autocorrelation are limitations. Publish a timeline.
- **Invalidity.** Preserve every attempted run. External termination, verified corrupted transport or missing mandatory recorder output may be repeated once as a whole block with identical order and new attempt ID. Never retry a real OOM, slow result, cold capture, missed needle, EOS, thermal throttling, fallback or parity failure to replace it. Mark the affected comparison failed. Pause on a safety warning, unexplained mismatch or a second instrumentation failure. Restore stock OEM protections. A code/config fix needs a new version and restart of the entire affected experiment with prior data archived, never a silent splice.
- **Timeouts.** Ready limit 600 s, short request 300 s, mid-depth 1,800 s, D 2,400 s, process teardown 120 s. Record right-censored attempts, no imputation of the limit as an observed latency. No confirmatory claim unless all ten valid blocks are complete. Release null findings and failures alongside successes. Any unexpected access to a validation prompt before rule freeze is logged and that set loses held-out status.

## 7 · Manuscript and submission agreement

**Proposed title**  
*Sharing GPU memory between experts and attention on an 8 GiB laptop: a controlled study of hybrid inference and recurrent rollback*

**Story.** Begin with the cost of reclaiming memory and recovering from rejected speculation. Put the unfavorable cases beside the favorable ones. The original hardware throughput and five-workload scoreboard are supporting context. State explicitly which numbers predate registration. Suggested allocation is an editorial choice.

| Old material | Stage 2 action |
|---|---|
| pp. 1–3, Tables 1–2, Fig. 1 | Shorten the abstract to ≤250 words with at most two principal effects and one failure case. Give one compact resource table, model derivative, CPU/PCIe limits, actual F and WDDM constraints. Move nine-path measurements and all allocation snapshots to supplement. |
| pp. 4–6, Fig. 2, Algorithm 1 | Retain a readable architecture diagram, high-water invariant, synchronization order, 928-row analytical geometry and correctness contract. Add a treatment table showing shared versus changing code paths. Distinguish requested W from actual warmed rows. |
| p. 7, Table 3 | Keep scoped greedy equivalence, suffix checks and state assertions. Add engine-boundary and verification-pair definitions. Archive full test inventory and diff. |
| pp. 8–10, Tables 4–9, Fig. 3 | Promote A and C to central results with block plots. Replace the old Table 5 head-to-head with D, preserve the original in an archival appendix. Put crossover and held-out regret in B. Keep a one-row summary of the original 119,900-live-token probe. Archive the full cumulative ladder, Vulkan and combo diagnostics and prior single-toggle table. |
| pp. 11–13, Figs. 4–5 | Replace mixed evidence panels with recovery distributions plus checkpoint cost, capacity/retirement vs live depth, and budget vs latency including failures. Move OFAT sensitivity and profiling to the supplement. Add threats, disclosure, preregistration deviations and durable artifact links. |

**Comparison matrix.** Columns should cover hardware assumptions, sequence/serving regime, memory ownership, change granularity, migration or retirement trigger, scheduling information, speculative state repair, correctness target, physical evaluation and direct-comparison status. Distinguish conceptual comparisons from measured baselines. Cite and check the final versions of the works already catalogued in paper/refs.bib. At minimum:

- VAMP and [ReFrame](https://arxiv.org/abs/2612.41967) for competing expert/KV storage, staging and rebinding. Contrast fixed stripes under single-sequence append with multi-tenant placement. Add [TideKV](https://doi.org/10.1016/j.sysarc.2026.104036) to distinguish peak KV construction and eviction.
- Fiddler, [HybriMoE](https://arxiv.org/abs/2504.05897) and Apex for dynamic CPU/GPU expert assignment. Compare information requirements and scheduling granularity. No performance order without matched trials.
- [ReplaySSM](https://arxiv.org/abs/2610.13778) and [TurboDecode](https://arxiv.org/abs/2612.43779) for retained state representation, repair work and verification widths. Add [Nightjar](https://doi.org/10.1016/j.sysarc.2026.103889) for online serving policy. Do not conflate dynamic draft depth with B’s pre-request choice.
- PagedAttention and the pinned llama.cpp implementation for allocator context and measured controls. No “first ever” priority claim.

### Journal checklist, checked 31 December 2026

Primary sources are the [JSA Guide for Authors](https://www.sciencedirect.com/journal/journal-of-systems-architecture/publish/guide-for-authors), [journal publication options](https://www.sciencedirect.com/journal/journal-of-systems-architecture/about/insights) and [Elsevier AI policy](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals). Save current copies when submitting. Where the portal adds required fields, follow the live portal.

| Item | Publisher obligation and team decision |
|---|---|
| Article and files | Original research article, single-anonymized review. Include names in submission order, genuine affiliations and full postal addresses including country, corresponding author and email. An independent author should supply an accurate contact address and no fictitious institution. Editable TeX, bibliography, required styles/assets and a matching PDF. Elsevier’s LaTeX class is encouraged. Choose `\documentclass[preprint,12pt]{elsarticle}`, single-column, numbered sections and numerical references. No journal rule found requiring this exact class option or a particular page count. Two-column formatting is permitted for LaTeX. |
| Abstract and keywords | Factual, self-contained abstract ≤250 words. Define unavoidable abbreviations. Supply 1–7 English keywords. Suggested terms include inference, caching, speculation, offloading and accelerators. |
| Highlights | Encouraged in the live guide. Required by this team. Upload highlights.docx or another accepted editable file with “highlights” in its name. Three to five bullets, each ≤85 characters including spaces. The supplied text is a source draft. Graphical abstract encouraged, omitted here. |
| Artwork and tables | Upload each numbered vector graphic separately as PDF or EPS with embedded fonts. Provide captions, define encodings and refer to figures in order. Editable tables with captions, notes and source data. Author cutoff ≥7 PDF pt after inclusion, check full manuscript and all supplementary captions. Include supplementary files at submission. |
| CRediT and authorship | JSA requires the corresponding author to credit co-author contributions using CRediT. Supply a truthful statement even if solo. Resolve human engineering contributions before submission. Credit qualifying authors and obtain approval, acknowledge other help with permission. No AI authorship. |
| Interests and funding | Complete the declarations tool for all authors. Upload the resulting unsigned Word .doc/.docx even if there are no interests. Also include a consistent manuscript statement. Identify funding sources and roles or report no specific funding if true. |
| Data, software and preregistration | **Option C applies.** Deposit supporting data in a suitable repository and give the link at submission. Explain any restriction during submission. Put the data and code statement in the manuscript, cite both versioned artifacts and the preprint separately by DOI. Supply hashes, logs including invalid attempts, schedule, code, patches, provenance, analysis and figures. Link restricted third-party weights by exact revision and provide acquisition instructions. Do not redistribute without permission. |
| AI use | Use the heading below and a separate declaration before references at first submission. Report actual tools and purposes and keep the author responsible. Document AI-assisted study design, stimuli or analysis reproducibly in Methods. Where applicable disclose AI-assisted figure creation in captions, with tool, version and developer. Keep numerical plots reproducible. Do not generate or manipulate primary observed evidence. |
| Cover letter and charges | Include the letter even if the portal treats it as optional. Identify the preprint and license, describe new evidence and confirm no concurrent journal submission. Select subscription. Decline paid open access, optional print services and separate paid companion submissions. Confirm zero balance before accepting the final publishing agreement. |

**Declaration of generative AI and AI-assisted technologies in the manuscript preparation process**

Proposed wording, to be completed and verified by the author:

> The author used OpenAI ChatGPT/Codex [versions and dates] to review the experimental design, prepare candidate benchmark inputs, check reproducibility and assist with manuscript editing [amend to reflect actual use]. The author verified the sources and calculations, reviewed and revised the material, and accepts responsibility for the final article.

**Other statements** — adopt only after confirming accuracy.

- CRediT example for a sole contributor: *Rafsan Riasat — Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft, Writing – review & editing.* Add or redistribute human roles as applicable.
- Interests: *The author reports no financial or personal relationships that could have influenced this work.* Funding: *This study received no specific external grant.* Disclose relevant employment, funding or commercial interests instead if present.
- Availability: *The preregistration [DOI], Stage 2 data and analysis [DOI], and versioned implementation [DOI, commit] support this article. Stage 1 is archived at https://doi.org/10.5281/zenodo.25839284. The archive includes acquisition instructions and hashes for separately licensed model weights and runtimes.*
- Cover letter: *An earlier non-peer-reviewed version is on Zenodo under DOI 10.5281/zenodo.25839284. We identify all reused material. This submission adds preregistered paired comparisons, verification of timing and token boundaries, a measured recovery-cost analysis and held-out routing evaluation [revise after results]. The deposit records CC BY 4.0 and MIT. We seek subscription publication subject to the earlier grants.*
- The JSA 30% new-content and title/abstract change condition applies to extensions of **conference publications**. A Zenodo preprint alone does not trigger it. The team will nevertheless provide a visible change table and a distinct article.

## 8 · Rights and release controls

Direct checks of the [Zenodo API](https://zenodo.org/api/records/25839284) and [DataCite record](https://api.datacite.org/dois/10.5281/zenodo.25839284) show a preprint. Zenodo reports cc-by-4.0. DataCite lists CC BY 4.0 and MIT. The tagged project’s LICENSE and paper README describe MIT covering code and manuscript artifacts. The metadata alone does not conclusively partition licenses by file. Avoid claiming that only the code carries MIT. Preserve original notices, add a file-level rights inventory to Stage 2 and explicitly disclose both grants. [Creative Commons licenses already granted cannot simply be withdrawn](https://creativecommons.org/faq/).

| Version | Binding action |
|---|---|
| Stage 1 preprint | Leave the public copy and DOI intact. Cite and disclose it. The [sharing policy](https://www.elsevier.com/about/policies-and-standards/sharing) allows preprints and encourages a link back to the formal paper. Update repository metadata and README when the published DOI becomes available. Do not make the preprint resemble the typeset journal article. |
| Stage 2 data and code | Use a separately versioned deposit with explicit license scope, citation file and stable identifiers. Avoid accidentally putting new journal text, proofs or figures under a blanket software license via releases or CI. Document which material is new, adapted, reused or third-party. Keep the evolving article separate from automatic public archival. |
| Subscription agreement | [Elsevier copyright terms](https://www.elsevier.com/en-in/about/policies-and-standards/copyright) normally involve transfer or an exclusive grant. Preprint eligibility does not certify that a particular rights warranty can be signed. Disclose earlier grants, list reused tables/figures, confirm co-author and employer rights and seek written publisher clarification before signing if existing permissions conflict. Reserve new manuscript rights pending the agreement. |
| Author accepted manuscript (AAM) | Immediate sharing has specific exceptions, including a noncommercial personal homepage/blog and qualifying updates of an existing arXiv or RePEc preprint. These do not automatically extend to Zenodo or a public GitHub release. For public repository posting use the journal embargo, permitted host, CC BY-NC-ND, publication DOI link, correct version and hosting terms. The [publisher list p. 24, ISSN 1383-7621](https://legacyfileshare.elsevier.com/promis_misc/external-embargo-list.pdf#page=24) lists **24 months** from [formal online publication of the fully citable article](https://www.elsevier.com/en-gb/about/policies-and-standards/sharing/policy-faq), subject to the actual agreement and any later policy update. Set a reminder from that date, not acceptance. |
| Version of record | Share the DOI or permitted publisher link. No public repost of the typeset subscription PDF, proofs or publisher layout without explicit permission. |

## 9 · Definition of done

A completed experiment may refute its hypothesis. The rightmost column is the maximum claim if the corresponding evidence passes.

| Experiment / artifact | Exact protocol | Pass criterion | Claim unlocked |
|---|---|---|---|
| Gate 0 | Signed hashes, adapter, pilot and parser tests | Identity, counters, telemetry tolerance, reset and timing boundaries pass | Measured campaign may begin |
| A | 10 pairs, 120K allocated, 939 fixed, 4 × 64 | Exact parity, OFF zero borrowing, ON occupied mid-prefill retirement, valid 10 blocks, Holm and effect gates | Net effect of enabling elastic capacity on this suite |
| B | 2 cohorts × 3 budgets × 3 pairs × 3 tasks | Actual-length parity and observed bracket for crossover. Selector beats each fixed policy ≥5%, with ≤10% worst cell median regret | Local budget behavior and offline selector benefit, as separately earned |
| C | 10 pairs, 1,402 fixed, W=0, common non-graph verification | All events aligned, no incidental warm, state checks, Holm gate. ≥2× for material benefit | Cost of rejection repair and accepted checkpoint service time |
| D | 4 balanced blocks × 4 arms, one slot | Matching actual input IDs, 97 emitted, 96 transitions and no truncation. Score phrase separately | Within-input comparative timing, scoped retrieval and divergence |
| Telemetry | Per §5 with missingness and full failures | Reconciled counts, units and hash provenance | Resource associations only unless independently intervened on |
| Article | One-host claims, signed deviations, CRediT, interests, funding, AI, data links | Editorial checklist, permissions and human sign-off | Submit regular JSA article |
| Rights and fees | Version ledger, Option C deposit, subscription | Existing grants disclosed, agreement compatible, zero balance | Proceed to publication under signed terms |

**Signatures and change control**

- Corresponding author / date / registration DOI ____________________________________
- Engineering owner / date / study commit and build manifest __________________________
- Analysis owner / date / frozen analysis digest ____________________________________
- Gate 0 reviewer / date / pilot record and exceptions ________________________________
- Rights and submission owner / date / portal and policy recheck ________________________

A single researcher may fill multiple roles but should identify which checks received independent verification. No named person or reviewer is presumed to have approved this draft. Retain all versions, deviations, null results and failed checks in the final archive.

