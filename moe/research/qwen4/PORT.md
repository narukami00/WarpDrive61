# Qwen4 port and experiment log

## Exact prompt-copy and sparse kernels on Pascal

Use `moe` as the working directory. Logs are local in `target`. The experiment scripts refuse to overwrite their log or output files. Choose new names or use `--analyze` for an existing run.

### What changed

* Sparse prefill tiles four consecutive queries and four pooled keys per warp. Each query sees the same causal groups, four indexer heads and chronological 512-group selection. The last partially visible tile checks each row's position independently. Smaller batches and decode use the original score kernel. A warp now finds each radix threshold in parallel and compacts selected groups with ballots, retaining the lower-ID tie break. Set `WARP_Q4_PLAIN_SCORE=1` or `WARP_Q4_SERIAL_SELECT=1` to isolate either change.
* Hot-cache decode uploads the contiguous span covering the CPU miss ranks, keeping original rank offsets. Zero misses skip the transfer. GPU hits within the span ignore the corresponding CPU slot. `WARP_Q4_FULL_RANK_COPY=1` restores the captured full 64 KiB upload.
* Prompt-copy indexes matching token sequences in the prompt. The target model evaluates the last confirmed ID and up to 31 candidate IDs together. The vocabulary projection reads tiled Q6_K weights for four rows at a time. Accepted IDs, the first correction, and the bonus prediction come from the same target argmax. Control IDs cannot be drafted. A rejected block restores the recurrent and PLE state, lookup history, sparse tail and cursor, then replays only the confirmed inputs. Causal masking hides abandoned KV rows. This uses slack in the existing prefill arena and leaves the expert cache size unchanged.
* For CLI prompts use `WARP_Q4_COPY=24` and `--batch 128`. Unset it for ordinary decoding. The interactive REPL, long probe and worker use separate paths. Set `WARP_Q4_COPY_SERIAL=1` for individual head projections. The full audit additionally computes each projection serially and checks every FP32 vocabulary logit, including rejected positions.
* For the HTTP worker use `WARP_Q4_WORK_COPY=24` before starting the server. It is opt-in. The worker needs a match of eight IDs, avoids drafting during reasoning, backs off after poor acceptance, and considers only the last 32 KiB of text for copying. This limits the suggestion index only. The full conversation still enters the model. The worker can send tokens in bursts and cancellation can wait for an in-flight block. Insufficient workspace falls back to regular decoding.

### Paired measurements

```powershell
python -B research/qwen4/copy_bench.py --rows 24 --tasks edit novel code --rounds 3 --tokens 224 --log target/q4-copy24.log --output target/q4-copy24.txt
python -B research/qwen4/copy_bench.py --rows 32 --tasks sparse echo --rounds 1 --tokens 224 --audit --log target/q4-copy-audit.log
python -B research/qwen4/copy_bench.py --dma --tasks code --rounds 7 --tokens 64 --log target/q4-copy-dma.log
python -B research/qwen4/copy_bench.py --grouped --tasks code --rounds 7 --tokens 64 --log target/q4-copy-grouped.log
```

The ordinary and candidate runs share one loaded checkpoint per command. Order reverses between rounds. Exclude one warm-up pair and pool elapsed time over subsequent steps. Report decode separately from prompt processing, loading and verification readback. The first ID comes from prefill. Drafting and replay cost count in the timed decode. `WARP_Q4_VERIFY=1` compares the initial and final live states, logits, positions, history and greedy IDs in each pair. The coding fixture also checks 64 pinned greedy IDs. The edit fixture changes one default in a 205-step Python rewrite. The negative control asks for a new graph traversal.

| Workload at 32K allocation | Ordinary tok/s | Candidate tok/s | Observations |
| --- | ---: | ---: | --- |
| Rewrite with one change | 26.04 | 65.54 | 186/196 proposed IDs accepted, two replays per reply |
| New Python traversal | 24.05 | 23.93 | 0/14 accepted per reply |
| First non-repeating character | 26.15 | 26.32 | No drafts, noise control |
| Short ordinary coding, range upload | 28.81 | 29.71 | Six warm pairs, 39 CPU layers, one GPU layer |

The three copy rows used a 40-CPU-layer allocation and full uploads. All six edit outputs matched the requested file. The separate audit used a 2,939-token prompt crossing the sparse threshold, then an echo. It checked 197 + 202 rows of 248,320 logits each. Exclude the audit timings from speed comparisons. Default hot-cache placement depends on available RAM at startup.

### NextN inventory and next decision

Run `python -B research/qwen4/plan.py --variant huihui --folder <shard-directory>` to inspect the actual headers without running inference. The pinned body declares 41 blocks and one NextN predictor. Block 40 has 30 tensors taking 593,886,208 bytes, including 553,648,128 bytes of Q5_K routed weights. The remaining 40,238,080 bytes include the projection, attention, shared expert, hyper-connections, BF16 indexer and F32 parameters. Shard two contains the lookup table. The engine still runs the 40 target blocks. There is no MTP implementation in this measurement.

Before reserving VRAM for MTP, time the two-row verifier on a highly copyable prompt. Compare the cost of verification plus drafting and expected rejection replay against the time to generate 1 + acceptance tokens ordinarily. A two-row verifier that cannot win at near-total acceptance needs a faster small-batch path first. Validate the predictor separately against a trusted reference before enabling it. Keep target precision, expert count, causal selection, and the existing rollback checks.

## Selected model

[Huihui UD-Q4_K_S](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/main/unsloth/UD-Q4_K_S)
is the requested uncensored candidate. [Pinned checksums](huihui.json) differ
from standard Unsloth on shard 1 only. The publisher describes a modification
of layers 3 through 31. The effect on tool reliability is unknown.

- Body, 22,655,508,576 bytes. The launchers prefer
  %USERPROFILE%/.lmstudio/models/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF
  and fall back to the same relative folder in F:/AI Models.
- Lookup table, 11,520,258,240 bytes, under the same relative path in
  %USERPROFILE%/.lmstudio/models on the SSD.
- Files have a .part suffix until the background transfer validates SHA-256.
  Keep the files immutable while mapped. This layout requires explicit paths.
  LM Studio may not discover a pair split between disks.

Run python -B research/qwen4/status.py from moe for transfer progress. Exit code 1 means at least one path is still pending.

From the moe directory after download, inspect the pair without GPU execution.

~~~powershell
$rel = 'huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF'
$folder = Join-Path "$env:USERPROFILE/.lmstudio/models" $rel
if (!(Test-Path (Join-Path $folder '*-00001-of-00002.gguf'))) { $folder = Join-Path 'F:/AI Models' $rel }
$body = Join-Path $folder 'Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
$table = Join-Path "$env:USERPROFILE/.lmstudio/models/$rel" 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
python -B research/qwen4/plan.py --variant huihui --folder $folder --table $table --verify
.\target\release\warp-moe.exe --model $body --inspect-qwen4 $table
~~~

The Rust inspection path checks directory structure, dimensions, offsets and
expert encodings. The optional Python verification reads both files to check
the publisher hashes. A truncated shard should fail inspection. Use the Qwen4 server launcher for Chat and Work.

## Which variant to test next

[Swift Q4_K_S](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/tree/main/Q4_K_S)
is the next coding candidate. Its publisher reports a 54.2% median reduction
in thinking tokens on Terminal-Bench 2.1 with improved task success. Those
are [publisher results](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)
at different precision, large budgets and a different harness. Test useful
work per minute and first-pass success in Pi before adopting it. Swift is
not billed as uncensored. Its [table checksum](swift.json) matches Huihui.
The body differs by 128 bytes in size and has the same tensor names, shapes
and types. Standard Unsloth's 11,006,548 directory bytes matched Huihui
exactly. None of these comparisons establishes equal output quality.

[Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/main/Q4_K_S)
uses a different 14.08 GB second shard. The
[Coding specialist](https://huggingface.co/master-is-six/Qwen4-35B-A3B-Coder-Uncensored-Abliterated-GGUF)
publishes a 36.06 GB single Q4_K_M file. Both need extra loader work.
Prefer the existing split format until a local evaluation justifies that cost.

## CPU implementation

The model-specific loader keeps the 911 body tensors and one IQ4_NL table
separate. It builds read-only mappings and CPU descriptors for the main
40 expert layers. Block 40 is reserved for MTP. Body metadata showed:

| Routed projections | Count | Encoding |
|---|---:|---|
| Gate and up, blocks 0–7 | 16 | IQ4_XS |
| Gate and up, blocks 8–39 | 64 | Q4_K |
| Down, blocks 0–39 | 40 | Q5_K |

At 36 CPU layers and eight active experts, that is 518 MiB of routed weight
slices per step with no cache reuse. The new AVX2 IQ4_XS dot covers ordinary
and grouped CPU calls. Check GPU decode and prefill separately before enabling.
The table reader hashes the previous two IDs, handles EOS boundaries,
orders lookups by file offset, reads each distinct row once per chunk and
scatters back to token order. CPU references cover four-stream residual
gating and top-512 selection from projected, normalized and rotated keys.
The selection reference keeps the incomplete tail. Its tie rule still needs
comparison with the runtime. See the [architecture reference](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp)
and [GGML formats](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c).

The single-user-turn encoder matched the published [Qwen token example](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)
with a literal thinking marker. Multi-turn formatting, Unicode parity and tool
messages still need wider fixture coverage.

## Browser and API

Run from the repository root. Build once after updating this branch.
The launcher uses the two shard locations above.

```powershell
.\moe\build.bat qwen4
.\start-pascal-qwen4-server.bat
```

Open http://127.0.0.1:8787/ and wait for Local · Ready. Choose Chat for a
conversation or Work for Pi. The model ID is `qwen4` on the loopback
OpenAI-compatible endpoint `http://127.0.0.1:8787/v1`. Stop the other
model server first. Each worker needs most of the P4000.

The initial browser context is 32,768. In Engine, choose a context and
Save & reload. This clears cached tokens. Use Auto for expert placement
and 0 for the default batch of 128. Larger windows reserve VRAM up front
and can push more expert layers onto the CPU. Cyber-Tiel's expert cache
is unavailable here. The worker reads its own `target/workbench/engine-qwen4.json`.
Saved chats are separate in this browser. Work folders are shared.

The server uses the effort preamble and contiguous thinking tokens from
the local GGUF. Reason off selects `off`. Reason on selects `high` and
the worker enforces the requested token budget. Generation is greedy.
The last exact prompt and reply can be reused for the next turn. Editing
earlier text, changing the preamble or switching models can require a
new prefill. Chat compaction is distinct from sparse attention.

### Stop and resume

Work stops both the Pi subprocess and its active inference request.
A scoped cancellation signal cannot affect unrelated API clients. The
worker may need to finish one prompt chunk. Type the next request while
it stops. The draft survives a page reload in the same tab.

The native worker retains up to four recent recurrent checkpoints in
host RAM (about 253 MiB), sharing the live KV cache. After a cancelled
request or a rejected tool reply, it can restore a matching earlier
prefix. On a fresh prompt of at least 2,048 tokens, two intermediate
checkpoints also cover late edits. They fall on existing batch boundaries
near halfway and near the start of the last eighth (up to 2,048 tokens
from the end). Newer turns can evict them. A mismatch invalidates later
checkpoints before any KV writes.
A worker exit, engine reload or changed earlier messages can still cause
a full prefill. The activity panel reports the actual number reused.
Malformed JSON tool batches are rejected as a unit. Build mode can retry
once when repair is enabled and the tool budget permits.

Run `python research/qwen4/recovery_smoke.py` from `moe` with an idle
Qwen4 server. This discards one completed reply, tests a new continuation
and compares the output with a forced cold replay. It replaces the
current prefix. On the P4000 this replay reused 3,193 of 3,220 prompt
tokens and took 0.61 s to prefill. Cold replay took 55.26 s and gave
the same answer. In an isolated Work playground, cancelling during
reasoning returned Build in 0.35 s. The continuation reused 3,178 of
3,227 tokens. Cancelling during prefill returned Build in 3.99 s and
recovered 3,628 processed tokens after a page refresh. These are single
measurements, including the UI poll delay, on the 32K server.

The SSD build also ran the recovery script with `--rows 160`. After
discarding a reply it reused 2,300 of 2,327 tokens (0.72 s prefill
versus 35.64 s cold). Editing the question near the end of the original
message reused 2,075 of 2,308 tokens (3.75 s versus 34.98 s). Both
answers matched independent cold replays.

For an optional live check, run `python research/qwen4/server_smoke.py --browser`
from `moe` with the Qwen4 server ready. This requires Chrome and Playwright,
uses an isolated browser session and replaces the worker's cached prefix.

The live smoke test retrieved a color from a 2,637-token prompt. Its
follow-up reused all 2,639 cached tokens and processed 22 new tokens in
0.53 s. A separate read-only Pi run read the requested marker file and
returned the right value, reusing 1,034 of 1,077 input tokens on the
tool-result turn. Browser streaming and a 32-token reasoning budget
were also exercised. These checks cover text chat and one read tool.

## Native CLI

From the repository root, build once and keep the terminal open to avoid
repeated model loads. The launcher uses the shard paths above. It builds on
first use if the executable is missing.

~~~powershell
.\moe\build.bat qwen4
.\start-pascal-qwen4.bat -n 256
~~~

Enter a single line per independent prompt. Type `/quit` to exit.
For a multiline prompt, pass `--file prompt.txt`. For one benchmark run,
use `-p "What is 17 + 25? Reply with just the number." -n 16`.
Without the launcher, use `moe/target/release/warp-qwen4.exe --model BODY --qwen4 TABLE`.
The default cap is 128 generated tokens. Input including control tokens plus
all but the final output token must fit in the selected context. The CLI
default is 8,192. Set `--ctx` up to 131,072 subject to available memory.

- Eight CPU threads by default. Set `--threads` to 1 through 8. The loader
  chooses the GPU expert count from free VRAM. Lower it with `--gpu-layers`
  if other applications are competing for memory.
- The loader releases the mapping used for GPU uploads and warms CPU expert
  pages in file order, subject to a RAM budget. `--lazy` skips this step and
  can be extremely slow on a mechanical disk.
- Rust gathers the prompt's distinct IQ4_NL lookup rows in file order.
  CUDA graphs run four-stream mixing, the layer-1 lookup convolution, 30
  recurrent blocks with sigmoid output gates, ten attention blocks and
  the Q6_K vocabulary projection. CPU workers evaluate routed experts
  while the GPU handles shared experts. The first eight IQ4_XS layers
  stay on the CPU.
- The CLI uses greedy decoding with reasoning off. Each independent
  prompt resets history, recurrent state, convolution and raw indexer tail.
  Neither backend uses MTP in these Qwen4 measurements.

From `moe`, after building, run the local checks with the GPU free.

~~~powershell
$env:WARP_TEST_Q4_HEADER = $body
$env:WARP_TEST_Q4_TABLE = $table
cargo +stable-x86_64-pc-windows-gnu test --offline --features qwen4 -- --include-ignored --test-threads=1
python -B research/qwen4/smoke.py --tokens 64
~~~

For this test suite, `$body` must refer to the complete first shard. The
optional GPU projection benchmark reads the vocabulary weights from it. The smoke script checks
arithmetic, prompt lengths, a 64-token coding fixture and deterministic replay
after independent resets. Use `--reference` with a llama.cpp completion JSON containing the greedy
coding token IDs. It compares the emitted IDs without executing model output.

## Long context probes

~~~powershell
.\start-pascal-qwen4.bat --ctx 102400 --batch 128 --probe 30000,50000,100000 -n 97
~~~

The ten attention layers retain every FP16 key and value. At 100,000
positions that uses 1,953 MiB, plus 122 MiB for FP32 pooled keys.
Every four raw indexer keys are averaged before normalization and
partial rotary embedding. Each query scores all completed groups,
retains the 512 highest scores and includes the incomplete group.
The first exclusion occurs at position 2,052 counting from one.
The GPU uses radix selection with lower group numbers winning ties.
It gathers in chronological order and reuses score storage across layers.
No sliding window or additional weight or KV quantization is applied.

The probe reads a deterministic synthetic maintenance archive with a
recovery phrase near the start. At each exact token count it asks for that
phrase and a Python function. A checkpoint saves the recurrent state,
convolution history, lookup history and unfinished groups. Complete pools
and KV entries are append-only, so rewinding the visible length is enough.
The next measurement continues the archive without any prior test reply.

Prompt time includes SSD lookup and the first prediction, excludes model
load, corpus tokenization, validation and checkpoints, and counts the
shared prefix once per reported depth. Decode measures up to 96 subsequent
greedy steps. Validation replays the question sequentially from each
checkpoint and compares all logits. This checks batch consistency, not
equivalence to another runtime or general retrieval accuracy.

### P4000 measurements

A single 102,400-position allocation used five GPU expert layers, 35 CPU
expert layers, eight CPU threads, batch 128 and the original compact
output head. The two GGUF files were on separate drives. Startup took
40.29 s on this run. Builds and browser tests overlapped some prompt
chunks. Each reply used 96 timed decode steps after the first prediction.

| Prompt tokens | Prompt time | Prompt tok/s | Decode tok/s | Phrase | Differing logits |
|---:|---:|---:|---:|---|---:|
| 30,000 | 510.10 s | 58.81 | 14.85 | Correct | 0 |
| 50,000 | 854.80 s | 58.49 | 15.68 | Correct | 0 |
| 100,000 | 1,739.80 s | 57.48 | 15.71 | Correct | 0 |

All three responses started with the expected phrase and supplied a
frequency-counting function. The cap cut off the explanations. The
50-token question was replayed after each branch, with 248,320 finite
logits matching bit for bit each time. These are single observations
at each depth, not independent cold loads. The shorter coding baseline
used a different expert split. Reproduce the original head for this
table by setting `WARP_Q4_COMPACT_HEAD=1`. The new layout below was
measured separately and no estimated speedup is included here.

## Batched prefill

The Qwen4 launcher accepts `--batch` in the range 1 through 256. The
default is 128. Use 1 for sequential processing. Lower the batch size
to save VRAM. This setting is independent of the context limit.
The scratch allocation scales with the batch size and the
loader can reduce a single requested batch if memory is tight. A sweep
requires enough memory for the largest requested batch.

Each chunk runs layer by layer. Q8_0 matrices use a four-row, eight-token
CUDA tile with the same DP4A reduction order as the single-token path.
Four tokens routed to the same CPU expert can share one AVX2 unpack of
the weights and scales. Each token retains its own accumulation and
routing weights. The CPU merge preserves the original worker order for
all supported thread counts. The recurrent scan consumes only real
positions. Attention applies the causal boundary separately to each
query, and the lookup convolution carries its last nine rows between
chunks. Only the last prompt position needs a vocabulary projection.

To compare schedules in a single process, run from `moe` after building.

~~~powershell
python -B research/qwen4/bench.py --batch 1,128,256 --repeat 1
python -B research/qwen4/bench.py --batch 128 --paired-code --repeat 6
~~~

The first command checks arithmetic, Python code and a 901-token manifest
lookup. It verifies the recurrent state, nine convolution history rows,
live FP16 KV entries, four residual streams and all vocabulary logits
bit for bit against the first batch size. It also compares the generated
IDs and checks the answers. State readback is outside timed sections.
The second command alternates two generation graphs on the Python task.
It discards one warm-up pair and checks state both before and after
generation. The commands overwrite `target/q4-bench.log` and
`target/q4-paired.log`, respectively. Pass
`--log PATH` with the original options to reanalyze a saved log.

For custom prompts, pass `--batch 1,128` or `--compare-decode` to the
launcher with `-p` or `--file`. These compare greedy IDs. Set
`$env:WARP_Q4_VERIFY = '1'` to include the state comparisons. They require
additional host memory. Set `$env:WARP_Q4_UNFUSED = '1'` to run the original
generation graph alone. Clear either override with `Remove-Item` on the
corresponding environment variable.

### Prefill measurements on the Quadro P4000

Each row below is one prompt in a single resident session with eight CPU
threads and nine GPU expert layers. Batch sizes ran in ascending order,
so later passes can benefit from warm file caches. Loading took 274 s
and is excluded. Times include the first output projection.

| Prompt | Sequential tok/s | Batch 128 tok/s | Batch 256 tok/s | Sequential → 128 elapsed |
|---|---:|---:|---:|---:|
| Arithmetic, 39 tokens | 16.05 | 63.33 | 57.93 | 2.430 → 0.616 s |
| Python, 43 tokens | 19.04 | 60.94 | 61.20 | 2.259 → 0.706 s |
| Manifest, 901 tokens | 20.30 | 65.27 | 65.70 | 44.374 → 13.804 s |

The manifest produced `sunflower` in all three runs. The 901-token
comparison covered 21,409,280 32-bit words of state and logits per
schedule. All matched the sequential run. The Python task also matched
the 64-token Vulkan fixture. These checks cover these prompts and
hardware only.

The loader reserved 129 MiB for batch 128 or 257 MiB for batch 256.
The manifest used an estimated 135.11 MiB of CPU expert weights per
token at batch 128 and 126.16 MiB at batch 256, compared with 445.50 MiB
sequentially. The estimate counts one pass per expert group and excludes
cache effects. The larger batch saved 0.089 s, so 128 remains the default.
Both batch sizes fit the full 43-token prompt in one chunk.

### CPU group width

The default reduces four independent integer dot products together with
AVX2, retaining the original FP32 operation order. For a paired timing run,
use the release-mode Rust test `bench_four` with `--ignored --nocapture`.
On the i7-7820HQ the synthetic Q4_K, Q5_K and IQ4_XS projections took
1.873, 2.105 and 3.820 ms, down from 2.185, 2.670 and 4.132 ms.
All output bits matched. These are kernel timings only.

Set `WARP_Q4_WIDE=1` before starting the Qwen4 worker to let eight
tokens share a weight block. The ignored `bench_group_width` test uses
real weights from four layers with synthetic 128-token routing. Wider
groups reduced estimated reads per layer from 4.86 to 4.41 MiB/token.
They won two of four paired runs, so four remains the default. The
`grouped_expert_parity` test checks 13 rows against single-token experts
with 1, 3, 4 and 8 CPU threads.

### Resident HTTP benchmarks

Run `python -B research/qwen4/live_bench.py` from `moe` on an idle
32,768-token worker. It replaces the current prefix. These measurements
used 32 CPU and eight GPU expert layers, eight CPU threads and batch 128.
Each pass alternates a 901-token retrieval prompt with a 43-token Python
request producing 64 tokens. The table reports medians of four pairs
after one warm-up pair. Cached input was zero for each request.

| Worker | Load (s) | Retrieval prefill (tok/s) | Python decode (tok/s) |
|---|---:|---:|---:|
| Earlier worker, body on HDD | 296.42 | 63.27 | 18.13 |
| Vector reduction, both shards on SSD | 65.33 | 63.02 | 16.48 |
| Same SSD worker, second pass | already loaded | 66.96 | 18.76 |

Both answer hashes matched across every pass. Startup includes warming
14,992 MiB of CPU weights. Windows file caching and other workloads were
uncontrolled. The load measurements are single observations. The spread
across the SSD passes is larger than the difference from baseline, so
these runs do not establish a steady-state throughput improvement.

### Generation after prefill

The optimized graph packs activations as it computes them and combines
the routed sum, shared expert and residual update. It keeps the original
weight formats and FP32 reduction order. Startup now includes a sequential
read of the 273 MiB input embedding when the CPU preload budget allows.
This helps avoid a random HDD read on an unfamiliar token. It does not
preload the large lookup shard.

With 128-token chunks on the 43-token coding fixture, both graphs ran
in the same process. After the warm-up pair the test reversed the run
order each round. The rate is 378 timed generation steps divided by total
generation time per graph. The first output token is part of prompt timing.

| Graph | Warm decode tok/s by round | Pooled tok/s |
|---|---|---:|
| Original | 18.95, 18.92, 18.96, 19.03, 19.09, 18.46 | 18.90 |
| Fused, default | 18.98, 19.47, 19.45, 19.41, 19.20, 19.39 | **19.32** |

All six measured pairs and the warm-up matched the reference token IDs
and each other's state after prefill and generation. Fusion improved
pooled generation by 2.2% in this test. The original and fused graphs
share the batched prompt kernels. Prompt timing varies across runs.
These measurements do not cover long-context sparse attention.

## Initial P4000 results

For the 43-token Python prompt in [smoke.py](smoke.py), the two engines
produced the same 64 greedy IDs. Generation rates count the 63 steps
after the first token. The native timings include console output. Prompt
timing includes the first vocabulary projection. Startup is separate.

| Engine | Prompt tok/s | Decode tok/s |
|---|---:|---:|
| llama.cpp Vulkan, one warmed completion | 13.23 | 9.10 |
| WarpDrive61 compact, median of four completions | 19.09 | 16.79 |
| WarpDrive61 expanded, median of four completions | 20.85 | 18.90 |

Both native runs used eight CPU threads and nine GPU expert layers.
Compact generation rates were 15.23, 16.17, 17.46 and 17.41 tok/s.
Expanded rates were 16.41, 18.92, 19.07 and 18.87 tok/s. The runs had
different disk activity. Use the isolated test below to assess the layout
change. The output projection runs only once during prompt processing.
The reference server used temperature zero, no prompt reuse and three token
probabilities per step. The native CLI returned only the greedy ID.
This compares local configurations on a single prompt. It does not establish
general quality equivalence or a long-context speedup.

The split files took 224 s to load in the first successful run and 447 s
during the compact comparison with competing writes on F:. The expanded
run took 275 s to load after the writes stopped. Keep the CLI open for repeated prompts. With a 96-token cap the first run completed
both functions. The character finder passed ten examples, and the prime
checker agreed with trial division on integers from −10 through 1,000.
The 64-token timing cap deliberately cuts off the longer function.

### Q6_K vocabulary layout

The default now groups eight signed six-bit values per warp lane,
split into a 32-bit plane and a 16-bit plane. The original scales and
FP32 reduction order stay unchanged. This preserves the 210 bytes per
block in Q6_K and avoids 121.25 MiB of extra VRAM for the expanded byte
layout. The GGUF on disk stays intact. Set `$env:WARP_Q4_COMPACT_HEAD = '1'`
to force the original layout. Clear the override with
`Remove-Item Env:WARP_Q4_COMPACT_HEAD`.

For an isolated comparison with the GPU free, run this from `moe` after
setting `$env:WARP_TEST_Q4_HEADER` as above.

~~~powershell
cargo +stable-x86_64-pc-windows-gnu test --offline --features qwen4 pascal_head_benchmark -- --ignored --nocapture
~~~

The test compares all 248,320 logits bit for bit on ten deterministic
vectors. It rotates kernel order, discards the first round and reports
the median of nine batches of ten launches per kernel. Upload and packing
are excluded. On this P4000 the original compact kernel took 7.235 ms,
the expanded kernel 3.898 ms and the new six-bit kernel 3.856 ms.
Both candidates matched all 2,483,200 reference values.

With the six-bit layout and an 8,192-position allocation, the CLI selected
nine GPU expert layers. The four short coding runs in `smoke.py --tokens 64`
had median prompt throughput of 55.87 tok/s and median decode of 18.17
tok/s. All 64 generated coding IDs matched the saved reference. This test
does not demonstrate an end-to-end speedup over the old expanded head.
The 32,768-position browser worker selected eight GPU layers and took
265.34 s to load from the split drives during the live test.
The separate argmax kernel took about 0.02 ms, so fusing
it would save little on this card.

## Where to optimize next

With the last nine expert layers on the GPU, the first 31 route eight
experts each on the CPU. Each selected expert reads two gate/up matrices
plus one down matrix. Each matrix contains 2,048 × 512 weights.
At this quantization, the first eight layers read 1.75 MiB per selected
expert and the next 23 read 1.8125 MiB. This gives **445.5 MiB per step**
before cache reuse, or about **21.75 GiB/s at 50 tokens/s** for CPU routed
weights alone. These are format-based estimates. No hardware traffic
counters were used.

Measure the remaining critical path separately for CPU experts, shared GPU
projections, lookup misses and the output projection. For larger prompts,
compare the grouped CPU path against streaming expert weights to the GPU.
Verify the token fixture after each scheduling change.
For generation, compare expert cache hit rates and CPU time saved against
the cost of making room for cached rows on the GPU.

## Speculation experiment

Run python -B research/qwen4/speculation.py on the existing private Cyber
trace. Only aggregate statistics belong in source control. The 256-step
trace contains 36 CPU expert layers. Each sliding window counts distinct
(layer, expert) pairs. Assume equal bytes per pair and perfect reuse in
one grouped verification. Draft errors can cause different routes.

| Draft steps | Reads relative to one step | Ideal saving per token | Conditional acceptance needed |
|---:|---:|---:|---:|
| 1 | 1.641 | 18.0% | 64.1% |
| 2 | 2.199 | 26.7% | 70.4% |
| 3 | 2.701 | 32.5% | 74.2% |
| 4 | 3.168 | 36.6% | 77.0% |

These thresholds solve 1 + p + ... + p^draft = relative reads, ignoring
draft time, compute, synchronization, state restore and all non-expert costs.
They describe traffic only. No speedup has been measured. Compare with
[expert-byte modeling](https://arxiv.org/abs/2610.34440) and
[offloaded verification](https://arxiv.org/abs/2610.15417).

Start with one greedy MTP proposal, plus a separate prompt-copy source for
edits. Group verification by expert, cache the exact state after the first
token and roll back the extra step on mismatch. That includes the DeltaNet
state, PLE token and convolution histories, KV cursor, partially pooled keys
and MTP state. For a safe first implementation allow no sampling. Check token
and state equality against sequential decode through EOS and context bounds.
Log actual accepted tokens, distinct expert bytes and elapsed time with
drafting and rollback included. Disable drafting when its rolling time per
committed token exceeds plain decode. Keep ordinary throughput separate.
