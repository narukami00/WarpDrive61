# Qwen4 port and experiment log

## Selected model

[Huihui UD-Q4_K_S](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/main/unsloth/UD-Q4_K_S)
is the requested uncensored candidate. [Pinned checksums](huihui.json) differ
from standard Unsloth on shard 1 only. The publisher describes a modification
of layers 3 through 31. The effect on tool reliability is unknown.

- Body, 22,655,508,576 bytes, in F:/AI Models/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF.
- Lookup table, 11,520,258,240 bytes, under the same relative path in
  %USERPROFILE%/.lmstudio/models on the SSD.
- Files have a .part suffix until the background transfer validates SHA-256.
  Keep the files immutable while mapped. This layout requires explicit paths.
  LM Studio may not discover a pair split between disks.

Run python -B research/qwen4/status.py from moe for transfer progress. Exit code 1 means at least one path is still pending.

From the moe directory after download, inspect the pair without GPU execution.

~~~powershell
$rel = 'huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF'
$folder = Join-Path 'F:/AI Models' $rel
$body = Join-Path $folder 'Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf'
$table = Join-Path "$env:USERPROFILE/.lmstudio/models/$rel" 'Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf'
python -B research/qwen4/plan.py --variant huihui --folder $folder --table $table --verify
.\target\release\warp-moe.exe --model $body --inspect-qwen4 $table
~~~

The Rust inspection path checks directory structure, dimensions, offsets and
expert encodings. The optional Python verification reads both files to check
the publisher hashes. A truncated shard should fail inspection. The HTTP worker has its own model-specific state and remains on Cyber.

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

## Native short-context CLI

From the repository root, build once and keep the terminal open to avoid
repeated HDD loads. The launcher uses the split paths above. It builds on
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
all but the final output token must fit in 2,048 positions.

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
- At most 512 complete four-token pools fit in this window. All are visible
  along with the causal tail. The indexer score kernel is tested separately.
  Longer contexts require pooled keys, top-k selection and sparse attention.
- Generation is greedy, with reasoning off. Each prompt resets recurrent
  and convolution state. Prompt computation still advances one token at a
  time. The browser, Pi and HTTP worker remain on Cyber. MTP is disabled.

From `moe`, after building, run the local checks with the GPU free.

~~~powershell
$env:WARP_TEST_Q4_HEADER = $body
cargo +stable-x86_64-pc-windows-gnu test --offline --features qwen4 -- --include-ignored --test-threads=1
python -B research/qwen4/smoke.py --tokens 64
~~~

For this test suite, `$body` must refer to the complete first shard. The
optional GPU projection benchmark reads the vocabulary weights from it. The smoke script checks
arithmetic, prompt lengths, a 64-token coding fixture and deterministic replay
after independent resets. Use `--reference` with a llama.cpp completion JSON containing the greedy
coding token IDs. It compares the emitted IDs without executing model output.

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

The loader chooses expert placement first. If another 121.25 MiB fits
within the device budget, it unpacks each six-bit weight into a signed
byte and groups the original signed scales by warp lane. The half scales
and FP32 reduction order stay unchanged. The GGUF on disk stays intact.
Set `$env:WARP_Q4_COMPACT_HEAD = '1'` before launching to force the smaller
layout. Clear the override with `Remove-Item Env:WARP_Q4_COMPACT_HEAD`.

For an isolated comparison with the GPU free, run this from `moe` after
setting `$env:WARP_TEST_Q4_HEADER` as above.

~~~powershell
cargo +stable-x86_64-pc-windows-gnu test --offline --features qwen4 pascal_head_benchmark -- --ignored --nocapture
~~~

The test compares all 248,320 logits bit for bit on ten deterministic
vectors. It alternates kernel order, discards the first pair and reports
the median of nine batches of ten launches per kernel. Upload and packing
are excluded. On this P4000 the compact kernel took 7.242 ms and the
expanded kernel took 3.906 ms. All 2,483,200 comparisons matched.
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

Measure the critical path separately for CPU experts, shared GPU projections,
lookup misses and the output projection. For prompt processing, the first
candidate is grouping tokens by expert while preserving causal order in the
recurrent blocks. Verify the token fixture after each scheduling change.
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
