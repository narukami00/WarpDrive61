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
the publisher hashes. A truncated shard should fail inspection. No new
model is registered with the HTTP server until generation works.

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
messages still need wider fixture coverage. In the moe folder, run
python compile.py --qwen4 to compile the seven experimental kernels for
sm_61 into target/qwen4.cubin using NVRTC. This leaves the normal embedded
Cyber cubin untouched. The prototype includes stream normalization, low-rank
activation, mixing, residual addition, lookup gating, a dilated convolution
and tiled indexer scores. It has compiled but has never been launched.

Remaining work includes recurrent layout and gates, projections, rotary
indexer pooling, top-k and selected-row attention, GPU quantization,
graph wiring, state restore, logits and tool protocol.
Tests so far use headers and synthetic inputs only. No generation is enabled.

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
