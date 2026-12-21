# Qwen4-35B-A3B on the P4000

See the [port log](PORT.md) for current progress, selected Huihui files and tests.
The [Qwen4 CLI](PORT.md#native-cli) and [browser server](PORT.md#browser-and-api)
accept the split model and support [batched prefill](PORT.md#batched-prefill)
and [native sparse attention](PORT.md#long-context-probes).
The sections below record the initial planning
and hardware assumptions before the port.

## First experiment

Choose [UD-Q4_K_S](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_S)
for a quality-oriented port with a 21.10 GiB body, close in size to Cyber.
Get both files when ready. The included [inventory](inventory.json) records
decimal bytes and SHA-256 from the [pinned publisher metadata](https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/3260a77d6f04ad2a5b227b1915b6a1d148140fad?blobs=true).
All seven sampled variants have the same 10.73 GiB second shard by checksum.
Keep the original filenames and verify the revision before reusing a table.
A quant label alone cannot establish the per-tensor types or coding accuracy.

| Alternative | Body GiB | Why test it |
|---|---:|---|
| UD-Q4_K_M | 22.04 | Nearby quality comparator if room allows |
| UD-Q3_K_XL | 18.03 | Save 3.07 GiB if the body pages during decode. Check Q3_K kernel needs first |
| UD-IQ2_XXS | 11.06 | Historical LM Studio comparison. IQ expert types require separate work |

The machine has 32 GiB RAM and 8 GiB VRAM. C is SATA SSD and F is HDD.
At inspection C had 16.5 GiB free. Leave it alone until the Cyber move is
scheduled and its launcher path is updated. For the reference runtime,
prefer both files on SSD with enough OS headroom, or the body on F and a
verified SSD-backed table if split paths are supported. Keep the frequently
read body pages resident. Random cold HDD reads can dominate latency.
For Warp, accept two explicit paths. Map the table separately with no full
warm-up. Deduplicate and sort known prompt lookups by page, gather in a
bounded buffer and scatter to token order. For decode cache frequently
used rows and overlap CPU lookup with early GPU work. Profile hard faults,
cache hits and p95 token gaps before choosing a cache size.

## Offline tools

From this directory with Python 3.11 or later, run

~~~powershell
python -B plan.py
python -B sensitivity.py
python -B -m unittest test_plan
~~~

After obtaining the actual files, pass the directory containing both files
to plan.py with --folder and optionally --quant UD-Q4_K_S and --verify.
Header mode checks sizes and split metadata and reports routed tensor shapes.
Verification additionally reads every byte for SHA-256. The parser targets
trusted GGUF v3. We checked actual headers and synthetic inputs.
Compatibility still needs a complete tensor and numerical audit.

## Architecture and implementation order

[Official configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
and [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) describe 40
blocks, width 2048, 30 DeltaNet and 10 sparse attention layers, 8 of 256
routed experts plus a shared expert, width 512. Check the [conversion code](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen4exp.py)
and [reference graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp)
against the chosen revision. Unsloth describes the [lookup table](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
and its SSD placement.

1. Introduce a separate split loader and model profile. Validate all offsets,
   tensor spans, architecture, tokenizer and expert block encodings before
   allocating GPU memory. Cyber's graph requires separate gate, up and
   down in Q4_K through Q6_K. The CPU dot path also supports IQ4_XS. Dense projections assume Q8_0. Map mixed types
   explicitly. Keep the MTP head inactive for ordinary decode.
2. Capture token and tool-call fixtures from the official reference, including
   literal control-looking user text, Unicode and reasoning turns. Match IDs,
   stop rules and chat framing. Implement the n-gram lookup and convolution,
   four residual streams and rank-256 gates. Preserve rolling token history,
   convolution state, DeltaNet state and indexer tails across cache restore.
3. Compare one block at a time against a trusted reference. Reuse AVX2 expert
   workers, staged GPU uploads and grouped prompt routes only after checking
   layout, scales, routing and output. Record per-stage wall times separately
   from overlapping CPU work.
4. Prototype exact sparse attention. Pool groups of four, score pooled keys
   and reproduce the reference causal mask, tail handling and 512-block
   selection. Test 2047/2048/2049, partial groups and prompt splits. Tile
   query rows and keep a running top-k to avoid a full prompt score matrix.
   Share selected KV loads across grouped query heads. Do not evict old KV
   based on today's selection. At 100K, FP16 KV alone is 1953 MiB and one
   FP16 pooled-key copy costs 61 MiB. Also budget raw index keys, recurrent
   state, scratch, driver and display before placing GPU experts.
5. Only after parity, time CPU expert prefetch, GPU layer placement and
   attention separately. Use identical-state replay within Warp, compare
   logits and top-token agreement across engines with numerical tolerances.
   Test MTP separately after establishing ordinary generation.

## How to read the speed estimates

The saved OPTIMAL-CONFIG.md and START-OPTIMIZED.ps1 under the LM Studio
unsloth model directory describe Vulkan IQ2_XXS, six CPU threads, full dense
offload, 37 CPU expert layers, 512 MiB cache, Flash Attention, batch 2048,
ubatch 512 and mmap off. At 32K allocated and roughly 2K input the notes
report 95.8 prompt and 12.0 generation tokens/s. Recheck with the chosen
quant. Do not extrapolate a full 32K prompt from that measurement.

The [sensitivity calculation](sensitivity.py) combines different historical
Cyber profiles from [results](../../results/). It holds other work constant
and varies the fraction of dense attention time still needed plus an assumed
cost for new operations. For example, halving attention and adding 1 ms per
input token and 10 ms per generated token gives 221 prompt and 14.8 decode
tokens/s at 100K. These are illustrative budgets, not predictions. Disk
faults and slow quant kernels could push rates below the scenarios.
At 36 CPU layers, uniform Q4_K expert matrices imply 486 MiB of selected
weights per token before cache effects. Reaching 50 tokens/s requires
23.73 GiB/s for these reads alone. A routed model reads selected expert
slices, not the entire expert bank for every token.

## Once the GPU is free

- Record engine build, exact shard hashes, available memory, cache state,
  storage, thread count and placement. Reproduce the historical 2K input
  with 256 generated tokens at 8K and 32K limits. Compare the same Q4_K_S
  in both engines. Keep historical IQ2 results separate.
- Use actual tokenized prefixes of 8K, 30K, 50K and 100K plus reply headroom.
  Compare fresh prefill, shared-prefix follow-ups, first token latency, steady
  decode, p95 gaps, page faults and peak RAM/VRAM. Run one cold and three
  warm trials. Sweep 4/6/8 threads and batch size one variable at a time.
- Check useful quality against Cyber with the same prompts and output budgets.
  Include retrieval at multiple depths, a multi-file edit with tests, Pi tool
  argument validity, SVG and a Chrome-rendered 3D task with console and
  screenshot checks. Report first-pass success, repairs and elapsed time.
