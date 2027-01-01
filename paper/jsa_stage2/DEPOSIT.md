# WarpDrive61 • JSA Stage 2 replication archive

This is a data and software package. Its primary test is offline reconstruction of the results. No GPU, network, model weights or Windows installation is required for that test. Use a short extraction path on Windows. The tested environment is Python 3.13.4 with NumPy 2.3.1 and Matplotlib 3.10.7. Install the pinned packages once, or use a pre-provisioned environment.

From the unpacked root run

    python -B paper/jsa_stage2/verify_deposit.py --figures

Omit --figures for numeric reconstruction alone. Verification reads checksums, checks the frozen protocol, exercises the validator, validates raw IDs and streams, and rebuilds both ledgers into a temporary directory. Only the explicit --figures option regenerates the six PDF plots in that temporary directory. To retain plots run

    python -B paper/jsa_stage2/generate_figures_s2.py --out-dir review-figures

## Reading the results

- paper/jsa_stage2/contract holds the internal prior plan and dated study design. The original title says preregistration. No third-party receipt is claimed. AMENDMENTS.md records A1–A5. See provenance/ for the historical parser and its two-line change. The current exhibit builder is a post-collection analysis.
- runs/jsa_s2_v1 contains 92 fresh launches. Use a2 for B and a1 otherwise. Count the 36 a1 B launches in the invalid directory only for incident provenance. Those 18 intended ordinary launches actually enabled speculation. Never pool their results. Both Gate 0 directories and three diagnostics are outside the campaign. Gate 0 v2 is the reported pilot. The unsuccessful state-digest diagnostic is retained. No primary trial was replaced because of a timing result.
- The contract lists 318 possible fields across record families. Unsupported values have reasons where recorded. Original raw prelaunch gate series, complete hardware counters and separately hashed tokenizer and layout exports are unavailable. Clock samples are periodic plus launch/exit. Timeline start uses launcher metadata where available. Kernel CPU seconds cannot identify the cause of a delay.
- analysis/computed_exhibits_s2.json and comparisons.jsonl contain derived results. The comparison file uses a separate analysis schema, identified by exp and keyed by block/workload or event position and ID digests, or by the two arms for D. It includes 40 A, 54 B, 800 C attempts, 10 C summaries and 6 D comparisons. Join to immutable input identities through schedule.csv and per-launch events. Negative time change favors treatment. Rates are transitions per second after the first emitted ID. Each .bin is a raw little-endian u32 token vector without headers. Pinned llama input arrays are tokenizer observations. The evaluation buffer was not exported.
- Scope a speedup to its timer. In C, synchronized recovery was 18.70× faster and the paired geometric full request took 8.54% longer with trace. The 80-event digest diagnostic failed despite greedy parity. In A, 53 occupied shrinks occurred in each juniper request, 57 per process. In B, all three individual speculative losses remain visible. In D, equal retrieval did not imply equal continuations.

## Export and licenses

Original observations stay private and untouched. Paths in exported copies use <HOME> and <ROOT>, with GPU, boot and power-profile identifiers pseudonymized. Nested captured JSON fields retain Windows separators. Use the process-local basename to locate ID files. Historic hashes embedded in process logs refer to the private originals. TRANSFORMATIONS.json maps original and sanitized hashes by path. SHA256SUMS covers the unpacked public files except itself. The mapping documents provenance and cannot reconstruct redacted values.

The MIT license in LICENSE applies to author-owned software, including code fragments in prompts. Rights-cleared author-owned research data are offered separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party rights and license notices remain with their owners. No model, executable, CUDA library, accepted manuscript or article PDF is licensed or supplied by this archive. See paper/jsa_stage2/UPSTREAM_ACQUISITION.md. The earlier [Stage 1 report](https://doi.org/10.5281/zenodo.25839284) is a separate record.

