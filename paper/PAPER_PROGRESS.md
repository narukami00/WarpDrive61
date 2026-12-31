# WarpDrive61 Publication Pipeline — Round-3 Release-Ready Progress

**Status:** Camera-ready v4 complete (all Round-3 P0/P1/P2 findings resolved: Copy-only `F=1,509`, `.gitattributes` byte preservation, `.gitignore` 4 phase-2 logs included, historical `112 MiB` reserve pinned in `run_clean_v2.py`, strict cohort capacity/cardinality fault-injection validation `6/6 PASS`, redesigned Fig. 2, inline `Matched 72.4K PP` inset in Fig. 5, `>= 7.20 pt` on EVERY page including all table notes, and clean Windows `core.autocrlf=true` checkout verified `6/6` prompts + `4/4` logs).

## Release Digests (v4.1 — Final Preprint & Zenodo Release Ready)

- **`paper/main.pdf`** (13 pages, 28/28 cited BibTeX entries, 0 overfull boxes, 0 undefined references, **every text span >= 7.20 pt across all 13 pages**, balanced 2-column Page 13 references):
  - SHA-256: `916A92456C249300AF49ADE94F120B3EE7BEB1D3FD6890BF8254FEE5D83D386F`
- **`paper/warpdrive61_arxiv_src.zip`** (8 members, verified offline standalone Tectonic compile, `13/13` pixel-identical pages):
  - SHA-256: `623E9DA696387E84BC04E7F108B894D99F61C512514CFBE07900DDEC3F47B454`
- **`paper/data/clean_v2/computed_exhibits.json`** (full-precision unrounded ledger, Copy-only `fixed_cap=1509`, sanitized `192.192 GB/s` peak, 7/7 fault-injection checks rejected including missing `hot` telemetry):
  - SHA-256: `8239228514F33450EC9169F3302500B58EA3A79F8AE816AB89DAC8D75F440A0C`

## Completed Deliverables

1. **Round-1 Engine Fixes & Direct Instrumentation (`moe/src/qwen4/decode/`):**
   - `mtp.rs`: Fixed draft KV cursor over-advance and 2,048-wrap bug (`commit_kv_len` + unit test `mtp_commit_cursor_bounds_and_wrap`).
   - `decode.rs`: Raised default MTP-enabled `HotCache` reserve from `112 MiB` to `256 MiB` (`WARP_Q4_HOT_RESERVE_MIB` override), keeping sampled global free VRAM `>= 128 MiB` at 80K and `>= 129 MiB` at 120K across all 4 `VerifyGraph` captures.
   - `copy.rs`, `hot.rs`, `decode.rs`: Opt-in `WARP_Q4_REWIND_TIMES=1`, `WARP_Q4_HOT_STATS=1`, `WARP_Q4_MEM_LOG=1`, `WARP_Q4_COLD_RESET=1`; 24/24 executed CPU tests pass (25 ignored opt-in GPU tests; P4000 opt-in `hot_verify_v4_parity_and_bench` independently passed).

2. **Round-2 P0 Blocker Resolutions (All 7/7 Resolved):**
   - **P0 #1 (72,386-token timing boundaries):** Uniform engine-internal `PP`, `TG`, and `PP+TG` times reported across Table 5 and Fig. 1b (`601.65 / 634.15 / 243.39 / 248.74 s`), HTTP client walls (`601.72 / 634.22 s`) footnoted separately, `97 vs 96` IDs (`96 vs 95` transitions), `n_slots=4`, legacy `F=1,481` Spec, and exact `217,749 B (212.65 KiB)` body disclosed explicitly.
   - **P0 #2 (Unmixed rollback cohorts):** Eliminated `N=147` pooling completely; Table 8 and Fig. 5b report matched `F=1,481` (`N=29`, `2.38–3.19 ms` vs `40.18–80.05 ms`, `17.1×–27.6×` paired median ratio) and standalone post-fix `F=1,402` (`256 MiB`, `N=129`, `2.29–3.02 ms`, max `3.96 ms`) separately, with exact nearest-rank p95 formula, per-bin counts `k`, and incidental slow-path warming noted.
   - **P0 #3 (Unmixed speculation decomposition & end-to-end `PP+TG`):** Fixed MTP-only v2 (`F=1,402`) ranges (`6.52/19.11`, `26.85/30.41`, `31.67/35.60`, `50.56/53.90`); added speculative PP and per-request `PP+TG` medians to Table 4 exposing `+92%` (`mixed`) and `+101%` (`source`) internal time regressions alongside `5%` (`code`), `19%` (`novel`), and `27%` (`edit`) end-to-end wins; corrected `llama.cpp` combo `edit` draft count (`58/58` vs `47/47`).
   - **P0 #4 (VRAM accounting & causality):** Dense aligned resident total corrected to `2,324.3 MiB`, Table 2 split into allocation requests vs sampled global `cuMemGetInfo` snapshots vs theoretical `H=0` ceilings, unsubstantiated `"zero-spill"` / WDDM causal spike attribution removed.
   - **P0 #5 (OFAT v2 & Elastic isolation):** Scoped `>= 104 MiB` free VRAM strictly to the 3 speculative OFAT families (disclosing `0 MiB` at ordinary `p=60%`), corrected `W=512` `source` warmup to `212.65 ms`, and framed Table 6 (`n=1`, legacy `112 MiB` reserve) as descriptive single-toggle evidence with `(ON)` headers and `80K code` hit% dip noted.
   - **P0 #6 (Non-destructive reproduction & strict figure pipeline):** Hardened `reproduce.ps1` (fresh `repro_runs/<RunTag>/`, `post-fix` stage, `-DryRun`, exit-code checks, env restoration & shard propagation), `roofline_bench.py`, `run_phase2_ablations.py`, `run_clean_v2.py` (SHA-256 frozen prompt verification + `--overwrite` guard), `compare_llamacpp.py`, and `generate_figures.py` (zero silent v1 fallback, zero hardcoded benchmark constants, full-precision ledger). Archived `runP_profile80k.log` and `runW1_k4_w256.log` under `paper/data/phase2/profiles/`.
   - **P0 #7 (Argmax tie rule, chunk-aligned `W`, & verification scope):** Replaced lowest-ID argmax claim with deterministic reduction-order tie breaking, explained chunk-aligned `W` warmup mechanics, corrected Table 3 (`24/24 pass, 25 ignored`; grouped hot gate/up/down vs `v4`), and corrected QSA to **Qwen Sparse Attention**.

3. **Graphics, Bibliography & Pagination Polish:**
   - Rebuilt all 5 figures (`>= 7.27 pt` effective post-inclusion font sizes), fixed Fig. 2 exact-flow semantics, fixed Fig. 3 spine clearance, fixed Fig. 4 labels/ticks/colors, added all 9 Table 1 paths + unmixed rollback cohorts in Fig. 5.
   - Fixed `refs.bib` (`Youbi Idrissi, Badr`, VAMP title, Fiddler ICLR 2025, Pascal Tuning Guide), cited `FlashAttention` (`28/28` printed BibTeX entries, zero orphans), deepened Related Work against VAMP/ReFrame/Fiddler/HybriMoE/Apex/ReplaySSM/TurboDecode/FlashSampling, and achieved balanced 2-column Page 13 references with zero split entries.
