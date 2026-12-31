# WarpDrive61 Systems Paper & Reproducibility Artifact

**Title:** *WarpDrive61: Sharing KV Memory with MoE Experts and Fast Recurrent Rollback on an 8 GiB Pascal Laptop*
**Author:** Rafsan Riasat
**DOI (Preprint & Artifact `v1.0-paper`):** [10.5281/zenodo.25839284](https://doi.org/10.5281/zenodo.25839284) (concept DOI: [10.5281/zenodo.25839283](https://doi.org/10.5281/zenodo.25839283))
**License:** MIT for code and manuscript artifacts (see root `LICENSE`; third-party GGUF weights and external `llama.cpp` binaries are governed by their respective licenses).

## Directory Layout

- `main.tex`, `refs.bib`, `main.pdf` — Two-column LaTeX manuscript (13 pages, 28/28 cited references, 0 overfull boxes) and compiled PDF.
- `warpdrive61_arxiv_src.zip` — Verified standalone arXiv source archive (`main.tex`, `refs.bib`, `main.bbl`, `figures/*.pdf`; offline compile produces 13/13 pixel-identical pages).
- `figures/generate_figures.py` — Strictly data-driven figure & ledger generator (zero hardcoded constants, zero silent v1 fallback; accepts `--data-dir`, `--out-dir`, `--ledger-out`, emits full-precision `computed_exhibits.json` plus all 5 print-scale vector figures at `>= 7.27 pt` effective print lettering).
- `bench/` — Non-destructive benchmark harnesses (`run_clean_v2.py`, `compare_llamacpp.py`, `run_phase2_ablations.py`, `roofline_bench.py`, `summarize_clean_v2.py`) with `--out-dir` and `--overwrite` guards protecting frozen archives.
- `data/clean_v2/` — Frozen prompts (`prompts/*.txt`), SHA-256 hardware/GGUF/binary `manifest.json`, matched 72,386-token and 80K runs, elastic single-toggle runs, OFAT v2 sweeps, unmixed direct rollback timings, and full-precision `computed_exhibits.json`.
- `data/phase1/`, `data/phase2/` — Archived calibrated `llama.cpp` build 13171 server logs, roofline microbenchmarks, 9-step ablations, cumulative 50K–119.9K probe logs, and archived §5.6 profile logs (`data/phase2/profiles/`).
- `reproduce.ps1` — Non-destructive reproduction harness routing fresh GPU runs into `data/repro_runs/<RunTag>/`, with per-command exit checks, env restoration, shard propagation, and `-DryRun`.

## Quick Reproduction

```powershell
# Inspect resolved commands, binary SHA-256, and non-destructive output roots without running benchmarks
.\paper\reproduce.ps1 -Stage all -DryRun

# CPU-only: regenerate computed_exhibits.json, all 5 figures, and compile paper/main.pdf from frozen data
.\paper\reproduce.ps1 -Stage paper

# Full non-destructive GPU rerun (writes to paper/data/repro_runs/<RunTag>/ without touching frozen archives)
.\paper\reproduce.ps1 -Stage clean-v2
```
