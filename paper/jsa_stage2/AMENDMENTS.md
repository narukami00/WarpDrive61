# WarpDrive61 JSA Stage 2 — Protocol Amendments & Incident Log

This ledger distinguishes **pre-measurement prospective amendments** (A1–A3, dated before Process 1 launched at `2027-01-01T01:13:32Z`), **post-launch execution incidents** (A4, dated after invalid Experiment B attempt `a1` ended and before clean attempt `a2` launched at `2027-01-01T05:14:09Z`), and **post-collection analysis/validation maintenance** (A5). Note that the Stage 2 contract packet (`schedule.csv`, `inputs.json`, `telemetry-fields.csv`) was preserved and hashed locally prior to `p01` as an internal pre-measurement plan; no external third-party timestamped registration receipt was created before launch (`manifest.jsonl` records `registration_uri: null`).

---

## Part I — Pre-Measurement Prospective Amendments (2027-01-01T01:10Z, Before `p01`)

### Amendment A1 — Windows 10 WDDM Idle Gate Normalization
- **Observation during Gate 0 pre-flight:** On the Quadro P4000 mobile under Windows 10 WDDM with the desktop display active, a 15-second pure-idle measurement (`P8` at `139 MHz`, `5.48 W / 100 W`, `38 °C`, zero CUDA compute processes) reported raw `nvidia-smi` `utilization.gpu = 6–8%` (`avg 8.0%`) due to 60 Hz DWM desktop compositing running at the 9× downclocked `139 MHz` idle frequency, and `nvidia-smi --query-compute-apps` listed WDDM `C+G` desktop shell apps (`SearchApp`, `LockApp`, `WindowsTerminal`, `Antigravity`) with `[N/A]` memory.
- **Prospective change:**
  1. `query_gpu_compute_apps()` parses the `nvidia-smi` process table and filters strictly for pure `C` (Compute) processes (excluding our target PID).
  2. `wait_for_idle_gpu()` evaluates clock-normalized GPU utilization `util * (graphics_mhz / 1252.0) <= 5.0%` AND `avg_power_W <= 12.0 W` AND `other_compute_apps == 0` AND `|temp_C - baseline_temp_C| <= 3.0 °C` over 60 seconds, logging both raw and clock-normalized utilization to the orchestrator stdout log (note: raw 60 s idle-gate series are not written to per-process `gpu_samples.jsonl`).

### Amendment A2 — Idle Baseline Temperature & Awake Guard
- **Recorded idle baseline:** `40.0 °C` (`±3.0 °C` window `37.0–43.0 °C`), covering observed cold idle (`38.0 °C`) and post-prefill laptop chassis idle equilibrium (`41–43 °C`).
- **Windows sleep guard:** `run_stage2.py` calls `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while the campaign runs and restores `ES_CONTINUOUS` on exit so Windows never enters standby mid-block.

### Amendment A3 — Experiment D `llama-server.exe` b13171 Input-ID Audit Protocol
- **Observation during Gate 0 pilot (`gate0_v2/p905_llama_std`):** Pinned stock `llama-server.exe` b13171 (`88405c1af`, `llama-server-impl.dll` SHA-256 `a8ab4e81483359fd9a684af64518026caf326c4ed0afbf67f36d6753b15b2a33`) supports `"return_tokens": true` returning raw generated `tokens` directly, exact `tokens_evaluated`, exact `stop_type`/`truncated`/`cache_n`, and verified `N - 1` transition timing (`predicted_ms / predicted_per_token_ms = predicted_n - 1`), while `/tokenize` on the live server matched WarpDrive61's `input_ids.bin` byte-for-byte (`43/43`). However, `/completion` echoes a string `"prompt"` rather than an internal evaluated input-ID array.
- **Prospective change:** Preserve the exact unmodified stock b13171 binary for all 8 timed llama.cpp runs in Experiment D, log `/tokenize` + `tokens_evaluated` on every run, and execute a separate untimed post-D observational twin on `needle50k` comparing `POST /completion` with `"prompt": format_qwen4_off(body)` vs `"prompt": <exact 72,386 u32 IDs>` on the standard server. Note: this twin establishes output agreement for that standard-server check and does not dump internal evaluation buffers for all 8 timed runs or MTP.

---

## Part II — Post-Launch Execution Incident (2027-01-01T05:12Z, Between Exp B `a1` and `a2`)

### Amendment A4 — Experiment B Attempt `a1` Orchestrator Arm-Name Defect & Full Clean Restart `a2`
- **Incident discovered during immediate post-Exp-B audit (`2027-01-01T05:12Z`):** In `run_stage2.py:161` (`build_warp_spec`), `is_ord = arm in ("ord", "warp_ord")` did not match `schedule.csv`'s literal string `"ordinary"` used for Experiment B. Consequently, all 18 `ordinary` processes in attempt `a1` (`p21`–`p56`, ending `05:09:58Z`) erroneously launched with `WARP_Q4_SPEC=1, WARP_Q4_MTP=4, WARP_Q4_MTP_WARM=256` instead of `0`. Experiment A (`off`/`on`), Experiment C (`trace`/`replay`), and Experiment D (`warp_ord`/`warp_spec`/`llama_std`/`llama_mtp`) were unaffected.
- **Remediation:**
  1. All 36 raw process directories from invalid Exp B attempt `a1` (`p21`–`p56`) are preserved verbatim without modification or deletion in `paper/jsa_stage2/runs/jsa_s2_v1_invalid_expB_a1_arm_bug/`.
  2. Patched `run_stage2.py` (`is_ord = arm in ("ordinary", "ord", "warp_ord")`), `analyze_stage2.py` (`arms.get("ordinary") or arms.get("ord")`), and strengthened `validate_run.py` to fail closed if `B/ordinary` or `D/warp_ord` enables speculation, MTP, or prompt-copy.
  3. Restarted all 36 processes of Experiment B (`p21`–`p56`) cleanly from scratch under `attempt_id = a2` (`05:14:09Z`–`06:35:27Z`) with zero splicing of `a1` runs.
  4. **Held-out disclosure:** Invalid attempt `a1` did execute held-out validation prompts (`hold_code`, `hold_edit`, `hold_source`) under `spec` without producing a valid `ordinary` contrast. Prompt hashes remained invariant across attempts and the prior `P <= 512` selector was never altered; however, file hashes alone cannot independently prove zero human inspection of `a1` speculative outputs.

---

## Part III — Post-Collection Analysis & Validator Maintenance (2027-01-01)

### Amendment A5 — Analysis Script Bugfixes, Provenance Archiving & Validator Hardening
- **`analyze_stage2.py` update:** The pre-measurement snapshot hashed in `manifest.jsonl` (`341077e183e753bb07912109db41ccb84afccfd7f288a9e049ba0e25cf7f0586`) had two non-statistical parsing bugs on Experiment B (`int(kv[0])` on string block IDs like `d1-64`, and `arms.get("ord")` instead of `"ordinary"`). Fixing those two lines yielded `cd7ea0ea8a59406095d6815917ca8e0e11657366ffe6ffe050573f322b69d74d`. Both the original snapshot (`provenance/analyze_stage2_orig_341077e1.py`) and unified diff (`provenance/analyze_stage2.diff`) are archived alongside `build_stage2_exhibits.py`.
- **`validate_run.py` hardening:** Updated to enforce exact 92-row schedule completeness by default (rejecting empty or partial campaign directories unless `--allow-partial` is explicit), enforce uniform per-experiment `attempt_id`, resolve `.bin` files strictly by local basename inside each validated directory (portable offline verification), and invoke Exp C 1-to-1 ordered token/event pair alignment across all 10 blocks.
