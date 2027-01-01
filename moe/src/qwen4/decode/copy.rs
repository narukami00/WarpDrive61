//! Prompt-copy experiment for the standalone greedy CLI. The prompt supplies
//! candidates only. Every returned ID comes from the target vocabulary head.
use super::*;
use std::collections::HashMap;

const MIN_MATCH: usize = 5;
const MAX_MATCH: usize = 48;
const MAX_ROWS: usize = 32;
pub(super) const BACKUP: usize = (STATE + 10 * 8192 + 10 * 384) * 4;

pub(super) struct Copier {
    prompt: Vec<u32>,
    ends: HashMap<[u32; MIN_MATCH], Vec<usize>>,
    rows: usize,
    min_req: usize,
    proposed: usize,
    accepted: usize,
    attempts: usize,
    replays: usize,
    cooldown: usize,
}

impl Copier {
    pub(super) fn new(prompt: &[u32], rows: usize) -> Self {
        Self::with_min(prompt, rows, MIN_MATCH)
    }

    pub(super) fn with_min(prompt: &[u32], rows: usize, min_req: usize) -> Self {
        let mut ends: HashMap<_, Vec<_>> = HashMap::new();
        for (i, key) in prompt.windows(MIN_MATCH).enumerate() {
            let k: [u32; MIN_MATCH] = key.try_into().unwrap();
            ends.entry(k).or_default().push(i + MIN_MATCH);
        }
        Self {
            prompt: prompt.to_vec(),
            ends,
            rows,
            min_req: min_req.max(MIN_MATCH),
            proposed: 0,
            accepted: 0,
            attempts: 0,
            replays: 0,
            cooldown: 0,
        }
    }

    fn continuation(&self, output: &[u32], limit: usize) -> &[u32] {
        if limit < 2 || output.len() < self.min_req {
            return &[];
        }
        let key: &[u32; MIN_MATCH] = output.last_chunk().unwrap();
        let Some(ends) = self.ends.get(key) else {
            return &[];
        };
        let mut best = self.min_req - 1;
        let mut found = &[][..];
        // Prefer the latest match among equal-length prefixes. Cap the
        // search on highly repetitive inputs, never the model context.
        for &end in ends.iter().rev().take(64) {
            let len = self.prompt[..end]
                .iter()
                .rev()
                .zip(output.iter().rev())
                .take(MAX_MATCH)
                .take_while(|(a, b)| a == b)
                .count();
            if len <= best {
                continue;
            }
            let tail = &self.prompt[end..];
            let n = tail
                .iter()
                .take(limit - 1)
                .take_while(|&&id| id < 248044)
                .count();
            if n == 0 {
                continue;
            }
            best = len;
            found = &tail[..n];
        }
        found
    }

    /// Attempt prompt-copy speculation if a prompt continuation matches; returns None
    /// on cooldown or no match so a unified caller can fall back to blk.40 MTP drafting.
    pub(super) fn try_next(
        &mut self,
        r: &mut Runner,
        output: &[u32],
        remaining: usize,
    ) -> Option<Vec<u32>> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let t_copy = r.study.as_ref().map(|_| study::qpc_now());
        let draft = self.continuation(output, self.rows.min(remaining));
        if draft.is_empty() {
            return None;
        }
        let copy_draft_ns = t_copy.map_or(0, |t0| {
            study::qpc_delta_ns(t0, study::qpc_now(), study::qpc_freq())
        });
        let current = *output.last().unwrap();
        let mut inputs = Vec::with_capacity(draft.len() + 1);
        inputs.push(current);
        inputs.extend_from_slice(draft);
        if let Some(st) = r.study.as_mut() {
            st.req_draft_ns += copy_draft_ns;
            st.pending_source = "copy";
            st.pending_draft_ns = copy_draft_ns;
            st.pending_draft_cursor_start = r.mtp.as_ref().map(|m| m.kv_len() as u64);
            st.pending_mtp_commit = None;
        }
        let predictions = verify(r, &inputs);
        let proposed = draft.len();
        self.attempts += 1;
        self.proposed += proposed;
        self.accepted += predictions.len() - 1;
        if predictions.len() < inputs.len() {
            self.replays += 1;
            if predictions.len() <= 3 {
                self.cooldown = 8;
            }
        }
        Some(predictions)
    }

    pub(super) fn next(&mut self, r: &mut Runner, output: &[u32], remaining: usize) -> Vec<u32> {
        let current = *output.last().unwrap();
        self.try_next(r, output, remaining)
            .unwrap_or_else(|| vec![r.advance(current)])
    }

    pub(super) fn worker_block(
        &mut self,
        r: &mut Runner,
        output: &[u32],
        left: usize,
    ) -> Option<Vec<u32>> {
        // Require a longer match for the worker. Short formulaic chat
        // fragments rarely offset a rejected verification batch.
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        if self.attempts >= 2 && self.accepted < self.attempts * 3 {
            return None;
        }
        if output.len() < 8 || left < 4 {
            return None;
        }
        let key: &[u32; MIN_MATCH] = output.last_chunk().unwrap();
        if !self.ends.get(key).is_some_and(|ends| {
            ends.iter()
                .rev()
                .take(64)
                .any(|&end| end >= 8 && self.prompt[end - 8..end] == output[output.len() - 8..])
        }) {
            return None;
        }
        Some(self.next(r, output, left))
    }

    pub(super) fn report(&self) {
        eprintln!(
            "prompt-copy rows={} attempts={} accepted={}/{} replay={}",
            self.rows, self.attempts, self.accepted, self.proposed, self.replays
        );
    }
}

// Back up only non-append-only state on device. KV and completed pooled
// rows are masked by position. Speculative rows are overwritten on reuse.
// Store the snapshot in the unused end of the prefill arena. Neither the
// single-token graph nor the head uses this arena.
pub(super) fn checkpoint(r: &Runner, backup: u64, restore: bool) {
    let mut offset = backup;
    let mut transfer = |address, bytes| {
        if restore {
            r.g.copy(address, offset, bytes)
        } else {
            r.g.copy(offset, address, bytes)
        }
        offset += bytes as u64;
    };
    transfer(r.recurrent, STATE * 4);
    transfer(r.ple_state, 10 * 8192 * 4);
    if let Some(s) = &r.sparse {
        transfer(s.tail, 10 * 384 * 4);
    }
    debug_assert!(offset <= backup + BACKUP as u64);
}

// Reuse the tiled vocabulary weights across four positions. The residual
// rows remain at the front of the prefill workspace until all heads finish.
fn heads(r: &mut Runner, streams: u64, backup: u64, n: usize) -> (Vec<u32>, u64) {
    let b = n as u32;
    let mut p = streams + (n * 8192 * 4) as u64;
    let mut alloc = |width: usize| {
        let a = p;
        p += (n * width * 4).next_multiple_of(256) as u64;
        a
    };
    let xn = alloc(8192);
    let packed = alloc(2560);
    let gate = alloc(8192);
    let low = alloc(256);
    let act = alloc(256);
    let norm = alloc(2048);
    let results = alloc(2);
    let logits = alloc(248320);
    assert!(p <= backup);
    let g = &mut r.g;
    let w = &r.device;
    g.launch(
        "q4_stream_norm",
        4,
        b,
        256,
        &mut [streams, w["output_hc_norm.weight"], xn],
    );
    g.launch("quant_rows", b, 32, 256, &mut [xn, packed, 8192]);
    g.launch(
        "q4_mm8",
        4,
        b.div_ceil(8),
        128,
        &mut [w["output_hc_down.weight"], packed, low, 8192, 256, n as u64],
    );
    g.launch("q4_hc_low", 1, b, 256, &mut [low, act, 0]);
    g.launch("quant_rows", b, 1, 256, &mut [act, packed, 256]);
    g.launch(
        "q4_mm8",
        128,
        b.div_ceil(8),
        128,
        &mut [w["output_hc_up.weight"], packed, gate, 256, 8192, n as u64],
    );
    g.launch("q4_hc_mix", 8, b, 256, &mut [xn, gate, norm]);
    let (head_k, head_y) = match b {
        2 => ("q4_copy_head2", 1u32),
        3 => ("q4_copy_head3", 1u32),
        4 => ("q4_copy_head4", 1u32),
        5 => ("q4_copy_head5", 1u32),
        6 => ("q4_copy_head6", 1u32),
        7 => ("q4_copy_head7", 1u32),
        _ => ("q4_copy_head4", b.div_ceil(4)),
    };
    g.launch(
        head_k,
        248320 / 8,
        head_y,
        256,
        &mut [
            w["output.weight"],
            norm,
            logits,
            HEAD_BLOCKS as u64,
            n as u64,
        ],
    );
    for i in 0..n as u64 {
        g.launch(
            "argmax",
            1,
            1,
            1024,
            &mut [logits + i * 248320 * 4, results + i * 8, 248320],
        );
    }
    let mut top = vec![0.; n * 2];
    g.read(results, &mut top);
    let ids: Vec<_> = top
        .chunks_exact(2)
        .map(|pair| {
            assert!((0.0..248320.).contains(&pair[0]) && pair[1].is_finite());
            pair[0] as u32
        })
        .collect();
    if std::env::var_os("WARP_Q4_AUDIT_COPY").is_some() {
        let mut reference = vec![0.; 248320];
        let mut actual = vec![0.; 248320];
        for (i, id) in ids.iter().enumerate() {
            r.g.copy(r.streams, streams + (i * 8192 * 4) as u64, 8192 * 4);
            assert_eq!(*id, r.predict());
            r.g.read(r.logits, &mut reference);
            r.g.read(logits + (i * 248320 * 4) as u64, &mut actual);
            assert!(
                reference
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "candidate logit mismatch at row {i}"
            );
        }
        eprintln!("copy head audit: {n} rows matched all logits");
    }
    r.g.copy(r.logits, logits + ((n - 1) * 248320 * 4) as u64, 248320 * 4);
    (ids, logits)
}

struct VerifyTelemetry {
    proposal_source: &'static str,
    attempt: u64,
    occurrence: u64,
    start_offset: u64,
    draft_cursor_start: Option<u64>,
    draft_cursor_end: Option<u64>,
    n: u64,
    m: u64,
    accepted: u64,
    candidate_n: u64,
    candidate_sha256: String,
    committed_prefix_sha256: String,
    target_ids_sha256: String,
    recovery_path: &'static str,
    state_digest_before: Option<String>,
    state_digest_after: Option<String>,
    owner_digest_before: Option<String>,
    owner_digest_after: Option<String>,
    pre_sync_wait_ns: Option<u64>,
    checkpoint_bytes: u64,
    checkpoint_enqueue_ns: Option<u64>,
    checkpoint_device_ns: Option<u64>,
    trace_bytes: u64,
    draft_ns: u64,
    verification_ns: u64,
    recovery_ns: u64,
    recovery_end_sync_ns: Option<u64>,
    restore_device_ns: Option<u64>,
    replay_layers: u64,
    warm_rows_during_verify: u64,
    warm_rows_during_replay: u64,
    pump_ns: u64,
    accepted_all: bool,
    graph_used: bool,
    trace_recorded: bool,
    timing_valid: bool,
}

fn record_verify_event(r: &mut Runner, ev: VerifyTelemetry) {
    let Some(st) = r.study.as_mut() else {
        return;
    };
    st.req_verify_ns += ev.verification_ns;
    st.req_rewind_ns += ev.recovery_ns;
    if !ev.accepted_all {
        st.req_rejections += 1;
    }
    if ev.proposal_source == "copy" {
        st.req_copy_attempts += 1;
        st.req_copy_proposed += ev.candidate_n;
        st.req_copy_accepted += ev.accepted;
    } else if ev.proposal_source == "mtp" {
        st.req_mtp_attempts += 1;
        st.req_mtp_proposed += ev.candidate_n;
        st.req_mtp_accepted += ev.accepted;
    }
    let mut reasons: Vec<(&str, &str)> = Vec::new();
    if ev.draft_cursor_start.is_none() {
        reasons.push(("draft_cursor_start", "mtp_not_loaded"));
    }
    if ev.draft_cursor_end.is_none() {
        reasons.push(("draft_cursor_end", "mtp_not_loaded"));
    }
    if ev.state_digest_before.is_none() {
        reasons.push(("state_digest_before", "timed_run_state_dump_disabled"));
    }
    if ev.state_digest_after.is_none() {
        reasons.push(("state_digest_after", "timed_run_state_dump_disabled"));
    }
    if ev.owner_digest_before.is_none() {
        reasons.push(("owner_digest_before", "hot_cache_disabled"));
    }
    if ev.owner_digest_after.is_none() {
        reasons.push(("owner_digest_after", "hot_cache_disabled"));
    }
    if ev.pre_sync_wait_ns.is_none() {
        reasons.push(("pre_sync_wait_ns", "accepted_no_recovery"));
    }
    if ev.checkpoint_enqueue_ns.is_none() {
        reasons.push(("checkpoint_enqueue_ns", "captured_inside_vgraph_segment0"));
    }
    if ev.checkpoint_device_ns.is_none() {
        reasons.push(("checkpoint_device_ns", "captured_inside_vgraph_segment0"));
    }
    if ev.recovery_end_sync_ns.is_none() {
        reasons.push(("recovery_end_sync_ns", "accepted_no_recovery"));
    }
    if ev.restore_device_ns.is_none() {
        reasons.push((
            "restore_device_ns",
            if ev.accepted_all {
                "accepted_no_recovery"
            } else {
                "restore_events_not_recorded"
            },
        ));
    }
    use study::JsonField;
    st.emit(
        "verify",
        "tg",
        &reasons,
        &[
            ("proposal_source", JsonField::Str(ev.proposal_source.to_string())),
            ("candidate_sha256", JsonField::Str(ev.candidate_sha256)),
            ("committed_prefix_sha256", JsonField::Str(ev.committed_prefix_sha256)),
            ("target_ids_sha256", JsonField::Str(ev.target_ids_sha256)),
            ("recovery_path", JsonField::Str(ev.recovery_path.to_string())),
            (
                "state_digest_before",
                ev.state_digest_before.map_or(JsonField::Null, JsonField::Str),
            ),
            (
                "state_digest_after",
                ev.state_digest_after.map_or(JsonField::Null, JsonField::Str),
            ),
            (
                "owner_digest_before",
                ev.owner_digest_before.map_or(JsonField::Null, JsonField::Str),
            ),
            (
                "owner_digest_after",
                ev.owner_digest_after.map_or(JsonField::Null, JsonField::Str),
            ),
            ("attempt", JsonField::U64(ev.attempt)),
            ("occurrence", JsonField::U64(ev.occurrence)),
            ("start_offset", JsonField::U64(ev.start_offset)),
            (
                "draft_cursor_start",
                ev.draft_cursor_start.map_or(JsonField::Null, JsonField::U64),
            ),
            (
                "draft_cursor_end",
                ev.draft_cursor_end.map_or(JsonField::Null, JsonField::U64),
            ),
            ("n", JsonField::U64(ev.n)),
            ("m", JsonField::U64(ev.m)),
            ("accepted", JsonField::U64(ev.accepted)),
            ("candidate_n", JsonField::U64(ev.candidate_n)),
            (
                "pre_sync_wait_ns",
                ev.pre_sync_wait_ns.map_or(JsonField::Null, JsonField::U64),
            ),
            ("checkpoint_bytes", JsonField::U64(ev.checkpoint_bytes)),
            (
                "checkpoint_enqueue_ns",
                ev.checkpoint_enqueue_ns.map_or(JsonField::Null, JsonField::U64),
            ),
            (
                "checkpoint_device_ns",
                ev.checkpoint_device_ns.map_or(JsonField::Null, JsonField::U64),
            ),
            ("trace_bytes", JsonField::U64(ev.trace_bytes)),
            ("draft_ns", JsonField::U64(ev.draft_ns)),
            ("verification_ns", JsonField::U64(ev.verification_ns)),
            ("recovery_ns", JsonField::U64(ev.recovery_ns)),
            (
                "recovery_end_sync_ns",
                ev.recovery_end_sync_ns.map_or(JsonField::Null, JsonField::U64),
            ),
            (
                "restore_device_ns",
                ev.restore_device_ns.map_or(JsonField::Null, JsonField::U64),
            ),
            ("replay_layers", JsonField::U64(ev.replay_layers)),
            (
                "warm_rows_during_verify",
                JsonField::U64(ev.warm_rows_during_verify),
            ),
            (
                "warm_rows_during_replay",
                JsonField::U64(ev.warm_rows_during_replay),
            ),
            ("pump_ns", JsonField::U64(ev.pump_ns)),
            ("accepted_all", JsonField::Bool(ev.accepted_all)),
            ("graph_used", JsonField::Bool(ev.graph_used)),
            ("trace_recorded", JsonField::Bool(ev.trace_recorded)),
            ("timing_valid", JsonField::Bool(ev.timing_valid)),
        ],
    );
}

pub(super) fn verify(r: &mut Runner, inputs: &[u32]) -> Vec<u32> {
    let n = inputs.len();
    assert!((2..=MAX_ROWS).contains(&n) && r.at + n <= r.ctx);
    let rewind_bytes = prefill::RewindTrace::bytes(n);
    let recovery_mode = r
        .study
        .as_ref()
        .map(|s| s.recovery)
        .unwrap_or_else(|| study::RecoveryMode::from_env().unwrap_or(study::RecoveryMode::Default));
    let controlled_c = matches!(
        recovery_mode,
        study::RecoveryMode::Trace | study::RecoveryMode::Replay
    );
    let use_fast_rewind = if controlled_c {
        assert!(
            r.mpos == r.at && ((n + 1) << 20) + BACKUP + rewind_bytes <= r.workspace.bytes,
            "WARP_STUDY_RECOVERY requires contiguous mpos and rewind trace workspace"
        );
        true
    } else {
        r.mpos == r.at
            && std::env::var_os("WARP_Q4_SLOW_REWIND").is_none()
            && ((n + 1) << 20) + BACKUP + rewind_bytes <= r.workspace.bytes
    };
    let grouped = std::env::var_os("WARP_Q4_COMPACT_HEAD").is_none()
        && std::env::var_os("WARP_Q4_COPY_SERIAL").is_none();
    let use_vgraph = !controlled_c
        && use_fast_rewind
        && grouped
        && n <= 8
        && r.profile.is_none()
        && std::env::var_os("WARP_Q4_AUDIT_COPY").is_none()
        && std::env::var_os("WARP_Q4_NO_VGRAPH").is_none();
    let (start, start_mpos, start_tail, history) = (r.at, r.mpos, r.tail_pos3, r.history);
    let has_study = r.study.is_some();
    let freq = study::qpc_freq();
    let (
        proposal_source,
        draft_ns,
        draft_cursor_start,
        mut mtp_commit,
        attempt_idx,
        occurrence,
        audit_state,
    ) = if let Some(st) = r.study.as_mut() {
        let src = st.pending_source;
        let dns = st.pending_draft_ns;
        let dcs = st.pending_draft_cursor_start;
        let mc = st.pending_mtp_commit.take();
        let att = st.req_attempt_seq;
        st.req_attempt_seq += 1;
        let occ_entry = st.req_occurrence_map.entry((start, src, n)).or_insert(0);
        let occ = *occ_entry;
        *occ_entry += 1;
        (src, dns, dcs, mc, att, occ, st.plan.audit_state_digest)
    } else {
        ("unknown", 0, None, None, 0, 0, false)
    };
    let owner_digest_before = if has_study {
        r.hot.as_ref().map(|h| h.owner_digest())
    } else {
        None
    };
    let state_digest_before = if audit_state {
        Some(r.compute_state_digest())
    } else {
        None
    };
    let candidate_sha256 = if has_study {
        study::sha256_u32_le(&inputs[1..])
    } else {
        String::new()
    };

    if use_vgraph {
        let hot_min = if std::env::var_os("WARP_Q4_NO_HOT_PREFILL").is_none() {
            r.hot.as_ref().map_or(40, HotCache::min_layer)
        } else {
            40
        };
        let sp_grp = r.sparse.as_ref().is_some_and(|s| s.grouped_prefill);
        let key = (n, hot_min, sp_grp);
        if !r.vgraphs.contains_key(&key) {
            let t_cap = study::qpc_now();
            if let Some(vg) = vgraph::VerifyGraph::capture(r, n) {
                let cap_ns = study::qpc_delta_ns(t_cap, study::qpc_now(), freq);
                let (free_b, total_b) = r.g.mem_info();
                if std::env::var_os("WARP_Q4_MEM_LOG").is_some() {
                    eprintln!("mem_log event=after_vgraph_capture n={n} free_mib={}", free_b >> 20);
                }
                if let Some(st) = r.study.as_mut() {
                    st.req_graph_captures += 1;
                    st.req_graph_capture_ns += cap_ns;
                    st.emit_memory(
                        "tg",
                        "after_vgraph_capture",
                        "cuda_graph",
                        "capture",
                        free_b as u64,
                        total_b as u64,
                        None,
                        None,
                        Some(n as u64),
                        Some(cap_ns),
                        None,
                    );
                }
                r.vgraphs.insert(key, vg);
            }
        }
        let log_rewind = std::env::var_os("WARP_Q4_REWIND_TIMES").is_some();
        if let Some(vg) = r.vgraphs.remove(&key) {
            let warm_before = r.mtp.as_ref().map_or(0, |m| m.warmed_tokens);
            let t_ver = study::qpc_now();
            let ids = vg.run(r, inputs);
            let verification_ns = study::qpc_delta_ns(t_ver, study::qpc_now(), freq);
            let warm_rows_during_verify =
                (r.mtp.as_ref().map_or(0, |m| m.warmed_tokens) - warm_before) as u64;
            assert_eq!(warm_rows_during_verify, 0, "incidental MTP warming during vgraph verify");
            let mut output = Vec::with_capacity(n);
            for row in 0..n {
                let id = ids[row];
                output.push(id);
                if row + 1 < n && inputs[row + 1] != id {
                    let used = row + 1;
                    let pre_sync_wait_ns = if has_study || log_rewind {
                        let t_ps = study::qpc_now();
                        r.g.sync();
                        Some(study::qpc_delta_ns(t_ps, study::qpc_now(), freq))
                    } else {
                        None
                    };
                    let t_rec = study::qpc_now();
                    r.g.copy(r.streams, vg.streams + (row * 8192 * 4) as u64, 8192 * 4);
                    r.g.copy(r.logits, vg.logits + (row * 248320 * 4) as u64, 248320 * 4);
                    checkpoint(r, vg.backup, true);
                    r.at = start;
                    r.mpos = start_mpos;
                    r.tail_pos3 = start_tail;
                    r.history = history;
                    r.weights.table.advance_history(&mut r.history, &inputs[..used]);
                    let old = start_tail;
                    for j in 0..3 {
                        let idx = used as isize - 3 + j as isize;
                        r.tail_pos3[j] = if idx < 0 {
                            old[(3 + idx) as usize]
                        } else {
                            [(start_mpos + idx as usize) as i32; 3]
                        };
                    }
                    r.apply_rewind(&vg.rewind, start, start_mpos, used);
                    r.at = start + used;
                    r.mpos = start_mpos + used;
                    if let (Some((saved_kv, written, wrapped)), Some(m)) =
                        (mtp_commit.take(), r.mtp.as_mut())
                    {
                        m.commit(saved_kv, written, wrapped, used - 1);
                    }
                    let recovery_end_sync_ns = if log_rewind {
                        let t_es = study::qpc_now();
                        r.g.sync();
                        Some(study::qpc_delta_ns(t_es, study::qpc_now(), freq))
                    } else {
                        None
                    };
                    let recovery_ns = study::qpc_delta_ns(t_rec, study::qpc_now(), freq);
                    if log_rewind {
                        eprintln!(
                            "rewind_ms path=vgraph n={n} used={used} ms={:.3}",
                            recovery_ns as f64 / 1e6
                        );
                    }
                    let t_pump = study::qpc_now();
                    if let Some(hot) = r.hot.as_mut() {
                        hot.set_phase(study::RoutePhase::Verify);
                        hot.pump_verify_uploads(&r.g, &r.weights.experts, used);
                    }
                    let pump_ns = study::qpc_delta_ns(t_pump, study::qpc_now(), freq);
                    r.vgraphs.insert(key, vg);
                    if has_study {
                        let owner_after = r.hot.as_ref().map(|h| h.owner_digest());
                        let state_after = if audit_state {
                            Some(r.compute_state_digest())
                        } else {
                            None
                        };
                        record_verify_event(
                            r,
                            VerifyTelemetry {
                                proposal_source,
                                attempt: attempt_idx,
                                occurrence,
                                start_offset: start as u64,
                                draft_cursor_start,
                                draft_cursor_end: r.mtp.as_ref().map(|m| m.kv_len() as u64),
                                n: n as u64,
                                m: used as u64,
                                accepted: (used - 1) as u64,
                                candidate_n: (n - 1) as u64,
                                candidate_sha256,
                                committed_prefix_sha256: study::sha256_u32_le(&inputs[..used]),
                                target_ids_sha256: study::sha256_u32_le(&output),
                                recovery_path: "vgraph",
                                state_digest_before,
                                state_digest_after: state_after,
                                owner_digest_before,
                                owner_digest_after: owner_after,
                                pre_sync_wait_ns,
                                checkpoint_bytes: BACKUP as u64,
                                checkpoint_enqueue_ns: None,
                                checkpoint_device_ns: None,
                                trace_bytes: rewind_bytes as u64,
                                draft_ns,
                                verification_ns,
                                recovery_ns,
                                recovery_end_sync_ns,
                                restore_device_ns: None,
                                replay_layers: 0,
                                warm_rows_during_verify,
                                warm_rows_during_replay: 0,
                                pump_ns,
                                accepted_all: false,
                                graph_used: true,
                                trace_recorded: true,
                                timing_valid: true,
                            },
                        );
                    }
                    return output;
                }
            }
            if let (Some((saved_kv, written, wrapped)), Some(m)) =
                (mtp_commit.take(), r.mtp.as_mut())
            {
                m.commit(saved_kv, written, wrapped, n - 1);
            }
            let t_pump = study::qpc_now();
            if let Some(hot) = r.hot.as_mut() {
                hot.set_phase(study::RoutePhase::Verify);
                hot.pump_verify_uploads(&r.g, &r.weights.experts, n);
            }
            let pump_ns = study::qpc_delta_ns(t_pump, study::qpc_now(), freq);
            r.vgraphs.insert(key, vg);
            if has_study {
                let owner_after = r.hot.as_ref().map(|h| h.owner_digest());
                let state_after = if audit_state {
                    Some(r.compute_state_digest())
                } else {
                    None
                };
                record_verify_event(
                    r,
                    VerifyTelemetry {
                        proposal_source,
                        attempt: attempt_idx,
                        occurrence,
                        start_offset: start as u64,
                        draft_cursor_start,
                        draft_cursor_end: r.mtp.as_ref().map(|m| m.kv_len() as u64),
                        n: n as u64,
                        m: n as u64,
                        accepted: (n - 1) as u64,
                        candidate_n: (n - 1) as u64,
                        candidate_sha256,
                        committed_prefix_sha256: study::sha256_u32_le(inputs),
                        target_ids_sha256: study::sha256_u32_le(&output),
                        recovery_path: "none",
                        state_digest_before,
                        state_digest_after: state_after,
                        owner_digest_before,
                        owner_digest_after: owner_after,
                        pre_sync_wait_ns: None,
                        checkpoint_bytes: BACKUP as u64,
                        checkpoint_enqueue_ns: None,
                        checkpoint_device_ns: None,
                        trace_bytes: rewind_bytes as u64,
                        draft_ns,
                        verification_ns,
                        recovery_ns: 0,
                        recovery_end_sync_ns: None,
                        restore_device_ns: None,
                        replay_layers: 0,
                        warm_rows_during_verify,
                        warm_rows_during_replay: 0,
                        pump_ns,
                        accepted_all: true,
                        graph_used: true,
                        trace_recorded: true,
                        timing_valid: true,
                    },
                );
            }
            return output;
        }
    }
    let (streams, backup, rewind) = if use_fast_rewind {
        let (s, tail) = r.workspace.draft_space(n, BACKUP + rewind_bytes);
        (s, tail + rewind_bytes as u64, Some(prefill::RewindTrace::at(tail, n)))
    } else {
        let (s, b) = r.workspace.draft_space(n, BACKUP);
        (s, b, None)
    };
    let head_limit = if let Some(tr) = rewind { tr.qkv } else { backup };
    let t_ver = study::qpc_now();
    // Bracket the recurrent + PLE + QSA checkpoint DtoD copies on the issuing stream;
    // resolve device elapsed time AFTER `heads()` already syncs the stream.
    let ckpt_events = r
        .study
        .as_mut()
        .and_then(|s| s.ev_ckpt_start.take().zip(s.ev_ckpt_end.take()));
    let checkpoint_enqueue_ns = if let Some((ref e0, ref e1)) = ckpt_events {
        let t_enq = study::qpc_now();
        r.g.record(e0);
        checkpoint(r, backup, false);
        r.g.record(e1);
        Some(study::qpc_delta_ns(t_enq, study::qpc_now(), freq))
    } else {
        checkpoint(r, backup, false);
        None
    };
    let warm_before_verify = r.mtp.as_ref().map_or(0, |m| m.warmed_tokens);
    if let Some(st) = r.study.as_mut() {
        st.in_verify = true;
    }
    if let Some(tr) = rewind {
        r.ingest_prompt_rewind(inputs, &tr);
    } else {
        r.ingest_prompt(inputs, n);
    }
    if let Some(st) = r.study.as_mut() {
        st.in_verify = false;
    }
    let warm_rows_during_verify =
        (r.mtp.as_ref().map_or(0, |m| m.warmed_tokens) - warm_before_verify) as u64;
    if controlled_c {
        assert_eq!(
            warm_rows_during_verify, 0,
            "Experiment C forbids MTP warming during forward verification"
        );
    }
    let predictions = grouped.then(|| heads(r, streams, head_limit, n));
    let checkpoint_device_ns = if let Some((e0, e1)) = ckpt_events {
        if predictions.is_none() {
            r.g.sync();
        }
        let ns = (r.g.elapsed_ms(&e0, &e1).max(0.0) as f64 * 1e6).round() as u64;
        if let Some(st) = r.study.as_mut() {
            st.ev_ckpt_start = Some(e0);
            st.ev_ckpt_end = Some(e1);
        }
        Some(ns)
    } else {
        None
    };
    let verification_ns = study::qpc_delta_ns(t_ver, study::qpc_now(), freq);

    let mut output = Vec::with_capacity(n);
    // A successful batch commits n inputs and yields n next IDs including
    // the bonus prediction. On rejection, keep only the matching prefix
    // and the first corrected prediction. Never emit an unchecked ID.
    for row in 0..n {
        let id = if let Some((ids, _)) = &predictions {
            ids[row]
        } else {
            r.g.copy(r.streams, streams + (row * 8192 * 4) as u64, 8192 * 4);
            r.predict()
        };
        output.push(id);
        if row + 1 < n && inputs[row + 1] != id {
            let used = row + 1;
            let log_rewind = std::env::var_os("WARP_Q4_REWIND_TIMES").is_some();
            let pre_sync_wait_ns = if has_study || log_rewind {
                let t_ps = study::qpc_now();
                r.g.sync();
                Some(study::qpc_delta_ns(t_ps, study::qpc_now(), freq))
            } else {
                None
            };
            let restore_events = r
                .study
                .as_mut()
                .and_then(|s| s.ev_restore_start.take().zip(s.ev_restore_end.take()));
            let t_rec = study::qpc_now();
            let (recovery_path, replay_layers, warm_rows_during_replay) =
                if recovery_mode == study::RecoveryMode::Replay {
                    // Experiment C controlled replay branch: identical forward path already ran;
                    // now restore identical backup snapshot and replay inputs[..used] through all
                    // 40 layers with zero incidental MTP warming and read-only HotCache state.
                    if let Some((ref r0, ref r1)) = restore_events {
                        r.g.record(r0);
                        checkpoint(r, backup, true);
                        r.g.record(r1);
                    } else {
                        checkpoint(r, backup, true);
                    }
                    r.at = start;
                    r.mpos = start_mpos;
                    r.tail_pos3 = start_tail;
                    r.history = history;
                    let warm_before_rep = r.mtp.as_ref().map_or(0, |m| m.warmed_tokens);
                    if let Some(st) = r.study.as_mut() {
                        st.in_replay = true;
                    }
                    let replay = if used == 1 {
                        r.replay_single_token(inputs[0])
                    } else {
                        r.replay_multi_token(&inputs[..used])
                    };
                    if let Some(st) = r.study.as_mut() {
                        st.in_replay = false;
                    }
                    let warm_rep =
                        (r.mtp.as_ref().map_or(0, |m| m.warmed_tokens) - warm_before_rep) as u64;
                    assert_eq!(
                        warm_rep, 0,
                        "Experiment C forbids incidental MTP warming during replay"
                    );
                    assert_eq!(id, replay, "controlled replay changed greedy prediction");
                    ("replay", 40u64, warm_rep)
                } else if let Some(tr) = rewind {
                    // Fast bit-exact rewind (also Experiment C `trace` arm): copy accepted row's
                    // streams & logits BEFORE apply_rewind reuses workspace.base as scratch,
                    // restore backup, and roll only DeltaNet + PLE + sparse tail forward by `used`.
                    r.g.copy(r.streams, streams + (row * 8192 * 4) as u64, 8192 * 4);
                    if let Some((_, logits_ptr)) = &predictions {
                        r.g.copy(r.logits, logits_ptr + (row * 248320 * 4) as u64, 248320 * 4);
                    }
                    if let Some((ref r0, ref r1)) = restore_events {
                        r.g.record(r0);
                        checkpoint(r, backup, true);
                        r.g.record(r1);
                    } else {
                        checkpoint(r, backup, true);
                    }
                    r.at = start;
                    r.mpos = start_mpos;
                    r.tail_pos3 = start_tail;
                    r.history = history;
                    r.weights.table.advance_history(&mut r.history, &inputs[..used]);
                    let old = start_tail;
                    for j in 0..3 {
                        let idx = used as isize - 3 + j as isize;
                        r.tail_pos3[j] = if idx < 0 {
                            old[(3 + idx) as usize]
                        } else {
                            [(start_mpos + idx as usize) as i32; 3]
                        };
                    }
                    r.apply_rewind(&tr, start, start_mpos, used);
                    r.at = start + used;
                    r.mpos = start_mpos + used;
                    ("trace", 0u64, 0u64)
                } else {
                    if let Some((ref r0, ref r1)) = restore_events {
                        r.g.record(r0);
                        checkpoint(r, backup, true);
                        r.g.record(r1);
                    } else {
                        checkpoint(r, backup, true);
                    }
                    r.at = start;
                    r.mpos = start_mpos;
                    r.tail_pos3 = start_tail;
                    r.history = history;
                    let replay = if used == 1 {
                        r.advance(inputs[0])
                    } else {
                        r.extend(&inputs[..used], used).0
                    };
                    assert_eq!(id, replay, "rejected prefix changed greedy prediction");
                    ("legacy_slow", 40u64, 0u64)
                };
            if let (Some((saved_kv, written, wrapped)), Some(m)) =
                (mtp_commit.take(), r.mtp.as_mut())
            {
                m.commit(saved_kv, written, wrapped, used - 1);
            }
            let recovery_end_sync_ns = if has_study || log_rewind {
                let t_es = study::qpc_now();
                r.g.sync();
                Some(study::qpc_delta_ns(t_es, study::qpc_now(), freq))
            } else {
                None
            };
            let recovery_ns = study::qpc_delta_ns(t_rec, study::qpc_now(), freq);
            let restore_device_ns = if let Some((r0, r1)) = restore_events {
                let ns = (r.g.elapsed_ms(&r0, &r1).max(0.0) as f64 * 1e6).round() as u64;
                if let Some(st) = r.study.as_mut() {
                    st.ev_restore_start = Some(r0);
                    st.ev_restore_end = Some(r1);
                }
                Some(ns)
            } else {
                None
            };
            if log_rewind {
                eprintln!(
                    "rewind_ms path={recovery_path} n={n} used={used} ms={:.3}",
                    recovery_ns as f64 / 1e6
                );
            }
            let t_pump = study::qpc_now();
            if let Some(hot) = r.hot.as_mut() {
                hot.set_phase(study::RoutePhase::Verify);
                hot.pump_verify_uploads(&r.g, &r.weights.experts, used);
            }
            let pump_ns = study::qpc_delta_ns(t_pump, study::qpc_now(), freq);
            if has_study {
                let owner_after = r.hot.as_ref().map(|h| h.owner_digest());
                let state_after = if audit_state {
                    Some(r.compute_state_digest())
                } else {
                    None
                };
                record_verify_event(
                    r,
                    VerifyTelemetry {
                        proposal_source,
                        attempt: attempt_idx,
                        occurrence,
                        start_offset: start as u64,
                        draft_cursor_start,
                        draft_cursor_end: r.mtp.as_ref().map(|m| m.kv_len() as u64),
                        n: n as u64,
                        m: used as u64,
                        accepted: (used - 1) as u64,
                        candidate_n: (n - 1) as u64,
                        candidate_sha256,
                        committed_prefix_sha256: study::sha256_u32_le(&inputs[..used]),
                        target_ids_sha256: study::sha256_u32_le(&output),
                        recovery_path,
                        state_digest_before,
                        state_digest_after: state_after,
                        owner_digest_before,
                        owner_digest_after: owner_after,
                        pre_sync_wait_ns,
                        checkpoint_bytes: BACKUP as u64,
                        checkpoint_enqueue_ns,
                        checkpoint_device_ns,
                        trace_bytes: if rewind.is_some() { rewind_bytes as u64 } else { 0 },
                        draft_ns,
                        verification_ns,
                        recovery_ns,
                        recovery_end_sync_ns,
                        restore_device_ns,
                        replay_layers,
                        warm_rows_during_verify,
                        warm_rows_during_replay,
                        pump_ns,
                        accepted_all: false,
                        graph_used: false,
                        trace_recorded: rewind.is_some(),
                        timing_valid: true,
                    },
                );
            }
            return output;
        }
    }
    if let (Some((saved_kv, written, wrapped)), Some(m)) = (mtp_commit.take(), r.mtp.as_mut()) {
        m.commit(saved_kv, written, wrapped, n - 1);
    }
    let t_pump = study::qpc_now();
    if let Some(hot) = r.hot.as_mut() {
        hot.set_phase(study::RoutePhase::Verify);
        hot.pump_verify_uploads(&r.g, &r.weights.experts, n);
    }
    let pump_ns = study::qpc_delta_ns(t_pump, study::qpc_now(), freq);
    if has_study {
        let owner_after = r.hot.as_ref().map(|h| h.owner_digest());
        let state_after = if audit_state {
            Some(r.compute_state_digest())
        } else {
            None
        };
        record_verify_event(
            r,
            VerifyTelemetry {
                proposal_source,
                attempt: attempt_idx,
                occurrence,
                start_offset: start as u64,
                draft_cursor_start,
                draft_cursor_end: r.mtp.as_ref().map(|m| m.kv_len() as u64),
                n: n as u64,
                m: n as u64,
                accepted: (n - 1) as u64,
                candidate_n: (n - 1) as u64,
                candidate_sha256,
                committed_prefix_sha256: study::sha256_u32_le(inputs),
                target_ids_sha256: study::sha256_u32_le(&output),
                recovery_path: "none",
                state_digest_before,
                state_digest_after: state_after,
                owner_digest_before,
                owner_digest_after: owner_after,
                pre_sync_wait_ns: None,
                checkpoint_bytes: BACKUP as u64,
                checkpoint_enqueue_ns,
                checkpoint_device_ns,
                trace_bytes: if rewind.is_some() { rewind_bytes as u64 } else { 0 },
                draft_ns,
                verification_ns,
                recovery_ns: 0,
                recovery_end_sync_ns: None,
                restore_device_ns: None,
                replay_layers: 0,
                warm_rows_during_verify,
                warm_rows_during_replay: 0,
                pump_ns,
                accepted_all: true,
                graph_used: false,
                trace_recorded: rewind.is_some(),
                timing_valid: true,
            },
        );
    }
    output
}

pub(super) fn worker(r: &Runner, text: &str, limit: usize) -> Option<Copier> {
    let rows = if let Ok(v) = std::env::var("WARP_Q4_WORK_COPY") {
        v.parse::<usize>().ok()?
    } else if std::env::var("WARP_Q4_WORK_SPEC").as_deref() != Ok("0") {
        24usize
    } else {
        return None;
    };
    if !(2..=MAX_ROWS).contains(&rows) || limit < 16 || text.len() < 128 {
        return None;
    }
    if rows > r.workspace.capacity || ((rows + 1) << 20) + BACKUP > r.workspace.bytes {
        eprintln!("prompt-copy disabled for this batch allocation");
        return None;
    }
    // Bound the index rebuild for repeated Pi tool calls. Only the source
    // of hints is limited. The model still receives the entire context.
    let mut start = text.len().saturating_sub(32768);
    if start > 0 {
        while !text.is_char_boundary(start) {
            start += 1;
        }
        // Align to a newline so we never slice inside a \x01 control or image marker.
        if let Some(off) = text[start..].find('\n') {
            start += off + 1;
        }
    }
    let ids = crate::worker::encode(r, &text[start..]);
    Some(Copier::new(&ids, rows))
}

pub(super) fn options(batch: usize, r: &Runner) -> Option<usize> {
    let rows = std::env::var("WARP_Q4_COPY")
        .ok()?
        .parse::<usize>()
        .expect("WARP_Q4_COPY must be a row count");
    if rows == 0 {
        return None;
    }
    assert!(
        (2..=MAX_ROWS).contains(&rows) && rows <= batch,
        "use WARP_Q4_COPY=2..32 and --batch 128"
    );
    r.workspace.draft_space(rows, BACKUP);
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_copy_bounds_and_match() {
        let c = Copier::new(&[9, 1, 2, 3, 4, 5, 6, 7, 248046, 1, 2, 3, 4, 5, 8, 9], 16);
        assert_eq!(c.continuation(&[9, 1, 2, 3, 4, 5], 16), &[6, 7]);
        assert_eq!(c.continuation(&[1, 2, 3, 4, 5], 2), &[8]);
        assert!(c.continuation(&[1, 2, 3, 4, 5], 1).is_empty());
        assert!(c.continuation(&[1, 2, 3, 4], 16).is_empty());
        assert!(c.continuation(&[2, 3, 4, 5, 8, 9], 16).is_empty());
        assert!(c.continuation(&[3, 4, 5, 6, 7], 16).is_empty());
    }
}
