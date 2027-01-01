//! Native Qwen4 blk.40 NextN / Multi-Token Prediction (MTP) speculative drafter.
//! Keeps all 27 dense blk.40 tensors (38.4 MiB) in native GGUF Q5_K/BF16/F32 on GPU,
//! runs blk.40's 256 routed Q5_K experts on CPU via the shared thread pool, and retains
//! a compact 2,048-position dense KV cache (4 MiB). Captured into 2 CUDA graphs
//! (pre+shared overlapped with CPU, post+head) for ~4 ms/draft on Pascal.
//! Every drafted token is verified by the exact 40-layer target model; zero quality loss.
use super::*;
use crate::gguf::Tensor as Weight;
use crate::gpu::Gpu;

pub(super) const MTP_KV_CAP: usize = 2048;
const MTP_KV_TILES: u32 = (MTP_KV_CAP / 64) as u32;

/// Pure planning helper for warming blk.40's dense KV cache from a prefill chunk.
/// Given the current cache state (`kv_len`, `has_prev_stream`), chunk length `n`,
/// cache capacity `cap`, and requested warmup window `warm_n`, returns:
/// `(new_kv_len_before_loop, start_r_in_chunk, use_prev_stream)`.
/// Pair index `r` writes `(src_stream, tokens[r])` where `src_stream` is
/// `prev_stream` when `r == 0` (requiring `use_prev_stream == true`) or
/// `streams[r - 1]` when `r >= 1`.
/// Guarantees gap-free contiguous KV slots and bounds `new_kv_len <= cap`.
pub(super) fn warm_plan(
    kv_len: usize,
    has_prev_stream: bool,
    is_prompt_start: bool,
    n: usize,
    cap: usize,
    warm_n: usize,
) -> (usize, usize, bool) {
    if warm_n == 0 || n == 0 || cap == 0 {
        return (if is_prompt_start { 0 } else { kv_len }, n, false);
    }
    let eff_warm = warm_n.min(cap);
    if is_prompt_start || kv_len == 0 || n >= eff_warm {
        let base_kv = 0;
        let count = n.saturating_sub(1).min(eff_warm);
        let start_r = n.saturating_sub(count);
        return (base_kv, start_r, false);
    }
    // Continuation small chunk (n < eff_warm) with an already-warmed contiguous tail.
    let need = n.min(eff_warm);
    let can_bridge = has_prev_stream && kv_len + need <= cap;
    if can_bridge {
        let start_r = n - need;
        (kv_len, start_r, start_r == 0)
    } else if kv_len + need > cap {
        let count = n.saturating_sub(1).min(eff_warm);
        let start_r = n.saturating_sub(count);
        (0, start_r, false)
    } else {
        let count = n.saturating_sub(1).min(eff_warm);
        let start_r = n.saturating_sub(count);
        (0, start_r, false)
    }
}

/// Pure KV cursor commit rule after drafting `written` rows from `saved_kv`.
/// Prevents advancing past actually materialized rows on full acceptance
/// (`accepted_drafts == written`) and resets conservatively across a 2,048 wrap.
pub(super) fn commit_kv_len(
    saved_kv: usize,
    written: usize,
    wrapped: bool,
    accepted_drafts: usize,
    cap: usize,
) -> usize {
    if wrapped {
        return 0;
    }
    let desired = saved_kv.saturating_add(accepted_drafts).saturating_add(1);
    let max_valid = saved_kv.saturating_add(written);
    desired.min(max_valid).min(cap)
}

/// Parse `WARP_Q4_MTP_WARM` env var (unset defaults to `DEFAULT_MTP_WARM = 256`; `0` disables; clamped to `cap`).
pub(super) const DEFAULT_MTP_WARM: usize = 256;
pub(super) fn parse_warm_n(raw: Option<&str>, cap: usize) -> usize {
    match raw {
        None => DEFAULT_MTP_WARM.min(cap),
        Some(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                DEFAULT_MTP_WARM.min(cap)
            } else {
                trimmed.parse::<usize>().map_or(0, |v| v.min(cap))
            }
        }
    }
}

struct WarmGraph {
    step: usize,
    uploaded: crate::gpu::Event,
    host_in: *mut u8,
}

impl Drop for WarmGraph {
    fn drop(&mut self) {
        Gpu::destroy_graph(self.step);
        Gpu::free_pinned(self.host_in);
    }
}

struct MtpGraphs {
    target_streams: u64,
    vocab: u64,
    pre_target: usize,
    pre_self: usize,
    post: usize,
    ready: crate::gpu::Event,
    host_in: *mut u8,
    host_routed: *mut u8,
    host_cpu_sum: *mut u8,
    host_res: *mut u8,
}

impl Drop for MtpGraphs {
    fn drop(&mut self) {
        Gpu::destroy_graph(self.pre_target);
        Gpu::destroy_graph(self.pre_self);
        Gpu::destroy_graph(self.post);
        Gpu::free_pinned(self.host_in);
        Gpu::free_pinned(self.host_routed);
        Gpu::free_pinned(self.host_cpu_sum);
        Gpu::free_pinned(self.host_res);
    }
}

pub(super) struct MtpDrafter {
    ptrs: BTreeMap<String, u64>,
    experts: [Weight; 3],
    kv: u64,
    kv_len: usize,
    // Scratch pointers in dedicated 6 MiB arena
    streams_40: u64,
    prev_stream: u64,
    emb: u64,
    pos: u64,
    e_norm: u64,
    h_norm: u64,
    xn: u64,
    low: u64,
    act: u64,
    inject: u64,
    gate: u64,
    norm: u64,
    ids: u64,
    qkv: u64,
    k: u64,
    v: u64,
    temp: u64,
    att: u64,
    partial: u64,
    out: u64,
    route: u64,
    share: u64,
    eg: u64,
    eu: u64,
    cpu_sum: u64,
    logits: u64,
    res: u64,
    graphs: Option<MtpGraphs>,
    warm_graph: Option<WarmGraph>,
    pub(super) swap_eh: bool,
    pub(super) rope_shift: isize,
    pub(super) thresh: f32,
    pub(super) dynamic: bool,
    pub(super) warm_n: usize,
    has_prev_stream: bool,
    warm_just_filled: bool,
    pub(super) warmed_tokens: usize,
    pub(super) warm_calls: u64,
    pub(super) warm_us: u128,
    pub(super) proposed: usize,
    pub(super) accepted: usize,
    pub(super) attempts: usize,
    pub(super) rewinds: usize,
    pub(super) skips: usize,
    draft_us: u128,
    pre_us: u128,
    cpu_us: u128,
    post_us: u128,
}

impl MtpDrafter {
    pub(super) fn new(g: &Gpu, model: &Weights, warm: bool) -> Option<Self> {
        let mut dense: Vec<(&String, &Tensor)> = model
            .tensors
            .iter()
            .filter(|(k, _)| k.starts_with("blk.40.") && !k.contains("_exps."))
            .collect();
        if dense.len() < 27 {
            return None;
        }
        dense.sort_by_key(|(_, w)| w.offset);
        let dense_bytes: usize = dense
            .iter()
            .map(|(_, w)| (w.bytes as usize).next_multiple_of(256))
            .sum();
        let kv_bytes = MTP_KV_CAP * 2048;
        let arena_bytes = 6 << 20;
        let total = dense_bytes + kv_bytes + arena_bytes;
        if g.free() <= total + (128 << 20) {
            eprintln!(
                "MTP blk.40 skipped: insufficient VRAM ({} MiB needed)",
                total >> 20
            );
            return None;
        }
        let mut next = g.alloc(dense_bytes);
        let mut ptrs = BTreeMap::new();
        let raw = model.body.bytes();
        for (name, w) in dense {
            let src = &raw[w.offset as usize..(w.offset + w.bytes) as usize];
            g.upload(next, src);
            ptrs.insert(name.clone(), next);
            next += w.bytes.next_multiple_of(256);
        }
        let ex_weight = |role: &str, shape: [usize; 3]| -> Weight {
            let key = format!("blk.40.ffn_{role}_exps.weight");
            let t = &model.tensors[&key];
            assert_eq!(t.kind, 13, "expected Q5_K for {key}");
            Weight {
                start: t.offset as usize,
                len: t.bytes as usize,
                kind: t.kind as usize,
                shape,
                p: 0,
            }
        };
        let experts = [
            ex_weight("gate", [2048, 512, 256]),
            ex_weight("up", [2048, 512, 256]),
            ex_weight("down", [512, 2048, 256]),
        ];
        if warm {
            model.body.warm_experts(experts.iter().collect());
        }
        let kv = g.alloc(kv_bytes);
        let arena = g.alloc(arena_bytes);
        let mut ap = arena;
        let mut alloc = |floats: u64| -> u64 {
            let p = ap;
            ap += (floats * 4).next_multiple_of(256);
            assert!(ap <= arena + arena_bytes as u64);
            p
        };
        let streams_40 = alloc(8192);
        let prev_stream = alloc(8192);
        // Contiguous [emb(2048) | pos(2)] so one async HtoD uploads both inside pre_graph!
        let emb = alloc(2050);
        let pos = emb + 2048 * 4;
        let e_norm = alloc(2048);
        let h_norm = alloc(8192);
        let xn = alloc(8192);
        let low = alloc(260);
        let act = alloc(256);
        let inject = alloc(4);
        let gate = alloc(8192);
        let norm = alloc(2064);
        let ids = norm + 8192;
        let qkv = alloc(8192);
        let k = alloc(512);
        let v = alloc(512);
        let temp = alloc(4096);
        let att = alloc(4096);
        let partial = alloc(33 * 16 * 258);
        let out = alloc(2048);
        let route = alloc(256);
        let share = alloc(1);
        let eg = alloc(512);
        let eu = alloc(512);
        let cpu_sum = alloc(2048);
        let logits = alloc(248320);
        let res = alloc(2);
        let swap_eh = std::env::var("WARP_Q4_MTP_SWAP_EH").as_deref() == Ok("1");
        let rope_shift = std::env::var("WARP_Q4_MTP_ROPE_SHIFT")
            .ok()
            .and_then(|s| s.parse::<isize>().ok())
            .unwrap_or(0);
        let thresh = std::env::var("WARP_Q4_MTP_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.78);
        let dynamic = std::env::var("WARP_Q4_MTP_STATIC").as_deref() != Ok("1");
        let warm_n = parse_warm_n(std::env::var("WARP_Q4_MTP_WARM").ok().as_deref(), MTP_KV_CAP);
        eprintln!(
            "Qwen4 blk.40 NextN/MTP loaded ({} MiB VRAM, kv={MTP_KV_CAP}, swap_eh={swap_eh}, rope_shift={rope_shift}, thresh={thresh:.2}, warm={warm_n})",
            total >> 20
        );
        Some(Self {
            ptrs,
            experts,
            kv,
            kv_len: 0,
            streams_40,
            prev_stream,
            emb,
            pos,
            e_norm,
            h_norm,
            xn,
            low,
            act,
            inject,
            gate,
            norm,
            ids,
            qkv,
            k,
            v,
            temp,
            att,
            partial,
            out,
            route,
            share,
            eg,
            eu,
            cpu_sum,
            logits,
            res,
            graphs: None,
            warm_graph: None,
            swap_eh,
            rope_shift,
            thresh,
            dynamic,
            warm_n,
            has_prev_stream: false,
            warm_just_filled: false,
            warmed_tokens: 0,
            warm_calls: 0,
            warm_us: 0,
            proposed: 0,
            accepted: 0,
            attempts: 0,
            rewinds: 0,
            skips: 0,
            draft_us: 0,
            pre_us: 0,
            cpu_us: 0,
            post_us: 0,
        })
    }

    pub(super) fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub(super) fn hard_reset(&mut self, g: &Gpu) {
        g.clear(self.kv, (MTP_KV_CAP * 2048) / 4);
        self.kv_len = 0;
        self.warm_just_filled = false;
        self.has_prev_stream = false;
        self.proposed = 0;
        self.accepted = 0;
        self.attempts = 0;
        self.rewinds = 0;
        self.skips = 0;
        self.draft_us = 0;
        self.pre_us = 0;
        self.cpu_us = 0;
        self.post_us = 0;
        self.warm_us = 0;
        self.warmed_tokens = 0;
        self.warm_calls = 0;
    }

    pub(super) fn reset(&mut self) {
        if self.warm_n > 0 && self.warm_just_filled {
            // Preserve freshly warmed prefill KV once across prepare_copy()'s post-prefill reset().
            // (A future decode.rs change can split reset_stats() from reset().)
            self.warm_just_filled = false;
        } else {
            self.kv_len = 0;
            self.warm_just_filled = false;
        }
        self.has_prev_stream = false;
        self.proposed = 0;
        self.accepted = 0;
        self.attempts = 0;
        self.rewinds = 0;
        self.skips = 0;
        self.draft_us = 0;
        self.pre_us = 0;
        self.cpu_us = 0;
        self.post_us = 0;
        self.warm_us = 0;
        self.warmed_tokens = 0;
        self.warm_calls = 0;
    }

    fn ensure_warm_graph(&mut self, g: &mut Gpu) -> Option<u64> {
        if self.warm_graph.is_some() {
            return None;
        }
        let t_cap = study::qpc_now();
        let host_in = g.alloc_pinned(2050 * 4);
        let uploaded = g.event();
        let w = |key: &str| self.ptrs[&format!("blk.40.{key}")];
        g.sync();
        g.begin();
        g.upload_async_ptr(self.emb, host_in, 2050 * 4);
        g.record_external(&uploaded);
        g.launch("rms", 1, 1, 256, &mut [self.emb, w("nextn.enorm.weight"), self.e_norm, 0]);
        g.launch("q4_stream_norm", 4, 1, 256, &mut [self.prev_stream, w("nextn.hnorm.weight"), self.h_norm]);
        g.launch(
            "q4_mv13_eh4",
            2048 / 16,
            1,
            128,
            &mut [
                w("nextn.eh_proj.weight"),
                self.e_norm,
                self.h_norm,
                self.streams_40,
                u64::from(self.swap_eh),
            ],
        );
        g.launch("q4_stream_norm", 4, 1, 256, &mut [self.streams_40, w("hc_attn_norm.weight"), self.xn]);
        g.launch("q4_mv13", 260u32.div_ceil(16), 1, 128, &mut [w("hc_attn_down_inject.weight"), self.xn, self.low, 8192, 260]);
        g.launch("q4_hc_low", 1, 1, 256, &mut [self.low, self.act, self.inject]);
        g.launch("q4_mv13", 8192 / 16, 1, 128, &mut [w("hc_attn_up.weight"), self.act, self.gate, 256, 8192]);
        g.launch("q4_hc_mix", 8, 1, 256, &mut [self.xn, self.gate, self.norm]);
        g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("attn_k.weight"), self.norm, self.k, 2048, 512]);
        g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("attn_v.weight"), self.norm, self.v, 2048, 512]);
        g.launch(
            "q4_heads_decode",
            18,
            1,
            256,
            &mut [
                self.pos,
                w("attn_q_norm.weight"),
                w("attn_k_norm.weight"),
                self.qkv,
                self.k,
                self.v,
                self.temp,
                self.kv,
            ],
        );
        let step = g.end();
        let cap_ns = study::qpc_delta_ns(t_cap, study::qpc_now(), study::qpc_freq());
        self.warm_graph = Some(WarmGraph {
            step,
            uploaded,
            host_in,
        });
        Some(cap_ns)
    }

    /// Populate blk.40's dense KV cache on the tail of a prefill chunk using only the
    /// attention K/V projections (skips attn_q, attention read, FFN, CPU experts, and
    /// 248K vocab head). Captured as a CUDA graph to eliminate WDDM launch overhead.
    /// No-op when `WARP_Q4_MTP_WARM` is 0 or unset.
    /// Returns `(warmed_rows_this_call, optional_graph_capture_ns)`.
    pub(super) fn warm_kv_tail(
        &mut self,
        g: &mut Gpu,
        emb_fn: impl Fn(u32, &mut [f32]),
        streams_base: u64,
        tokens: &[u32],
        start_mpos: usize,
        is_prompt_start: bool,
    ) -> (usize, Option<u64>) {
        if self.warm_n == 0 || tokens.is_empty() {
            return (0, None);
        }
        assert!(
            std::env::var("WARP_STUDY_RECOVERY")
                .map_or(true, |v| matches!(v.trim().to_ascii_lowercase().as_str(), "" | "none" | "default")),
            "Experiment C forbids incidental MTP KV warming"
        );
        let t0 = Instant::now();
        let n = tokens.len();
        let (base_kv, start_r, use_prev) = warm_plan(
            self.kv_len,
            self.has_prev_stream,
            is_prompt_start,
            n,
            MTP_KV_CAP,
            self.warm_n,
        );
        self.kv_len = base_kv;
        let mut cap_ns = None;
        let mut rows_this_call = 0usize;
        if start_r < n {
            self.warm_calls += 1;
            cap_ns = self.ensure_warm_graph(g);
            let wg = self.warm_graph.as_ref().unwrap();
            let mut started = false;
            for r in start_r..n {
                if started {
                    g.sync_event(&wg.uploaded);
                }
                if r == 0 {
                    debug_assert!(use_prev);
                } else {
                    g.copy(
                        self.prev_stream,
                        streams_base + ((r - 1) * 8192 * 4) as u64,
                        8192 * 4,
                    );
                }
                let rp = ((start_mpos + r) as isize + self.rope_shift).max(0) as usize;
                unsafe {
                    let hin = std::slice::from_raw_parts_mut(wg.host_in.cast::<f32>(), 2050);
                    emb_fn(tokens[r], &mut hin[..2048]);
                    hin[2048] = self.kv_len as f32;
                    hin[2049] = rp as f32;
                }
                g.replay(wg.step);
                started = true;
                self.kv_len += 1;
                self.warmed_tokens += 1;
                rows_this_call += 1;
            }
            if started {
                g.sync_event(&wg.uploaded);
            }
        }
        // Save the last hidden state of this chunk so a small continuation chunk can bridge gap-free.
        g.copy(self.prev_stream, streams_base + ((n - 1) * 8192 * 4) as u64, 8192 * 4);
        self.has_prev_stream = true;
        self.warm_just_filled = self.kv_len > 0;
        self.warm_us += t0.elapsed().as_micros();
        (rows_this_call, cap_ns)
    }

    pub(super) fn report(&self) {
        let denom = self.proposed.max(1) as f64 * 1000.0;
        let per_draft = if self.proposed > 0 {
            self.draft_us as f64 / denom
        } else {
            0.0
        };
        let warm_ms = self.warm_us as f64 / 1000.0;
        if self.pre_us > 0 || self.cpu_us > 0 || self.post_us > 0 {
            eprintln!(
                "mtp-blk40 attempts={} accepted={}/{} ({:.1}%) rewinds={} skips={} draft_ms={:.2}/tok (pre={:.2} cpu={:.2} post={:.2}) warm={}/{} ({:.2}ms)",
                self.attempts,
                self.accepted,
                self.proposed,
                if self.proposed > 0 {
                    100.0 * self.accepted as f64 / self.proposed as f64
                } else {
                    0.0
                },
                self.rewinds,
                self.skips,
                per_draft,
                self.pre_us as f64 / denom,
                self.cpu_us as f64 / denom,
                self.post_us as f64 / denom,
                self.kv_len,
                self.warmed_tokens,
                warm_ms
            );
        } else {
            eprintln!(
                "mtp-blk40 attempts={} accepted={}/{} ({:.1}%) rewinds={} skips={} draft_ms={:.2}/tok warm={}/{} ({:.2}ms)",
                self.attempts,
                self.accepted,
                self.proposed,
                if self.proposed > 0 {
                    100.0 * self.accepted as f64 / self.proposed as f64
                } else {
                    0.0
                },
                self.rewinds,
                self.skips,
                per_draft,
                self.kv_len,
                self.warmed_tokens,
                warm_ms
            );
        }
    }

    fn ensure_graphs(&mut self, g: &mut Gpu, target_streams: u64, vocab: u64) -> Option<u64> {
        if let Some(gr) = &self.graphs {
            if gr.target_streams == target_streams && gr.vocab == vocab {
                return None;
            }
        }
        let t_cap = study::qpc_now();
        let host_in = g.alloc_pinned(2050 * 4);
        let host_routed = g.alloc_pinned(2064 * 4);
        let host_cpu_sum = g.alloc_pinned(2048 * 4);
        let host_res = g.alloc_pinned(8);
        let ready = g.event();
        let w = |key: &str| self.ptrs[&format!("blk.40.{key}")];

        let capture_pre = |g: &mut Gpu, src_streams: u64| -> usize {
            g.sync();
            g.begin();
            g.upload_async_ptr(self.emb, host_in, 2050 * 4);
            g.launch("rms", 1, 1, 256, &mut [self.emb, w("nextn.enorm.weight"), self.e_norm, 0]);
            g.launch("q4_stream_norm", 4, 1, 256, &mut [src_streams, w("nextn.hnorm.weight"), self.h_norm]);
            g.launch(
                "q4_mv13_eh4",
                2048 / 16,
                1,
                128,
                &mut [
                    w("nextn.eh_proj.weight"),
                    self.e_norm,
                    self.h_norm,
                    self.streams_40,
                    u64::from(self.swap_eh),
                ],
            );
            // Attention hyper-connection
            g.launch("q4_stream_norm", 4, 1, 256, &mut [self.streams_40, w("hc_attn_norm.weight"), self.xn]);
            g.launch("q4_mv13", 260u32.div_ceil(16), 1, 128, &mut [w("hc_attn_down_inject.weight"), self.xn, self.low, 8192, 260]);
            g.launch("q4_hc_low", 1, 1, 256, &mut [self.low, self.act, self.inject]);
            g.launch("q4_mv13", 8192 / 16, 1, 128, &mut [w("hc_attn_up.weight"), self.act, self.gate, 256, 8192]);
            g.launch("q4_hc_mix", 8, 1, 256, &mut [self.xn, self.gate, self.norm]);
            // QSA dense attention over compact 2048-slot MTP KV (tiles=32 masked dynamically by *pos)
            g.launch("q4_mv13", 8192 / 16, 1, 128, &mut [w("attn_q.weight"), self.norm, self.qkv, 2048, 8192]);
            g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("attn_k.weight"), self.norm, self.k, 2048, 512]);
            g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("attn_v.weight"), self.norm, self.v, 2048, 512]);
            g.launch(
                "q4_heads_decode",
                18,
                1,
                256,
                &mut [
                    self.pos,
                    w("attn_q_norm.weight"),
                    w("attn_k_norm.weight"),
                    self.qkv,
                    self.k,
                    self.v,
                    self.temp,
                    self.kv,
                ],
            );
            g.launch("q4_attn_grouped", MTP_KV_TILES, 2, 64, &mut [self.pos, self.temp, self.kv, self.partial]);
            g.launch("merge", 16, 1, 256, &mut [self.pos, self.partial, self.qkv, self.att, MTP_KV_TILES as u64]);
            g.launch("q4_mv13", 2048 / 16, 1, 128, &mut [w("attn_output.weight"), self.att, self.out, 4096, 2048]);
            g.launch("q4_hc_add", 8, 1, 256, &mut [self.streams_40, self.out, self.inject]);
            // FFN hyper-connection + router
            g.launch("q4_stream_norm", 4, 1, 256, &mut [self.streams_40, w("hc_ffn_norm.weight"), self.xn]);
            g.launch("q4_mv13", 260u32.div_ceil(16), 1, 128, &mut [w("hc_ffn_down_inject.weight"), self.xn, self.low, 8192, 260]);
            g.launch("q4_hc_low", 1, 1, 256, &mut [self.low, self.act, self.inject]);
            g.launch("q4_mv13", 8192 / 16, 1, 128, &mut [w("hc_ffn_up.weight"), self.act, self.gate, 256, 8192]);
            g.launch("q4_hc_mix", 8, 1, 256, &mut [self.xn, self.gate, self.norm]);
            g.launch("mvf", 64, 1, 128, &mut [w("ffn_gate_inp.weight"), self.norm, self.route]);
            g.launch("route", 1, 1, 256, &mut [self.route, self.ids]);
            // Hand off norm+ids to host while GPU overlaps shared expert!
            g.capture_dtoh_ptr(host_routed, self.norm, 2064 * 4);
            g.record_external(&ready);
            g.launch("shared_gate", 1, 1, 256, &mut [w("ffn_gate_inp_shexp.weight"), self.norm, self.share]);
            g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("ffn_gate_shexp.weight"), self.norm, self.eg, 2048, 512]);
            g.launch("q4_mv13", 512 / 16, 1, 128, &mut [w("ffn_up_shexp.weight"), self.norm, self.eu, 2048, 512]);
            g.launch("gated", 2, 1, 256, &mut [self.eg, self.eu]);
            g.launch("q4_mv13", 2048 / 16, 1, 128, &mut [w("ffn_down_shexp.weight"), self.eg, self.out, 512, 2048]);
            g.end()
        };

        let pre_target = capture_pre(g, target_streams);
        let pre_self = capture_pre(g, self.streams_40);

        g.sync();
        g.begin();
        g.upload_async_ptr(self.cpu_sum, host_cpu_sum, 2048 * 4);
        g.launch(
            "q4_finish_ffn",
            8,
            1,
            256,
            &mut [self.streams_40, self.cpu_sum, 0, self.ids, self.out, self.share, self.inject],
        );
        g.launch("q4_stream_norm", 4, 1, 256, &mut [self.streams_40, w("nextn.hc_head_norm.weight"), self.xn]);
        g.launch("q4_mv13", 256 / 16, 1, 128, &mut [w("nextn.hc_head_down.weight"), self.xn, self.low, 8192, 256]);
        g.launch("q4_hc_low", 1, 1, 256, &mut [self.low, self.act, 0]);
        g.launch("q4_mv13", 8192 / 16, 1, 128, &mut [w("nextn.hc_head_up.weight"), self.act, self.gate, 256, 8192]);
        g.launch("q4_hc_mix", 8, 1, 256, &mut [self.xn, self.gate, self.norm]);
        if std::env::var("WARP_Q4_MTP_OLD_HEAD").as_deref() == Ok("1") {
            g.launch("q4_six_head_v2", 248320 / 8, 1, 256, &mut [vocab, self.norm, self.logits, HEAD_BLOCKS as u64]);
            g.launch("q4_argmax_prob", 1, 1, 1024, &mut [self.logits, self.res, 248320]);
        } else {
            g.launch("q4_six_head_mtp", 248320 / 8, 1, 256, &mut [vocab, self.norm, self.logits, HEAD_BLOCKS as u64]);
            g.launch("q4_mtp_merge", 1, 1, 1024, &mut [self.logits, self.res, (248320 / 8) as u64]);
        }
        g.capture_dtoh_ptr(host_res, self.res, 8);
        let post = g.end();

        let cap_ns = study::qpc_delta_ns(t_cap, study::qpc_now(), study::qpc_freq());
        self.graphs = Some(MtpGraphs {
            target_streams,
            vocab,
            pre_target,
            pre_self,
            post,
            ready,
            host_in,
            host_routed,
            host_cpu_sum,
            host_res,
        });
        Some(cap_ns)
    }

    pub(super) fn draft_k(
        &mut self,
        g: &mut Gpu,
        pool: &Pool,
        vocab: u64,
        emb_fn: impl Fn(u32, &mut [f32]),
        target_streams: u64,
        current_tok: u32,
        start_pos: usize,
        k: usize,
    ) -> (Vec<u32>, usize, usize, bool, Option<u64>) {
        let cap_ns = self.ensure_graphs(g, target_streams, vocab);
        self.warm_just_filled = false;
        let t0 = Instant::now();
        let saved_kv = self.kv_len;
        let mut written = 0usize;
        let mut wrapped = false;
        let mut drafts = Vec::with_capacity(k);
        let mut tok = current_tok;
        let mut cpu_out = [0f32; 2052];
        let mut cum_p = 1.0f32;
        let timed = std::env::var_os("WARP_Q4_STAGE_TIMES").is_some();
        let gr = self.graphs.as_ref().unwrap();
        for step in 0..k {
            if self.kv_len >= MTP_KV_CAP {
                self.kv_len = 0;
                wrapped = true;
            }
            let rp = ((start_pos + step) as isize + self.rope_shift).max(0) as usize;
            unsafe {
                let hin = std::slice::from_raw_parts_mut(gr.host_in.cast::<f32>(), 2050);
                emb_fn(tok, &mut hin[..2048]);
                hin[2048] = self.kv_len as f32;
                hin[2049] = rp as f32;
            }
            let tp = timed.then(Instant::now);
            g.replay(if step == 0 { gr.pre_target } else { gr.pre_self });
            g.sync_event(&gr.ready);
            if let Some(t) = tp {
                self.pre_us += t.elapsed().as_micros();
            }
            let tc = timed.then(Instant::now);
            let routed = unsafe { &*(gr.host_routed.cast::<[f32; 2064]>()) };
            pool.eval(self.experts, routed, &mut cpu_out);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cpu_out.as_ptr().cast::<u8>(),
                    gr.host_cpu_sum,
                    2048 * 4,
                );
            }
            if let Some(t) = tc {
                self.cpu_us += t.elapsed().as_micros();
            }
            let tq = timed.then(Instant::now);
            g.replay(gr.post);
            g.sync();
            if let Some(t) = tq {
                self.post_us += t.elapsed().as_micros();
            }
            self.kv_len += 1;
            written += 1;
            let res = unsafe { std::slice::from_raw_parts(gr.host_res.cast::<f32>(), 2) };
            let next_id = res[0] as u32;
            let p_max = res[1];
            if next_id >= 248044 {
                break;
            }
            cum_p *= p_max;
            if self.dynamic && step == 0 && p_max < 0.25 {
                // First draft is almost certain to reject; avoid verify+rewind overhead.
                self.skips += 1;
                break;
            }
            drafts.push(next_id);
            tok = next_id;
            if self.dynamic && step + 1 < k && cum_p < self.thresh {
                break;
            }
        }
        self.draft_us += t0.elapsed().as_micros();
        (drafts, saved_kv, written, wrapped, cap_ns)
    }

    pub(super) fn commit(
        &mut self,
        saved_kv: usize,
        written: usize,
        wrapped: bool,
        accepted_drafts: usize,
    ) {
        self.kv_len = commit_kv_len(saved_kv, written, wrapped, accepted_drafts, MTP_KV_CAP);
    }
}

impl Runner {
    pub(super) fn mtp_next(&mut self, current: u32, remaining: usize) -> Vec<u32> {
        let k = self.mtp_k.min(remaining.saturating_sub(1));
        if k == 0 || self.mtp.is_none() || self.at + k + 1 > self.ctx {
            return vec![self.advance(current)];
        }
        let mut mtp = self.mtp.take().unwrap();
        let vocab = self.device["output.weight"];
        let emb_off = self.weights.tensors["token_embd.weight"].offset as usize;
        let raw = self.weights.body.bytes();
        let cursor_start = mtp.kv_len() as u64;
        let t_draft = study::qpc_now();
        let (drafts, saved_kv, written, wrapped, cap_ns) = mtp.draft_k(
            &mut self.g,
            &self.pool,
            vocab,
            |tok, dst| {
                let off = emb_off + tok as usize * 1152;
                decode_iq4_nl(&raw[off..off + 1152], dst);
            },
            self.streams,
            current,
            self.mpos,
            k,
        );
        let draft_ns = study::qpc_delta_ns(t_draft, study::qpc_now(), study::qpc_freq());
        self.mtp = Some(mtp);
        if let Some(cap) = cap_ns {
            let (free_b, total_b) = self.g.mem_info();
            if let Some(st) = self.study.as_mut() {
                st.req_graph_captures += 1;
                st.req_graph_capture_ns += cap;
                st.emit_memory(
                    "tg",
                    "after_mtp_draft_graph_capture",
                    "cuda_graph",
                    "capture",
                    free_b as u64,
                    total_b as u64,
                    None,
                    None,
                    Some(1),
                    Some(cap),
                    None,
                );
            }
        }
        if let Some(st) = self.study.as_mut() {
            st.req_draft_ns += draft_ns;
        }
        if drafts.is_empty() {
            return vec![self.advance(current)];
        }
        let mut inputs = Vec::with_capacity(drafts.len() + 1);
        inputs.push(current);
        inputs.extend_from_slice(&drafts);
        if let Some(st) = self.study.as_mut() {
            st.pending_source = "mtp";
            st.pending_draft_ns = draft_ns;
            st.pending_draft_cursor_start = Some(cursor_start);
            st.pending_mtp_commit = Some((saved_kv, written, wrapped));
        }
        let predictions = copy::verify(self, &inputs);
        let acc = predictions.len() - 1;
        let already_committed = self
            .study
            .as_mut()
            .is_some_and(|st| st.pending_mtp_commit.take().is_none());
        if let Some(m) = self.mtp.as_mut() {
            m.attempts += 1;
            m.proposed += drafts.len();
            m.accepted += acc;
            if predictions.len() < inputs.len() {
                m.rewinds += 1;
            }
            if !already_committed {
                m.commit(saved_kv, written, wrapped, acc);
            }
        }
        predictions
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_commit_cursor_bounds_and_wrap() {
        // Partial acceptance advances by accepted + 1 within written rows.
        assert_eq!(commit_kv_len(100, 4, false, 0, 2048), 101);
        assert_eq!(commit_kv_len(100, 4, false, 2, 2048), 103);
        assert_eq!(commit_kv_len(100, 4, false, 3, 2048), 104);
        // Full acceptance (4/4) MUST NOT advance past the 4 actually written rows!
        assert_eq!(commit_kv_len(100, 4, false, 4, 2048), 104);
        // Crossing the 2048 wrap boundary resets conservatively to 0 (no stale gap).
        assert_eq!(commit_kv_len(2046, 4, true, 4, 2048), 0);
        assert_eq!(commit_kv_len(2047, 2, true, 1, 2048), 0);
        assert_eq!(commit_kv_len(2048, 1, true, 0, 2048), 0);
    }

    #[test]
    fn mtp_warm_parse_bounds() {
        assert_eq!(parse_warm_n(None, 2048), DEFAULT_MTP_WARM);
        assert_eq!(parse_warm_n(Some(""), 2048), DEFAULT_MTP_WARM);
        assert_eq!(parse_warm_n(Some("0"), 2048), 0);
        assert_eq!(parse_warm_n(Some("bad"), 2048), 0);
        assert_eq!(parse_warm_n(Some("64"), 2048), 64);
        assert_eq!(parse_warm_n(Some(" 128 "), 2048), 128);
        assert_eq!(parse_warm_n(Some("9999"), 2048), 2048);
    }

    #[test]
    fn mtp_warm_plan_contiguous_windows() {
        // Disabled -> empty range.
        assert_eq!(warm_plan(0, false, true, 512, 2048, 0), (0, 512, false));
        // Short prompt (code: 43 tok, warm=64): fills 42 pairs (r=1..43) into kv[0..42].
        assert_eq!(warm_plan(0, false, true, 43, 2048, 64), (0, 1, false));
        // Single-token prompt: 0 pairs possible.
        assert_eq!(warm_plan(0, false, true, 1, 2048, 64), (0, 1, false));
        // Full chunk (512 tok, warm=64): resets kv=0, fills final 64 pairs (r=448..512).
        assert_eq!(warm_plan(0, false, true, 512, 2048, 64), (0, 448, false));
        assert_eq!(warm_plan(64, true, false, 512, 2048, 64), (0, 448, false));
        // Small tail chunk after a 512 chunk (8 tok, warm=64): bridges gap-free using prev_stream!
        assert_eq!(warm_plan(64, true, false, 8, 2048, 64), (64, 0, true));
        // Exact boundary where kv_len + n == cap.
        assert_eq!(warm_plan(2040, true, false, 8, 2048, 64), (2040, 0, true));
        // Overflow past cap wraps cleanly to kv=0 with no partial gap.
        assert_eq!(warm_plan(2041, true, false, 8, 2048, 64), (0, 1, false));
        // Fresh prompt start ignores any stale kv_len / has_prev_stream.
        assert_eq!(warm_plan(64, true, true, 12, 2048, 64), (0, 1, false));
        // Continuation without prev_stream resets cleanly instead of introducing a gap.
        assert_eq!(warm_plan(64, false, false, 12, 2048, 64), (0, 1, false));
        // warm_n > cap clamps to cap.
        assert_eq!(warm_plan(0, false, true, 5000, 2048, 4096), (0, 2952, false));
    }
}
