//! Native Qwen4 blk.40 NextN / Multi-Token Prediction (MTP) speculative drafter.
//! Keeps all 27 dense blk.40 tensors (38.4 MiB) in native GGUF Q5_K/BF16/F32 on GPU,
//! runs blk.40's 256 routed Q5_K experts on CPU via the shared thread pool, and retains
//! a compact 2,048-position dense KV cache (4 MiB). Captured into 2 CUDA graphs
//! (pre+shared overlapped with CPU, post+head) for ~4 ms/draft on Pascal.
//! Every drafted token is verified by the exact 40-layer target model; zero quality loss.
use super::*;
use crate::gguf::Tensor as Weight;
use crate::gpu::Gpu;

const MTP_KV_CAP: usize = 2048;
const MTP_KV_TILES: u32 = (MTP_KV_CAP / 64) as u32;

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
    pub(super) swap_eh: bool,
    pub(super) rope_shift: isize,
    pub(super) thresh: f32,
    pub(super) dynamic: bool,
    pub(super) proposed: usize,
    pub(super) accepted: usize,
    pub(super) attempts: usize,
    pub(super) rewinds: usize,
    pub(super) skips: usize,
    draft_us: u128,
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
        eprintln!(
            "Qwen4 blk.40 NextN/MTP loaded ({} MiB VRAM, kv={MTP_KV_CAP}, swap_eh={swap_eh}, rope_shift={rope_shift}, thresh={thresh:.2})",
            total >> 20
        );
        Some(Self {
            ptrs,
            experts,
            kv,
            kv_len: 0,
            streams_40,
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
            swap_eh,
            rope_shift,
            thresh,
            dynamic,
            proposed: 0,
            accepted: 0,
            attempts: 0,
            rewinds: 0,
            skips: 0,
            draft_us: 0,
        })
    }

    pub(super) fn reset(&mut self) {
        self.kv_len = 0;
        self.proposed = 0;
        self.accepted = 0;
        self.attempts = 0;
        self.rewinds = 0;
        self.skips = 0;
        self.draft_us = 0;
    }

    pub(super) fn report(&self) {
        let per_draft = if self.proposed > 0 {
            self.draft_us as f64 / self.proposed as f64 / 1000.0
        } else {
            0.0
        };
        eprintln!(
            "mtp-blk40 attempts={} accepted={}/{} ({:.1}%) rewinds={} skips={} draft_ms={:.2}/tok",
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
            per_draft
        );
    }

    fn ensure_graphs(&mut self, g: &mut Gpu, target_streams: u64, vocab: u64) {
        if let Some(gr) = &self.graphs {
            if gr.target_streams == target_streams && gr.vocab == vocab {
                return;
            }
        }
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
        g.launch("q4_six_head_v2", 248320 / 8, 1, 256, &mut [vocab, self.norm, self.logits, HEAD_BLOCKS as u64]);
        g.launch("q4_argmax_prob", 1, 1, 1024, &mut [self.logits, self.res, 248320]);
        g.capture_dtoh_ptr(host_res, self.res, 8);
        let post = g.end();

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
    ) -> (Vec<u32>, usize) {
        self.ensure_graphs(g, target_streams, vocab);
        let t0 = Instant::now();
        let saved_kv = self.kv_len;
        let mut drafts = Vec::with_capacity(k);
        let mut tok = current_tok;
        let mut cpu_out = [0f32; 2052];
        let mut cum_p = 1.0f32;
        let gr = self.graphs.as_ref().unwrap();
        for step in 0..k {
            if self.kv_len >= MTP_KV_CAP {
                self.kv_len = 0;
            }
            let rp = ((start_pos + step) as isize + self.rope_shift).max(0) as usize;
            unsafe {
                let hin = std::slice::from_raw_parts_mut(gr.host_in.cast::<f32>(), 2050);
                emb_fn(tok, &mut hin[..2048]);
                hin[2048] = self.kv_len as f32;
                hin[2049] = rp as f32;
            }
            g.replay(if step == 0 { gr.pre_target } else { gr.pre_self });
            g.sync_event(&gr.ready);
            let routed = unsafe { &*(gr.host_routed.cast::<[f32; 2064]>()) };
            pool.eval(self.experts, routed, &mut cpu_out);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cpu_out.as_ptr().cast::<u8>(),
                    gr.host_cpu_sum,
                    2048 * 4,
                );
            }
            g.replay(gr.post);
            g.sync();
            self.kv_len += 1;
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
        (drafts, saved_kv)
    }

    pub(super) fn commit(&mut self, saved_kv: usize, accepted_drafts: usize) {
        self.kv_len = (saved_kv + accepted_drafts + 1).min(MTP_KV_CAP);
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
        let (drafts, saved_kv) = mtp.draft_k(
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
        self.mtp = Some(mtp);
        if drafts.is_empty() {
            return vec![self.advance(current)];
        }
        let mut inputs = Vec::with_capacity(drafts.len() + 1);
        inputs.push(current);
        inputs.extend_from_slice(&drafts);
        let predictions = copy::verify(self, &inputs);
        let acc = predictions.len() - 1;
        if let Some(m) = self.mtp.as_mut() {
            m.attempts += 1;
            m.proposed += drafts.len();
            m.accepted += acc;
            if predictions.len() < inputs.len() {
                m.rewinds += 1;
            }
            m.commit(saved_kv, acc);
        }
        predictions
    }
}
