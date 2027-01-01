//! Layer-major prefill. Keep the single-token graph and its state layout
//! intact so a chunk can be followed by either another chunk or decode.
use super::*;

pub(super) const MAX_STAGE: usize = 256;
pub(super) const MAX_BATCH: usize = MAX_STAGE * 2;

/// Device-side pre-conv/PLE/raw-key snapshot captured during speculative verify so
/// rejected prefixes rewind DeltaNet + PLE + sparse tail in < 2 ms instead of replaying all 40 layers.
#[derive(Clone, Copy)]
pub(super) struct RewindTrace {
    pub(super) qkv: u64,
    pub(super) beta: u64,
    pub(super) alpha: u64,
    pub(super) ple: u64,
    pub(super) raw: u64,
    pub(super) n: usize,
}
impl RewindTrace {
    pub(super) fn bytes(n: usize) -> usize {
        let qkv = (30 * n * 8192 * 4).next_multiple_of(256);
        let beta = (30 * n * 32 * 4).next_multiple_of(256);
        let alpha = (30 * n * 32 * 4).next_multiple_of(256);
        let ple = ((9 + n) * 8192 * 4).next_multiple_of(256);
        let raw = (10 * n * 128 * 4).next_multiple_of(256);
        qkv + beta + alpha + ple + raw
    }
    pub(super) fn at(base: u64, n: usize) -> Self {
        let mut p = base;
        let mut take = |sz: usize| {
            let a = p;
            p += sz.next_multiple_of(256) as u64;
            a
        };
        let qkv = take(30 * n * 8192 * 4);
        let beta = take(30 * n * 32 * 4);
        let alpha = take(30 * n * 32 * 4);
        let ple = take((9 + n) * 8192 * 4);
        let raw = take(10 * n * 128 * 4);
        debug_assert_eq!((p - base) as usize, Self::bytes(n));
        Self { qkv, beta, alpha, ple, raw, n }
    }
}

// A single stage always fits one MiB per row. A pipelined batch keeps
// just the boundary values for both stages, plus one shared scratch area.
pub(super) fn scratch_mib(rows: usize) -> usize {
    rows.min(MAX_STAGE)
}
// q4_make_tiles8/32 emits ceil(routes / tile) tiles per nonempty expert.
// CPU layers already have the exact same routing rows as the GPU queue.
fn hot_tiles_n(selected: &[f32], present: &[u64], tile: u16) -> u32 {
    let mut counts = [0u16; 256];
    let mut tiles = 0;
    for row in selected.as_chunks::<16>().0 {
        for &id in &row[..8] {
            let e = id as usize;
            if present[e] != 0 {
                tiles += u32::from(counts[e] % tile == 0);
                counts[e] += 1;
            }
        }
    }
    tiles
}
#[cfg(test)]
fn hot_tiles(selected: &[f32], present: &[u64]) -> u32 {
    hot_tiles_n(selected, present, 8)
}

// On GPU-only layers avoid a blocking D2H read. Rounding each expert
// up to eight adds at most seven padded slots per expert.
fn tile_bound(n: usize) -> u32 {
    (8 * n).min(n + 7 * 256 / 8) as u32
}

const STREAM_WAVE_SLOTS: usize = 8;
const STREAM_DIRECT_WAVE: usize = 32;
const STREAM_RING_SLOTS: usize = STREAM_WAVE_SLOTS * 2;
const STREAM_SLOT_BYTES: usize = 1_900_544;
const STREAM_UP_OFF: u64 = 589_824;
const STREAM_DOWN_OFF: u64 = 1_179_648;

pub(super) struct Workspace {
    pub(super) base: u64,
    pub(super) capacity: usize,
    pub(super) bytes: usize,
    pinned_miss: [*mut u8; 2],
    pinned_map: [*mut u8; 2],
    pinned_ev: [crate::gpu::Event; 2],
    pinned_cap: usize,
    // Double-buffered GPU streaming ring for heavy uncached prefill experts (16 slots = 29 MiB).
    stream_ring: u64,
    stream_tbl: [u64; 2],
    stream_tbl_host: [*mut u8; 2],
    stream_hot_tbl_host: *mut u8,
    stream_up_ev: [crate::gpu::Event; 2],
    stream_comp_ev: [crate::gpu::Event; 2],
    stream_dma: Option<crate::gpu::UploadStream>,
}
impl Drop for Workspace {
    fn drop(&mut self) {
        self.stream_dma.take();
        for p in self.pinned_miss {
            if !p.is_null() {
                unsafe { cuMemFreeHost_shim(p); }
            }
        }
        for p in self.pinned_map {
            if !p.is_null() {
                unsafe { cuMemFreeHost_shim(p); }
            }
        }
        for p in self.stream_tbl_host {
            if !p.is_null() {
                unsafe { cuMemFreeHost_shim(p); }
            }
        }
        if !self.stream_hot_tbl_host.is_null() {
            unsafe { cuMemFreeHost_shim(self.stream_hot_tbl_host); }
        }
    }
}
#[link(name = "nvcuda", kind = "raw-dylib")]
extern "system" {
    #[link_name = "cuMemFreeHost"]
    fn cuMemFreeHost_shim(p: *mut u8) -> i32;
}
impl Workspace {
    // Prefill stores the 8192-wide final streams at the front. The checked
    // per-batch bound below keeps the device checkpoint outside live scratch.
    pub(super) fn draft_space(&self, n: usize, bytes: usize) -> (u64, u64) {
        assert!(
            n <= self.capacity && ((n + 1) << 20) + bytes <= self.bytes,
            "prompt-copy needs extra workspace, use --batch 128"
        );
        (self.base, self.base + (self.bytes - bytes) as u64)
    }

    pub(super) fn new(g: &Gpu, requested: usize) -> Self {
        // One MiB per row covers the 33-tile attention scratch plus all
        // activations. Reserve another MiB for history and alignment.
        let available = (g.free() >> 20).saturating_sub(97);
        let capacity = if available >= MAX_STAGE { requested } else { requested.min(available) };
        let bytes = if capacity > 1 {
            (scratch_mib(capacity) + 1) << 20
        } else {
            0
        };
        if capacity < requested {
            eprintln!(
                "Prefill limited to {} positions by available VRAM",
                capacity.max(1)
            );
        }
        let base = if bytes > 0 { g.alloc(bytes) } else { 0 };
        let stage_cap = capacity.min(MAX_STAGE);
        let (pinned_miss, pinned_map, pinned_cap) = if stage_cap >= 16 {
            let miss_bytes = stage_cap * 8 * 2048 * 4;
            let map_bytes = stage_cap * 8 * 4;
            (
                [g.alloc_pinned(miss_bytes), g.alloc_pinned(miss_bytes)],
                [g.alloc_pinned(map_bytes), g.alloc_pinned(map_bytes)],
                stage_cap,
            )
        } else {
            ([std::ptr::null_mut(); 2], [std::ptr::null_mut(); 2], 0)
        };
        let stream_bytes = STREAM_RING_SLOTS * STREAM_SLOT_BYTES;
        let has_stream = stage_cap >= 64 && g.free() > stream_bytes + (200 << 20);
        let (stream_ring, stream_tbl, stream_tbl_host, stream_hot_tbl_host, stream_dma) = if has_stream {
            (
                g.alloc(stream_bytes),
                [g.alloc(256 * 8), g.alloc(256 * 8)],
                [g.alloc_pinned(256 * 8), g.alloc_pinned(256 * 8)],
                g.alloc_pinned(40 * 256 * 8),
                Some(crate::gpu::UploadStream::new(g.context())),
            )
        } else {
            (0, [0, 0], [std::ptr::null_mut(); 2], std::ptr::null_mut(), None)
        };
        Self {
            base,
            capacity: capacity.max(1),
            bytes,
            pinned_miss,
            pinned_map,
            pinned_ev: [g.event(), g.event()],
            pinned_cap,
            stream_ring,
            stream_tbl,
            stream_tbl_host,
            stream_hot_tbl_host,
            stream_up_ev: [g.event(), g.event()],
            stream_comp_ev: [g.event(), g.event()],
            stream_dma,
        }
    }
}

impl Runner {
    // Fill hot slots early. A first 512-row batch otherwise runs entirely
    // on CPU experts and delays the first upload until all 512 are done.
    pub(super) fn worker_batch(&self, cap: usize) -> usize {
        if self.ramp && self.hot.as_ref().is_some_and(|h| {
            h.burst_uploads > 0 && h.resident() < h.cap.min(1536)
        }) {
            cap.min(128)
        } else {
            cap
        }
    }

    pub(super) fn prompt(&mut self, ids: &[u32], rows: &[f32], batch: usize) -> usize {
        assert_eq!(rows.len(), ids.len() * 2048);
        let batch = batch.min(self.workspace.capacity);
        let batch = if self.pipeline && self.mpos == self.at && self.profile.is_none() {
            batch
        } else {
            batch.min(MAX_STAGE)
        };
        let mut bytes = 0;
        if batch == 1 {
            for (&id, ple) in ids.iter().zip(rows.chunks_exact(2048)) {
                self.step(id, ple, false);
            }
            let bytes = self.weights.experts[..self.cpu_layers]
                .iter()
                .flatten()
                .map(|w| w.len / 256 * 8)
                .sum::<usize>();
            return bytes * ids.len();
        }
        let chunks = ids.chunks(batch).zip(rows.chunks(batch * 2048));
        let total_chunks = ids.len().div_ceil(batch);
        let warm_n = self.mtp.as_ref().map_or(0, |m| m.warm_n);
        let prev_skip = self.skip_mtp_warm;
        for (idx, (tokens, ple)) in chunks.enumerate() {
            let rem_after = ids.len().saturating_sub((idx + 1) * batch);
            self.skip_mtp_warm = prev_skip || (warm_n > 0 && rem_after >= warm_n);
            if self.mpos != self.at {
                let p3: Vec<[i32; 3]> = (0..tokens.len())
                    .map(|r| [(self.mpos + r) as i32; 3])
                    .collect();
                bytes += self.prefill_ex(tokens, ple, Some(&p3), None, None, study::RoutePhase::Prefill);
                self.mpos += tokens.len();
            } else {
                bytes += self.prefill_ex(tokens, ple, None, None, None, study::RoutePhase::Prefill);
                self.mpos += tokens.len();
            }
            if idx + 1 < total_chunks {
                if let Some(hot) = self.hot.as_mut() {
                    hot.between_chunks(&self.g, &self.weights.experts);
                }
            }
        }
        self.skip_mtp_warm = prev_skip;
        bytes
    }

    pub(super) fn prompt_mm(
        &mut self,
        ids: &[u32],
        rows: &[f32],
        pos3: &[[i32; 3]],
        embds: &[Option<&[f32]>],
        mpos_after: usize,
        batch: usize,
    ) -> usize {
        assert_eq!(rows.len(), ids.len() * 2048);
        assert_eq!(pos3.len(), ids.len());
        assert_eq!(embds.len(), ids.len());
        let batch = batch.min(self.workspace.capacity).clamp(1, MAX_STAGE);
        let mut bytes = 0;
        let total_chunks = ids.len().div_ceil(batch);
        for (idx, start) in (0..ids.len()).step_by(batch).enumerate() {
            let end = (start + batch).min(ids.len());
            bytes += self.prefill_ex(
                &ids[start..end],
                &rows[start * 2048..end * 2048],
                Some(&pos3[start..end]),
                Some(&embds[start..end]),
                None,
                study::RoutePhase::Prefill,
            );
            if idx + 1 < total_chunks {
                if let Some(hot) = self.hot.as_mut() {
                    hot.between_chunks(&self.g, &self.weights.experts);
                }
            }
        }
        self.mpos = mpos_after;
        bytes
    }

    pub(super) fn prompt_rewind(&mut self, ids: &[u32], rows: &[f32], trace: &RewindTrace) -> usize {
        assert_eq!(ids.len(), trace.n);
        assert_eq!(rows.len(), ids.len() * 2048);
        let bytes = self.prefill_ex(ids, rows, None, None, Some(*trace), study::RoutePhase::Verify);
        self.mpos += ids.len();
        bytes
    }

    /// Controlled 40-layer replay path for Experiment C (`WARP_STUDY_RECOVERY=replay`):
    /// executes `ids` through all 40 layers with zero incidental MTP warming and read-only
    /// `HotCache` lookup so `HotCache` owners/frequencies match the `trace` arm bit-for-bit.
    pub(super) fn prompt_replay(&mut self, ids: &[u32], rows: &[f32]) -> usize {
        assert!(!ids.is_empty());
        assert_eq!(rows.len(), ids.len() * 2048);
        let prev_skip = self.skip_mtp_warm;
        self.skip_mtp_warm = true;
        let bytes = self.prefill_ex(ids, rows, None, None, None, study::RoutePhase::Replay);
        self.mpos += ids.len();
        self.skip_mtp_warm = prev_skip;
        bytes
    }

    /// Bit-exact <2ms state rewind after a speculative verify rejection:
    /// rolls restored recurrent (conv + DeltaNet), PLE history, and sparse raw tail
    /// forward by `used` tokens using saved pre-conv activations (zero 40-layer replay).
    pub(super) fn apply_rewind(&mut self, trace: &RewindTrace, start_at: usize, start_mpos: usize, used: usize) {
        assert!(used > 0 && used < trace.n);
        let g = &mut self.g;
        let weights = &self.device;
        let history_bytes = 9 * 8192 * 4;
        g.copy(self.ple_state, trace.ple + (used * 8192 * 4) as u64, history_bytes);
        let scratch_temp = self.workspace.base;
        let ub = used as u32;
        for linear in 0..30usize {
            let i = linear + linear / 3;
            let h = self.recurrent + (linear * (4096 * 128 + 3 * 8192) * 4) as u64;
            let qkv = trace.qkv + (linear * trace.n * 8192 * 4) as u64;
            let beta = trace.beta + (linear * trace.n * 32 * 4) as u64;
            let alpha = trace.alpha + (linear * trace.n * 32 * 4) as u64;
            let w = |key: &str| weights[&format!("blk.{i}.{key}")];
            g.launch("scan_conv", 32, 1, 256, &mut [qkv, w("ssm_conv1d.weight"), h, ub as u64]);
            g.launch("l2", 32, ub, 128, &mut [qkv]);
            g.launch(
                "scan_delta",
                512,
                1,
                DELTA_THREADS,
                &mut [
                    h + 3 * 8192 * 4,
                    qkv,
                    w("ssm_a"),
                    w("ssm_dt.bias"),
                    alpha,
                    beta,
                    scratch_temp,
                    ub as u64,
                ],
            );
        }
        if let Some(s) = &self.sparse {
            g.floats(self.pos, &[start_at as f32, start_mpos as f32]);
            for a in 0..10usize {
                let raw = trace.raw + (a * trace.n * 128 * 4) as u64;
                let tail = s.tail + (a * 384 * 4) as u64;
                g.launch("qsa_tail", 1, 1, 128, &mut [self.pos, raw, tail, ub as u64]);
            }
        }
    }

    fn prefill_ex(
        &mut self,
        tokens: &[u32],
        ple: &[f32],
        pos3: Option<&[[i32; 3]]>,
        embds: Option<&[Option<&[f32]>]>,
        rewind: Option<RewindTrace>,
        phase: study::RoutePhase,
    ) -> usize {
        let n = tokens.len();
        assert!(n > 0 && n <= self.workspace.capacity && self.at + n <= self.ctx);
        let chunk_stats_before = self
            .hot
            .as_ref()
            .filter(|_| phase == study::RoutePhase::Prefill && self.study.is_some())
            .map(|h| h.phase_stats[study::RoutePhase::Prefill as usize].clone());
        if let Some(hot) = &mut self.hot {
            hot.set_phase(phase);
            hot.reserve_kv(&self.g, self.at + n);
        }
        self.flush_stripe_events();
        let b = n as u32;
        let timed = std::env::var_os("WARP_Q4_STAGE_TIMES").is_some();
        let begin = timed.then(Instant::now);
        let (mut wait, mut cpu, mut send, mut misses) = (0u128, 0u128, 0u128, 0usize);
        let prof = self.profile.is_some();
        let lanes = if self.pipeline && n >= (if self.fast_pp_gpu { 64 } else { 128 }) && pos3.is_none() && rewind.is_none() && !prof {
            2
        } else {
            1
        };
        let width = n.div_ceil(lanes);
        assert!(width <= MAX_STAGE);
        let mut next = self.workspace.base;
        let mut alloc = |width: usize| {
            let p = next;
            next += (width * n * 4).next_multiple_of(256) as u64;
            p
        };
        let streams = alloc(8192);
        let inject = alloc(4);
        let norm = alloc(2064);
        let out = alloc(2048);
        let sum = alloc(2048);
        let ple_input = alloc(2048);
        // The next route can run before the CPU ranks are merged. Keep
        // expert products, queues and shared gate outside its scratch.
        let mut alloc = |cols: usize| {
            let p = next;
            next += (cols * width * 4).next_multiple_of(256) as u64;
            p
        };
        let share = alloc(1);
        let expert = alloc(40 * 1024);
        let qkv = alloc(8192);
        let temp = alloc(4096);
        let att = alloc(4096);
        // Attention reads norm, temp and cached keys, then merges into
        // att using qkv. The projection scratch is dead during this interval.
        let partial = alloc(0);
        let xn = alloc(8192);
        let gate = alloc(8192);
        let low = alloc(260);
        let act = alloc(256);
        let packed = alloc(2560);
        let fused = alloc(12288);
        let z = alloc(4096);
        let ba = alloc(64);
        let beta = alloc(32);
        let alpha = alloc(32);
        let k = alloc(512);
        let v = alloc(512);
        let route = alloc(256);
        let eg = alloc(4096);
        let eu = alloc(4096);
        let padded = alloc(8192);
        // Reserve nine additional rows at the end of the padded allocation.
        let history_bytes = 9 * 8192 * 4;
        let end = (next + history_bytes as u64).max(partial + (width * 33 * 16 * 258 * 4) as u64);
        let limit = ((scratch_mib(n) + 1) << 20).min(self.workspace.bytes);
        assert!(end <= self.workspace.base + limit as u64);
        let mut host = vec![0.; n * 2064];
        let t_emb = prof.then(Instant::now);
        if let Some(ov) = embds {
            for ((&id, maybe_e), row) in tokens
                .iter()
                .zip(ov.iter())
                .zip(host.chunks_exact_mut(2048))
            {
                if let Some(e) = maybe_e {
                    row.copy_from_slice(e);
                } else {
                    self.embedding(id, row);
                }
            }
        } else {
            for (&id, row) in tokens.iter().zip(host.chunks_exact_mut(2048)) {
                self.embedding(id, row);
            }
        }
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_emb) {
            p.pp_embed_ns += t.elapsed().as_nanos() as u64;
            p.pp_tokens += n as u64;
            p.pp_chunks += 1;
        }
        let g = &mut self.g;
        let weights = &self.device;
        let mut traffic = 0;
        let t_init = prof.then(Instant::now);
        g.floats(self.pos, &[self.at as f32, self.mpos as f32]);
        let mrope = if let Some(p3) = pos3 {
            let p3_bytes = unsafe {
                std::slice::from_raw_parts(p3.as_ptr().cast::<u8>(), std::mem::size_of_val(p3))
            };
            let tail_bytes = unsafe {
                std::slice::from_raw_parts(
                    self.tail_pos3.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&self.tail_pos3),
                )
            };
            g.upload(self.pos3_gpu, p3_bytes);
            g.upload(self.tail_pos3_gpu, tail_bytes);
            Some((self.pos3_gpu, self.tail_pos3_gpu))
        } else {
            None
        };
        if let Some(p) = self.profile.as_mut() {
            p.harvest_pp_gpu_layers(g);
        }
        g.floats(sum, &host[..2048 * n]);
        g.floats(ple_input, ple);
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_init) {
            p.pp_upload_init_ns += t.elapsed().as_nanos() as u64;
            g.record(&p.pp_a);
        }
        let mut t_pre = prof.then(Instant::now);
        let mut t_gpu_layers = None;
        // A text batch has two causal halves. The GPU can process the
        // next half's attention and routing while CPU experts run on the
        // current half. Each layer still sees rows in the original order.
        // Multimodal positions, profiler events and small batches keep
        // the single-stage path.
        if lanes == 2 {
            g.floats(self.pos3_gpu, &[(self.at + width) as f32, (self.mpos + width) as f32]);
        }
        // Both phases share temporary buffers on one ordered CUDA stream.
        // Only values live across the CPU boundary need per-lane addresses.
        let lane = |step: usize| {
            let start = (step % lanes) * width;
            let rows = width.min(n - start);
            let offset = |stride: usize| (start * stride * 4) as u64;
            let x = norm + offset(2064);
            (
                step / lanes, start, rows, rows as u32, streams + offset(8192),
                x, x + (rows * 2048 * 4) as u64, out + offset(2048),
                inject + offset(4),
            )
        };
        g.launch("q4_expand_rows", 32, b, 256, &mut [sum, streams]);
        let fast_pp_gpu = self.fast_pp_gpu;
        let stream_pp = self.stream_pp
            && self.workspace.stream_dma.is_some()
            && !prof
            && phase == study::RoutePhase::Prefill;
        if stream_pp {
            if let Some(hot) = self.hot.as_mut() {
                if hot.free_slots() > 0 && hot.has_pending() {
                    hot.drain(g);
                }
            }
        }
        let target_gpu_pct: usize = std::env::var("WARP_Q4_GPU_PCT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(73)
            .clamp(40, 95);
        let use_pinned = (fast_pp_gpu || stream_pp) && self.workspace.pinned_cap >= width && !prof;
        let mut slab_idx = 0usize;
        let mut slab_used = [false; 2];
        let mut stream_comp_used = [false; 2];
        let proj = |g: &mut Gpu, i: usize, b: u32, key: &str, dst: u64, cols: u64, rows: u64| {
            assert_eq!(rows % 4, 0);
            if fast_pp_gpu && b >= 64 && cols == 256 && rows >= 2048 {
                g.launch(
                    "q4_mm8_exact64_k256",
                    rows.div_ceil(64) as u32,
                    b.div_ceil(64),
                    256,
                    &mut [
                        weights[&format!("blk.{i}.{key}.weight")],
                        packed,
                        dst,
                        rows,
                        b as u64,
                    ],
                );
            } else if fast_pp_gpu && b >= 64 && cols >= 2048 && rows >= 2048 {
                g.launch(
                    "q4_mm8_w4",
                    rows.div_ceil(32) as u32,
                    b.div_ceil(64),
                    256,
                    &mut [
                        weights[&format!("blk.{i}.{key}.weight")],
                        packed,
                        dst,
                        cols,
                        rows,
                        b as u64,
                    ],
                );
            } else if fast_pp_gpu && b <= 4 && rows <= 512 {
                let k = match b {
                    2 => "q4_mm8_s2",
                    3 => "q4_mm8_s3",
                    _ => "q4_mm8_s4",
                };
                g.launch(
                    k,
                    rows.div_ceil(16) as u32,
                    1,
                    128,
                    &mut [
                        weights[&format!("blk.{i}.{key}.weight")],
                        packed,
                        dst,
                        cols,
                        rows,
                        b as u64,
                    ],
                );
            } else if fast_pp_gpu && b <= 4 {
                let k = match b {
                    2 => "q4_mm8_t2",
                    3 => "q4_mm8_t3",
                    _ => "q4_mm8_t4",
                };
                g.launch(
                    k,
                    rows.div_ceil(64) as u32,
                    1,
                    128,
                    &mut [
                        weights[&format!("blk.{i}.{key}.weight")],
                        packed,
                        dst,
                        cols,
                        rows,
                        b as u64,
                    ],
                );
            } else {
                g.launch(
                    "q4_mm8",
                    rows.div_ceil(64) as u32,
                    b.div_ceil(8),
                    128,
                    &mut [
                        weights[&format!("blk.{i}.{key}.weight")],
                        packed,
                        dst,
                        cols,
                        rows,
                        b as u64,
                    ],
                );
            }
        };
        let route_stage = |g: &mut Gpu, step: usize| {
            let (i, start, n, b, streams, norm, ids, out, inject) = lane(step);
            let position = if start == 0 { self.pos } else { self.pos3_gpu };
            let ple_input = ple_input + (start * 2048 * 4) as u64;
            let linear = (i - i / 4) as u64;
            macro_rules! launch {
                ($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$blocks,$rows,$threads,&mut[$($arg),+])}
            }
            macro_rules! quant {
                ($x:expr,$cols:expr) => {
                    launch!("quant_rows", b, $cols / 256, 256, $x, packed, $cols)
                };
            }
            let w = |key: &str| weights[&format!("blk.{i}.{key}")];
            macro_rules! mv {
                ($s:expr,$dst:expr,$cols:expr,$rows:expr) => {
                    proj(g, i, b, $s, $dst, $cols, $rows)
                };
            }
            macro_rules! hc {
                ($prefix:literal) => {{
                    launch!(
                        "q4_stream_norm",
                        4,
                        b,
                        256,
                        streams,
                        w(concat!($prefix, "_norm.weight")),
                        xn
                    );
                    quant!(xn, 8192);
                    mv!(concat!($prefix, "_down_inject"), low, 8192, 260);
                    launch!("q4_hc_low", 1, b, 256, low, act, inject);
                    quant!(act, 256);
                    mv!(concat!($prefix, "_up"), gate, 256, 8192);
                    launch!("q4_hc_mix", 8, b, 256, xn, gate, norm);
                }};
            }
            if i == 1 {
                // Reuse scratch that is dead until the attention mixer.
                let (key, value, kn, qn, gated) = (fused, out, gate, xn, qkv);
                for (rows, name, dst) in [(8192, "ple_key.weight", key), (2048, "ple_value.weight", value)] {
                    if self.ple_tiles && b >= 8 {
                        launch!("q4_bf16_rows", rows / 32, b.div_ceil(8), 128, w(name), ple_input, dst, b as u64);
                    } else {
                        launch!("q4_bf16", rows / 4, b, 128, w(name), ple_input, dst);
                    }
                }
                launch!(
                    "q4_stream_norm",
                    4,
                    b,
                    256,
                    key,
                    w("ple_norm_key.weight"),
                    kn
                );
                launch!(
                    "q4_stream_norm",
                    4,
                    b,
                    256,
                    streams,
                    w("ple_norm_query.weight"),
                    qn
                );
                g.copy(padded, self.ple_state, history_bytes);
                launch!(
                    "q4_ple_gate",
                    4,
                    b,
                    256,
                    kn,
                    qn,
                    value,
                    w("ple_norm_conv.weight"),
                    gated,
                    padded + history_bytes as u64
                );
                if let Some(tr) = rewind {
                    g.copy(tr.ple, padded, (9 + n) * 8192 * 4);
                }
                launch!(
                    "q4_ple_conv",
                    32,
                    b,
                    256,
                    streams,
                    gated,
                    padded,
                    w("ple_conv1d.weight")
                );
                g.copy(
                    self.ple_state,
                    padded + (n * 8192 * 4) as u64,
                    history_bytes,
                );
            }
            hc!("hc_attn");
            quant!(norm, 2048);
            if i % 4 != 3 {
                let h = self.recurrent + linear * (4096 * 128 + 3 * 8192) * 4;
                mv!("attn_qkv_gate", fused, 2048, 12288);
                mv!("ssm_beta_alpha", ba, 2048, 64);
                launch!("q4_split", 48, b, 256, fused, ba, qkv, z, beta, alpha);
                if let Some(tr) = rewind {
                    g.copy(tr.qkv + linear * (tr.n * 8192 * 4) as u64, qkv, n * 8192 * 4);
                    g.copy(tr.beta + linear * (tr.n * 32 * 4) as u64, beta, n * 32 * 4);
                    g.copy(tr.alpha + linear * (tr.n * 32 * 4) as u64, alpha, n * 32 * 4);
                }
                launch!(
                    "scan_conv",
                    32,
                    1,
                    256,
                    qkv,
                    w("ssm_conv1d.weight"),
                    h,
                    b as u64
                );
                launch!("l2", 32, b, 128, qkv);
                launch!(
                    if fast_pp_gpu && b >= 16 { "q4_scan_delta" } else { "scan_delta" },
                    512,
                    1,
                    DELTA_THREADS,
                    h + 3 * 8192 * 4,
                    qkv,
                    w("ssm_a"),
                    w("ssm_dt.bias"),
                    alpha,
                    beta,
                    temp,
                    b as u64
                );
                launch!("q4_gated_norm", 32, b, 128, temp, w("ssm_norm.weight"), z);
                quant!(temp, 4096);
                mv!("ssm_out", out, 4096, 2048);
            } else {
                let cache = self.kv + (i / 4 * self.ctx * 2048) as u64;
                mv!("attn_q", qkv, 2048, 8192);
                mv!("attn_k", k, 2048, 512);
                mv!("attn_v", v, 2048, 512);
                if let Some((pos3_ptr, _)) = mrope {
                    launch!(
                        "q4_heads_mrope",
                        18,
                        b,
                        256,
                        position,
                        pos3_ptr,
                        w("attn_q_norm.weight"),
                        w("attn_k_norm.weight"),
                        qkv,
                        k,
                        v,
                        temp,
                        cache
                    );
                } else {
                    launch!(
                        "q4_heads_decode",
                        18,
                        b,
                        256,
                        position,
                        w("attn_q_norm.weight"),
                        w("attn_k_norm.weight"),
                        qkv,
                        k,
                        v,
                        temp,
                        cache
                    );
                }
                sparse::attend(
                    g,
                    self.sparse.as_ref(),
                    i / 4,
                    b,
                    self.at + start + n,
                    position,
                    mrope,
                    norm,
                    temp,
                    cache,
                    partial,
                    qkv,
                    att,
                    rewind.map(|tr| tr.raw + ((i / 4) * tr.n * 128 * 4) as u64),
                );
                quant!(att, 4096);
                mv!("attn_output", out, 4096, 2048);
            }
            launch!("q4_hc_add", 8, b, 256, streams, out, inject);
            hc!("hc_ffn");
            if fast_pp_gpu && b >= 2 {
                launch!("q4_mvf_t8", 64, b.div_ceil(8), 128, w("ffn_gate_inp.weight"), norm, route, b as u64);
            } else {
                launch!("mvf", 64, b, 128, w("ffn_gate_inp.weight"), norm, route);
            }
            launch!("route", 1, b, 256, route, ids);
        };
        for step in 0..40 * lanes {
            let (i, _, n, b, streams, norm, ids, out, inject) = lane(step);
            let host = &mut host[..n * 2064];
            if i == self.cpu_layers && prof {
                let p = self.profile.as_mut().unwrap();
                g.record(&p.pp_c);
                t_gpu_layers = Some(Instant::now());
            }
            if lanes == 1 || step == 0 || i >= self.cpu_layers {
                route_stage(g, step);
            }
            let enqueue_next = |g: &mut Gpu| {
                if lanes == 2 && step + 1 < self.cpu_layers * lanes {
                    route_stage(g, step + 1);
                }
            };
            macro_rules! launch {
                ($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$blocks,$rows,$threads,&mut[$($arg),+])}
            }
            macro_rules! quant {
                ($x:expr,$cols:expr) => {
                    launch!("quant_rows", b, $cols / 256, 256, $x, packed, $cols)
                };
            }
            let w = |key: &str| weights[&format!("blk.{i}.{key}")];
            macro_rules! mv {
                ($s:expr,$dst:expr,$cols:expr,$rows:expr) => {
                    proj(g, i, b, $s, $dst, $cols, $rows)
                };
            }
            if i < self.cpu_layers {
                if let Some(p) = self.profile.as_mut() {
                    g.record(&p.pp_b);
                }
                let start = timed.then(Instant::now);
                g.read(norm, host);
                if let Some(t) = start { wait += t.elapsed().as_micros(); }
                if let Some(hot) = self.hot.as_mut() {
                    hot.publish_ready(g);
                }
                if let Some(p) = self.profile.as_mut() {
                    p.pp_pre_cpu_ns += t_pre.take().unwrap().elapsed().as_nanos() as u64;
                    p.pp_pre_gpu_ms += g.elapsed_ms(&p.pp_a, &p.pp_b) as f64;
                    g.record(&p.pp_c);
                }
            }
            let t_sh = (prof && i < self.cpu_layers).then(Instant::now);
            launch!(
                "shared_gate",
                1,
                b,
                256,
                w("ffn_gate_inp_shexp.weight"),
                norm,
                share
            );
            quant!(norm, 2048);
            mv!("ffn_gate_shexp", eg, 2048, 512);
            mv!("ffn_up_shexp", eu, 2048, 512);
            launch!("gated", 2 * b, 1, 256, eg, eu);
            quant!(eg, 512);
            mv!("ffn_down_shexp", out, 512, 2048);
            if i < self.cpu_layers {
                let (x, selected) = host.split_at_mut(n * 2048);
                let mut hot_grid = 0;
                let mut hot_tbl = 0u64;
                if let Some(hot) = self.hot.as_mut() {
                    if i >= hot.min_layer() && std::env::var_os("WARP_Q4_NO_HOT_PREFILL").is_none() {
                        let pres = hot.present_layer(i);
                        hot_grid = if self.tight_tiles {
                            hot_tiles_n(selected, pres, if fast_pp_gpu { 32 } else { 8 })
                        } else {
                            u32::from(selected.as_chunks::<16>().0.iter().any(|row| {
                                row[..8].iter().any(|&id| pres[id as usize] != 0)
                            }))
                        };
                        if hot_grid > 0 {
                            hot_tbl = hot.table_for_layer(i);
                        }
                    }
                }
                // Select heavy uncached experts to co-execute on GPU via PCIe streaming ring
                // in parallel with CPU computing the remaining light uncached experts.
                let mut stream_list: Vec<(usize, u16)> = Vec::new();
                let mut cpu_present_buf = [0u64; 256];
                let mut use_stream_this_layer = false;
                let mut deficit_routes_layer = 0usize;
                let mut pre_fixed_hits = 0u64;
                let mut pre_borrowed_hits = 0u64;
                let mut pre_cpu_routes = 0u64;
                let mut pre_streamed_routes = 0u64;
                if stream_pp && n >= 64 && std::env::var_os("WARP_Q4_NO_HOT_PREFILL").is_none() {
                    let base_pres: &[u64] = if let Some(hot) = self.hot.as_ref() {
                        if i >= hot.min_layer() {
                            hot.present_layer(i)
                        } else {
                            &[0u64; 256]
                        }
                    } else {
                        &[0u64; 256]
                    };
                    cpu_present_buf.copy_from_slice(base_pres);
                    let mut miss_cnt = [0u16; 256];
                    let mut hot_routes = 0usize;
                    let total_routes = n * 8;
                    for row in selected.as_chunks::<16>().0 {
                        for &id in &row[..8] {
                            let e = id as usize;
                            if base_pres[e] == 0 {
                                miss_cnt[e] += 1;
                            } else {
                                hot_routes += 1;
                            }
                        }
                    }
                    // Balance total GPU route share (resident hot + streamed misses) at target_gpu_pct
                    // (default 72%) so GPU and CPU finish together!
                    let target_gpu_routes = (total_routes * target_gpu_pct) / 100;
                    let deficit_routes = target_gpu_routes.saturating_sub(hot_routes);
                    deficit_routes_layer = deficit_routes;
                    if deficit_routes >= 24 {
                        let min_routes = if n >= 200 { 3u16 } else { 2u16 };
                        let max_stream_exps = if n >= 200 { 96usize } else { 64usize };
                        for e in 0..256 {
                            if miss_cnt[e] >= min_routes {
                                stream_list.push((e, miss_cnt[e]));
                            }
                        }
                        stream_list.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
                        let mut picked_routes = 0usize;
                        let mut keep = 0usize;
                        for &(e, c) in &stream_list {
                            if keep >= max_stream_exps || picked_routes >= deficit_routes {
                                break;
                            }
                            cpu_present_buf[e] = 1;
                            picked_routes += c as usize;
                            keep += 1;
                        }
                        stream_list.truncate(keep);
                        use_stream_this_layer = !stream_list.is_empty();
                    }
                }
                // Snapshot exact execution-time routing counts BEFORE any direct-slot mutation.
                if phase == study::RoutePhase::Prefill || phase == study::RoutePhase::Replay {
                    let use_hot_exec = hot_grid > 0;
                    if let Some(hot) = self.hot.as_ref() {
                        let pres = if i >= hot.min_layer() && use_hot_exec {
                            Some(hot.present_layer(i))
                        } else {
                            None
                        };
                        for row in selected.as_chunks::<16>().0 {
                            for &id in &row[..8] {
                                let e = id as usize;
                                let ptr = pres.map_or(0, |p| p[e]);
                                if ptr != 0 {
                                    if hot.is_fixed_ptr(ptr) {
                                        pre_fixed_hits += 1;
                                    } else {
                                        pre_borrowed_hits += 1;
                                    }
                                } else if use_stream_this_layer && cpu_present_buf[e] != 0 {
                                    pre_streamed_routes += 1;
                                } else {
                                    pre_cpu_routes += 1;
                                }
                            }
                        }
                    } else {
                        pre_cpu_routes = (n * 8) as u64;
                    }
                }
                let layer_cpu_bytes: u64;
                let mut layer_cpu_ns = 0u64;
                if hot_grid > 0 || use_stream_this_layer {
                    // Launch resident GPU experts before dispatching CPU misses.
                    let hot_q = expert;
                    let hot_h = hot_q + (n * 2560).next_multiple_of(256) as u64;
                    let ex = hot_h + (n * 8 * 640).next_multiple_of(256) as u64;
                    let cpu_miss_gpu = ex + (n * 8 * 2048 * 4).next_multiple_of(256) as u64;
                    let queues = cpu_miss_gpu + (n * 8 * 2048 * 4).next_multiple_of(256) as u64;
                    let counts = queues + (256 * n * 4).next_multiple_of(256) as u64;
                    let tiles = counts + 1024;
                    let slot_map_gpu = tiles + ((8 * n + 256) * 8).next_multiple_of(256) as u64;
                    assert!(slot_map_gpu + (8 * n * 4) as u64 <= qkv);
                    launch!("q4_hot_quant_rows", 8, b, 256, norm, hot_q);
                    let gu_kernel = match (fast_pp_gpu, self.weights.experts[i][0].kind == 23) {
                        (true, true) => "q4_hot_gu23_grp32",
                        (true, false) => "q4_hot_gu12_grp32",
                        (false, true) => "q4_hot_gu23_grp",
                        (false, false) => "q4_hot_gu12_grp",
                    };
                    let dn_kernel = if fast_pp_gpu { "q4_hot_down13_grp32" } else { "q4_hot_down13_grp" };
                    let tile_kernel = if fast_pp_gpu { "q4_make_tiles32" } else { "q4_make_tiles8" };
                    if hot_grid > 0 {
                        g.clear(counts, 256);
                        g.clear(tiles, 1);
                        launch!(
                            "q4_enqueue_hot",
                            (8 * n).div_ceil(256) as u32,
                            1,
                            256,
                            ids,
                            hot_tbl,
                            queues,
                            counts,
                            b as u64
                        );
                        launch!(tile_kernel, 1, 1, 256, counts, tiles);
                        let max_tiles = if self.tight_tiles { hot_grid } else { (8 * n + 256) as u32 };
                        launch!(
                            gu_kernel,
                            256,
                            max_tiles,
                            128,
                            hot_tbl,
                            hot_q,
                            eg,
                            eu,
                            b as u64,
                            queues,
                            counts,
                            tiles
                        );
                        launch!(
                            "q4_hot_silu_quant_rows",
                            2,
                            8 * b,
                            256,
                            hot_tbl,
                            ids,
                            eg,
                            eu,
                            hot_h
                        );
                        launch!(
                            dn_kernel,
                            256,
                            max_tiles,
                            128,
                            hot_tbl,
                            hot_h,
                            ex,
                            b as u64,
                            queues,
                            counts,
                            tiles
                        );
                    }
                    if let (Some(p), Some(t)) = (self.profile.as_mut(), t_sh) {
                        g.record(&p.pp_d);
                        p.pp_shared_launch_ns += t.elapsed().as_nanos() as u64;
                    }
                    if !use_stream_this_layer {
                        enqueue_next(g);
                    }
                    let mut sample_opt = self.profile.as_ref().map(|_| crate::expert::BatchSample::default());
                    if use_stream_this_layer && use_pinned {
                        let s = slab_idx;
                        if slab_used[s] {
                            g.sync_event(&self.workspace.pinned_ev[s]);
                        }
                        let dst_miss = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.workspace.pinned_miss[s].cast::<f32>(),
                                n * 8 * 2048,
                            )
                        };
                        let start = timed.then(Instant::now);
                        // 1) Immediately launch 7 CPU worker threads on the light uncached experts!
                        let (bytes, miss_slots, total_slots, dispatched) = self.pool.start_masked_ranks_into(
                            self.weights.experts[i],
                            x,
                            selected,
                            &cpu_present_buf,
                            dst_miss,
                        );
                        // 2) Simultaneously stream heavy uncached experts over UploadStream!
                        // Direct-admit the heaviest experts straight into empty HotCache slots
                        // (permanent VRAM, waves of 24) so Stage 1 & all later chunks hit resident!
                        let mut direct_list: Vec<(usize, u16, u64)> = Vec::new();
                        let mut ring_list: Vec<(usize, u16)> = Vec::new();
                        if let Some(hot) = self.hot.as_mut() {
                            if i >= hot.min_layer() && hot.free_slots() > 0 && !hot.has_pending() {
                                let rem_layers = (self.cpu_layers - i).max(1);
                                let quota = hot.free_slots().div_ceil(rem_layers);
                                for &(e, cnt) in &stream_list {
                                    if direct_list.len() < quota {
                                        if let Some(dst) = hot.claim_direct_slot(i, e) {
                                            hot.record_direct_upload(&self.weights.experts[i]);
                                            direct_list.push((e, cnt, dst));
                                            continue;
                                        }
                                    }
                                    ring_list.push((e, cnt));
                                }
                            } else {
                                ring_list = stream_list;
                            }
                        } else {
                            ring_list = stream_list;
                        }
                        if let Some(hot) = self.hot.as_mut() {
                            for _ in 0..ring_list.len() {
                                hot.record_ring_upload(&self.weights.experts[i]);
                            }
                        }
                        let dma = self.workspace.stream_dma.as_ref().unwrap();
                        let raw = self.weights.body.bytes();
                        let [tg, tu, td] = self.weights.experts[i];
                        let gs = tg.len / 256;
                        let ds = td.len / 256;
                        let tile_div: u16 = if fast_pp_gpu { 32 } else { 8 };
                        let mut wave_idx = 0usize;
                        for wave in direct_list.chunks(STREAM_DIRECT_WAVE) {
                            let half = wave_idx & 1;
                            wave_idx += 1;
                            if stream_comp_used[half] {
                                g.sync_event(&self.workspace.stream_up_ev[half]);
                                dma.wait_event(&self.workspace.stream_comp_ev[half]);
                            }
                            let tbl_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    self.workspace.stream_tbl_host[half].cast::<u64>(),
                                    256,
                                )
                            };
                            tbl_slice.fill(0);
                            let mut wave_tiles = 0u32;
                            for &(e, cnt, dst) in wave {
                                let g_off = tg.start + e * gs;
                                let u_off = tu.start + e * gs;
                                let d_off = td.start + e * ds;
                                dma.copy_async(dst, &raw[g_off..g_off + gs]);
                                dma.copy_async(dst + STREAM_UP_OFF, &raw[u_off..u_off + gs]);
                                dma.copy_async(dst + STREAM_DOWN_OFF, &raw[d_off..d_off + ds]);
                                tbl_slice[e] = dst;
                                wave_tiles += u32::from(cnt.div_ceil(tile_div));
                            }
                            let tbl_bytes = unsafe {
                                std::slice::from_raw_parts(self.workspace.stream_tbl_host[half], 256 * 8)
                            };
                            dma.copy_async(self.workspace.stream_tbl[half], tbl_bytes);
                            dma.record(&self.workspace.stream_up_ev[half]);
                            let wtbl = self.workspace.stream_tbl[half];
                            g.wait_event(&self.workspace.stream_up_ev[half]);
                            g.clear(counts, 256);
                            g.clear(tiles, 1);
                            launch!(
                                "q4_enqueue_hot",
                                (8 * n).div_ceil(256) as u32,
                                1,
                                256,
                                ids,
                                wtbl,
                                queues,
                                counts,
                                b as u64
                            );
                            launch!(tile_kernel, 1, 1, 256, counts, tiles);
                            launch!(
                                gu_kernel,
                                256,
                                wave_tiles.max(1),
                                128,
                                wtbl,
                                hot_q,
                                eg,
                                eu,
                                b as u64,
                                queues,
                                counts,
                                tiles
                            );
                            launch!(
                                "q4_hot_silu_quant_rows",
                                2,
                                8 * b,
                                256,
                                wtbl,
                                ids,
                                eg,
                                eu,
                                hot_h
                            );
                            launch!(
                                dn_kernel,
                                256,
                                wave_tiles.max(1),
                                128,
                                wtbl,
                                hot_h,
                                ex,
                                b as u64,
                                queues,
                                counts,
                                tiles
                            );
                            g.record(&self.workspace.stream_comp_ev[half]);
                            stream_comp_used[half] = true;
                        }
                        if !direct_list.is_empty() {
                            if let Some(hot) = self.hot.as_ref() {
                                let layer_ptr = unsafe {
                                    self.workspace.stream_hot_tbl_host.add(i * 256 * 8)
                                };
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        hot.present_layer(i).as_ptr().cast::<u8>(),
                                        layer_ptr,
                                        256 * 8,
                                    );
                                }
                                g.upload_async_ptr(hot.table_for_layer(i), layer_ptr, 256 * 8);
                            }
                        }
                        for wave in ring_list.chunks(STREAM_WAVE_SLOTS) {
                            let half = wave_idx & 1;
                            wave_idx += 1;
                            if stream_comp_used[half] {
                                g.sync_event(&self.workspace.stream_up_ev[half]);
                                dma.wait_event(&self.workspace.stream_comp_ev[half]);
                            }
                            let tbl_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    self.workspace.stream_tbl_host[half].cast::<u64>(),
                                    256,
                                )
                            };
                            tbl_slice.fill(0);
                            let mut wave_tiles = 0u32;
                            for (slot_k, &(e, cnt)) in wave.iter().enumerate() {
                                let dst = self.workspace.stream_ring
                                    + ((half * STREAM_WAVE_SLOTS + slot_k) * STREAM_SLOT_BYTES) as u64;
                                let g_off = tg.start + e * gs;
                                let u_off = tu.start + e * gs;
                                let d_off = td.start + e * ds;
                                dma.copy_async(dst, &raw[g_off..g_off + gs]);
                                dma.copy_async(dst + STREAM_UP_OFF, &raw[u_off..u_off + gs]);
                                dma.copy_async(dst + STREAM_DOWN_OFF, &raw[d_off..d_off + ds]);
                                tbl_slice[e] = dst;
                                wave_tiles += u32::from(cnt.div_ceil(tile_div));
                            }
                            let tbl_bytes = unsafe {
                                std::slice::from_raw_parts(self.workspace.stream_tbl_host[half], 256 * 8)
                            };
                            dma.copy_async(self.workspace.stream_tbl[half], tbl_bytes);
                            dma.record(&self.workspace.stream_up_ev[half]);
                            let wtbl = self.workspace.stream_tbl[half];
                            g.wait_event(&self.workspace.stream_up_ev[half]);
                            g.clear(counts, 256);
                            g.clear(tiles, 1);
                            launch!(
                                "q4_enqueue_hot",
                                (8 * n).div_ceil(256) as u32,
                                1,
                                256,
                                ids,
                                wtbl,
                                queues,
                                counts,
                                b as u64
                            );
                            launch!(tile_kernel, 1, 1, 256, counts, tiles);
                            launch!(
                                gu_kernel,
                                256,
                                wave_tiles.max(1),
                                128,
                                wtbl,
                                hot_q,
                                eg,
                                eu,
                                b as u64,
                                queues,
                                counts,
                                tiles
                            );
                            launch!(
                                "q4_hot_silu_quant_rows",
                                2,
                                8 * b,
                                256,
                                wtbl,
                                ids,
                                eg,
                                eu,
                                hot_h
                            );
                            launch!(
                                dn_kernel,
                                256,
                                wave_tiles.max(1),
                                128,
                                wtbl,
                                hot_h,
                                ex,
                                b as u64,
                                queues,
                                counts,
                                tiles
                            );
                            g.record(&self.workspace.stream_comp_ev[half]);
                            stream_comp_used[half] = true;
                        }
                        // All GPU streaming waves are queued; queue next lane's route_stage on GPU
                        // while main thread joins the 7 workers to finish remaining CPU light misses!
                        enqueue_next(g);
                        let slot_map = self.pool.finish_masked_ranks_into(total_slots, dispatched);
                        if let Some(t) = start {
                            let us = t.elapsed().as_micros();
                            cpu += us;
                            layer_cpu_ns = (us * 1000) as u64;
                        }
                        misses += miss_slots;
                        traffic += bytes;
                        layer_cpu_bytes = bytes as u64;
                        let send_start = timed.then(Instant::now);
                        let map_bytes_len = slot_map.len() * 4;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                slot_map.as_ptr().cast::<u8>(),
                                self.workspace.pinned_map[s],
                                map_bytes_len,
                            );
                        }
                        g.upload_async_ptr(slot_map_gpu, self.workspace.pinned_map[s], map_bytes_len);
                        if miss_slots > 0 {
                            g.upload_async_ptr(
                                cpu_miss_gpu,
                                self.workspace.pinned_miss[s],
                                miss_slots * 2048 * 4,
                            );
                        }
                        g.record(&self.workspace.pinned_ev[s]);
                        slab_used[s] = true;
                        slab_idx ^= 1;
                        if let Some(t) = send_start { send += t.elapsed().as_micros(); }
                    } else if use_pinned {
                        let pres = self.hot.as_ref().unwrap().present_layer(i);
                        let s = slab_idx;
                        if slab_used[s] {
                            g.sync_event(&self.workspace.pinned_ev[s]);
                        }
                        let dst_miss = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.workspace.pinned_miss[s].cast::<f32>(),
                                n * 8 * 2048,
                            )
                        };
                        let start = timed.then(Instant::now);
                        let (bytes, miss_slots, slot_map) = self.pool.batch_masked_ranks_into(
                            self.weights.experts[i],
                            x,
                            selected,
                            pres,
                            dst_miss,
                            sample_opt.as_mut(),
                        );
                        if let Some(t) = start {
                            let us = t.elapsed().as_micros();
                            cpu += us;
                            layer_cpu_ns = (us * 1000) as u64;
                        }
                        misses += miss_slots;
                        traffic += bytes;
                        layer_cpu_bytes = bytes as u64;
                        let send_start = timed.then(Instant::now);
                        let map_bytes_len = slot_map.len() * 4;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                slot_map.as_ptr().cast::<u8>(),
                                self.workspace.pinned_map[s],
                                map_bytes_len,
                            );
                        }
                        g.upload_async_ptr(slot_map_gpu, self.workspace.pinned_map[s], map_bytes_len);
                        if miss_slots > 0 {
                            g.upload_async_ptr(
                                cpu_miss_gpu,
                                self.workspace.pinned_miss[s],
                                miss_slots * 2048 * 4,
                            );
                        }
                        g.record(&self.workspace.pinned_ev[s]);
                        slab_used[s] = true;
                        slab_idx ^= 1;
                        if let Some(t) = send_start { send += t.elapsed().as_micros(); }
                    } else {
                        let pres = self.hot.as_ref().unwrap().present_layer(i);
                        let start = timed.then(Instant::now);
                        let (bytes, miss_slots, slot_map, cpu_miss) = self.pool.batch_masked_ranks(
                            self.weights.experts[i],
                            x,
                            selected,
                            pres,
                            sample_opt.as_mut(),
                        );
                        if let Some(t) = start {
                            let us = t.elapsed().as_micros();
                            cpu += us;
                            layer_cpu_ns = (us * 1000) as u64;
                        }
                        misses += miss_slots;
                        traffic += bytes;
                        layer_cpu_bytes = bytes as u64;
                        if let (Some(p), Some(s)) = (self.profile.as_mut(), sample_opt) {
                            p.add_batch(i, s);
                        }
                        let t_up = self.profile.as_ref().map(|_| Instant::now());
                        if let Some(p) = self.profile.as_mut() {
                            g.record(&p.pp_a);
                        }
                        let map_bytes = unsafe {
                            std::slice::from_raw_parts(slot_map.as_ptr().cast::<u8>(), slot_map.len() * 4)
                        };
                        let send_start = timed.then(Instant::now);
                        g.upload(slot_map_gpu, map_bytes);
                        if miss_slots > 0 {
                            g.floats(cpu_miss_gpu, cpu_miss);
                        }
                        if let Some(t) = send_start { send += t.elapsed().as_micros(); }
                        if let Some(p) = self.profile.as_mut() {
                            p.pp_upload_sum_ns += t_up.unwrap().elapsed().as_nanos() as u64;
                        }
                    }
                    launch!(
                        "q4_merge_hot_prefill",
                        8,
                        b,
                        256,
                        sum,
                        cpu_miss_gpu,
                        ex,
                        ids,
                        slot_map_gpu
                    );
                    if let Some(p) = self.profile.as_mut() {
                        p.pp_shared_gpu_ms += g.elapsed_ms(&p.pp_c, &p.pp_d) as f64;
                        p.pp_gpu_gap_ms += g.elapsed_ms(&p.pp_d, &p.pp_a) as f64;
                        if i + 1 < self.cpu_layers {
                            g.record(&p.pp_a);
                            t_pre = Some(Instant::now());
                        }
                    }
                    if let Some(hot) = self.hot.as_mut() {
                        match phase {
                            study::RoutePhase::Prefill => {
                                hot.record_prefill_layer_exec(
                                    phase,
                                    n,
                                    pre_fixed_hits,
                                    pre_borrowed_hits,
                                    pre_cpu_routes,
                                    pre_streamed_routes,
                                    layer_cpu_bytes,
                                    layer_cpu_ns,
                                    target_gpu_pct as u64,
                                    deficit_routes_layer as u64,
                                );
                                hot.observe_prefill_layer(i, selected);
                            }
                            study::RoutePhase::Verify => {
                                hot.observe_verify_layer(i, selected);
                            }
                            study::RoutePhase::Replay => {
                                hot.record_prefill_layer_exec(
                                    phase,
                                    n,
                                    pre_fixed_hits,
                                    pre_borrowed_hits,
                                    pre_cpu_routes,
                                    0,
                                    layer_cpu_bytes,
                                    layer_cpu_ns,
                                    0,
                                    0,
                                );
                            }
                            study::RoutePhase::Decode => {}
                        }
                    }
                } else {
                    if let (Some(p), Some(t)) = (self.profile.as_mut(), t_sh) {
                        g.record(&p.pp_d);
                        p.pp_shared_launch_ns += t.elapsed().as_nanos() as u64;
                    }
                    enqueue_next(g);
                    if let Some(p) = self.profile.as_mut() {
                        let (bytes, sample) =
                            self.pool
                                .batch_exact_profiled(self.weights.experts[i], x, selected);
                        traffic += bytes;
                        layer_cpu_bytes = bytes as u64;
                        p.add_batch(i, sample);
                        let t_up = Instant::now();
                        g.record(&p.pp_a);
                        g.floats(sum, x);
                        p.pp_upload_sum_ns += t_up.elapsed().as_nanos() as u64;
                        p.pp_shared_gpu_ms += g.elapsed_ms(&p.pp_c, &p.pp_d) as f64;
                        p.pp_gpu_gap_ms += g.elapsed_ms(&p.pp_d, &p.pp_a) as f64;
                        if i + 1 < self.cpu_layers {
                            g.record(&p.pp_a);
                            t_pre = Some(Instant::now());
                        }
                    } else {
                        let bytes = self.pool.batch_exact(self.weights.experts[i], x, selected);
                        traffic += bytes;
                        layer_cpu_bytes = bytes as u64;
                        g.floats(sum, x);
                    }
                    if let Some(hot) = self.hot.as_mut() {
                        match phase {
                            study::RoutePhase::Prefill => {
                                hot.record_prefill_layer_exec(
                                    phase,
                                    n,
                                    pre_fixed_hits,
                                    pre_borrowed_hits,
                                    pre_cpu_routes,
                                    pre_streamed_routes,
                                    layer_cpu_bytes,
                                    layer_cpu_ns,
                                    target_gpu_pct as u64,
                                    deficit_routes_layer as u64,
                                );
                                hot.observe_prefill_layer(i, selected);
                            }
                            study::RoutePhase::Verify => {
                                hot.observe_verify_layer(i, selected);
                            }
                            study::RoutePhase::Replay => {
                                hot.record_prefill_layer_exec(
                                    phase,
                                    n,
                                    pre_fixed_hits,
                                    pre_borrowed_hits,
                                    pre_cpu_routes,
                                    0,
                                    layer_cpu_bytes,
                                    layer_cpu_ns,
                                    0,
                                    0,
                                );
                            }
                            study::RoutePhase::Decode => {}
                        }
                    }
                }
            } else {
                // Attention scratch is no longer live. Keep the same FP32
                // expert products and rank order as single-token generation.
                let ex = expert;
                if self.fast_experts {
                    let queues = ex + (n * 8 * 2048 * 4) as u64;
                    let counts = queues + (256 * n * 4).next_multiple_of(256) as u64;
                    let tiles = counts + 1024;
                    g.clear(counts, 256);
                    g.clear(tiles, 1);
                    launch!(
                        "enqueue",
                        (8 * n).div_ceil(256) as u32,
                        1,
                        256,
                        ids,
                        queues,
                        counts,
                        b as u64
                    );
                    launch!("q4_make_tiles8", 1, 1, 256, counts, tiles);
                    let max_tiles = if self.tight_tiles { tile_bound(n) } else { (8 * n + 256) as u32 };
                    for (j, (key, x, y)) in [("gate", norm, eg), ("up", norm, eu), ("down", eg, ex)]
                        .into_iter()
                        .enumerate()
                    {
                        if j == 2 {
                            launch!("gated", 16 * b, 1, 256, eg, eu);
                        }
                        let t = self.weights.experts[i][j];
                        launch!(
                            &format!("q4_ex{}_v2_grp", t.kind),
                            (t.shape[1] / 16) as u32,
                            max_tiles,
                            128,
                            w(&format!("ffn_{key}_exps.weight")),
                            x,
                            y,
                            t.shape[0] as u64,
                            b as u64,
                            queues,
                            counts,
                            tiles
                        );
                    }
                } else {
                    for (j, (key, x, y)) in [("gate", norm, eg), ("up", norm, eu), ("down", eg, ex)]
                        .into_iter()
                        .enumerate()
                    {
                        if j == 2 {
                            launch!("gated", 16 * b, 1, 256, eg, eu);
                        }
                        let t = self.weights.experts[i][j];
                        launch!(
                            &format!("ex{}", t.kind),
                            (t.shape[1] / 4) as u32,
                            8 * b,
                            128,
                            w(&format!("ffn_{key}_exps.weight")),
                            x,
                            ids,
                            y,
                            t.shape[0] as u64
                        );
                    }
                }
                g.clear(sum, n * 2048);
                launch!("add_experts", 8, b, 256, sum, ex, ids);
            }
            launch!("shared_add", 8, b, 256, sum, out, share);
            launch!("q4_hc_add", 8, b, 256, streams, sum, inject);
        }
        if slab_used[0] {
            g.sync_event(&self.workspace.pinned_ev[0]);
        }
        if slab_used[1] {
            g.sync_event(&self.workspace.pinned_ev[1]);
        }
        if stream_comp_used[0] {
            g.sync_event(&self.workspace.stream_comp_ev[0]);
        }
        if stream_comp_used[1] {
            g.sync_event(&self.workspace.stream_comp_ev[1]);
        }
        g.copy(
            self.streams,
            streams + ((n - 1) * 8192 * 4) as u64,
            8192 * 4,
        );
        if let Some(p) = self.profile.as_mut() {
            if let Some(t) = t_gpu_layers {
                g.record(&p.pp_d);
                p.pp_gpu_layers_launch_ns += t.elapsed().as_nanos() as u64;
                p.pp_gpu_layers_pending = true;
            }
        }
        if phase == study::RoutePhase::Prefill
            && pos3.is_none()
            && rewind.is_none()
            && !prof
            && !self.skip_mtp_warm
            && self.mtp_k > 0
        {
            if let Some(st) = self.study.as_ref() {
                assert!(
                    !st.in_verify && !st.in_replay,
                    "MTP KV warm must never run during verification or replay"
                );
            }
            if let Some(mut mtp) = self.mtp.take() {
                if mtp.warm_n > 0 {
                    let emb_off = self.weights.tensors["token_embd.weight"].offset as usize;
                    let raw = self.weights.body.bytes();
                    let t_warm = study::qpc_now();
                    let (rows_warmed, cap_ns) = mtp.warm_kv_tail(
                        &mut self.g,
                        |tok, dst| {
                            let off = emb_off + tok as usize * 1152;
                            decode_iq4_nl(&raw[off..off + 1152], dst);
                        },
                        streams,
                        tokens,
                        self.mpos,
                        self.at == 0,
                    );
                    let warm_ns = study::qpc_delta_ns(t_warm, study::qpc_now(), study::qpc_freq());
                    if let Some(cap) = cap_ns {
                        let (free_b, total_b) = self.g.mem_info();
                        if let Some(st) = self.study.as_mut() {
                            st.req_graph_captures += 1;
                            st.req_graph_capture_ns += cap;
                            st.emit_memory(
                                "pp",
                                "after_mtp_warm_graph_capture",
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
                        if rows_warmed > 0 {
                            st.req_warm_calls += 1;
                            st.req_warm_rows += rows_warmed as u64;
                            st.req_warm_ns += warm_ns;
                        }
                    }
                }
                self.mtp = Some(mtp);
            }
        }
        if let Some(prev) = chunk_stats_before {
            self.emit_pp_chunk_routing_delta(&prev);
        }
        if let Some(p3) = pos3 {
            let old = self.tail_pos3;
            for j in 0..3 {
                let idx = n as isize - 3 + j as isize;
                self.tail_pos3[j] = if idx < 0 {
                    old[(3 + idx) as usize]
                } else {
                    p3[idx as usize]
                };
            }
        } else {
            let old = self.tail_pos3;
            for j in 0..3 {
                let idx = n as isize - 3 + j as isize;
                self.tail_pos3[j] = if idx < 0 {
                    old[(3 + idx) as usize]
                } else {
                    [(self.mpos + idx as usize) as i32; 3]
                };
            }
        }
        if let Some(t) = begin {
            eprintln!("stage_us at={} n={n} total={} wait={wait} masked_cpu={cpu} send={send} misses={misses} scheduled_mib={}", self.at, t.elapsed().as_micros(), traffic >> 20);
        }
        self.at += n;
        traffic
    }
}

impl Runner {
    // Only for explicit A/B sweeps. Compare live state, not unused cache
    // capacity. Treat packed FP16 cache data as bits, including NaN patterns.
    pub(super) fn verify_prompt(&self, reference: &mut Vec<u32>) {
        self.verify_suffix(0, reference)
    }

    // A probe branches after a common immutable prefix. Compare only the
    // appended KV data and completed pools to bound host memory at 100K.
    pub(super) fn verify_suffix(&self, from: usize, reference: &mut Vec<u32>) {
        assert!(from < self.at);
        let store = reference.is_empty();
        let mut cursor = 0;
        let mut mismatches = 0;
        let mut check = |label: &str, ptr: u64, count: usize| {
            let mut data = vec![0.; count];
            self.g.read(ptr, &mut data);
            if store {
                reference.extend(data.into_iter().map(f32::to_bits));
            } else {
                let diff = data
                    .iter()
                    .zip(&reference[cursor..cursor + count])
                    .filter(|(a, b)| a.to_bits() != **b)
                    .count();
                if diff > 0 {
                    eprintln!("{label}: {diff} differing words out of {count}");
                }
                mismatches += diff;
            }
            cursor += count;
        };
        check("recurrent", self.recurrent, STATE);
        check("ple", self.ple_state, 9 * 8192);
        for i in 0..10 {
            check(
                "kv",
                self.kv + ((i * self.ctx + from) * 2048) as u64,
                (self.at - from) * 512,
            );
        }
        if let Some(s) = &self.sparse {
            check("raw tail", s.tail, 10 * 384);
            for i in 0..10 {
                check(
                    "pooled keys",
                    s.pooled + ((i * s.groups + from / 4) * 128 * 4) as u64,
                    (self.at / 4 - from / 4) * 128,
                );
            }
        }
        check("streams", self.streams, 8192);
        check("logits", self.logits, 248320);
        assert_eq!(cursor, reference.len(), "live state length changed");
        assert_eq!(mismatches, 0, "inference state changed");
        eprintln!("Checked {cursor} prompt state words");
    }
}

#[test]
#[ignore = "requires Pascal GPU"]
fn tuned_projection_parity() {
    let mut g = Gpu::from_cubin(include_bytes!("../../../target/qwen4.cubin"));
    let mut state = 719u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as u8
    };
    let input = g.alloc(2048 * 128 * 4);
    let packed = g.alloc(8192 * 5 / 4);
    let y = g.alloc(8192 * 128 * 4);
    let weight = g.alloc(40 << 20);
    let x = (0..2048 * 128)
        .map(|_| next() as f32 * 0.012 - 1.5)
        .collect::<Vec<_>>();
    g.floats(input, &x);
    let ev = (g.event(), g.event());
    let bench = |g: &mut Gpu,
                 count: usize,
                 reference: &mut Vec<u32>,
                 name: &str,
                 blocks: u32,
                 rows: u32,
                 threads: u32,
                 args: &mut [u64]| {
        g.clear(y, count);
        g.launch(name, blocks, rows, threads, args);
        let mut values = vec![0.; count];
        g.read(y, &mut values);
        assert!(values.iter().all(|v| v.is_finite()));
        let bits = values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        if reference.is_empty() {
            *reference = bits;
        } else {
            assert!(bits == *reference, "projection mismatch in {name}");
        }
        let iters = if count > 65536 { 3 } else { 50 };
        g.record(&ev.0);
        for _ in 0..iters {
            g.launch(name, blocks, rows, threads, args);
        }
        g.record(&ev.1);
        g.sync();
        eprintln!(
            "{name} {count} outputs {:.2} us",
            g.elapsed_ms(&ev.0, &ev.1) * 1e3 / iters as f32
        );
    };
    for (n, m) in [
        (8192usize, 260usize),
        (8192, 256),
        (2048, 12288),
        (4096, 2048),
        (2048, 8192),
    ] {
        let mut w = (0..n * m).map(|_| next()).collect::<Vec<_>>();
        for _ in 0..n * m / 32 {
            w.extend([next(), 0x20 + (next() & 7)]);
        }
        g.upload(weight, &w);
        g.launch(
            "qact",
            (n / 256) as u32,
            1,
            256,
            &mut [input, packed, n as u64],
        );
        let mut reference = Vec::new();
        for tuned in [false, true] {
            let (name, blocks, threads) = if !tuned {
                ("mv8", m.div_ceil(16), 128)
            } else if n == 8192 {
                ("q4_hc_down8", m.div_ceil(8), 256)
            } else {
                ("q4_mv8_pair", m.div_ceil(16), 128)
            };
            bench(
                &mut g,
                m,
                &mut reference,
                name,
                blocks as u32,
                1,
                threads,
                &mut [weight, packed, y, n as u64, m as u64],
            );
        }
    }
    let w = (0..8192 * 2048)
        .flat_map(|_| [next(), 0x3c + (next() & 3)])
        .collect::<Vec<_>>();
    g.upload(weight, &w);
    for n in [1, 8, 17, 128] {
        let mut reference = Vec::new();
        bench(
            &mut g,
            n * 8192,
            &mut reference,
            "q4_bf16",
            2048,
            n as u32,
            128,
            &mut [weight, input, y],
        );
        bench(
            &mut g,
            n * 8192,
            &mut reference,
            "q4_bf16_rows",
            256,
            n.div_ceil(8) as u32,
            128,
            &mut [weight, input, y, n as u64],
        );
    }
}

#[test]
#[ignore = "requires Pascal GPU"]
fn batched_projection_parity() {
    let mut g = Gpu::from_cubin(include_bytes!("../../../target/qwen4.cubin"));
    // Non-multiple of the eight-token tile, non-multiple of 16 output rows.
    let count = 17usize;
    let mut seed = 0x12345678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (cols, rows) in [
        (8192usize, 260usize),
        (256, 8192),
        (2048, 64),
        (512, 2048),
        (4096, 256),
    ] {
        let mut w = vec![0u8; rows * cols / 32 * 34];
        for block in w.chunks_exact_mut(34) {
            block[0] = next();
            block[1] = 0x20 + (next() & 7);
            for q in &mut block[2..] {
                *q = next();
            }
        }
        let raw = g.alloc(w.len());
        let weight = g.alloc(w.len());
        g.upload(raw, &w);
        let blocks = (rows * cols / 32) as u64;
        g.launch(
            "pack8",
            blocks.div_ceil(8) as u32,
            1,
            256,
            &mut [raw, weight, blocks, 0, blocks],
        );
        let input = g.alloc(count * cols * 4);
        let packed = g.alloc(count * cols * 5 / 4);
        let out = g.alloc(count * rows * 4);
        let x: Vec<_> = (0..count * cols)
            .map(|_| (next() as f32 - 128.) * 0.011)
            .collect();
        g.floats(input, &x);
        let mut expected = vec![0.; count * rows];
        for t in 0..count {
            g.launch(
                "qact",
                (cols / 256) as u32,
                1,
                256,
                &mut [input + (t * cols * 4) as u64, packed, cols as u64],
            );
            g.launch(
                "mv8",
                rows.div_ceil(16) as u32,
                1,
                128,
                &mut [
                    weight,
                    packed,
                    out + (t * rows * 4) as u64,
                    cols as u64,
                    rows as u64,
                ],
            );
        }
        g.read(out, &mut expected);
        g.clear(out, count * rows);
        g.launch(
            "quant_rows",
            count as u32,
            (cols / 256) as u32,
            256,
            &mut [input, packed, cols as u64],
        );
        g.launch(
            "q4_mm8",
            rows.div_ceil(64) as u32,
            count.div_ceil(8) as u32,
            128,
            &mut [weight, packed, out, cols as u64, rows as u64, count as u64],
        );
        let mut actual = vec![0.; count * rows];
        g.read(out, &mut actual);
        let mismatches = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(mismatches, 0, "q4_mm8 {cols}x{rows}");
        if cols >= 2048 && rows >= 2048 {
            g.clear(out, count * rows);
            g.launch(
                "q4_mm8_w4",
                rows.div_ceil(32) as u32,
                count.div_ceil(64) as u32,
                256,
                &mut [weight, packed, out, cols as u64, rows as u64, count as u64],
            );
            g.read(out, &mut actual);
            let mm_w4 = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(mm_w4, 0, "q4_mm8_w4 {cols}x{rows}");
        } else if cols == 256 && rows >= 2048 {
            g.clear(out, count * rows);
            g.launch(
                "q4_mm8_exact64_k256",
                rows.div_ceil(64) as u32,
                count.div_ceil(64) as u32,
                256,
                &mut [weight, packed, out, rows as u64, count as u64],
            );
            g.read(out, &mut actual);
            let mm_k256 = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(mm_k256, 0, "q4_mm8_exact64_k256 {cols}x{rows}");
        }
    }
    // Verify small-K verify kernels (q4_mm8_t2..5, q4_mm8_s2..5, q4_hc_down8_t2..5) bit-exact vs mv8.
    for (cols, rows, is_hc) in [(8192usize, 260usize, true), (2048, 512, false), (2048, 2048, false)] {
        let blocks = (rows * cols / 32) as u64;
        let raw_bytes: Vec<u8> = (0..blocks as usize * 34).map(|_| next()).collect();
        let raw = g.alloc(raw_bytes.len());
        let weight = g.alloc(raw_bytes.len());
        g.upload(raw, &raw_bytes);
        g.launch("pack8", blocks.div_ceil(8) as u32, 1, 256, &mut [raw, weight, blocks, 0, blocks]);
        let input = g.alloc(5 * cols * 4);
        let packed = g.alloc(5 * cols * 5 / 4);
        let out = g.alloc(5 * rows * 4);
        let x: Vec<_> = (0..5 * cols).map(|_| (next() as f32 - 128.) * 0.011).collect();
        g.floats(input, &x);
        let mut expected = vec![0.; 5 * rows];
        for t in 0..5 {
            g.launch("qact", (cols / 256) as u32, 1, 256, &mut [input + (t * cols * 4) as u64, packed, cols as u64]);
            g.launch("mv8", rows.div_ceil(16) as u32, 1, 128, &mut [weight, packed, out + (t * rows * 4) as u64, cols as u64, rows as u64]);
        }
        g.read(out, &mut expected);
        g.launch("quant_rows", 5, (cols / 256) as u32, 256, &mut [input, packed, cols as u64]);
        for c in 2..=5usize {
            let mut actual = vec![0.; c * rows];
            g.clear(out, c * rows);
            g.launch(&format!("q4_mm8_s{c}"), rows.div_ceil(16) as u32, 1, 128, &mut [weight, packed, out, cols as u64, rows as u64, c as u64]);
            g.read(out, &mut actual);
            assert!(actual.iter().zip(&expected[..c * rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "q4_mm8_s{c} {cols}x{rows}");
            g.clear(out, c * rows);
            g.launch(&format!("q4_mm8_t{c}"), rows.div_ceil(64) as u32, 1, 128, &mut [weight, packed, out, cols as u64, rows as u64, c as u64]);
            g.read(out, &mut actual);
            assert!(actual.iter().zip(&expected[..c * rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "q4_mm8_t{c} {cols}x{rows}");
            if is_hc {
                g.clear(out, c * rows);
                g.launch(&format!("q4_hc_down8_t{c}"), rows.div_ceil(4) as u32, 1, 128, &mut [weight, packed, out, rows as u64, c as u64]);
                g.read(out, &mut actual);
                assert!(actual.iter().zip(&expected[..c * rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "q4_hc_down8_t{c} {cols}x{rows}");
            }
        }
        g.free_mem(raw);
        g.free_mem(weight);
        g.free_mem(input);
        g.free_mem(packed);
        g.free_mem(out);
    }
}

#[test]
#[ignore = "requires WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE"]
fn grouped_expert_parity() {
    let (Some(body), Some(table)) = (
        std::env::var_os("WARP_TEST_Q4_HEADER"),
        std::env::var_os("WARP_TEST_Q4_TABLE"),
    ) else {
        return;
    };
    let weights = Weights::open(Path::new(&body), Path::new(&table)).unwrap();
    let input: Vec<_> = (0..13 * 2048).map(|i| (0.0021 * i as f32).cos()).collect();
    let mut ids = vec![0.; 13 * 16];
    for (row, choices) in ids.chunks_exact_mut(16).enumerate() {
        for rank in 0..8 {
            choices[rank] = ((row + rank) % 11) as f32;
            choices[8 + rank] = (rank + 1) as f32 / 36.;
        }
    }
    for threads in [1, 3, 4, 8] {
        let mut pool = Pool::new(weights.body.clone(), threads);
        for layer in [0, 8] {
            let experts = weights.experts[layer];
            // Every rank must land in its original route order, including
            // the empty, mixed, and full CPU-miss cases.
            for stride in [0, 1, 2, 7] {
                let present: [u64; 256] = std::array::from_fn(|e| {
                    u64::from(stride != 0 && e % stride == 0)
                });
                let mut reference = None;
                for direct in [false, true] {
                    pool.direct_misses = direct;
                    let (_, count, map, values) = pool.batch_masked_ranks(
                        experts, &mut input.clone(), &ids, &present, None,
                    );
                    assert_eq!(count * 2048, values.len());
                    let result = (map.to_vec(), values.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                    if let Some(old) = &reference {
                        assert!(old == &result, "miss rank mismatch on layer {layer}, {threads} workers");
                    }
                    reference = Some(result);
                }
            }
            let mut batch = input.clone();
            let bytes = pool.batch_exact(experts, &mut batch, &ids);
            assert!(bytes < experts.iter().map(|w| w.len / 256 * 8 * 13).sum());
            for row in 0..13 {
                let mut single = [0.; 2064];
                single[..2048].copy_from_slice(&input[row * 2048..][..2048]);
                single[2048..].copy_from_slice(&ids[row * 16..][..16]);
                let mut out = [0.; 2052];
                pool.eval(experts, &single, &mut out);
                for i in 0..2048 {
                    assert_eq!(
                        out[i].to_bits(),
                        batch[row * 2048 + i].to_bits(),
                        "layer={layer} row={row} i={i} workers={threads}"
                    );
                }
            }
        }
    }
}

#[test]
fn expert_tile_bounds() {
    let mut ids = Vec::new();
    let mut routes = [0u32; 256];
    let partial = std::array::from_fn::<_, 256, _>(|i| (i % 3 != 0) as u64);
    for n in 1..=MAX_BATCH {
        let mut row = [0f32; 16];
        for i in 0..8 {
            let e = if n <= 16 { i } else { (n * 13 + i * 7) % 256 };
            row[i] = e as f32;
            routes[e] += 1;
        }
        ids.extend(row);
        let total = hot_tiles(&ids, &[1; 256]);
        assert_eq!(total, routes.iter().map(|x| x.div_ceil(8)).sum::<u32>());
        assert!(total <= tile_bound(n));
        let hits = routes.iter().zip(partial).filter(|(_, p)| *p != 0)
            .map(|(x, _)| x.div_ceil(8)).sum::<u32>();
        assert_eq!(hot_tiles(&ids, &partial), hits);
        assert_eq!(hot_tiles(&ids, &[0; 256]), 0);
    }
}
