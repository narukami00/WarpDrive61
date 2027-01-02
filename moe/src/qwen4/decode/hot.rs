//! Global full-expert GPU hot cache with bounded asynchronous PCIe uploads.
//! Each slot stores one complete expert (gate + up + down = 1.8125 MiB).
//! GPU cache hits execute bit-exact DP4A kernels matching CPU quantization;
//! cache misses run on CPU with row-parallel splitting across physical cores.
use crate::{
    gguf::{Map, Tensor},
    gpu::{Gpu, UploadStream},
};
use super::study::{self, RoutePhase};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread::{self, JoinHandle},
};

#[derive(Clone, Debug, Default)]
pub(super) struct PhaseRoutingStats {
    pub(super) layers: u64,
    pub(super) token_rows: u64,
    pub(super) routes: u64,
    pub(super) fixed_hits: u64,
    pub(super) borrowed_hits: u64,
    pub(super) misses: u64,
    pub(super) cpu_routes: u64,
    pub(super) streamed_routes: u64,
    pub(super) padded_routes: u64,
    pub(super) uploads_queued: u64,
    pub(super) uploads_completed: u64,
    pub(super) uploads_abandoned: u64,
    pub(super) evict_replacement: u64,
    pub(super) evict_retirement: u64,
    pub(super) upload_payload_bytes: u64,
    pub(super) h2d_bytes: u64,
    pub(super) d2h_bytes: u64,
    pub(super) d2d_bytes: u64,
    pub(super) weight_bytes_cpu_logical: u64,
    pub(super) upload_wait_ns: u64,
    pub(super) cpu_miss_ns: u64,
    pub(super) gpu_target_pct: u64,
    pub(super) gpu_deficit_rows: u64,
}

#[derive(Clone, Debug)]
pub(super) struct StripeCapEvent {
    pub(super) phase: &'static str,
    pub(super) live_l: u64,
    pub(super) high_water: u64,
    pub(super) high_water_prev: u64,
    pub(super) ctx: u64,
    pub(super) old_cap: u64,
    pub(super) new_cap: u64,
    pub(super) fixed_slots: u64,
    pub(super) borrow_limit: u64,
    pub(super) occupied_before: u64,
    pub(super) occupied_after: u64,
    pub(super) retired_slots: u64,
    pub(super) retire_ns: u64,
    pub(super) compute_fence_ns: u64,
    pub(super) drain_ns: u64,
    pub(super) republish_ns: u64,
    pub(super) zeroed_keys: u64,
    pub(super) occupied_shrink: bool,
    pub(super) pointer_safe: bool,
}

pub(super) const SLOT_BYTES: usize = 1_900_544;
const UP_OFF: u64 = 589_824;
const DOWN_OFF: u64 = 1_179_648;
const TOTAL_KEYS: usize = 40 * 256;
const KV_STRIDE: usize = 2048;
const KV_LAYERS: usize = 10;
const ROWS: usize = SLOT_BYTES / KV_STRIDE;
const _: () = assert!(SLOT_BYTES % KV_STRIDE == 0);

// Slot 0 starts at the very end of layer 0, slot 1 at the end of
// layer 1, etc. Valid slots are a prefix as the attention cache grows.
fn tail_count(ctx: usize, live: usize) -> usize {
    (ctx.saturating_sub(live) / ROWS) * KV_LAYERS
}
fn protected_rows(parked: &mut Option<(usize, usize)>, live: usize) -> usize {
    if let Some((cut, end)) = *parked {
        if live <= cut {
            return end;
        }
        *parked = None;
    }
    live
}

fn tail_offset(ctx: usize, slot: usize) -> usize {
    let end = (slot % KV_LAYERS + 1) * ctx;
    (end - (1 + slot / KV_LAYERS) * ROWS) * KV_STRIDE
}

struct UploadItem {
    dst: u64,
    tensors: [Tensor; 3],
    expert_id: usize,
}

pub(super) struct HotCache {
    pub(super) device_table: u64,
    pool_base: u64,
    fixed: usize,
    kv: u64,
    ctx: usize,
    pub(super) elastic: bool,
    pub(super) adaptive: bool,
    demand: Vec<u32>,
    prefill_rows: usize,
    prefill_uploads: usize,
    pub(super) cap: usize,
    min_layer: usize,
    cpu_layers: usize,
    present: Vec<u64>,
    slot_owner: Vec<Option<usize>>,
    slot_in_flight: Vec<bool>,
    freq: Vec<u32>,
    last_seen: Vec<u32>,
    used_step: Vec<u32>,
    step: u32,
    clock: usize,
    next_free: usize,
    step_misses: Vec<usize>,
    max_uploads: usize,
    evict_uploads: usize,
    pub(super) burst_uploads: usize,
    pub(super) publish_early: bool,
    min_admit: u32,
    pending: Vec<(usize, usize, u64)>,
    upload_done: Arc<AtomicBool>,
    tx: Option<mpsc::Sender<Vec<UploadItem>>>,
    worker: Option<JoinHandle<()>>,
    // Per-run profile counters
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) fixed_hits: u64,
    pub(super) borrowed_hits: u64,
    pub(super) prefill_hits: u64,
    pub(super) prefill_routes: u64,
    pub(super) zero_miss_layers: u64,
    pub(super) uploads: u64,
    pub(super) evictions: u64,
    pub(super) retire_calls: u64,
    pub(super) retire_slots: u64,
    pub(super) retire_us: u64,
    // Stage 2 phase-separated routing & stripe telemetry
    pub(super) current_phase: RoutePhase,
    pub(super) high_water: usize,
    // A parked project's untouched rows [cut, end) still live in KV.
    pub(super) parked: Option<(usize, usize)>,
    pub(super) phase_stats: [PhaseRoutingStats; 4],
    pub(super) stripe_events: Vec<StripeCapEvent>,
    qpc_freq: u64,
}

impl HotCache {
    pub(super) fn new(
        g: &Gpu,
        map: Arc<Map>,
        cpu_layers: usize,
        budget_bytes: usize,
        kv: u64,
        ctx: usize,
    ) -> Option<Self> {
        let cap = budget_bytes / SLOT_BYTES;
        if cap == 0 || cpu_layers == 0 {
            return None;
        }
        let min_layer = std::env::var("WARP_Q4_HOT_MIN_LAYER")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .min(cpu_layers);
        if min_layer >= cpu_layers {
            return None;
        }
        let max_uploads = std::env::var("WARP_Q4_HOT_MAX_UP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32)
            .clamp(1, 256);
        let evict_uploads = std::env::var("WARP_Q4_HOT_EVICT_UP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(0, max_uploads);
        let burst_uploads = std::env::var("WARP_Q4_HOT_BURST")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(128)
            .clamp(0, 512);
        let min_admit = std::env::var("WARP_Q4_HOT_ADMIT")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(2)
            .max(1);
        let pool_base = g.alloc(cap * SLOT_BYTES);
        let device_table = g.alloc(TOTAL_KEYS * 8);
        g.clear(device_table, TOTAL_KEYS * 2);
        g.sync();

        let (tx, rx) = mpsc::channel::<Vec<UploadItem>>();
        let upload_done = Arc::new(AtomicBool::new(true));
        let done_flag = upload_done.clone();
        let cuda_context = g.context();
        let worker = thread::spawn(move || {
            let stream = UploadStream::new(cuda_context);
            while let Ok(batch) = rx.recv() {
                let raw = map.bytes();
                for item in &batch {
                    let [tg, tu, td] = item.tensors;
                    let gs = tg.len / 256;
                    let ds = td.len / 256;
                    let id = item.expert_id;
                    let g_off = tg.start + id * gs;
                    let u_off = tu.start + id * gs;
                    let d_off = td.start + id * ds;
                    stream.copy_async(item.dst, &raw[g_off..g_off + gs]);
                    stream.copy_async(item.dst + UP_OFF, &raw[u_off..u_off + gs]);
                    stream.copy_async(item.dst + DOWN_OFF, &raw[d_off..d_off + ds]);
                }
                stream.sync();
                done_flag.store(true, Ordering::Release);
            }
        });
        eprintln!(
            "Qwen4 hot-expert cache: {cap} full-expert slots ({} MiB VRAM, layers {min_layer}..{cpu_layers}, max_up={max_uploads}, evict_up={evict_uploads}, burst={burst_uploads}, admit={min_admit})",
            (cap * SLOT_BYTES) >> 20
        );
        let elastic = std::env::var("WARP_Q4_ELASTIC").as_deref() != Ok("0");
        let adaptive = std::env::var("WARP_Q4_ADAPTIVE").as_deref() != Ok("0");
        let prefill_uploads = std::env::var("WARP_Q4_PP_UPLOADS")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(64usize)
            .min(256);
        let max_slots = cap + tail_count(ctx, 0);
        Some(Self {
            device_table,
            pool_base,
            fixed: cap,
            kv,
            ctx,
            elastic,
            adaptive,
            prefill_uploads,
            prefill_rows: 0,
            demand: vec![0; TOTAL_KEYS],
            cap,
            min_layer,
            cpu_layers,
            present: vec![0; TOTAL_KEYS],
            slot_owner: vec![None; max_slots],
            slot_in_flight: vec![false; max_slots],
            freq: vec![0; TOTAL_KEYS],
            last_seen: vec![0; TOTAL_KEYS],
            used_step: vec![0; TOTAL_KEYS],
            step: 1,
            clock: 0,
            next_free: 0,
            step_misses: Vec::with_capacity(256),
            max_uploads,
            evict_uploads,
            burst_uploads,
            publish_early: std::env::var("WARP_Q4_EARLY_HOT").as_deref() != Ok("0"),
            min_admit,
            pending: Vec::new(),
            upload_done,
            tx: Some(tx),
            worker: Some(worker),
            hits: 0,
            misses: 0,
            fixed_hits: 0,
            borrowed_hits: 0,
            prefill_hits: 0,
            prefill_routes: 0,
            zero_miss_layers: 0,
            uploads: 0,
            evictions: 0,
            retire_calls: 0,
            retire_slots: 0,
            retire_us: 0,
            current_phase: RoutePhase::Prefill,
            high_water: 0,
            parked: None,
            phase_stats: std::array::from_fn(|_| PhaseRoutingStats::default()),
            stripe_events: Vec::with_capacity(256),
            qpc_freq: study::qpc_freq(),
        })
    }

    pub(super) fn set_phase(&mut self, phase: RoutePhase) {
        self.current_phase = phase;
    }

    pub(super) fn fixed_and_borrowed_occupied(&self) -> (u64, u64) {
        let fixed_occ = self.next_free.min(self.fixed) as u64;
        let borrowed_occ = self.next_free.saturating_sub(self.fixed) as u64;
        (fixed_occ, borrowed_occ)
    }

    pub(super) fn pending_count(&self) -> u64 {
        self.pending.len() as u64
    }

    pub(super) fn owner_digest(&self) -> String {
        let mut h = study::Sha256::new();
        h.update(&(self.cap as u32).to_le_bytes());
        h.update(&(self.next_free as u32).to_le_bytes());
        for slot in 0..self.cap {
            let v = match self.slot_owner[slot] {
                Some(k) => k as u32,
                None => u32::MAX,
            };
            h.update(&v.to_le_bytes());
        }
        h.finish_hex()
    }

    pub(super) fn is_fixed_ptr(&self, ptr: u64) -> bool {
        let fixed_end = self.pool_base + (self.fixed * SLOT_BYTES) as u64;
        ptr >= self.pool_base && ptr < fixed_end
    }

    pub(super) fn expert_payload_bytes(tensors: &[Tensor; 3]) -> u64 {
        let gs = (tensors[0].len / 256) as u64;
        let us = (tensors[1].len / 256) as u64;
        let ds = (tensors[2].len / 256) as u64;
        gs + us + ds
    }

    pub(super) fn record_direct_upload(&mut self, tensors: &[Tensor; 3]) {
        let payload = Self::expert_payload_bytes(tensors);
        let st = &mut self.phase_stats[self.current_phase as usize];
        st.uploads_queued += 1;
        st.uploads_completed += 1;
        st.upload_payload_bytes += payload;
        st.h2d_bytes += payload;
    }

    pub(super) fn record_ring_upload(&mut self, tensors: &[Tensor; 3]) {
        let payload = Self::expert_payload_bytes(tensors);
        let st = &mut self.phase_stats[self.current_phase as usize];
        st.upload_payload_bytes += payload;
        st.h2d_bytes += payload;
    }

    pub(super) fn record_prefill_layer_exec(
        &mut self,
        phase: RoutePhase,
        rows: usize,
        fixed_hits: u64,
        borrowed_hits: u64,
        cpu_routes: u64,
        streamed_routes: u64,
        weight_bytes_cpu_logical: u64,
        cpu_miss_ns: u64,
        gpu_target_pct: u64,
        gpu_deficit_rows: u64,
    ) {
        let misses = cpu_routes + streamed_routes;
        let routes = fixed_hits + borrowed_hits + misses;
        debug_assert_eq!(routes, (rows * 8) as u64);
        let st = &mut self.phase_stats[phase as usize];
        st.layers += 1;
        st.token_rows += rows as u64;
        st.routes += routes;
        st.fixed_hits += fixed_hits;
        st.borrowed_hits += borrowed_hits;
        st.misses += misses;
        st.cpu_routes += cpu_routes;
        st.streamed_routes += streamed_routes;
        st.weight_bytes_cpu_logical += weight_bytes_cpu_logical;
        st.cpu_miss_ns += cpu_miss_ns;
        st.gpu_target_pct = gpu_target_pct;
        st.gpu_deficit_rows += gpu_deficit_rows;
    }

    pub(super) fn min_layer(&self) -> usize {
        self.min_layer
    }

    pub(super) fn resident(&self) -> usize {
        self.next_free
    }

    pub(super) fn free_slots(&self) -> usize {
        self.cap.saturating_sub(self.next_free)
    }

    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Claim an empty HotCache slot directly during cold prefill streaming so the
    /// expert is uploaded once into its permanent VRAM slot instead of a throwaway
    /// streaming ring slot. Caller uploads weights on UploadStream, waits the event
    /// on the compute stream, and then publishes the layer table to device_table.
    pub(super) fn claim_direct_slot(&mut self, layer: usize, expert: usize) -> Option<u64> {
        if layer < self.min_layer || layer >= self.cpu_layers || self.next_free >= self.cap {
            return None;
        }
        let key = layer * 256 + expert;
        if self.present[key] != 0 {
            return None;
        }
        let slot = self.next_free;
        self.next_free += 1;
        let ptr = if slot < self.fixed {
            self.pool_base + (slot * SLOT_BYTES) as u64
        } else {
            self.kv + tail_offset(self.ctx, slot - self.fixed) as u64
        };
        self.slot_owner[slot] = Some(key);
        self.slot_in_flight[slot] = false;
        self.present[key] = ptr;
        self.last_seen[key] = self.step;
        self.uploads += 1;
        Some(ptr)
    }

    // Called before ANY new KV writes, including SSD hydration, verification
    // rows and ordinary decode. Retire a complete stripe before handing bytes
    // back to attention. Never move live KV or change its original stride.
    pub(super) fn reserve_kv(&mut self, g: &Gpu, live: usize) {
        // Applies to ordinary, prompt, graph verification, and restore writes.
        // Crossing the cut permanently invalidates this resident shortcut,
        // even if verification rewinds afterward.
        let live = protected_rows(&mut self.parked, live);
        let h_prev = self.high_water;
        self.high_water = self.high_water.max(live);
        let borrow_limit = if self.elastic {
            tail_count(self.ctx, live)
        } else {
            0
        };
        let cap = self.fixed + borrow_limit;
        if self.cap == cap {
            return;
        }
        let old_cap = self.cap;
        let occupied_before = self.next_free;
        let occupied_shrink = occupied_before > cap;
        let mut retired = 0u64;
        let mut zeroed_keys = 0u64;
        let mut compute_fence_ns = 0u64;
        let mut drain_ns = 0u64;
        let mut republish_ns = 0u64;
        let mut retire_ns = 0u64;
        if occupied_shrink {
            let t0 = study::qpc_now();
            g.sync();
            let t1 = study::qpc_now();
            compute_fence_ns = study::qpc_delta_ns(t0, t1, self.qpc_freq);
            self.drain(g);
            let t2 = study::qpc_now();
            drain_ns = study::qpc_delta_ns(t1, t2, self.qpc_freq);
            for slot in cap..self.next_free {
                debug_assert!(!self.slot_in_flight[slot]);
                if let Some(key) = self.slot_owner[slot].take() {
                    self.present[key] = 0;
                    self.evictions += 1;
                    self.phase_stats[self.current_phase as usize].evict_retirement += 1;
                    retired += 1;
                    zeroed_keys += 1;
                }
            }
            self.next_free = cap;
            let bytes = unsafe {
                std::slice::from_raw_parts(self.present.as_ptr().cast::<u8>(), TOTAL_KEYS * 8)
            };
            let t3 = study::qpc_now();
            g.upload(self.device_table, bytes);
            let t4 = study::qpc_now();
            republish_ns = study::qpc_delta_ns(t3, t4, self.qpc_freq);
            retire_ns = study::qpc_delta_ns(t0, t4, self.qpc_freq);
            self.phase_stats[self.current_phase as usize].h2d_bytes += (TOTAL_KEYS * 8) as u64;
            self.retire_calls += 1;
            self.retire_slots += retired;
            self.retire_us += retire_ns / 1000;
        }
        self.clock %= cap;
        self.cap = cap;
        // Verify no live borrowed slot overlaps [0, live * KV_STRIDE) in any KV layer.
        let mut pointer_safe = true;
        if self.next_free > self.fixed {
            let live_bytes = live * KV_STRIDE;
            for slot in self.fixed..self.next_free {
                let off = tail_offset(self.ctx, slot - self.fixed);
                let in_layer = off % (self.ctx * KV_STRIDE);
                if in_layer < live_bytes {
                    pointer_safe = false;
                    break;
                }
            }
        }
        self.stripe_events.push(StripeCapEvent {
            phase: self.current_phase.as_str(),
            live_l: live as u64,
            high_water: self.high_water as u64,
            high_water_prev: h_prev as u64,
            ctx: self.ctx as u64,
            old_cap: old_cap as u64,
            new_cap: cap as u64,
            fixed_slots: self.fixed as u64,
            borrow_limit: borrow_limit as u64,
            occupied_before: occupied_before as u64,
            occupied_after: self.next_free as u64,
            retired_slots: retired,
            retire_ns,
            compute_fence_ns,
            drain_ns,
            republish_ns,
            zeroed_keys,
            occupied_shrink,
            pointer_safe,
        });
    }

    /// Offline sweep only. Test admission with empty slots, without re-reading
    /// all CPU weights or recapturing the CUDA graphs. Keep the same pointers.
    pub(super) fn reset_for_sweep(&mut self, g: &Gpu, burst: usize) {
        g.sync();
        self.drain(g);
        self.present.fill(0);
        self.slot_owner.fill(None);
        self.slot_in_flight.fill(false);
        self.freq.fill(0);
        self.demand.fill(0);
        self.prefill_rows = 0;
        self.last_seen.fill(0);
        self.used_step.fill(0);
        self.step = 1;
        self.clock = 0;
        self.next_free = 0;
        self.cap = self.fixed;
        self.high_water = 0;
        self.parked = None;
        self.step_misses.clear();
        self.stripe_events.clear();
        self.burst_uploads = burst;
        g.clear(self.device_table, TOTAL_KEYS * 2);
        g.sync();
    }

    pub(super) fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.fixed_hits = 0;
        self.borrowed_hits = 0;
        self.prefill_hits = 0;
        self.prefill_routes = 0;
        self.zero_miss_layers = 0;
        self.uploads = 0;
        self.evictions = 0;
        self.retire_calls = 0;
        self.retire_slots = 0;
        self.retire_us = 0;
        self.phase_stats = std::array::from_fn(|_| PhaseRoutingStats::default());
        self.stripe_events.clear();
    }

    pub(super) fn fixed_cap(&self) -> usize {
        self.fixed
    }

    #[inline(always)]
    pub(super) fn table_for_layer(&self, layer: usize) -> u64 {
        self.device_table + (layer * 256 * 8) as u64
    }

    #[inline(always)]
    pub(super) fn present_layer(&self, layer: usize) -> &[u64] {
        &self.present[layer * 256..(layer + 1) * 256]
    }

    pub(super) fn observe_decode_layer(&mut self, layer: usize, routed: &[f32; 2064]) -> u8 {
        if layer < self.min_layer || layer >= self.cpu_layers {
            return 0xff;
        }
        let base = layer * 256;
        let step = self.step;
        let fixed_end = self.pool_base + (self.fixed * SLOT_BYTES) as u64;
        let mut miss_mask = 0u8;
        let mut fh = 0u64;
        let mut bh = 0u64;
        let mut mi = 0u64;
        for h in 0..8 {
            let id = routed[2048 + h] as usize;
            let key = base + id;
            self.freq[key] = self.freq[key].saturating_add(1);
            self.last_seen[key] = step;
            self.used_step[key] = step;
            let ptr = self.present[key];
            if ptr != 0 {
                self.hits += 1;
                if ptr >= self.pool_base && ptr < fixed_end {
                    self.fixed_hits += 1;
                    fh += 1;
                } else {
                    self.borrowed_hits += 1;
                    bh += 1;
                }
            } else {
                self.misses += 1;
                mi += 1;
                miss_mask |= 1 << h;
                if self.freq[key] >= self.min_admit {
                    self.step_misses.push(key);
                }
            }
        }
        if miss_mask == 0 {
            self.zero_miss_layers += 1;
        }
        let st = &mut self.phase_stats[RoutePhase::Decode as usize];
        st.layers += 1;
        st.token_rows += 1;
        st.routes += 8;
        st.fixed_hits += fh;
        st.borrowed_hits += bh;
        st.misses += mi;
        st.cpu_routes += mi;
        miss_mask
    }

    /// Read-only miss mask query for Experiment C controlled 1-token replay:
    /// uses exact current device residency without mutating frequencies, timestamps,
    /// or admission queues, and logs execution stats exclusively under `RoutePhase::Replay`.
    pub(super) fn observe_decode_layer_replay(&mut self, layer: usize, routed: &[f32; 2064]) -> u8 {
        if layer < self.min_layer || layer >= self.cpu_layers {
            return 0xff;
        }
        let base = layer * 256;
        let fixed_end = self.pool_base + (self.fixed * SLOT_BYTES) as u64;
        let mut miss_mask = 0u8;
        let mut fh = 0u64;
        let mut bh = 0u64;
        let mut mi = 0u64;
        for h in 0..8 {
            let id = routed[2048 + h] as usize;
            let ptr = self.present[base + id];
            if ptr != 0 {
                if ptr >= self.pool_base && ptr < fixed_end {
                    fh += 1;
                } else {
                    bh += 1;
                }
            } else {
                mi += 1;
                miss_mask |= 1 << h;
            }
        }
        let st = &mut self.phase_stats[RoutePhase::Replay as usize];
        st.layers += 1;
        st.token_rows += 1;
        st.routes += 8;
        st.fixed_hits += fh;
        st.borrowed_hits += bh;
        st.misses += mi;
        st.cpu_routes += mi;
        miss_mask
    }

    pub(super) fn observe_verify_layer(&mut self, layer: usize, selected: &[f32]) {
        if layer < self.min_layer || layer >= self.cpu_layers {
            return;
        }
        let base = layer * 256;
        let step = self.step;
        let fixed_end = self.pool_base + (self.fixed * SLOT_BYTES) as u64;
        let rows = selected.len() / 16;
        let mut fh = 0u64;
        let mut bh = 0u64;
        let mut mi = 0u64;
        for row in selected.as_chunks::<16>().0 {
            for h in 0..8 {
                let key = base + row[h] as usize;
                self.freq[key] = self.freq[key].saturating_add(1);
                self.last_seen[key] = step;
                self.used_step[key] = step;
                let ptr = self.present[key];
                if ptr != 0 {
                    self.hits += 1;
                    if ptr >= self.pool_base && ptr < fixed_end {
                        self.fixed_hits += 1;
                        fh += 1;
                    } else {
                        self.borrowed_hits += 1;
                        bh += 1;
                    }
                } else {
                    self.misses += 1;
                    mi += 1;
                    if self.freq[key] >= self.min_admit {
                        self.step_misses.push(key);
                    }
                }
            }
        }
        let st = &mut self.phase_stats[RoutePhase::Verify as usize];
        st.layers += 1;
        st.token_rows += rows as u64;
        st.routes += (rows * 8) as u64;
        st.fixed_hits += fh;
        st.borrowed_hits += bh;
        st.misses += mi;
        st.cpu_routes += mi;
    }

    pub(super) fn observe_prefill_layer(&mut self, layer: usize, selected: &[f32]) {
        if layer < self.min_layer || layer >= self.cpu_layers {
            return;
        }
        let base = layer * 256;
        let step = self.step;
        self.prefill_rows = selected.len() / 16;
        self.prefill_routes += (self.prefill_rows * 8) as u64;
        let tracking = self.adaptive && self.prefill_rows >= 32;
        if tracking {
            for v in &mut self.demand[base..base + 256] {
                *v = (*v * 3) / 4;
            }
        }
        for row in selected.as_chunks::<16>().0 {
            for h in 0..8 {
                let key = base + row[h] as usize;
                self.prefill_hits += u64::from(self.present[key] != 0);
                if tracking {
                    self.demand[key] += 16;
                }
                self.freq[key] = self.freq[key].saturating_add(1).min(24);
                self.last_seen[key] = step;
                if self.present[key] == 0 && self.freq[key] >= self.min_admit {
                    self.step_misses.push(key);
                }
            }
        }
    }

    /// Call ONLY when the compute stream is synchronized (e.g., right after predict() or step()).
    /// Publishes completed async uploads, evicts cold slots cleanly, and kicks off the next
    /// bounded background DMA batch.
    pub(super) fn pump_uploads(&mut self, g: &Gpu, experts: &[[Tensor; 3]], burst: bool) {
        self.schedule(g, experts, burst, self.burst_uploads);
    }

    /// Adaptation cadence for speculative verify batches: uses burst eviction budget (16/batch)
    /// and bounded cold-fill (<=128 slots/step so background PCIe DMA completes & publishes
    /// every single verify call without starving CPU DDR4 bandwidth), plus advances `step`
    /// and decay at the exact token cadence of 1-token decode.
    pub(super) fn pump_verify_uploads(&mut self, g: &Gpu, experts: &[[Tensor; 3]], committed: usize) {
        let prev_step = self.step;
        let fill = std::env::var("WARP_Q4_VERIFY_FILL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| self.burst_uploads.min(128))
            .min(512);
        self.schedule(g, experts, true, fill);
        let extra = committed.saturating_sub(1) as u32;
        if extra > 0 {
            let next_step = self.step.wrapping_add(extra).max(1);
            if prev_step / 128 != next_step / 128 && self.step % 128 != 0 {
                for f in &mut self.freq {
                    *f >>= 1;
                }
            }
            self.step = next_step;
        }
    }

    // The following prompt chunk can hide a larger initial transfer.
    // Keep the final batch, decoding, and already-full cache budgets intact.
    pub(super) fn between_chunks(&mut self, g: &Gpu, experts: &[[Tensor; 3]]) {
        g.sync();
        let burst = if self.publish_early && std::env::var_os("WARP_Q4_HOT_BURST").is_none() {
            512
        } else {
            self.burst_uploads
        };
        self.schedule(g, experts, true, burst);
    }

    fn schedule(&mut self, g: &Gpu, experts: &[[Tensor; 3]], burst: bool, fill: usize) {
        // Keep the small, capped LFU counters for decoding. Most routed
        // experts saturate them within a few prefill batches. Rank long
        // batches separately by decayed route count, with hysteresis.
        let track = self.adaptive && burst && self.prefill_rows >= 32;
        self.prefill_rows = 0;
        let scores = if track { &self.demand } else { &self.freq };
        let mut table_dirty = false;
        if !self.pending.is_empty() && self.upload_done.load(Ordering::Acquire) {
            let completed = self.pending.len() as u64;
            for (key, slot, ptr) in self.pending.drain(..) {
                self.present[key] = ptr;
                self.slot_in_flight[slot] = false;
                table_dirty = true;
            }
            self.phase_stats[self.current_phase as usize].uploads_completed += completed;
        }

        let mut batch = Vec::new();
        if self.pending.is_empty() && !self.step_misses.is_empty() {
            self.step_misses.sort_unstable();
            self.step_misses.dedup();
            self.step_misses
                .sort_unstable_by_key(|&k| std::cmp::Reverse((scores[k], self.last_seen[k])));
            let budget = if burst {
                if self.next_free < self.cap {
                    fill.min(self.cap - self.next_free)
                } else {
                    if track {
                        self.prefill_uploads
                    } else {
                        self.evict_uploads * 2
                    }
                }
            } else if self.next_free < self.cap {
                self.max_uploads
            } else {
                self.evict_uploads
            };
            let cur_step = self.step;
            for &key in &self.step_misses {
                if batch.len() >= budget {
                    break;
                }
                let layer = key / 256;
                if self.present[key] != 0 || layer < self.min_layer || layer >= self.cpu_layers {
                    continue;
                }
                let slot = if self.next_free < self.cap {
                    let s = self.next_free;
                    self.next_free += 1;
                    s
                } else {
                    // Clock-LFU scan over 64 candidate slots; resist thrashing.
                    let mut victim = None;
                    let mut best = (u32::MAX, u32::MAX);
                    let scan = self.cap.min(64);
                    for _ in 0..scan {
                        let s = self.clock;
                        self.clock = (self.clock + 1) % self.cap;
                        if self.slot_in_flight[s] {
                            continue;
                        }
                        if let Some(old) = self.slot_owner[s] {
                            if self.used_step[old] == cur_step {
                                continue;
                            }
                            let score = (scores[old], self.last_seen[old]);
                            if score < best {
                                best = score;
                                victim = Some((s, old));
                            }
                        }
                    }
                    let Some((s, old)) = victim else {
                        break;
                    };
                    let stale = cur_step.saturating_sub(self.last_seen[old]) >= 96;
                    if track && scores[key] <= scores[old] + scores[old] / 5 + 16 {
                        continue;
                    }
                    if !track && self.freq[key] <= self.freq[old] && !stale {
                        continue;
                    }
                    self.present[old] = 0;
                    table_dirty = true;
                    self.evictions += 1;
                    self.phase_stats[self.current_phase as usize].evict_replacement += 1;
                    s
                };
                let ptr = if slot < self.fixed {
                    self.pool_base + (slot * SLOT_BYTES) as u64
                } else {
                    self.kv + tail_offset(self.ctx, slot - self.fixed) as u64
                };
                self.slot_owner[slot] = Some(key);
                self.slot_in_flight[slot] = true;
                self.pending.push((key, slot, ptr));
                let payload = Self::expert_payload_bytes(&experts[key / 256]);
                batch.push(UploadItem {
                    dst: ptr,
                    tensors: experts[key / 256],
                    expert_id: key % 256,
                });
                self.uploads += 1;
                let st = &mut self.phase_stats[self.current_phase as usize];
                st.uploads_queued += 1;
                st.upload_payload_bytes += payload;
                st.h2d_bytes += payload;
            }
        }

        if table_dirty {
            let bytes = unsafe {
                std::slice::from_raw_parts(self.present.as_ptr().cast::<u8>(), TOTAL_KEYS * 8)
            };
            g.upload(self.device_table, bytes);
            self.phase_stats[self.current_phase as usize].h2d_bytes += (TOTAL_KEYS * 8) as u64;
        }
        if !batch.is_empty() {
            self.upload_done.store(false, Ordering::Release);
            if let Some(tx) = &self.tx {
                let _ = tx.send(batch);
            }
        }
        self.step_misses.clear();
        self.step = self.step.wrapping_add(1).max(1);
        if self.step % 128 == 0 {
            for f in &mut self.freq {
                *f >>= 1;
            }
        }
    }

    /// Called at an existing route readback barrier. The background stream
    /// writes only unowned slots and publishes its completion with Release.
    /// Never wait here for an unfinished batch.
    pub(super) fn publish_ready(&mut self, g: &Gpu) {
        if self.publish_early
            && !self.pending.is_empty()
            && self.upload_done.load(Ordering::Acquire)
        {
            self.drain(g);
        }
    }

    /// Wait for any in-flight upload to complete and publish it.
    pub(super) fn drain(&mut self, g: &Gpu) {
        let t0 = study::qpc_now();
        while !self.upload_done.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let wait_ns = study::qpc_delta_ns(t0, study::qpc_now(), self.qpc_freq);
        if !self.pending.is_empty() {
            let completed = self.pending.len() as u64;
            for (key, slot, ptr) in self.pending.drain(..) {
                self.present[key] = ptr;
                self.slot_in_flight[slot] = false;
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(self.present.as_ptr().cast::<u8>(), TOTAL_KEYS * 8)
            };
            g.upload(self.device_table, bytes);
            let st = &mut self.phase_stats[self.current_phase as usize];
            st.uploads_completed += completed;
            st.upload_wait_ns += wait_ns;
            st.h2d_bytes += (TOTAL_KEYS * 8) as u64;
        }
    }
}

impl Drop for HotCache {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parked_rows_are_protected_until_the_first_overwrite() {
        let mut state = Some((56320, 104042));
        for live in [54057, 56320, 54000] {
            let end = protected_rows(&mut state, live);
            assert_eq!(end, 104042);
            assert!(tail_count(126976, end) < tail_count(126976, live));
        }
        // A speculative advance followed by a rewind cannot resurrect the tail.
        assert_eq!(protected_rows(&mut state, 56321), 56321);
        assert_eq!(protected_rows(&mut state, 54057), 54057);
        assert!(state.is_none());
    }

    #[test]
    fn borrowed_slots_never_touch_live_kv() {
        for ctx in [2048, 32768, 80000, 100003, 114688, 131072] {
            for live in 0..=ctx {
                let cap = tail_count(ctx, live);
                if cap > 0 {
                    let first = tail_offset(ctx, cap - KV_LAYERS);
                    assert!(first >= live * KV_STRIDE && first - live * KV_STRIDE < SLOT_BYTES);
                }
            }
            for slot in 0..tail_count(ctx, 0) {
                let start = tail_offset(ctx, slot);
                assert_eq!(start % 256, 0);
                assert_eq!(start / (ctx * KV_STRIDE), slot % KV_LAYERS);
                assert!((start + SLOT_BYTES) <= (slot % KV_LAYERS + 1) * ctx * KV_STRIDE);
                if slot >= KV_LAYERS {
                    assert_eq!(start + SLOT_BYTES, tail_offset(ctx, slot - KV_LAYERS));
                }
            }
        }
    }

    #[test]
    fn analytical_borrowable_staircase_matches_contract() {
        assert_eq!(ROWS, 928);
        assert_eq!(tail_count(120_000, 0), 1_290);
        assert_eq!(tail_count(120_000, 50_000), 750);
        assert_eq!(tail_count(120_000, 100_000), 210);
        assert_eq!(tail_count(120_000, 119_900), 0);
    }
}
