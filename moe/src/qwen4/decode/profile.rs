//! Opt-in timing and route instrumentation for Qwen4.
//! Uses existing stream synchronizations for CUDA event queries so profiling
//! introduces no extra host-device barriers.
use crate::{
    expert::{BatchSample, EvalSample},
    gpu::{Event, Gpu},
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) struct RouteTrace {
    out: BufWriter<File>,
    step: usize,
    buf: String,
}
impl RouteTrace {
    pub(super) fn create(path: &Path, cpu_layers: usize) -> Self {
        let mut out = BufWriter::new(File::create(path).expect("create route trace"));
        writeln!(out, "meta cpu_layers={cpu_layers}").unwrap();
        Self {
            out,
            step: 0,
            buf: String::with_capacity(cpu_layers * 16),
        }
    }
    pub(super) fn begin_decode_step(&mut self) {
        self.buf.clear();
    }
    pub(super) fn push_decode_layer(&mut self, routed: &[f32; 2064]) {
        use std::fmt::Write as _;
        for &v in &routed[2048..2056] {
            let _ = write!(self.buf, "{:02x}", v as u8);
        }
    }
    pub(super) fn finish_decode_step(&mut self) {
        if !self.buf.is_empty() {
            writeln!(self.out, "trace {} {}", self.step, self.buf).unwrap();
            self.step += 1;
        }
    }
    pub(super) fn flush(&mut self) {
        let _ = self.out.flush();
    }
}
impl Drop for RouteTrace {
    fn drop(&mut self) {
        self.flush();
    }
}

#[derive(Default)]
struct PoolAgg {
    calls: u64,
    total_ns: u64,
    iq4_ns: u64,
    iq4_calls: u64,
    q4k_ns: u64,
    q4k_calls: u64,
    prep_ns: u64,
    send_ns: u64,
    recv_wait_ns: u64,
    reduce_ns: u64,
    wake_max_ns: u64,
    wake_mean_ns: u64,
    work_min_ns: u64,
    work_max_ns: u64,
    // Sum each dispatch's lane mean. A hit-only dispatch has zero workers.
    work_mean_ns: u64,
}
impl PoolAgg {
    fn add_eval(&mut self, layer: usize, s: EvalSample) {
        self.calls += 1;
        self.total_ns += s.total_ns;
        if layer < 8 {
            self.iq4_ns += s.total_ns;
            self.iq4_calls += 1;
        } else {
            self.q4k_ns += s.total_ns;
            self.q4k_calls += 1;
        }
        self.prep_ns += s.prep_ns;
        self.send_ns += s.send_ns;
        self.recv_wait_ns += s.recv_wait_ns;
        self.reduce_ns += s.reduce_ns;
        self.wake_max_ns += s.wake_max_ns;
        self.wake_mean_ns += s.wake_sum_ns / u64::from(s.lanes.saturating_sub(1).max(1));
        self.work_min_ns += s.work_min_ns;
        self.work_max_ns += s.work_max_ns;
        self.work_mean_ns += s.work_sum_ns / u64::from(s.lanes.max(1));
    }
    fn add_batch(&mut self, layer: usize, s: BatchSample) {
        self.calls += 1;
        self.total_ns += s.total_ns;
        if layer < 8 {
            self.iq4_ns += s.total_ns;
            self.iq4_calls += 1;
        } else {
            self.q4k_ns += s.total_ns;
            self.q4k_calls += 1;
        }
        self.prep_ns += s.prep_ns;
        self.send_ns += s.send_ns;
        self.recv_wait_ns += s.recv_wait_ns;
        self.reduce_ns += s.merge_ns;
        self.wake_max_ns += s.wake_max_ns;
        self.wake_mean_ns += s.wake_sum_ns / u64::from(s.lanes.saturating_sub(1).max(1));
        self.work_min_ns += s.work_min_ns;
        self.work_max_ns += s.work_max_ns;
        self.work_mean_ns += s.work_sum_ns / u64::from(s.lanes.max(1));
    }
}

#[test]
fn profile_mixed_dispatches() {
    let mut p = PoolAgg::default();
    p.add_eval(0, EvalSample::default());
    p.add_eval(
        1,
        EvalSample {
            lanes: 3,
            wake_sum_ns: 18,
            wake_max_ns: 10,
            work_sum_ns: 90,
            work_max_ns: 32,
            ..Default::default()
        },
    );
    p.add_batch(
        9,
        BatchSample {
            lanes: 1,
            work_sum_ns: 6,
            work_max_ns: 6,
            ..Default::default()
        },
    );
    assert_eq!((p.calls, p.work_mean_ns, p.wake_mean_ns), (3, 36, 9));
    assert!(p.work_mean_ns <= p.work_max_ns && p.wake_mean_ns <= p.wake_max_ns);
}

pub(super) struct Profile {
    pub(super) seg_start: Event,
    pub(super) seg_end: Event,
    pub(super) seg_end_prev: Event,
    pub(super) shared_start: Event,
    pub(super) shared_end: Event,
    pub(super) head_start: Event,
    pub(super) head_end: Event,
    pub(super) pp_a: Event,
    pub(super) pp_b: Event,
    pub(super) pp_c: Event,
    pub(super) pp_d: Event,
    pub(super) pp_gpu_layers_pending: bool,
    cpu_layers: usize,

    // Decode counters (advance + step + predict)
    pub(super) dec_steps: u64,
    pub(super) dec_advance_ns: u64,
    pub(super) dec_ple_gather_ns: u64,
    pub(super) dec_ple_upload_ns: u64,
    pub(super) dec_embed_ns: u64,
    pub(super) dec_trim_ns: u64,
    pub(super) dec_seg0_cpu_ns: u64,
    pub(super) dec_seg0_gpu_ms: f64,
    pub(super) dec_seg1_cpu_ns: u64,
    pub(super) dec_seg1_gpu_ms: f64,
    pub(super) dec_delta_cpu_ns: u64,
    pub(super) dec_delta_gpu_ms: f64,
    pub(super) dec_delta_cnt: u64,
    pub(super) dec_attn_cpu_ns: u64,
    pub(super) dec_attn_gpu_ms: f64,
    pub(super) dec_attn_cnt: u64,
    pub(super) dec_gpu_layers_cpu_ns: u64,
    pub(super) dec_gpu_layers_gpu_ms: f64,
    pub(super) dec_replay_shared_cpu_ns: u64,
    pub(super) dec_shared_gpu_ms: f64,
    pub(super) dec_gpu_gap_ms: f64,
    pub(super) dec_shared_overrun: u64,
    pub(super) dec_head_calls: u64,
    pub(super) dec_head_cpu_ns: u64,
    pub(super) dec_head_gpu_ms: f64,
    pub(super) dec_hot_pump_ns: u64,
    dec_pool: PoolAgg,

    // Prefill counters
    pub(super) pp_tokens: u64,
    pub(super) pp_chunks: u64,
    pub(super) pp_total_ns: u64,
    pub(super) pp_gather_ns: u64,
    pub(super) pp_embed_ns: u64,
    pub(super) pp_upload_init_ns: u64,
    pub(super) pp_trim_ns: u64,
    pub(super) pp_pre_cpu_ns: u64,
    pub(super) pp_pre_gpu_ms: f64,
    pub(super) pp_shared_launch_ns: u64,
    pub(super) pp_shared_gpu_ms: f64,
    pub(super) pp_gpu_gap_ms: f64,
    pub(super) pp_upload_sum_ns: u64,
    pub(super) pp_gpu_layers_launch_ns: u64,
    pub(super) pp_gpu_layers_gpu_ms: f64,
    pub(super) pp_head_cpu_ns: u64,
    pub(super) pp_head_gpu_ms: f64,
    pub(super) pp_head_calls: u64,
    pub(super) pp_group_hist: [u64; 9],
    pp_pool: PoolAgg,
}

impl Profile {
    pub(super) fn new(g: &Gpu, cpu_layers: usize) -> Self {
        Self {
            seg_start: g.event(),
            seg_end: g.event(),
            seg_end_prev: g.event(),
            shared_start: g.event(),
            shared_end: g.event(),
            head_start: g.event(),
            head_end: g.event(),
            pp_a: g.event(),
            pp_b: g.event(),
            pp_c: g.event(),
            pp_d: g.event(),
            pp_gpu_layers_pending: false,
            cpu_layers,
            dec_steps: 0,
            dec_advance_ns: 0,
            dec_ple_gather_ns: 0,
            dec_ple_upload_ns: 0,
            dec_embed_ns: 0,
            dec_trim_ns: 0,
            dec_seg0_cpu_ns: 0,
            dec_seg0_gpu_ms: 0.,
            dec_seg1_cpu_ns: 0,
            dec_seg1_gpu_ms: 0.,
            dec_delta_cpu_ns: 0,
            dec_delta_gpu_ms: 0.,
            dec_delta_cnt: 0,
            dec_attn_cpu_ns: 0,
            dec_attn_gpu_ms: 0.,
            dec_attn_cnt: 0,
            dec_gpu_layers_cpu_ns: 0,
            dec_gpu_layers_gpu_ms: 0.,
            dec_replay_shared_cpu_ns: 0,
            dec_shared_gpu_ms: 0.,
            dec_gpu_gap_ms: 0.,
            dec_shared_overrun: 0,
            dec_head_calls: 0,
            dec_head_cpu_ns: 0,
            dec_head_gpu_ms: 0.,
            dec_hot_pump_ns: 0,
            dec_pool: PoolAgg::default(),
            pp_tokens: 0,
            pp_chunks: 0,
            pp_total_ns: 0,
            pp_gather_ns: 0,
            pp_embed_ns: 0,
            pp_upload_init_ns: 0,
            pp_trim_ns: 0,
            pp_pre_cpu_ns: 0,
            pp_pre_gpu_ms: 0.,
            pp_shared_launch_ns: 0,
            pp_shared_gpu_ms: 0.,
            pp_gpu_gap_ms: 0.,
            pp_upload_sum_ns: 0,
            pp_gpu_layers_launch_ns: 0,
            pp_gpu_layers_gpu_ms: 0.,
            pp_head_cpu_ns: 0,
            pp_head_gpu_ms: 0.,
            pp_head_calls: 0,
            pp_group_hist: [0; 9],
            pp_pool: PoolAgg::default(),
        }
    }
    pub(super) fn reset(&mut self) {
        self.pp_gpu_layers_pending = false;
        self.dec_steps = 0;
        self.dec_advance_ns = 0;
        self.dec_ple_gather_ns = 0;
        self.dec_ple_upload_ns = 0;
        self.dec_embed_ns = 0;
        self.dec_trim_ns = 0;
        self.dec_seg0_cpu_ns = 0;
        self.dec_seg0_gpu_ms = 0.;
        self.dec_seg1_cpu_ns = 0;
        self.dec_seg1_gpu_ms = 0.;
        self.dec_delta_cpu_ns = 0;
        self.dec_delta_gpu_ms = 0.;
        self.dec_delta_cnt = 0;
        self.dec_attn_cpu_ns = 0;
        self.dec_attn_gpu_ms = 0.;
        self.dec_attn_cnt = 0;
        self.dec_gpu_layers_cpu_ns = 0;
        self.dec_gpu_layers_gpu_ms = 0.;
        self.dec_replay_shared_cpu_ns = 0;
        self.dec_shared_gpu_ms = 0.;
        self.dec_gpu_gap_ms = 0.;
        self.dec_shared_overrun = 0;
        self.dec_head_calls = 0;
        self.dec_head_cpu_ns = 0;
        self.dec_head_gpu_ms = 0.;
        self.dec_hot_pump_ns = 0;
        self.dec_pool = PoolAgg::default();
        self.pp_tokens = 0;
        self.pp_chunks = 0;
        self.pp_total_ns = 0;
        self.pp_gather_ns = 0;
        self.pp_embed_ns = 0;
        self.pp_upload_init_ns = 0;
        self.pp_trim_ns = 0;
        self.pp_pre_cpu_ns = 0;
        self.pp_pre_gpu_ms = 0.;
        self.pp_shared_launch_ns = 0;
        self.pp_shared_gpu_ms = 0.;
        self.pp_gpu_gap_ms = 0.;
        self.pp_upload_sum_ns = 0;
        self.pp_gpu_layers_launch_ns = 0;
        self.pp_gpu_layers_gpu_ms = 0.;
        self.pp_head_cpu_ns = 0;
        self.pp_head_gpu_ms = 0.;
        self.pp_head_calls = 0;
        self.pp_group_hist = [0; 9];
        self.pp_pool = PoolAgg::default();
    }
    pub(super) fn add_eval(&mut self, layer: usize, s: EvalSample) {
        self.dec_pool.add_eval(layer, s);
    }
    pub(super) fn add_batch(&mut self, layer: usize, s: BatchSample) {
        for k in 0..9 {
            self.pp_group_hist[k] += s.group_hist[k];
        }
        self.pp_pool.add_batch(layer, s);
    }
    pub(super) fn harvest_pp_gpu_layers(&mut self, g: &Gpu) {
        if self.pp_gpu_layers_pending {
            self.pp_gpu_layers_gpu_ms += g.elapsed_ms(&self.pp_c, &self.pp_d) as f64;
            self.pp_gpu_layers_pending = false;
        }
    }
    pub(super) fn report(&self) {
        if self.pp_tokens > 0 {
            let tok = self.pp_tokens as f64;
            let ms = |ns: u64| ns as f64 / 1e6;
            let p = &self.pp_pool;
            let calls = p.calls.max(1) as f64;
            let mean_work = ms(p.work_mean_ns);
            let max_work = p.work_max_ns as f64 / 1e6;
            let min_work = p.work_min_ns as f64 / 1e6;
            let mean_wake = p.wake_mean_ns as f64 / calls / 1e3;
            let max_wake = p.wake_max_ns as f64 / calls / 1e3;
            eprintln!(
                "profile prefill ({} tok, {} chunks, total {:.2} ms, {:.2} tok/s):",
                self.pp_tokens,
                self.pp_chunks,
                ms(self.pp_total_ns),
                tok / (self.pp_total_ns as f64 / 1e9).max(1e-9)
            );
            eprintln!(
                "  host/io: gather {:.2} ms | embed {:.2} ms | upload_init {:.2} ms | upload_sum {:.2} ms | trim {:.2} ms",
                ms(self.pp_gather_ns),
                ms(self.pp_embed_ns),
                ms(self.pp_upload_init_ns),
                ms(self.pp_upload_sum_ns),
                ms(self.pp_trim_ns)
            );
            eprintln!(
                "  gpu/sync (do not sum overlapping intervals): pre_cpu_wall {:.2} ms (gpu {:.2} ms) | shared_launch {:.2} ms (gpu {:.2} ms, idle_gap {:.2} ms) | gpu_layers_launch {:.2} ms (gpu {:.2} ms) | head {:.2} ms (gpu {:.2} ms)",
                ms(self.pp_pre_cpu_ns),
                self.pp_pre_gpu_ms,
                ms(self.pp_shared_launch_ns),
                self.pp_shared_gpu_ms,
                self.pp_gpu_gap_ms,
                ms(self.pp_gpu_layers_launch_ns),
                self.pp_gpu_layers_gpu_ms,
                ms(self.pp_head_cpu_ns),
                self.pp_head_gpu_ms
            );
            if p.calls > 0 {
                eprintln!(
                    "  cpu_batch: total {:.2} ms (iq4xs {:.2} ms / {} calls, q4k {:.2} ms / {} calls) | prep {:.2} ms | send {:.2} ms | recv_wait {:.2} ms | merge {:.2} ms",
                    ms(p.total_ns),
                    ms(p.iq4_ns),
                    p.iq4_calls,
                    ms(p.q4k_ns),
                    p.q4k_calls,
                    ms(p.prep_ns),
                    ms(p.send_ns),
                    ms(p.recv_wait_ns),
                    ms(p.reduce_ns)
                );
                eprintln!(
                    "  cpu_batch workers: work_sum min/mean/max {:.2}/{:.2}/{:.2} ms (tail {:.2} ms) | wake mean/max {:.1}/{:.1} us | groups L1={} L2={} L3={} L4={} L8={}",
                    min_work,
                    mean_work,
                    max_work,
                    max_work - mean_work,
                    mean_wake,
                    max_wake,
                    self.pp_group_hist[1],
                    self.pp_group_hist[2],
                    self.pp_group_hist[3],
                    self.pp_group_hist[4],
                    self.pp_group_hist[8]
                );
            }
        }
        if self.dec_steps > 0 {
            let n = self.dec_steps as f64;
            let per = |ns: u64| ns as f64 / 1e6 / n;
            let per_ms = |v: f64| v / n;
            let seg_cpu_layers_cpu = self.dec_seg0_cpu_ns
                + self.dec_seg1_cpu_ns
                + self.dec_delta_cpu_ns
                + self.dec_attn_cpu_ns;
            let seg_cpu_layers_gpu = self.dec_seg0_gpu_ms
                + self.dec_seg1_gpu_ms
                + self.dec_delta_gpu_ms
                + self.dec_attn_gpu_ms;
            let p = &self.dec_pool;
            let calls = p.calls.max(1) as f64;
            let mean_work_step = per(p.work_mean_ns);
            let min_work_step = p.work_min_ns as f64 / 1e6 / n;
            let max_work_step = p.work_max_ns as f64 / 1e6 / n;
            let mean_wake_us = p.wake_mean_ns as f64 / calls / 1e3;
            let max_wake_us = p.wake_max_ns as f64 / calls / 1e3;
            eprintln!(
                "profile decode ({} steps, {} CPU / {} GPU layers, advance {:.3} ms/tok, {:.2} tok/s):",
                self.dec_steps,
                self.cpu_layers,
                40 - self.cpu_layers,
                per(self.dec_advance_ns),
                1e9 * n / self.dec_advance_ns.max(1) as f64
            );
            eprintln!(
                "  critical path (non-overlapping CPU wall ms/tok): ple_gather {:.3} | ple_upload {:.3} | embed {:.3} | g.run(0..{}) {:.3} | replay_shared {:.3} | pool.eval {:.3} | g.run(gpu_layers) {:.3} | head {:.3} | hot_pump {:.3} | trim {:.3}",
                per(self.dec_ple_gather_ns),
                per(self.dec_ple_upload_ns),
                per(self.dec_embed_ns),
                self.cpu_layers,
                per(seg_cpu_layers_cpu),
                per(self.dec_replay_shared_cpu_ns),
                per(p.total_ns),
                per(self.dec_gpu_layers_cpu_ns),
                per(self.dec_head_cpu_ns),
                per(self.dec_hot_pump_ns),
                per(self.dec_trim_ns)
            );
            eprintln!(
                "  gpu events (ms/tok): seg0 {:.3} (wall {:.3}) | seg1+PLE {:.3} (wall {:.3}) | delta({}) {:.3} (wall {:.3}) | attn({}) {:.3} (wall {:.3}) | sum_0..{} {:.3}",
                per_ms(self.dec_seg0_gpu_ms),
                per(self.dec_seg0_cpu_ns),
                per_ms(self.dec_seg1_gpu_ms),
                per(self.dec_seg1_cpu_ns),
                self.dec_delta_cnt / self.dec_steps,
                per_ms(self.dec_delta_gpu_ms),
                per(self.dec_delta_cpu_ns),
                self.dec_attn_cnt / self.dec_steps,
                per_ms(self.dec_attn_gpu_ms),
                per(self.dec_attn_cpu_ns),
                self.cpu_layers,
                per_ms(seg_cpu_layers_gpu)
            );
            eprintln!(
                "  gpu tail & overlap (ms/tok): gpu_layers({}) {:.3} (wall {:.3}) | head {:.3} (wall {:.3}) | shared_gpu {:.3} (overlapped w/ pool.eval, overruns {}) | gpu_idle_gap {:.3}",
                40 - self.cpu_layers,
                per_ms(self.dec_gpu_layers_gpu_ms),
                per(self.dec_gpu_layers_cpu_ns),
                per_ms(self.dec_head_gpu_ms),
                per(self.dec_head_cpu_ns),
                per_ms(self.dec_shared_gpu_ms),
                self.dec_shared_overrun,
                per_ms(self.dec_gpu_gap_ms)
            );
            if p.calls > 0 {
                eprintln!(
                    "  pool.eval (ms/tok): total {:.3} (iq4xs[0..8] {:.3} = {:.3}/layer, q4k[8..{}] {:.3} = {:.3}/layer) | prep {:.3} | send {:.3} | recv_wait {:.3} | reduce {:.3}",
                    per(p.total_ns),
                    per(p.iq4_ns),
                    p.iq4_ns as f64 / p.iq4_calls.max(1) as f64 / 1e6,
                    self.cpu_layers,
                    per(p.q4k_ns),
                    p.q4k_ns as f64 / p.q4k_calls.max(1) as f64 / 1e6,
                    per(p.prep_ns),
                    per(p.send_ns),
                    per(p.recv_wait_ns),
                    per(p.reduce_ns)
                );
                eprintln!(
                    "  pool.eval workers: work min/mean/max {:.3}/{:.3}/{:.3} ms/tok (imbalance max-mean {:.3} ms/tok) | wake mean/max {:.1}/{:.1} us/layer",
                    min_work_step,
                    mean_work_step,
                    max_work_step,
                    max_work_step - mean_work_step,
                    mean_wake_us,
                    max_wake_us
                );
            }
        }
    }
}
