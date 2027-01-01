//! CUDA-graphed speculative verification for small widths (n = 2..=8).
//! Eliminates ~18.5 ms of WDDM cuLaunchKernel overhead per verify call, overlaps
//! shared + hot GPU experts with CPU miss workers, captures RewindTrace DtoD copies
//! for <2 ms bit-exact DeltaNet rewind, and includes output_hc + q4_copy_head4 + argmax.
use super::*;
use crate::gpu::Gpu;

pub(super) struct VerifyGraph {
    pub(super) n: usize,
    pub(super) hot_min: usize,
    pub(super) streams: u64,
    pub(super) backup: u64,
    pub(super) logits: u64,
    pub(super) rewind: prefill::RewindTrace,
    slot_map_gpu: u64,
    cpu_miss_gpu: u64,
    sum_gpu: u64,
    segments: Vec<usize>,
    ready: Vec<crate::gpu::Event>,
    host_pos: *mut u8,
    host_emb: *mut u8,
    host_ple: *mut u8,
    host_norm: *mut u8,
    host_miss: *mut u8,
    host_map: *mut u8,
    host_res: *mut u8,
}

impl Drop for VerifyGraph {
    fn drop(&mut self) {
        for &e in &self.segments {
            Gpu::destroy_graph(e);
        }
        Gpu::free_pinned(self.host_pos);
        Gpu::free_pinned(self.host_emb);
        Gpu::free_pinned(self.host_ple);
        Gpu::free_pinned(self.host_norm);
        Gpu::free_pinned(self.host_miss);
        Gpu::free_pinned(self.host_map);
        Gpu::free_pinned(self.host_res);
    }
}

fn proj_small(
    g: &mut Gpu,
    weight: u64,
    packed: u64,
    dst: u64,
    cols: u64,
    rows: u64,
    b: u32,
) {
    assert_eq!(rows % 4, 0);
    if b <= 6 && cols == 8192 && matches!(rows, 256 | 260) {
        let k = match b {
            2 => "q4_hc_down8_t2",
            3 => "q4_hc_down8_t3",
            4 => "q4_hc_down8_t4",
            5 => "q4_hc_down8_t5",
            _ => "q4_hc_down8_t6",
        };
        g.launch(
            k,
            rows.div_ceil(4) as u32,
            1,
            128,
            &mut [weight, packed, dst, rows, b as u64],
        );
    } else if b <= 7 && rows <= 512 {
        let k = match b {
            2 => "q4_mm8_s2",
            3 => "q4_mm8_s3",
            4 => "q4_mm8_s4",
            5 => "q4_mm8_s5",
            6 => "q4_mm8_s6",
            _ => "q4_mm8_s7",
        };
        g.launch(
            k,
            rows.div_ceil(16) as u32,
            1,
            128,
            &mut [weight, packed, dst, cols, rows, b as u64],
        );
    } else if b <= 7 {
        let k = match b {
            2 => "q4_mm8_t2",
            3 => "q4_mm8_t3",
            4 => "q4_mm8_t4",
            5 => "q4_mm8_t5",
            6 => "q4_mm8_t6",
            _ => "q4_mm8_t7",
        };
        g.launch(
            k,
            rows.div_ceil(64) as u32,
            1,
            128,
            &mut [weight, packed, dst, cols, rows, b as u64],
        );
    } else {
        g.launch(
            "q4_mm8",
            rows.div_ceil(64) as u32,
            b.div_ceil(8),
            128,
            &mut [weight, packed, dst, cols, rows, b as u64],
        );
    }
}

impl VerifyGraph {
    pub(super) fn capture(r: &mut Runner, n: usize) -> Option<Self> {
        if !(2..=8).contains(&n) || n > r.workspace.capacity {
            return None;
        }
        let rewind_bytes = prefill::RewindTrace::bytes(n);
        if ((n + 1) << 20) + copy::BACKUP + rewind_bytes > r.workspace.bytes {
            return None;
        }
        let (streams, tail) = r.workspace.draft_space(n, copy::BACKUP + rewind_bytes);
        let rewind = prefill::RewindTrace::at(tail, n);
        let backup = tail + rewind_bytes as u64;
        let head_limit = rewind.qkv;

        // Layer-major workspace layout identical to prefill_ex with lanes=1, width=n.
        let mut next = r.workspace.base;
        let mut alloc = |width: usize| {
            let p = next;
            next += (width * n * 4).next_multiple_of(256) as u64;
            p
        };
        let streams_alloc = alloc(8192);
        debug_assert_eq!(streams_alloc, streams);
        let inject = alloc(4);
        let norm = alloc(2064);
        let ids = norm + (n * 2048 * 4) as u64;
        let out = alloc(2048);
        let sum = alloc(2048);
        let ple_input = alloc(2048);
        let share = alloc(1);
        let expert = alloc(40 * 1024);
        let qkv = alloc(8192);
        let temp = alloc(4096);
        let att = alloc(4096);
        let partial = alloc(0);
        let xn = alloc(8192);
        let gate = alloc(8192);
        let low = alloc(260);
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
        let history_bytes = 9 * 8192 * 4;
        let end = (next + history_bytes as u64).max(partial + (n * 33 * 16 * 258 * 4) as u64);
        let limit = ((prefill::scratch_mib(n) + 1) << 20).min(r.workspace.bytes);
        if end > r.workspace.base + limit as u64 {
            return None;
        }

        // Hot-expert scratch inside `expert` (160 KiB * n).
        let hot_q = expert;
        let hot_h = hot_q + (n * 2560).next_multiple_of(256) as u64;
        let ex = hot_h + (n * 8 * 640).next_multiple_of(256) as u64;
        let cpu_miss_gpu = ex + (n * 8 * 2048 * 4).next_multiple_of(256) as u64;
        let queues = cpu_miss_gpu + (n * 8 * 2048 * 4).next_multiple_of(256) as u64;
        let counts = queues + (256 * n * 4).next_multiple_of(256) as u64;
        let tiles = counts + 1024;
        let slot_map_gpu = tiles + ((8 * n + 256) * 8).next_multiple_of(256) as u64;
        if slot_map_gpu + (8 * n * 4) as u64 > qkv {
            return None;
        }

        // Head scratch after final layer, starting right after `streams`.
        let mut hp = streams + (n * 8192 * 4) as u64;
        let mut halloc = |width: usize| {
            let a = hp;
            hp += (n * width * 4).next_multiple_of(256) as u64;
            a
        };
        let h_xn = halloc(8192);
        let h_packed = halloc(2560);
        let h_gate = halloc(8192);
        let h_low = halloc(256);
        let h_norm = halloc(2048);
        let h_results = halloc(2);
        let h_logits = halloc(248320);
        if hp > head_limit {
            return None;
        }

        let hot_min = if std::env::var_os("WARP_Q4_NO_HOT_PREFILL").is_none() {
            r.hot.as_ref().map_or(40, HotCache::min_layer)
        } else {
            40
        };
        let hot_v4 = std::env::var("WARP_Q4_HOT_V4").as_deref() != Ok("0");

        let host_pos = r.g.alloc_pinned(8);
        let host_emb = r.g.alloc_pinned(n * 2048 * 4);
        let host_ple = r.g.alloc_pinned(n * 2048 * 4);
        let host_norm = r.g.alloc_pinned(n * 2064 * 4);
        let host_miss = r.g.alloc_pinned(n * 8 * 2048 * 4);
        let host_map = r.g.alloc_pinned(n * 8 * 4);
        let host_res = r.g.alloc_pinned(n * 2 * 4);

        let b = n as u32;
        let max_hot_tiles = (8 * n) as u32;
        let mut segments = Vec::with_capacity(r.cpu_layers + 1);
        let mut ready = Vec::with_capacity(r.cpu_layers);

        if let Some(hot) = r.hot.as_mut() {
            hot.drain(&r.g);
        }
        r.g.sync();
        r.g.begin();
        // Segment 0 begins with device checkpoint + async HtoD of pos, emb, ple.
        copy::checkpoint(r, backup, false);
        r.g.upload_async_ptr(r.pos, host_pos, 8);
        r.g.upload_async_ptr(sum, host_emb, n * 2048 * 4);
        r.g.upload_async_ptr(ple_input, host_ple, n * 2048 * 4);
        r.g.launch("q4_expand_rows", 32, b, 256, &mut [sum, streams]);

        for i in 0..40usize {
            let linear = (i - i / 4) as u64;
            let weights = &r.device;
            let w = |key: &str| weights[&format!("blk.{i}.{key}")];
            macro_rules! launch {
                ($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+) => {
                    r.g.launch($name, $blocks, $rows, $threads, &mut [$($arg),+])
                };
            }
            macro_rules! quant {
                ($x:expr,$cols:expr) => {
                    launch!("quant_rows", b, $cols / 256, 256, $x, packed, $cols)
                };
            }
            macro_rules! mv {
                ($s:expr,$dst:expr,$cols:expr,$rows:expr) => {
                    proj_small(&mut r.g, w(concat!($s, ".weight")), packed, $dst, $cols, $rows, b)
                };
            }
            macro_rules! hc {
                ($prefix:literal) => {{
                    launch!(
                        "q4_stream_norm_packed_rows",
                        4,
                        b,
                        256,
                        streams,
                        w(concat!($prefix, "_norm.weight")),
                        xn,
                        packed
                    );
                    proj_small(
                        &mut r.g,
                        w(concat!($prefix, "_down_inject.weight")),
                        packed,
                        low,
                        8192,
                        260,
                        b,
                    );
                    launch!("q4_low_packed_rows", 1, b, 256, low, packed, inject);
                    proj_small(
                        &mut r.g,
                        w(concat!($prefix, "_up.weight")),
                        packed,
                        gate,
                        256,
                        8192,
                        b,
                    );
                    launch!("q4_mix_packed_rows", 8, b, 256, xn, gate, norm, packed);
                }};
            }

            if i == 1 {
                let (key, value, kn, qn, gated) = (fused, out, gate, xn, qkv);
                for (rows, name, dst) in [
                    (8192u32, "ple_key.weight", key),
                    (2048u32, "ple_value.weight", value),
                ] {
                    if r.ple_tiles && b >= 8 {
                        launch!(
                            "q4_bf16_rows",
                            rows / 32,
                            b.div_ceil(8),
                            128,
                            w(name),
                            ple_input,
                            dst,
                            b as u64
                        );
                    } else {
                        launch!("q4_bf16", rows / 4, b, 128, w(name), ple_input, dst);
                    }
                }
                launch!("q4_stream_norm", 4, b, 256, key, w("ple_norm_key.weight"), kn);
                launch!(
                    "q4_stream_norm",
                    4,
                    b,
                    256,
                    streams,
                    w("ple_norm_query.weight"),
                    qn
                );
                r.g.copy(padded, r.ple_state, history_bytes);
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
                r.g.copy(rewind.ple, padded, (9 + n) * 8192 * 4);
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
                r.g.copy(r.ple_state, padded + (n * 8192 * 4) as u64, history_bytes);
            }

            hc!("hc_attn");
            if i % 4 != 3 {
                let h = r.recurrent + linear * (4096 * 128 + 3 * 8192) * 4;
                mv!("attn_qkv_gate", fused, 2048, 12288);
                mv!("ssm_beta_alpha", ba, 2048, 64);
                launch!("q4_split", 48, b, 256, fused, ba, qkv, z, beta, alpha);
                r.g.copy(rewind.qkv + linear * (n * 8192 * 4) as u64, qkv, n * 8192 * 4);
                r.g.copy(rewind.beta + linear * (n * 32 * 4) as u64, beta, n * 32 * 4);
                r.g.copy(rewind.alpha + linear * (n * 32 * 4) as u64, alpha, n * 32 * 4);
                launch!("scan_conv", 32, 1, 256, qkv, w("ssm_conv1d.weight"), h, b as u64);
                launch!("l2", 32, b, 128, qkv);
                launch!(
                    "scan_delta",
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
                launch!("q4_gated_packed_rows", 32, b, 128, temp, w("ssm_norm.weight"), z, packed);
                mv!("ssm_out", out, 4096, 2048);
            } else {
                let cache = r.kv + (i / 4 * r.ctx * 2048) as u64;
                mv!("attn_q", qkv, 2048, 8192);
                mv!("attn_k", k, 2048, 512);
                mv!("attn_v", v, 2048, 512);
                launch!(
                    "q4_heads_decode",
                    18,
                    b,
                    256,
                    r.pos,
                    w("attn_q_norm.weight"),
                    w("attn_k_norm.weight"),
                    qkv,
                    k,
                    v,
                    temp,
                    cache
                );
                sparse::attend(
                    &mut r.g,
                    r.sparse.as_ref(),
                    i / 4,
                    b,
                    r.ctx,
                    r.pos,
                    None,
                    norm,
                    temp,
                    cache,
                    partial,
                    qkv,
                    att,
                    Some(rewind.raw + ((i / 4) * n * 128 * 4) as u64),
                );
                quant!(att, 4096);
                mv!("attn_output", out, 4096, 2048);
            }
            launch!("q4_hc_add", 8, b, 256, streams, out, inject);
            hc!("hc_ffn");
            launch!(
                "q4_mvf_t8",
                64,
                b.div_ceil(8),
                128,
                w("ffn_gate_inp.weight"),
                norm,
                route,
                b as u64
            );
            launch!("route", 1, b, 256, route, ids);

            if i < r.cpu_layers {
                // Hand off norm+ids to host while GPU runs shared + hot experts in parallel!
                r.g.capture_dtoh_ptr(host_norm, norm, n * 2064 * 4);
                let ev = r.g.event();
                r.g.record_external(&ev);
                ready.push(ev);
            }

            // packed already holds Q8_0(norm) from hc!("hc_ffn")!
            mv!("ffn_gate_shexp", eg, 2048, 512);
            mv!("ffn_up_shexp", eu, 2048, 512);
            launch!(
                "q4_shared_pack_rows",
                3,
                b,
                256,
                w("ffn_gate_inp_shexp.weight"),
                norm,
                share,
                eg,
                eu,
                packed
            );
            mv!("ffn_down_shexp", out, 512, 2048);

            if i < r.cpu_layers {
                let use_hot = i >= hot_min && r.hot.is_some();
                if use_hot {
                    let hot_tbl = r.hot.as_ref().unwrap().table_for_layer(i);
                    let gu_kernel = match (hot_v4, r.weights.experts[i][0].kind == 23) {
                        (true, true) => "q4_hot_gu23_v4",
                        (true, false) => "q4_hot_gu12_v4",
                        (false, true) => "q4_hot_gu23_grp",
                        (false, false) => "q4_hot_gu12_grp",
                    };
                    let dn_kernel = if hot_v4 {
                        "q4_hot_down13_v4"
                    } else {
                        "q4_hot_down13_grp"
                    };
                    launch!("q4_hot_quant_rows", 8, b, 256, norm, hot_q);
                    r.g.clear(counts, 256);
                    r.g.clear(tiles, 1);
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
                    launch!("q4_make_tiles8", 1, 1, 256, counts, tiles);
                    launch!(
                        gu_kernel,
                        256,
                        max_hot_tiles,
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
                        max_hot_tiles,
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
                segments.push(r.g.end());
                // Next segment starts right after host async-uploads CPU misses.
                r.g.begin();
                if use_hot {
                    launch!(
                        "q4_finish_ffn_hot_rows",
                        8,
                        b,
                        256,
                        streams,
                        cpu_miss_gpu,
                        ex,
                        ids,
                        slot_map_gpu,
                        out,
                        share,
                        inject
                    );
                } else {
                    launch!("shared_add", 8, b, 256, sum, out, share);
                    launch!("q4_hc_add", 8, b, 256, streams, sum, inject);
                }
            } else {
                let ex_gpu = expert;
                if r.fast_experts {
                    let q_gpu = ex_gpu + (n * 8 * 2048 * 4) as u64;
                    let c_gpu = q_gpu + (256 * n * 4).next_multiple_of(256) as u64;
                    let t_gpu = c_gpu + 1024;
                    r.g.clear(c_gpu, 256);
                    r.g.clear(t_gpu, 1);
                    launch!(
                        "enqueue",
                        (8 * n).div_ceil(256) as u32,
                        1,
                        256,
                        ids,
                        q_gpu,
                        c_gpu,
                        b as u64
                    );
                    launch!("q4_make_tiles8", 1, 1, 256, c_gpu, t_gpu);
                    for (j, (key, x, y)) in [("gate", norm, eg), ("up", norm, eu), ("down", eg, ex_gpu)]
                        .into_iter()
                        .enumerate()
                    {
                        if j == 2 {
                            launch!("gated", 16 * b, 1, 256, eg, eu);
                        }
                        let t = r.weights.experts[i][j];
                        launch!(
                            &format!("q4_ex{}_v2_grp", t.kind),
                            (t.shape[1] / 16) as u32,
                            max_hot_tiles,
                            128,
                            w(&format!("ffn_{key}_exps.weight")),
                            x,
                            y,
                            t.shape[0] as u64,
                            b as u64,
                            q_gpu,
                            c_gpu,
                            t_gpu
                        );
                    }
                } else {
                    for (j, (key, x, y)) in [("gate", norm, eg), ("up", norm, eu), ("down", eg, ex_gpu)]
                        .into_iter()
                        .enumerate()
                    {
                        if j == 2 {
                            launch!("gated", 16 * b, 1, 256, eg, eu);
                        }
                        let t = r.weights.experts[i][j];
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
                r.g.clear(sum, n * 2048);
                launch!("add_experts", 8, b, 256, sum, ex_gpu, ids);
                launch!("shared_add", 8, b, 256, sum, out, share);
                launch!("q4_hc_add", 8, b, 256, streams, sum, inject);
            }
        }

        // Finalize last row's streams + run full output_hc + q4_copy_head2/3/4 + argmax inside final segment.
        r.g.copy(r.streams, streams + ((n - 1) * 8192 * 4) as u64, 8192 * 4);
        let wd = &r.device;
        r.g.launch(
            "q4_stream_norm_packed_rows",
            4,
            b,
            256,
            &mut [streams, wd["output_hc_norm.weight"], h_xn, h_packed],
        );
        proj_small(
            &mut r.g,
            wd["output_hc_down.weight"],
            h_packed,
            h_low,
            8192,
            256,
            b,
        );
        r.g.launch("q4_low_packed_rows", 1, b, 256, &mut [h_low, h_packed, 0]);
        proj_small(
            &mut r.g,
            wd["output_hc_up.weight"],
            h_packed,
            h_gate,
            256,
            8192,
            b,
        );
        r.g.launch("q4_hc_mix", 8, b, 256, &mut [h_xn, h_gate, h_norm]);
        let (head_k, head_y) = match b {
            2 => ("q4_copy_head2", 1u32),
            3 => ("q4_copy_head3", 1u32),
            4 => ("q4_copy_head4", 1u32),
            5 => ("q4_copy_head5", 1u32),
            6 => ("q4_copy_head6", 1u32),
            7 => ("q4_copy_head7", 1u32),
            _ => ("q4_copy_head4", b.div_ceil(4)),
        };
        r.g.launch(
            head_k,
            248320 / 8,
            head_y,
            256,
            &mut [
                wd["output.weight"],
                h_norm,
                h_logits,
                HEAD_BLOCKS as u64,
                b as u64,
            ],
        );
        for row in 0..n as u64 {
            r.g.launch(
                "argmax",
                1,
                1,
                1024,
                &mut [h_logits + row * 248320 * 4, h_results + row * 8, 248320],
            );
        }
        r.g.copy(r.logits, h_logits + ((n - 1) * 248320 * 4) as u64, 248320 * 4);
        r.g.capture_dtoh_ptr(host_res, h_results, n * 2 * 4);
        segments.push(r.g.end());

        Some(Self {
            n,
            hot_min,
            streams,
            backup,
            logits: h_logits,
            rewind,
            slot_map_gpu,
            cpu_miss_gpu,
            sum_gpu: sum,
            segments,
            ready,
            host_pos,
            host_emb,
            host_ple,
            host_norm,
            host_miss,
            host_map,
            host_res,
        })
    }

    /// Execute the captured verify graph for `inputs` (length == self.n).
    /// Returns the n greedy predictions and leaves `r.at`/`r.mpos`/`r.tail_pos3`/`r.history`
    /// updated for all n tokens (caller rewinds if any draft rejected).
    pub(super) fn run(&self, r: &mut Runner, inputs: &[u32]) -> Vec<u32> {
        let n = self.n;
        assert_eq!(inputs.len(), n);
        if let Some(hot) = &mut r.hot {
            hot.set_phase(study::RoutePhase::Verify);
            hot.reserve_kv(&r.g, r.at + n);
            hot.publish_ready(&r.g);
        }
        r.flush_stripe_events();
        let timed = std::env::var_os("WARP_Q4_STAGE_TIMES").is_some();
        let begin = timed.then(Instant::now);
        let (mut wait_us, mut cpu_us, mut send_us, mut misses) = (0u128, 0u128, 0u128, 0usize);

        // Fill pinned pos, embeddings, and PLE rows on host before segment 0.
        unsafe {
            let pos = std::slice::from_raw_parts_mut(self.host_pos.cast::<f32>(), 2);
            pos[0] = r.at as f32;
            pos[1] = r.mpos as f32;
            let emb = std::slice::from_raw_parts_mut(self.host_emb.cast::<f32>(), n * 2048);
            for (&id, row) in inputs.iter().zip(emb.chunks_exact_mut(2048)) {
                r.embedding(id, row);
            }
            let ple = std::slice::from_raw_parts_mut(self.host_ple.cast::<f32>(), n * 2048);
            if r.ple_prefetch {
                r.weights
                    .table
                    .gather_prefetch(&mut r.history, inputs, ple)
                    .expect("verify lookup");
            } else {
                r.weights
                    .table
                    .gather(&mut r.history, inputs, ple)
                    .expect("verify lookup");
            }
        }

        for i in 0..r.cpu_layers {
            r.g.replay(self.segments[i]);
            let tw = timed.then(Instant::now);
            r.g.sync_event(&self.ready[i]);
            if let Some(t) = tw {
                wait_us += t.elapsed().as_micros();
            }
            let host_norm = unsafe {
                std::slice::from_raw_parts_mut(self.host_norm.cast::<f32>(), n * 2064)
            };
            let (x, selected) = host_norm.split_at_mut(n * 2048);
            let use_hot = i >= self.hot_min && r.hot.is_some();
            if use_hot {
                let dst_miss = unsafe {
                    std::slice::from_raw_parts_mut(self.host_miss.cast::<f32>(), n * 8 * 2048)
                };
                let pres = r.hot.as_ref().unwrap().present_layer(i);
                let tc = timed.then(Instant::now);
                let (_bytes, miss_slots, slot_map) = r.pool.batch_masked_ranks_into(
                    r.weights.experts[i],
                    x,
                    selected,
                    pres,
                    dst_miss,
                    None,
                );
                if let Some(t) = tc {
                    cpu_us += t.elapsed().as_micros();
                }
                misses += miss_slots;
                r.hot.as_mut().unwrap().observe_verify_layer(i, selected);
                let ts = timed.then(Instant::now);
                let map_bytes = slot_map.len() * 4;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        slot_map.as_ptr().cast::<u8>(),
                        self.host_map,
                        map_bytes,
                    );
                }
                r.g.upload_async_ptr(self.slot_map_gpu, self.host_map, map_bytes);
                if miss_slots > 0 {
                    r.g.upload_async_ptr(
                        self.cpu_miss_gpu,
                        self.host_miss,
                        miss_slots * 2048 * 4,
                    );
                }
                if let Some(t) = ts {
                    send_us += t.elapsed().as_micros();
                }
            } else {
                let tc = timed.then(Instant::now);
                r.pool.batch_exact(r.weights.experts[i], x, selected);
                if let Some(t) = tc {
                    cpu_us += t.elapsed().as_micros();
                }
                if let Some(hot) = r.hot.as_mut() {
                    hot.observe_verify_layer(i, selected);
                }
                let ts = timed.then(Instant::now);
                r.g.upload_async_ptr(self.sum_gpu, self.host_norm, n * 2048 * 4);
                if let Some(t) = ts {
                    send_us += t.elapsed().as_micros();
                }
            }
        }

        let th = timed.then(Instant::now);
        r.g.replay(self.segments[r.cpu_layers]);
        r.g.sync();
        let head_us = th.map_or(0, |t| t.elapsed().as_micros());

        let old = r.tail_pos3;
        for j in 0..3 {
            let idx = n as isize - 3 + j as isize;
            r.tail_pos3[j] = if idx < 0 {
                old[(3 + idx) as usize]
            } else {
                [(r.mpos + idx as usize) as i32; 3]
            };
        }
        r.at += n;
        r.mpos += n;
        r.trim_table(n);

        let top = unsafe { std::slice::from_raw_parts(self.host_res.cast::<f32>(), n * 2) };
        let ids: Vec<u32> = top
            .chunks_exact(2)
            .map(|pair| {
                assert!((0.0..248320.).contains(&pair[0]) && pair[1].is_finite());
                pair[0] as u32
            })
            .collect();

        if let Some(t) = begin {
            eprintln!(
                "vgraph_us at={} n={n} total={} wait={wait_us} cpu={cpu_us} send={send_us} head={head_us} misses={misses}",
                r.at - n,
                t.elapsed().as_micros()
            );
        }
        ids
    }
}
