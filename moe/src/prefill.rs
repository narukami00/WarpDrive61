//! Layer-major prompt evaluation. Decode graphs own separate scratch, but both
//! paths write the same recurrent state and absolute-position KV cache.
use super::*;
use std::time::Instant;
const STREAM: usize = 192;
// Per query, 16 FP32 score rows, one maximum per 128 entries and
// one 256-float weighted sum per 1024 entries, per head.
fn query_bytes(pitch: usize) -> usize {
    16 * 4 * (pitch + pitch / 128 + pitch / 4)
}
fn staging(batch: usize, ctx: usize) -> usize {
    if batch >= STREAM {
        210 << 20
    } else {
        (16 * query_bytes(ctx.next_multiple_of(1024))).min(210 << 20)
    }
}
pub(super) fn bytes(batch: usize, ctx: usize) -> usize {
    (320 << 10) + batch * 32000 * 4 + staging(batch, ctx)
}
impl Engine {
    pub fn finish_decode(&mut self) {
        self.hot.finish();
    }
    // Replay both decode graphs from an identical state. The ABBA order
    // balances gradual speed changes. Only KV positions >= pos are modified.
    pub fn compare_decode(&mut self, first: u32, pos: usize, n: usize) {
        assert!(
            (!self.reference.is_empty()
                || self.hot.compare
                || self.compare_prefetch
                || self.compare_pipeline)
                && self.checkpoint != 0
                && pos + n <= self.ctx
        );
        self.gpu.copy(self.checkpoint, self.state, 4 * STATE);
        let mut baseline = None;
        use std::arch::x86_64::{_MM_HINT_T0, _MM_HINT_T1};
        let modes: &[i32] = if self.compare_pipeline {
            &[-1, _MM_HINT_T0, _MM_HINT_T1, _MM_HINT_T1, _MM_HINT_T0, -1]
        } else {
            &[-1, _MM_HINT_T0, _MM_HINT_T0, -1]
        };
        for &hint in modes {
            let old = hint < 0;
            self.gpu.copy(self.state, self.checkpoint, 4 * STATE);
            self.gpu.sync();
            if old && !self.reference.is_empty() {
                std::mem::swap(&mut self.graphs, &mut self.reference);
            }
            self.pool.prefetch = if self.compare_prefetch || self.compare_pipeline {
                hint
            } else {
                _MM_HINT_T0
            };
            self.start_decode(pos, n, old);
            let mut ids = Vec::with_capacity(n);
            let mut id = first;
            let mut cpu = Duration::ZERO;
            let start = Instant::now();
            for j in 0..n {
                id = self.step_timed(id, pos + j, true, Some(&mut cpu));
                ids.push(id);
            }
            self.finish_decode();
            let elapsed = start.elapsed().as_secs_f64();
            if old && !self.reference.is_empty() {
                std::mem::swap(&mut self.graphs, &mut self.reference);
            }
            self.cache_report();
            if let Some(ref expected) = baseline {
                assert_eq!(expected, &ids, "decode changed at {pos}");
            } else {
                baseline = Some(ids);
            }
            eprintln!(
                "paired {pos} {} {n} steps {elapsed:.6}s CPU {:.6}s",
                if old {
                    "previous"
                } else if self.compare_pipeline && hint == _MM_HINT_T0 {
                    "l1"
                } else {
                    "current"
                },
                cpu.as_secs_f64()
            );
        }
        self.pool.prefetch = _MM_HINT_T0;
        self.gpu.copy(self.state, self.checkpoint, 4 * STATE);
        self.gpu.sync();
    }
    pub fn probe(&mut self, mut id: u32, pos: usize, n: usize, profile: bool) {
        assert!(self.checkpoint != 0 && pos + n <= self.ctx);
        self.gpu.copy(self.checkpoint, self.state, 4 * STATE);
        self.gpu.sync();
        self.start_decode(pos, n, false);
        let start = Instant::now();
        let mut cpu = Duration::ZERO;
        for j in 0..n {
            id = self.step_timed(id, pos + j, true, profile.then_some(&mut cpu));
        }
        self.finish_decode();
        let s = start.elapsed().as_secs_f64();
        if profile {
            self.cache_report();
            eprintln!(
                "CPU experts at {pos}: {:.3} ms/token",
                cpu.as_secs_f64() * 1000. / n as f64
            );
        }
        // Probe keys at and beyond pos are overwritten before any later query sees them.
        self.gpu.copy(self.state, self.checkpoint, 4 * STATE);
        self.gpu.sync();
        eprintln!(
            "probe at {pos}: {n} steps in {s:.3}s ({:.2} tok/s)",
            n as f64 / s
        );
    }

    // Timing excludes the checkpoint and bit comparison. Inspect all new KV
    // entries, the complete recurrent state and the last hidden vector.
    fn snapshot(&self, pos: usize, n: usize) -> Vec<f32> {
        let mut data = vec![0.; STATE + 2048 + n * 512 * 10];
        self.gpu.read(self.state, &mut data[..STATE]);
        self.gpu.read(self.x, &mut data[STATE..STATE + 2048]);
        for (layer, dst) in data[STATE + 2048..].chunks_exact_mut(n * 512).enumerate() {
            self.gpu
                .read(self.cache + ((layer * self.ctx + pos) * 2048) as u64, dst);
        }
        data
    }
    pub fn compare_prompt(
        &mut self,
        tokens: &[u32],
        pos: usize,
        predict: bool,
        serial_first: bool,
    ) -> (u32, f64) {
        assert!(self.checkpoint != 0);
        self.gpu.copy(self.checkpoint, self.state, 4 * STATE);
        self.gpu.sync();
        let mut times = [0.; 2];
        let mut first = None;
        let mut id = 0;
        for overlap in [!serial_first, serial_first] {
            self.gpu.copy(self.state, self.checkpoint, 4 * STATE);
            self.gpu.sync();
            let start = Instant::now();
            id = self.prefill_impl(tokens, pos, predict, false, overlap);
            times[overlap as usize] = start.elapsed().as_secs_f64();
            let data = self.snapshot(pos, tokens.len());
            if let Some((expected, ref before)) = first {
                assert_eq!(id, expected);
                assert!(
                    data.iter()
                        .zip(before)
                        .all(|(a, b): (&f32, &f32)| a.to_bits() == b.to_bits()),
                    "state mismatch after chunk at {pos}"
                );
            } else {
                first = Some((id, data));
            }
        }
        eprintln!(
            "pipeline {} {} {:.6} {:.6}",
            pos + tokens.len(),
            tokens.len(),
            times[0],
            times[1]
        );
        (id, times[1])
    }

    pub fn prefill(&mut self, tokens: &[u32], pos: usize, predict: bool, profile: bool) -> u32 {
        self.prefill_impl(tokens, pos, predict, profile, true)
    }

    fn prefill_impl(
        &mut self,
        tokens: &[u32],
        pos: usize,
        predict: bool,
        profile: bool,
        overlap: bool,
    ) -> u32 {
        self.finish_decode();
        self.hot.active = false;
        let b = tokens.len();
        assert!(b > 0 && b <= self.batch && pos + b <= self.ctx);
        if b <= 3 {
            let mut id = 0;
            for (j, &t) in tokens.iter().enumerate() {
                id = self.step(t, pos + j, predict && j + 1 == b);
            }
            return id;
        }
        let g = &mut self.gpu;
        let mut next = self.scratch;
        let mut alloc = |n: usize| {
            let p = next;
            next += (n * 4).next_multiple_of(256) as u64;
            p
        };
        let x = alloc(2048 * b);

        // Attention and expert evaluation are disjoint. Reuse all large buffers.
        let padded = b.next_multiple_of(16);
        let ex_elements = 16384 * b + 4096 * (padded - b);
        let ex = alloc(ex_elements);
        // After attention, ex is idle until the down projection. When it can
        // hold a complete up matrix, use it as the second transfer buffer.
        let spare = ex_elements * 4;
        let transfer = (overlap && b >= STREAM && spare >= 144 << 20)
            .then(|| crate::gpu::UploadStream::new(g.context()));
        let qkv = ex;
        let gate = qkv + (8192 * 4 * b) as u64;
        let k = gate;
        let v = k + (512 * 4 * b) as u64;
        let temp = gate + (4096 * 4 * padded) as u64;
        let eg = alloc(4096 * b);

        let aux = eg;
        let alpha = alloc(32 * b);
        let beta = alloc(32 * b);
        let route = alloc(256 * b);
        let share = alloc(b);
        let ids = alloc(b * 16);
        let queues = alloc(b * 256);
        let counts = alloc(256);
        let max_tiles = 256 + b.div_ceil(4);
        let tiles = alloc(max_tiles + 1);
        let position = alloc(1);
        let capacity = staging(self.batch, self.ctx);
        let stage = alloc(capacity / 4);
        // The projection input and output buffers are idle between the heads
        // and output projections. Lend those bytes to the attention kernel.
        let eu = alloc(4096 * b);
        let out = eu;
        let norm = alloc(2048 * b);
        let packed = alloc(1280 * b);
        let arena = (next - stage) as usize;
        assert!(next - self.scratch <= bytes(self.batch, self.ctx) as u64);
        let mut host = vec![0f32; 2048 * b];
        let mut embedding = [0.; 2052];
        for (row, &t) in host.as_chunks_mut::<2048>().0.iter_mut().zip(tokens) {
            self.model.embed(t, &mut embedding);
            row.copy_from_slice(&embedding[..2048]);
        }
        g.floats(x, &host);
        g.floats(position, &[pos as f32]);
        let mut selected = vec![0.; 16 * b];
        let mut recurrent = 0;
        let mut times = [0.; 5];
        let mut pipelined = false;
        let mut weight_bytes = 0;
        let mut last = Instant::now();
        let mut mark = |g: &Gpu, i: usize| {
            if profile {
                g.sync();
                times[i] += last.elapsed().as_secs_f64();
                last = Instant::now()
            }
        };
        macro_rules! launch { ($name:expr,$grid:expr,$y:expr,$block:expr,$($arg:expr),+)=>{g.launch($name,($grid) as u32,($y) as u32,$block,&mut[$($arg as u64),+])} }
        macro_rules! quant {
            ($src:expr,$n:expr,$rows:expr) => {
                launch!("quant_rows", $rows, $n / 256, 256, $src, packed, $n)
            };
        }
        for i in 0..40 {
            let get = |name: &str| self.model.ts[&format!("blk.{i}.{name}")];
            let weight = |name: &str| get(&format!("{name}.weight"));
            let w = |name: &str| weight(name).p;
            macro_rules! mm {
                ($name:expr,$dst:expr) => {{
                    let t = weight($name);
                    let [n, m, _] = t.shape;
                    launch!(
                        "mm8",
                        m / 64,
                        b.div_ceil(64),
                        128,
                        t.p,
                        packed,
                        $dst,
                        m,
                        n,
                        b
                    );
                }};
            }
            let weights = [
                weight("ffn_gate_exps"),
                weight("ffn_up_exps"),
                weight("ffn_down_exps"),
            ];
            let pipeline = transfer
                .as_ref()
                .filter(|_| weights[0].p == 0 && weights[1].len <= spare);
            if pipeline.is_some() {
                pipelined = true;
                // The previous layer may still be reading stage or ex.
                g.sync();
            }
            launch!("rms", 1, b, 256, x, w("attn_norm"), norm, 0);
            quant!(norm, 2048, b);
            if i % 4 != 3 {
                let h = self.state + recurrent * (4096 * 128 + 3 * 8192) * 4;
                recurrent += 1;
                mm!("attn_qkv", qkv);
                mm!("attn_gate", gate);
                launch!("mvf", 8, b, 128, w("ssm_alpha"), norm, alpha);
                launch!("mvf", 8, b, 128, w("ssm_beta"), norm, beta);
                launch!("scan_conv", 32, 1, 256, qkv, w("ssm_conv1d"), h, b);
                launch!("l2", 32, b, 128, qkv);
                launch!(
                    "scan_delta",
                    512,
                    1,
                    256,
                    h + 3 * 8192 * 4,
                    qkv,
                    get("ssm_a").p,
                    get("ssm_dt.bias").p,
                    alpha,
                    beta,
                    temp,
                    b
                );
                launch!("gated_norm", 32, b, 128, temp, w("ssm_norm"), gate);
                quant!(temp, 4096, b);
                mm!("ssm_out", out);
            } else {
                let kv = self.cache + (i / 4 * self.ctx * 2048) as u64;
                mm!("attn_q", qkv);
                mm!("attn_k", k);
                mm!("attn_v", v);
                launch!(
                    "heads",
                    18,
                    b,
                    256,
                    position,
                    w("attn_q_norm"),
                    w("attn_k_norm"),
                    qkv,
                    k,
                    v,
                    temp,
                    kv
                );
                mark(g, 0);
                let pitch = (pos + b).next_multiple_of(1024);
                // Pack only if we can still fit a complete 16-position tile.
                let per_query = query_bytes(pitch);
                let use_packed = b >= STREAM && arena >= 1024 * pitch + 16 * per_query;
                let room = if use_packed {
                    arena - 1024 * pitch
                } else {
                    arena
                };
                let step = (room / per_query).min(256) / 16 * 16;
                let (kernel, keys) = if use_packed {
                    let dst = stage + room as u64;
                    launch!("pack_keys", 32, pitch / 64, 256, kv, dst, pos + b);
                    ("scores", dst)
                } else {
                    ("direct_scores", kv)
                };
                // After heads, gate holds obsolete K/V projections. The
                // transposed queries fit there and stats can then reuse temp.
                launch!("pack_queries", 32, padded / 8, 256, temp, gate, b);
                for j in (0..b).step_by(step) {
                    let n = step.min(b - j);
                    let groups = n.div_ceil(16) * 2;
                    let partial = stage + (groups * 128 * (pitch + pitch / 128) * 4) as u64;
                    let a = (j * 4096 * 4) as u64;
                    launch!(
                        kernel,
                        pitch / 128,
                        groups,
                        256,
                        pos + j,
                        n,
                        gate + a,
                        keys,
                        stage,
                        pitch
                    );
                    launch!(
                        "stats",
                        groups * 128,
                        1,
                        1024,
                        pos + j,
                        n,
                        stage,
                        pitch,
                        temp
                    );
                    launch!(
                        "values",
                        pitch / 512,
                        groups,
                        256,
                        pos + j,
                        n,
                        stage,
                        kv,
                        partial,
                        pitch,
                        temp
                    );
                    launch!(
                        "combine",
                        n * 16,
                        1,
                        256,
                        pos + j,
                        n,
                        partial,
                        aux + a,
                        pitch,
                        qkv + a * 2
                    );
                }
                mark(g, 1);
                if pipeline.is_some() {
                    // The attention workspace aliases stage.
                    g.sync();
                }
                quant!(aux, 4096, b);
                mm!("attn_output", out);
            }
            launch!("rms", 1, b, 256, x, w("post_attention_norm"), norm, out);
            launch!("mvf", 64, b, 128, w("ffn_gate_inp"), norm, route);
            launch!("route", 1, b, 256, route, ids);
            launch!(
                "shared_gate",
                1,
                b,
                256,
                w("ffn_gate_inp_shexp"),
                norm,
                share
            );
            quant!(norm, 2048, b);
            mm!("ffn_gate_shexp", eg);
            mm!("ffn_up_shexp", eu);
            launch!("gated", 2 * b, 1, 256, eg, eu);
            quant!(eg, 512, b);
            mm!("ffn_down_shexp", out);
            launch!("shared_add", 8, b, 256, x, out, share);
            if let Some(stream) = pipeline {
                assert!(weights[0].len <= capacity && weights[2].len <= capacity);
                stream.copy(stage, weights[0].bytes(&self.model.map));
                // qkv / gate share ex. Finish their last use before copying up.
                g.sync();
            }
            mark(g, 0);
            if weights[0].p == 0 && b < STREAM {
                g.read(norm, &mut host);
                g.read(ids, &mut selected);
                weight_bytes += self.pool.batch(weights, &mut host, &selected, overlap);
                g.floats(out, &host);
                launch!("residual", 8 * b, 1, 256, x, out);
                mark(g, 4);
            } else {
                g.clear(counts, 256);
                g.clear(tiles, 1);
                launch!("enqueue", b.div_ceil(32), 1, 256, ids, queues, counts, b);
                launch!("make_tiles", 1, 1, 256, counts, tiles);
                quant!(norm, 2048, b);
                for (j, t) in weights.into_iter().enumerate() {
                    if j == 2 {
                        launch!("gated", 16 * b, 1, 256, eg, eu);
                        quant!(eg, 512, b * 8);
                    }
                    let [n, m, _] = t.shape;
                    let p = if pipeline.is_some() {
                        [stage, ex, stage][j]
                    } else if t.p == 0 {
                        mark(g, 3);
                        assert!(t.len <= capacity);
                        g.upload(stage, t.bytes(&self.model.map));
                        mark(g, 2);
                        stage
                    } else {
                        t.p
                    };
                    let dst = [eg, eu, ex][j];
                    launch!(
                        &format!("mm{}", t.kind),
                        m / 64,
                        max_tiles,
                        128,
                        p,
                        packed,
                        dst,
                        m,
                        n,
                        b,
                        queues,
                        counts,
                        tiles
                    );
                    if let Some(stream) = pipeline {
                        if j < 2 {
                            // UploadStream::copy waits for the upload only. The
                            // kernel runs concurrently on the compute stream.
                            stream.copy([ex, stage][j], weights[j + 1].bytes(&self.model.map));
                            g.sync();
                        }
                    }
                }
                launch!("add_experts", 8, b, 256, x, ex, ids);
                mark(g, 3);
            }
        }
        g.copy(self.x, x + ((b - 1) * 8192) as u64, 8192);
        g.sync();
        if weight_bytes > 0 && self.compare_pipeline {
            eprintln!(
                "cpu_weights {} {} {weight_bytes}",
                pos + b,
                if overlap { "optimized" } else { "original" }
            );
        }
        if profile {
            // When pipelined the first upload shares the dense interval and
            // subsequent uploads share the GPU expert interval.
            let labels = if pipelined {
                "dense+gate upload, attention, serial transfer, GPU experts+uploads, CPU experts"
            } else {
                "dense+recurrent, attention, transfer, GPU experts, CPU experts"
            };
            eprintln!("seconds [{labels}] {times:.3?}");
        }
        if !predict {
            return 0;
        }
        let mut result = [0.; 2064];
        g.run(self.head, &embedding, &mut result);
        assert!(result[1].is_finite() && result[1] > -1e20, "invalid logits");
        result[0] as u32
    }
}
