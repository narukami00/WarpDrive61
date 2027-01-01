use crate::{
    gguf::{Model, Tensor, PLE_ROW},
    gpu::{Gpu, Ptr},
};
use std::path::Path;

pub struct Engine {
    gpu: Gpu,
    pub model: Model,
    pub ctx: u32,
    state: Ptr,
    cache: Vec<Ptr>,
    keys: [Ptr; 4],
    x: Ptr,
    norm: Ptr,
    q: Ptr,
    k: Ptr,
    v: Ptr,
    tmp: Ptr,
    att: Ptr,
    gate: Ptr,
    up: Ptr,
    quant: Ptr,
    ple: Ptr,
    logits: Ptr,
    top: Ptr,
    result: Ptr,
    graphs: [usize; 8],
    pub(crate) attention_chunk: u32,
    buf: Vec<u8>,
}
fn mv(batch: u32, g: &mut Gpu, w: &Tensor, x: Ptr, out: Ptr, n: u32, m: u32) {
    assert_eq!((w.cols, w.rows), (n, m));
    assert!(matches!(
        (w.kind, n),
        (12, 256 | 2048 | 2560 | 4096 | 10240) | (14, 2560 | 10240)
    ));
    if batch == 1 {
        match (w.kind, n) {
            (12, 256) => {
                g.launch("m4_256_fast", m * 4 / 128 / 2, 1, 128, &mut [w.p, x, out, m as u64]);
                return;
            }
            (12, 4096) => {
                g.launch("m4_4096_fast", m * 8 / 128 / 2, 1, 128, &mut [w.p, x, out, m as u64]);
                return;
            }
            (12, 10240) => {
                g.launch("m4_10240_fast", m * 16 / 128 / 2, 1, 128, &mut [w.p, x, out, m as u64]);
                return;
            }
            (14, 10240) => {
                g.launch("m6_10240_fast", m * 32 / 256 / 4, 1, 256, &mut [w.p, x, out, m as u64]);
                return;
            }
            _ => {}
        }
    }
    if batch == 4 {
        let lanes = if w.kind == 12 && n <= 2560 { 8 } else { 16 };
        g.launch(
            &format!("v{}_{}", w.kind - 8, n),
            m * lanes / 256,
            1,
            128,
            &mut [w.p, x, out, m as u64],
        );
        return;
    }
    if batch >= 64 {
        g.launch(
            if w.kind == 12 { "tile4_48" } else { "tile6_48" },
            m / 64,
            batch / 64,
            128,
            &mut [w.p, x, out, m as u64, n as u64],
        );
        return;
    }
    // Two outputs per eight lanes during prefill. Larger decode reductions use 16 lanes.
    let lanes = if batch == 8 {
        4
    } else if w.kind == 12 && n <= 2560 {
        8
    } else {
        16
    };
    // The compact scalar kernels keep the same lanes per dot product.
    // Width 10240 benefits from a larger block. Q6 output reuses x across two rows.
    let threads = if batch == 1 && n == 10240 { 256 } else { 128 };
    let pairs = batch == 1 && ((w.kind == 12 && n != 256) || (w.kind == 14 && n == 2560));
    g.launch(
        &format!("{}{}_{}", if batch == 8 { "b" } else { "m" }, w.kind - 8, n),
        m * lanes / threads / if pairs { 2 } else { 1 },
        1,
        threads,
        &mut [w.p, x, out, m as u64],
    );
}
impl Engine {
    pub fn new(path: &Path, ctx: u32) -> Self {
        let mut gpu = Gpu::new();
        let free = gpu.free();
        assert!((1..=131072).contains(&ctx));
        let model = Model::load(path, &mut gpu);
        // Keep 256-token matmuls at long context, but cap temporary attention
        // storage by slicing only the global-attention stage.
        let attention_chunk = if ctx <= 16384 {
            256
        } else if ctx <= 32768 {
            128
        } else if ctx <= 65536 {
            64
        } else {
            32
        };
        let mb = 256;
        let f = |n: usize| gpu.alloc(n * 4 * mb);
        // 256 spare ring slots keep a batch from overwriting the oldest visible keys.
        let cache = (0..24)
            .map(|i| {
                gpu.alloc(if i % 6 == 5 {
                    ctx as usize * 4 * 512 * 2
                } else {
                    768 * 4 * 256 * 2
                })
            })
            .collect();
        let e = Self {
            ctx,
            model,
            state: gpu.alloc((8 + PLE_ROW) * mb),
            cache,
            keys: std::array::from_fn(|_| gpu.alloc(ctx.next_multiple_of(64) as usize * 1024 * 2)),
            x: f(2560),
            norm: f(2560),
            q: f(4096),
            k: f(1024),
            v: f(1024),
            tmp: gpu.alloc({
                let pitch = ctx.next_multiple_of(1024) as usize;
                // One full score plane + one partial output per 1024 keys.
                let global = 8 * attention_chunk as usize * (pitch + pitch / 2);
                let small = 8 * 8 * ctx.div_ceil(64) as usize * 514;
                let local = mb * 8 * 9 * 258;
                4 * global.max(local).max(small)
            }),
            att: f(4096),
            gate: f(10240),
            up: f(10240),
            quant: f(4096),
            ple: f(10752),
            logits: gpu.alloc(16 * 262144),
            top: f(64),
            result: f(1),
            attention_chunk,
            graphs: [0; 8],
            buf: vec![0; (8 + PLE_ROW) * mb],
            gpu,
        };
        eprintln!(
            "{} MiB allocated, {} MiB free, context {}",
            (free - e.gpu.free()) >> 20,
            e.gpu.free() >> 20,
            ctx
        );
        e
    }
    fn output(&mut self, index: usize) {
        let g = &mut self.gpu;
        let x = self.x + index as u64 * 2560 * 4;
        g.launch(
            "rms_quant",
            1,
            1,
            256,
            &mut [x, self.model.get("output_norm").p, 0, self.quant],
        );
        let blocks = 262144u32 * 16 / 128 / 2;
        g.launch(
            "m6_2560_argmax",
            blocks,
            1,
            128,
            &mut [self.model.get("token_embd").p, self.quant, self.logits, 262144],
        );
        g.launch(
            "best_pairs",
            32,
            1,
            256,
            &mut [self.logits, self.top, blocks as u64],
        );
        g.launch("finish", 1, 1, 32, &mut [self.top, self.result]);
    }
    fn record(&mut self, decode: bool, batch: u32) -> usize {
        let g = &mut self.gpu;
        let m = &self.model;
        let (x, z, d, q, k, v, p, t, a, f, u) = (
            self.x, self.norm, self.quant, self.q, self.k, self.v, self.ple, self.state, self.att,
            self.gate, self.up,
        );
        macro_rules! run{($name:expr,$grid:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$grid,batch,$threads,&mut[$($arg as u64),+])}}
        g.begin();
        if decode {
            g.capture_input(t, batch);
        }
        run!("embed", 10, 256, t, m.get("token_embd").p, x);
        if batch >= 64 {
            g.launch(
                "project64_v2",
                168,
                batch / 64,
                64,
                &mut [m.get("per_layer_model_proj").p, x, p],
            );
        } else {
            run!("project_v2", 1344, 128, m.get("per_layer_model_proj").p, x, p);
        }
        run!("ple_norm", 42, 256, t, m.get("per_layer_proj_norm").p, p);
        for i in 0..42 {
            let w = |s: &str| m.get(&format!("blk.{i}.{s}"));
            let global = i % 6 == 5;
            let dim = if global { 512 } else { 256 };
            // Shared layers read the last independent local or global cache.
            let kv = if i < 24 {
                i
            } else if global {
                23
            } else {
                22
            };
            let cap = if global { self.ctx } else { 768 };
            let tiles = if global {
                cap.div_ceil(64)
            } else if batch >= 8 {
                9
            } else {
                16
            };
            if i == 0 {
                run!("rms_quant", 1, 256, x, w("attn_norm").p, 0, d);
            }
            if batch == 1 && i < 24 {
                let (wq, wk, wv) = (w("attn_q"), w("attn_k"), w("attn_v"));
                if wq.kind == 12 && wk.kind == 12 && wv.kind == 12 {
                    g.launch(
                        "m4_2560_qkv",
                        (dim * 8 + dim * 4) * 4 / 128,
                        1,
                        128,
                        &mut [wq.p, wk.p, wv.p, d, q, k, v, (dim * 8) as u64, (dim * 2) as u64],
                    );
                } else if wq.kind == 12 && wk.kind == 12 && wv.kind == 14 {
                    g.launch(
                        "m4_2560_qkv_q6v",
                        (dim * 8 + dim * 6) * 4 / 128,
                        1,
                        128,
                        &mut [wq.p, wk.p, wv.p, d, q, k, v, (dim * 8) as u64, (dim * 2) as u64],
                    );
                } else {
                    mv(batch, g, wq, d, q, 2560, dim * 8);
                    mv(batch, g, wk, d, k, 2560, dim * 2);
                    mv(batch, g, wv, d, v, 2560, dim * 2);
                }
            } else {
                mv(batch, g, w("attn_q"), d, q, 2560, dim * 8);
                if i < 24 {
                    mv(batch, g, w("attn_k"), d, k, 2560, dim * 2);
                    mv(batch, g, w("attn_v"), d, v, 2560, dim * 2);
                }
            }
            run!(
                "heads",
                if i < 24 { 12 } else { 8 },
                dim / 2,
                t,
                q,
                w("attn_q_norm").p,
                k,
                w("attn_k_norm").p,
                v,
                self.cache[kv],
                m.get("rope_freqs").p,
                cap,
                if global { self.keys[kv / 6] } else { 0 }
            );
            let chunk = if global {
                batch.min(self.attention_chunk)
            } else {
                batch
            };
            let mut att_quantized = false;
            for first in (0..batch).step_by(chunk as usize) {
                let state = t + first as u64 * (8 + PLE_ROW) as u64;
                let offset = (first * 8 * dim * 4) as u64;
                let qoff = first as u64 * 16384;
                let mut args = [state, q + offset, self.cache[kv], self.tmp, cap as u64];
                if !global && batch >= 64 {
                    g.launch(
                        "local_scores",
                        9,
                        chunk / 8,
                        128,
                        &mut [state, q + offset, self.cache[kv], self.tmp],
                    );
                    g.launch("soft_local", 8 * chunk, 1, 192, &mut [self.tmp]);
                    g.launch(
                        "local_values",
                        4,
                        chunk / 8,
                        128,
                        &mut [state, self.tmp, self.cache[kv], a + offset],
                    );
                    continue;
                }
                if global && chunk >= 16 {
                    let pitch = cap.next_multiple_of(1024);
                    let partial = self.tmp + u64::from(chunk * 8 * pitch * 4);
                    g.launch(
                        "scores16",
                        pitch / 128,
                        chunk / 8,
                        128,
                        &mut [state, q + offset, self.keys[kv / 6], self.tmp, pitch as u64],
                    );
                    g.launch(
                        "soft1024",
                        8 * chunk,
                        1,
                        1024,
                        &mut [state, self.tmp, pitch as u64],
                    );
                    g.launch(
                        "values16",
                        pitch / 256,
                        chunk / 8,
                        128,
                        &mut [state, self.tmp, self.cache[kv], partial, pitch as u64],
                    );
                    g.launch(
                        "sumPV",
                        chunk * 8,
                        1,
                        512,
                        &mut [state, partial, a + offset, pitch as u64],
                    );
                    continue;
                }
                att_quantized = true;
                if batch >= 8 {
                    g.launch(
                        if global { "global8" } else { "local8" },
                        tiles,
                        chunk / 4,
                        256,
                        &mut args[..4],
                    );
                    if global {
                        g.launch(
                            "merge_quant",
                            8,
                            chunk,
                            dim,
                            &mut [state, self.tmp, d + qoff, tiles as u64],
                        );
                    } else {
                        g.launch(
                            "combine_quant_fast",
                            8,
                            chunk,
                            dim,
                            &mut [state, self.tmp, d + qoff, tiles as u64, 64],
                        );
                    }
                } else if global {
                    g.launch("decode_global_u2", tiles, 2 * chunk, 128, &mut args);
                    g.launch(
                        "merge_quant",
                        8,
                        chunk,
                        dim,
                        &mut [state, self.tmp, d + qoff, tiles as u64],
                    );
                } else {
                    g.launch("decode_local_t32", tiles, 2 * chunk, 128, &mut args);
                    g.launch(
                        "combine_quant_fast",
                        8,
                        chunk,
                        dim,
                        &mut [state, self.tmp, d + qoff, tiles as u64, 32],
                    );
                }
            }
            if !att_quantized {
                run!("quant", dim * 8 / 256, 256, a, d, dim * 8, 0);
            }
            mv(batch, g, w("attn_output"), d, z, dim * 8, 2560);
            run!(
                "rms_add_rms_quant",
                1,
                256,
                z,
                w("post_attention_norm").p,
                x,
                0,
                w("ffn_norm").p,
                d
            );
            let (wgate, wup) = (w("ffn_gate"), w("ffn_up"));
            if batch == 1 && wgate.kind == 12 && wup.kind == 12 {
                // Write quantized gate*up into `f` (unused 10 MiB scratch) to avoid aliasing `d`.
                g.launch(
                    "m4_2560_gu_quant",
                    10240 / 32,
                    1,
                    128,
                    &mut [wgate.p, wup.p, d, f, 10240],
                );
                mv(batch, g, w("ffn_down"), f, z, 10240, 2560);
            } else if batch >= 64 && wgate.kind == 12 && wup.kind == 12 {
                g.launch(
                    "tile4_gu_quant",
                    10240 / 32,
                    batch / 64,
                    128,
                    &mut [wgate.p, wup.p, d, f, 10240, 2560],
                );
                mv(batch, g, w("ffn_down"), f, z, 10240, 2560);
            } else {
                mv(batch, g, wgate, d, f, 2560, 10240);
                mv(batch, g, wup, d, u, 2560, 10240);
                run!("quant", 40, 256, f, d, 10240, u);
                mv(batch, g, w("ffn_down"), d, z, 10240, 2560);
            }
            run!("rms_quant", 1, 256, z, w("post_ffw_norm").p, x, d);
            let winp = w("inp_gate");
            if batch == 1 && winp.kind == 12 {
                g.launch(
                    "m4_2560_inpgate_quant",
                    8,
                    1,
                    512,
                    &mut [winp.p, d, p + i as u64 * 1024, f],
                );
                mv(1, g, w("proj"), f, z, 256, 2560);
            } else {
                mv(batch, g, winp, d, f, 2560, 256);
                run!("quant", 1, 256, f, d, 256, p + i as u64 * 1024);
                mv(batch, g, w("proj"), d, z, 256, 2560);
            }
            if i + 1 < 42 {
                run!(
                    "rms_add_rms_quant",
                    1,
                    256,
                    z,
                    w("post_norm").p,
                    x,
                    w("layer_output_scale").p,
                    m.get(&format!("blk.{}.attn_norm", i + 1)).p,
                    d
                );
            } else if decode {
                run!(
                    "rms_add_rms_quant",
                    1,
                    256,
                    z,
                    w("post_norm").p,
                    x,
                    w("layer_output_scale").p,
                    m.get("output_norm").p,
                    d
                );
            } else {
                run!(
                    "rms",
                    1,
                    256,
                    z,
                    w("post_norm").p,
                    x,
                    x,
                    w("layer_output_scale").p
                );
            }
        }
        if decode && batch == 4 {
            mv(4, g, m.get("token_embd"), d, self.logits, 2560, 262144);
            run!("best", 32, 256, self.logits, self.top, 262144);
            run!("finish", 1, 32, self.top, self.result);
        } else if decode {
            let blocks = 262144u32 * 16 / 128 / 2;
            g.launch(
                "m6_2560_argmax",
                blocks,
                1,
                128,
                &mut [m.get("token_embd").p, d, self.logits, 262144],
            );
            g.launch(
                "best_pairs",
                32,
                1,
                256,
                &mut [self.logits, self.top, blocks as u64],
            );
            g.launch("finish", 1, 1, 32, &mut [self.top, self.result]);
        }
        if decode {
            self.gpu.capture_result(self.result, batch);
        }
        self.gpu.end()
    }
    pub fn prepare(&mut self) {
        self.graphs[0] = self.record(false, 1);
        self.graphs[1] = self.record(true, 1);
        self.graphs[2] = self.record(false, 8);
        self.graphs[3] = self.record(false, 64);
        self.graphs[5] = self.record(false, 4);
        self.graphs[6] = self.record(false, 256);
        self.graphs[7] = self.record(false, 128);
    }
    pub fn enable_lookup(&mut self) {
        self.graphs[4] = self.record(true, 4);
    }
    // Speculative writes after the accepted prefix are invisible to causal attention.
    pub fn verify(&mut self, input: [u32; 4], pos: u32) -> [u32; 4] {
        for (j, id) in input.iter().enumerate() {
            self.set_input(j, *id, pos + j as u32);
        }
        let mut v = [0; 16];
        self.gpu
            .decode(self.graphs[4], &self.buf[..4 * (8 + PLE_ROW)], &mut v);
        std::array::from_fn(|j| u32::from_le_bytes(v[4 * j..4 * j + 4].try_into().unwrap()))
    }
    fn set_input(&mut self, j: usize, id: u32, pos: u32) {
        assert!(id < 262144 && pos < self.ctx);
        let stride = 8 + PLE_ROW;
        let buf = &mut self.buf[j * stride..(j + 1) * stride];
        buf[..4].copy_from_slice(&id.to_le_bytes());
        buf[4..8].copy_from_slice(&pos.to_le_bytes());
        let offset = id as usize * PLE_ROW;
        buf[8..].copy_from_slice(&self.model.ple[offset..offset + PLE_ROW]);
    }
    pub fn prefill(&mut self, ids: &[u32], pos: &mut u32, serial: bool) -> u32 {
        let mut i = 0;
        let mut slot = 0usize;
        let stride = 8 + PLE_ROW;
        let progress = std::time::Instant::now();
        while !serial && i + 1 < ids.len() {
            let left = ids.len() - i;
            let (n, graph) = if left >= 224 && *pos + 256 <= self.ctx {
                (256, 6)
            } else if left >= 96 && *pos + 128 <= self.ctx {
                (128, 7)
            } else if left >= 26 && *pos + 64 <= self.ctx {
                (64, 3)
            } else if left <= 4 && *pos + 4 <= self.ctx {
                (4, 5)
            } else if *pos + 8 <= self.ctx {
                (8, 2)
            } else {
                break;
            };
            let valid = n.min(left);
            // Masked future positions are overwritten by subsequent tokens. Local rings
            // have one batch of extra slots so padding never evicts a live prefix.
            {
                let dst = self.gpu.prefill_slot_mut(slot, n * stride);
                for j in 0..n {
                    let id = if j < valid { ids[i + j] } else { 2 };
                    let p = *pos + j as u32;
                    assert!(id < 262144 && p < self.ctx);
                    let buf = &mut dst[j * stride..(j + 1) * stride];
                    buf[..4].copy_from_slice(&id.to_le_bytes());
                    buf[4..8].copy_from_slice(&p.to_le_bytes());
                    let offset = id as usize * PLE_ROW;
                    buf[8..].copy_from_slice(&self.model.ple[offset..offset + PLE_ROW]);
                }
            }
            self.gpu.upload_prefill_async(self.state, slot, n * stride);
            self.gpu.replay(self.graphs[graph]);
            slot ^= 1;
            *pos += valid as u32;
            i += valid;
            if i == ids.len() {
                self.output(valid - 1);
                let mut v = [0; 4];
                self.gpu.download(self.result, &mut v);
                return u32::from_le_bytes(v);
            }
            if ids.len() >= 8192 && i.is_multiple_of(4096) {
                self.gpu.sync();
                let elapsed = progress.elapsed().as_secs_f64();
                eprintln!(
                    "prefill {i}/{}  {:.3} s  {:.2} tok/s",
                    ids.len(),
                    elapsed,
                    i as f64 / elapsed
                );
            }
        }
        let mut id = 0;
        while i < ids.len() {
            id = self.step(ids[i], *pos, i + 1 == ids.len());
            *pos += 1;
            i += 1;
        }
        id
    }
    pub fn step(&mut self, id: u32, pos: u32, decode: bool) -> u32 {
        self.set_input(0, id, pos);
        if decode {
            let mut v = [0; 4];
            self.gpu
                .decode(self.graphs[1], &self.buf[..8 + PLE_ROW], &mut v);
            u32::from_le_bytes(v)
        } else {
            self.gpu.upload(self.state, &self.buf[..8 + PLE_ROW]);
            self.gpu.replay(self.graphs[0]);
            self.gpu.sync();
            0
        }
    }
}
