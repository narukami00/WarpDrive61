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
    graphs: [usize; 3],
    buf: Vec<u8>,
}
fn mv(batch: u32, g: &mut Gpu, w: &Tensor, x: Ptr, out: Ptr, n: u32, m: u32) {
    assert_eq!((w.cols, w.rows), (n, m));
    assert!(matches!(
        (w.kind, n),
        (12, 256 | 2048 | 2560 | 4096 | 10240) | (14, 2560 | 10240)
    ));
    // Two outputs per eight lanes during prefill. Larger decode reductions use 16 lanes.
    let lanes = if batch == 8 {
        4
    } else if w.kind == 12 && n <= 2560 {
        8
    } else {
        16
    };
    g.launch(
        &format!("{}{}_{}", if batch == 8 { "b" } else { "m" }, w.kind - 8, n),
        m * lanes / 128,
        1,
        128,
        &mut [w.p, x, out, m as u64],
    );
}
impl Engine {
    pub fn new(path: &Path, ctx: u32) -> Self {
        let mut gpu = Gpu::new();
        let free = gpu.free();
        assert!((1..=131072).contains(&ctx));
        let model = Model::load(path, &mut gpu);
        let f = |n| gpu.alloc(n * 4 * 8);
        // Eight spare ring slots keep a batch from overwriting the oldest visible keys.
        let cache = (0..24)
            .map(|i| {
                gpu.alloc(if i % 6 == 5 {
                    ctx as usize * 4 * 512 * 2
                } else {
                    520 * 4 * 256 * 2
                })
            })
            .collect();
        let e = Self {
            ctx,
            model,
            state: gpu.alloc((8 + PLE_ROW) * 8),
            cache,
            x: f(2560),
            norm: f(2560),
            q: f(4096),
            k: f(1024),
            v: f(1024),
            tmp: f(ctx.div_ceil(64).max(8) as usize * 8 * 514),
            att: f(4096),
            gate: f(10240),
            up: f(10240),
            quant: f(4096),
            ple: f(10752),
            logits: f(262144),
            top: f(64),
            result: f(1),
            graphs: [0; 3],
            buf: vec![0; (8 + PLE_ROW) * 8],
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
    fn record(&mut self, decode: bool, batch: u32) -> usize {
        let g = &mut self.gpu;
        let m = &self.model;
        let (x, z, d, q, k, v, p, t, a, f, u) = (
            self.x, self.norm, self.quant, self.q, self.k, self.v, self.ple, self.state, self.att,
            self.gate, self.up,
        );
        macro_rules! run{($name:expr,$grid:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$grid,batch,$threads,&mut[$($arg as u64),+])}}
        g.begin();
        run!("embed", 10, 256, t, m.get("token_embd").p, x);
        run!("project", 1344, 256, m.get("per_layer_model_proj").p, x, p);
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
            let cap = if global { self.ctx } else { 520 };
            let tiles = if global { cap.div_ceil(64) } else { 8 };
            run!("rms", 1, 256, x, w("attn_norm").p, z, 0, 0);
            run!("quant", 10, 256, z, d, 2560, 0);
            mv(batch, g, w("attn_q"), d, q, 2560, dim * 8);
            if i < 24 {
                mv(batch, g, w("attn_k"), d, k, 2560, dim * 2);
                mv(batch, g, w("attn_v"), d, v, 2560, dim * 2);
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
                cap
            );
            g.launch(
                if global { "global_attn" } else { "local_attn" },
                tiles,
                8 * batch,
                128,
                &mut [t, q, self.cache[kv], self.tmp, cap as u64],
            );
            run!("combine", 8, dim, t, self.tmp, a, tiles);
            run!("quant", dim * 8 / 256, 256, a, d, dim * 8, 0);
            mv(batch, g, w("attn_output"), d, z, dim * 8, 2560);
            run!("rms", 1, 256, z, w("post_attention_norm").p, x, x, 0);
            run!("rms", 1, 256, x, w("ffn_norm").p, z, 0, 0);
            run!("quant", 10, 256, z, d, 2560, 0);
            mv(batch, g, w("ffn_gate"), d, f, 2560, 10240);
            mv(batch, g, w("ffn_up"), d, u, 2560, 10240);
            run!("quant", 40, 256, f, d, 10240, u);
            mv(batch, g, w("ffn_down"), d, z, 10240, 2560);
            run!("rms", 1, 256, z, w("post_ffw_norm").p, x, x, 0);
            run!("quant", 10, 256, x, d, 2560, 0);
            mv(batch, g, w("inp_gate"), d, f, 2560, 256);
            run!("quant", 1, 256, f, d, 256, p + i as u64 * 1024);
            mv(batch, g, w("proj"), d, z, 256, 2560);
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
        if decode {
            run!("rms", 1, 256, x, m.get("output_norm").p, z, 0, 0);
            run!("quant", 10, 256, z, d, 2560, 0);
            mv(batch, g, m.get("token_embd"), d, self.logits, 2560, 262144);
            run!("best", 32, 256, self.logits, self.top, 262144);
            run!("finish", 1, 32, self.top, self.result);
        }
        g.end()
    }
    pub fn prepare(&mut self) {
        self.graphs[0] = self.record(false, 1);
        self.graphs[1] = self.record(true, 1);
        self.graphs[2] = self.record(false, 8);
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
        while !serial && i + 8 < ids.len() {
            for j in 0..8 {
                self.set_input(j, ids[i + j], *pos + j as u32);
            }
            self.gpu.upload(self.state, &self.buf);
            self.gpu.replay(self.graphs[2]);
            self.gpu.sync();
            *pos += 8;
            i += 8;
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
        self.gpu.upload(self.state, &self.buf[..8 + PLE_ROW]);
        self.gpu.replay(self.graphs[decode as usize]);
        if !decode {
            self.gpu.sync();
            return 0;
        }
        let mut v = [0; 4];
        self.gpu.download(self.result, &mut v);
        u32::from_le_bytes(v)
    }
}
