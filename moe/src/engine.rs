use crate::{
    expert::Pool,
    gguf::{Model, Tensor},
    gpu::{Gpu, Ptr},
};
use std::{
    path::Path,
    time::{Duration, Instant},
};
#[path = "hot.rs"]
mod hot;
#[path = "prefill.rs"]
mod prefill;
#[derive(Clone, Copy, PartialEq)]
pub enum DecodeMode {
    None,
    Attention,
    Experts,
    Prefetch,
    Pipeline,
    Cache,
}
type DecodeGraphs = Vec<(usize, Option<[Tensor; 3]>)>;
pub struct Engine {
    hot: hot::Hot,
    cache: Ptr,
    x: Ptr,
    scratch: Ptr,
    pub batch: usize,
    checkpoint: Ptr,
    pub model: Model,
    pub ctx: usize,
    gpu: Gpu,
    pool: Pool,
    graphs: DecodeGraphs,
    shared: Vec<usize>,
    reference: DecodeGraphs,
    compare_prefetch: bool,
    compare_pipeline: bool,
    state: Ptr,
    head: usize,
}
const STATE: usize = 30 * (4096 * 128 + 3 * 8192);
fn proj(g: &mut Gpu, w: Ptr, q: Ptr, y: Ptr, n: u32, m: u32) {
    g.launch(
        "mv8",
        m.div_ceil(16),
        1,
        128,
        &mut [w, q, y, n as u64, m as u64],
    )
}
impl Engine {
    pub fn new(
        path: &Path,
        ctx: usize,
        requested: Option<usize>,
        threads: usize,
        batch: usize,
        probe: bool,
        mode: DecodeMode,
    ) -> Self {
        assert!((1..=131072).contains(&ctx) && requested.is_none_or(|n| n <= 12));
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c"));
        let mut m = Model::load(path);
        let mut g = Gpu::new();
        let free = g.free();
        let tiles = ctx.div_ceil(64);
        let estimate = |layers| {
            m.device_bytes(40 - layers)
                + 4 * STATE
                + ctx * 20480
                + tiles * 16 * 258 * 4
                + (32 << 20)
                + prefill::bytes(batch, ctx)
                + if probe { 4 * STATE } else { 0 }
        };
        let ngpu = requested.unwrap_or_else(|| {
            (0usize..=10)
                .rev()
                .find(|&n| estimate(n) + (150 << 20) < free)
                .unwrap_or(0)
        });
        let need = estimate(ngpu);
        let cpu = 40 - ngpu;
        eprintln!("{} CPU expert layers, {ngpu} GPU expert layers, {} MiB estimated device use, {} MiB free",cpu,need>>20,free>>20);
        assert!(
            need + (128 << 20) < free,
            "Short on VRAM. Lower --gpu-layers or --ctx."
        );
        m.prepare(&mut g, cpu);
        m.remap();
        let pool = Pool::new(m.map.clone(), threads);
        let arena = g.alloc(4 << 20);
        let mut next = arena;
        let mut alloc = |n: usize| {
            let p = next;
            next += (n * 4).next_multiple_of(256) as u64;
            p
        };
        let input = alloc(2052);
        let pos = alloc(1);
        let x = alloc(2048);
        let norm = alloc(2064);
        let ids = norm + 8192;
        let packed = alloc(2048);
        let out = alloc(2048);
        let qkv = alloc(8192);
        let gate = alloc(4096);
        let temp = alloc(4096);
        let aux = alloc(4096);
        let k = alloc(512);
        let v = alloc(512);
        let alpha = alloc(32);
        let beta = alloc(32);
        let partial = g.alloc(tiles * 16 * 258 * 4);
        let route = alloc(256);
        let share = alloc(4);
        let eg = alloc(4096);
        let eu = alloc(4096);
        let ex = alloc(16384);
        let logits = alloc(248320);
        let result = alloc(2);
        let cache = g.alloc(ctx * 20480);
        let state = g.alloc(STATE * 4);
        let scratch = g.alloc(prefill::bytes(batch, ctx));
        let checkpoint = if probe { g.alloc(STATE * 4) } else { 0 };
        let use_hot = matches!(mode, DecodeMode::Cache | DecodeMode::Experts);
        let mut hot = hot::Hot::new(
            alloc(cpu * 256 * size_of::<Ptr>() / 4),
            cpu,
            use_hot,
            mode == DecodeMode::Experts,
        );
        let hot_result = alloc(8192);
        assert!(next - arena <= 4 << 20);
        let mut shared = Vec::with_capacity(cpu);
        let mut reference = vec![];
        let mut graphs = vec![];
        macro_rules! run { ($name:expr,$grid:expr,$block:expr,$($arg:expr),+)=>{g.launch($name,($grid) as u32,1,$block,&mut[$($arg as u64),+])} }
        macro_rules! quant {
            ($a:expr,$n:expr) => {
                run!("qact", $n / 256, 256, $a, packed, $n)
            };
        }
        for baseline in [true, false]
            .into_iter()
            .skip(usize::from(mode != DecodeMode::Attention))
        {
            g.begin();
            g.capture_input(input);
            run!("embed", 8, 256, input, x, pos);
            let mut recurrent = 0u64;
            for i in 0..40 {
                let get = |key: &str| m.ts[&format!("blk.{i}.{key}")];
                let weight = |key: &str| get(&format!("{key}.weight"));
                let wt = |key: &str, n: usize, r: usize, kind: usize| {
                    let t = weight(key);
                    assert_eq!((t.shape, t.kind), ([n, r, 1], kind), "{i} {key}");
                    assert_ne!(t.p, 0);
                    t.p
                };
                let small = |key: &str, n: usize| wt(key, n, 1, 0);
                macro_rules! mv {
                    ($key:expr,$dst:expr,$n:expr,$rows:expr) => {
                        proj(&mut g, wt($key, $n, $rows, 8), packed, $dst, $n, $rows)
                    };
                }
                run!("rms", 1, 256, x, small("attn_norm", 2048), norm, 0);
                quant!(norm, 2048);
                if i % 4 != 3 {
                    let h = state + recurrent * (4096 * 128 + 3 * 8192) * 4;
                    recurrent += 1;
                    mv!("attn_qkv", qkv, 2048, 8192);
                    mv!("attn_gate", gate, 2048, 4096);
                    run!("mvf", 8, 128, wt("ssm_alpha", 2048, 32, 0), norm, alpha);
                    run!("mvf", 8, 128, wt("ssm_beta", 2048, 32, 0), norm, beta);
                    run!("conv", 32, 256, qkv, wt("ssm_conv1d", 4, 8192, 0), h);
                    run!("l2", 32, 128, qkv);
                    let a = m.get(&format!("blk.{i}.ssm_a"), [32, 1, 1], 0).p;
                    let dt = m.get(&format!("blk.{i}.ssm_dt.bias"), [32, 1, 1], 0).p;
                    run!(
                        "delta",
                        512,
                        256,
                        h + 3 * 8192 * 4,
                        qkv,
                        a,
                        dt,
                        alpha,
                        beta,
                        temp
                    );
                    run!("gated_norm", 32, 128, temp, small("ssm_norm", 128), gate);
                    quant!(temp, 4096);
                    mv!("ssm_out", out, 4096, 2048);
                } else {
                    let kv = cache + (i / 4 * ctx * 2048) as u64;
                    mv!("attn_q", qkv, 2048, 8192);
                    mv!("attn_k", k, 2048, 512);
                    mv!("attn_v", v, 2048, 512);
                    run!(
                        "heads",
                        18,
                        256,
                        pos,
                        small("attn_q_norm", 256),
                        small("attn_k_norm", 256),
                        qkv,
                        k,
                        v,
                        temp,
                        kv
                    );
                    let (kernel, groups, threads) = match (ctx > 8192, baseline) {
                        (false, _) => ("attention", 16, 128),
                        (true, true) => ("grouped256", 2, 256),
                        (true, false) => ("grouped", 2, 64),
                    };
                    g.launch(
                        kernel,
                        tiles as u32,
                        groups,
                        threads,
                        &mut [pos, temp, kv, partial],
                    );
                    if ctx > 8192 && !baseline {
                        run!("merge_long", 64, 64, pos, partial, qkv, aux, tiles);
                    } else {
                        run!("merge", 16, 256, pos, partial, qkv, aux, tiles);
                    }
                    quant!(aux, 4096);
                    mv!("attn_output", out, 4096, 2048);
                }
                run!(
                    "rms",
                    1,
                    256,
                    x,
                    small("post_attention_norm", 2048),
                    norm,
                    out
                );
                run!(
                    "mvf",
                    64,
                    128,
                    wt("ffn_gate_inp", 2048, 256, 0),
                    norm,
                    route
                );
                run!("route", 1, 256, route, ids);
                macro_rules! shared_expert {
                    () => {{
                        // The shared gate has one row, not four.
                        run!(
                            "shared_gate",
                            1,
                            256,
                            small("ffn_gate_inp_shexp", 2048),
                            norm,
                            share
                        );
                        quant!(norm, 2048);
                        mv!("ffn_gate_shexp", eg, 2048, 512);
                        mv!("ffn_up_shexp", eu, 2048, 512);
                        run!("gated", 2, 256, eg, eu);
                        quant!(eg, 512);
                        mv!("ffn_down_shexp", out, 512, 2048);
                        run!("shared_add", 8, 256, x, out, share);
                    }};
                }
                let experts = [
                    weight("ffn_gate_exps"),
                    weight("ffn_up_exps"),
                    weight("ffn_down_exps"),
                ];
                for (j, t) in experts.iter().enumerate() {
                    assert_eq!(
                        t.shape,
                        if j == 2 {
                            [512, 2048, 256]
                        } else {
                            [2048, 512, 256]
                        }
                    );
                    assert!((12..=14).contains(&t.kind));
                }
                if i < cpu {
                    // Return the routed IDs and normalized input as soon as they
                    // exist. The shared projection is independent of CPU work.
                    g.capture_result(norm, 8256);
                    graphs.push((g.end(), Some(experts)));
                    if !baseline {
                        g.begin();
                        shared_expert!();
                        shared.push(g.end());
                    }
                    if use_hot {
                        g.begin();
                        run!("hot_quant", 8, 256, norm, packed);
                        g.launch(
                            "hot_rows",
                            256,
                            8,
                            128,
                            &mut [hot.table + (i * 256 * 8) as u64, ids, packed, hot_result],
                        );
                        g.capture_hot(hot_result);
                        shared_expert!();
                        hot.side.push(g.end());
                    }
                    g.begin();
                    g.capture_input(input);
                    run!("residual", 8, 256, x, input);
                } else {
                    shared_expert!();
                    let mut expert = |t: Tensor, src, dst| {
                        assert_ne!(t.p, 0);
                        g.launch(
                            &format!("ex{}", t.kind),
                            (t.shape[1] / 4) as u32,
                            8,
                            128,
                            &mut [t.p, src, ids, dst, t.shape[0] as u64],
                        );
                    };
                    expert(experts[0], norm, eg);
                    expert(experts[1], norm, eu);
                    run!("gated", 16, 256, eg, eu);
                    let t = experts[2];
                    g.launch(
                        &format!("ex{}", t.kind),
                        512,
                        8,
                        128,
                        &mut [t.p, eg, ids, ex, 512],
                    );
                    run!("add_experts", 8, 256, x, ex, ids);
                }
            }
            // The vocabulary projection reads 540 MB. Skip it on interior prompt tokens.
            graphs.push((g.end(), None));
            if baseline {
                std::mem::swap(&mut graphs, &mut reference);
            }
        }
        g.begin();
        run!(
            "rms",
            1,
            256,
            x,
            m.get("output_norm.weight", [2048, 1, 1], 0).p,
            norm,
            0
        );
        quant!(norm, 2048);
        proj(
            &mut g,
            m.get("output.weight", [2048, 248320, 1], 8).p,
            packed,
            logits,
            2048,
            248320,
        );
        run!("argmax", 1, 1024, logits, result, 248320);
        g.capture_result(result, 8);
        let head = g.end();
        eprintln!(
            "{} MiB allocated on device, {} MiB free",
            (free - g.free()) >> 20,
            g.free() >> 20
        );
        let engine = Self {
            model: m,
            hot,
            cache,
            x,
            scratch,
            batch,
            checkpoint,
            ctx,
            gpu: g,
            pool,
            graphs,
            shared,
            reference,
            compare_prefetch: mode == DecodeMode::Prefetch,
            compare_pipeline: mode == DecodeMode::Pipeline,
            head,
            state,
        };
        engine.reset();
        engine
    }
    pub fn reset(&self) {
        self.gpu.clear(self.state, STATE);
        self.gpu.sync();
    }
    // Attention cache rows after a rewind are hidden by the causal mask.
    // Only recurrent and convolution state need a copy.
    pub(crate) fn recurrent_snapshot(&self) -> Vec<f32> {
        let mut state = vec![0.; STATE];
        self.gpu.read(self.state, &mut state);
        state
    }
    pub(crate) fn restore_recurrent(&self, state: &[f32]) {
        assert_eq!(state.len(), STATE);
        self.gpu.floats(self.state, state);
        self.gpu.sync();
    }
    pub fn threads(&mut self, n: usize) {
        self.pool = Pool::new(self.model.map.clone(), n);
    }
    pub fn step(&mut self, id: u32, pos: usize, predict: bool) -> u32 {
        self.step_timed(id, pos, predict, None)
    }
    pub fn step_timed(
        &mut self,
        id: u32,
        pos: usize,
        predict: bool,
        mut cpu: Option<&mut Duration>,
    ) -> u32 {
        assert!(pos < self.ctx && id < 248320);
        let mut input = [0.; 2052];
        let mut out = [0.; 2064];
        self.model.embed(id, &mut input);
        input[2048] = pos as f32;
        let caching = self.hot.active;
        if caching {
            self.prepare_hot();
        }
        for (i, &(graph, weights)) in self.graphs.iter().enumerate() {
            self.gpu.run(graph, &input, &mut out);
            if let Some(w) = weights {
                let start = cpu.as_ref().map(|_| Instant::now());
                let mask = if caching {
                    self.hot.observe(i, &out)
                } else {
                    0
                };
                // Ordered on the compute stream before the next residual.
                // Layers with no hits need no gate/up download or host wait.
                if mask != 0 {
                    self.gpu.replay(self.hot.side[i]);
                    self.pool.hybrid(w, &out, &mut input, mask, &self.gpu);
                } else {
                    self.gpu.replay(self.shared[i]);
                    self.pool.eval(w, &out, &mut input);
                }
                if let (Some(t), Some(total)) = (start, cpu.as_deref_mut()) {
                    *total += t.elapsed();
                }
            }
        }
        if caching {
            self.hot.steps += 1;
        }
        if !predict {
            return 0;
        }
        self.gpu.run(self.head, &input, &mut out);
        assert!(out[1].is_finite() && out[1] > -1e20, "invalid logits");
        out[0] as u32
    }
}
