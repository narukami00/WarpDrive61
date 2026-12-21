//! Layer-major prefill. Keep the single-token graph and its state layout
//! intact so a chunk can be followed by either another chunk or decode.
use super::*;

pub(super) const MAX_BATCH: usize = 256;
pub(super) struct Workspace {
    base: u64,
    pub(super) capacity: usize,
    bytes: usize,
}
impl Workspace {
    pub(super) fn new(g: &Gpu, requested: usize) -> Self {
        // One MiB per row covers the 32-tile attention scratch plus all
        // activations. Reserve another MiB for history and alignment.
        let available = (g.free() >> 20).saturating_sub(97);
        let capacity = requested.min(available);
        let bytes = if capacity > 1 {
            (capacity + 1) << 20
        } else {
            0
        };
        if capacity < requested {
            eprintln!(
                "Prefill limited to {} positions by available VRAM",
                capacity.max(1)
            );
        }
        Self {
            base: if bytes > 0 { g.alloc(bytes) } else { 0 },
            capacity: capacity.max(1),
            bytes,
        }
    }
}

impl Runner {
    pub(super) fn prompt(&mut self, ids: &[u32], rows: &[f32], batch: usize) -> (u32, usize) {
        assert_eq!(rows.len(), ids.len() * 2048);
        let batch = batch.min(self.workspace.capacity);
        let mut bytes = 0;
        if batch == 1 {
            let mut result = None;
            for (i, (&id, ple)) in ids.iter().zip(rows.chunks_exact(2048)).enumerate() {
                result = self.step(id, ple, i + 1 == ids.len());
            }
            let bytes = self.weights.experts[..self.plan.shared.len()]
                .iter()
                .flatten()
                .map(|w| w.len / 256 * 8)
                .sum::<usize>();
            return (result.unwrap(), bytes * ids.len());
        }
        for (tokens, ple) in ids.chunks(batch).zip(rows.chunks(batch * 2048)) {
            bytes += self.prefill(tokens, ple);
        }
        (self.predict(), bytes)
    }

    fn prefill(&mut self, tokens: &[u32], ple: &[f32]) -> usize {
        let n = tokens.len();
        assert!(n > 0 && n <= self.workspace.capacity && self.at + n <= WINDOW);
        let b = n as u32;
        let mut next = self.workspace.base;
        let mut alloc = |width: usize| {
            let p = next;
            next += (width * n * 4).next_multiple_of(256) as u64;
            p
        };
        let streams = alloc(8192);
        let xn = alloc(8192);
        let gate = alloc(8192);
        let low = alloc(260);
        let act = alloc(256);
        let inject = alloc(4);
        let norm = alloc(2064);
        let ids = norm + (n * 2048 * 4) as u64;
        let packed = alloc(2560);
        let fused = alloc(12288);
        let qkv = alloc(8192);
        let z = alloc(4096);
        let ba = alloc(64);
        let beta = alloc(32);
        let alpha = alloc(32);
        let temp = alloc(4096);
        let att = alloc(4096);
        let k = alloc(512);
        let v = alloc(512);
        let out = alloc(2048);
        let route = alloc(256);
        let share = alloc(1);
        let eg = alloc(4096);
        let eu = alloc(4096);
        let sum = alloc(2048);
        let partial = alloc(32 * 16 * 258);
        let ple_input = alloc(2048);
        let padded = alloc(8192);
        // Reserve nine additional rows at the end of the padded allocation.
        let history_bytes = 9 * 8192 * 4;
        assert!(next + history_bytes as u64 <= self.workspace.base + self.workspace.bytes as u64);
        let mut host = vec![0.; n * 2064];
        for (&id, row) in tokens.iter().zip(host.chunks_exact_mut(2048)) {
            self.embedding(id, row);
        }
        let g = &mut self.g;
        let weights = &self.device;
        let mut traffic = 0;
        g.floats(self.pos, &[self.at as f32]);
        g.floats(sum, &host[..2048 * n]);
        g.floats(ple_input, ple);
        macro_rules! launch {
            ($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$blocks,$rows,$threads,&mut[$($arg),+])}
        }
        macro_rules! quant {
            ($x:expr,$cols:expr) => {
                launch!("quant_rows", b, $cols / 256, 256, $x, packed, $cols)
            };
        }
        launch!("q4_expand_rows", 32, b, 256, sum, streams);
        let mut linear = 0;
        for i in 0..40 {
            let w = |key: &str| weights[&format!("blk.{i}.{key}")];
            let proj = |g: &mut Gpu, key: &str, dst: u64, cols: u64, rows: u64| {
                assert_eq!(rows % 4, 0);
                g.launch(
                    "q4_mm8",
                    rows.div_ceil(64) as u32,
                    b.div_ceil(8),
                    128,
                    &mut [
                        w(&format!("{key}.weight")),
                        packed,
                        dst,
                        cols,
                        rows,
                        b as u64,
                    ],
                );
            };
            macro_rules! mv {
                ($s:expr,$dst:expr,$cols:expr,$rows:expr) => {
                    proj(g, $s, $dst, $cols, $rows)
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
                launch!("q4_bf16", 2048, b, 128, w("ple_key.weight"), ple_input, key);
                launch!(
                    "q4_bf16",
                    512,
                    b,
                    128,
                    w("ple_value.weight"),
                    ple_input,
                    value
                );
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
                linear += 1;
                mv!("attn_qkv_gate", fused, 2048, 12288);
                mv!("ssm_beta_alpha", ba, 2048, 64);
                launch!("q4_split", 48, b, 256, fused, ba, qkv, z, beta, alpha);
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
                launch!("q4_gated_norm", 32, b, 128, temp, w("ssm_norm.weight"), z);
                quant!(temp, 4096);
                mv!("ssm_out", out, 4096, 2048);
            } else {
                let cache = self.kv + (i / 4 * WINDOW * 2048) as u64;
                mv!("attn_q", qkv, 2048, 8192);
                mv!("attn_k", k, 2048, 512);
                mv!("attn_v", v, 2048, 512);
                launch!(
                    "heads",
                    18,
                    b,
                    256,
                    self.pos,
                    w("attn_q_norm.weight"),
                    w("attn_k_norm.weight"),
                    qkv,
                    k,
                    v,
                    temp,
                    cache
                );
                let tiles = (self.at + n).div_ceil(64);
                launch!(
                    "attention",
                    tiles as u32,
                    b * 16,
                    128,
                    self.pos,
                    temp,
                    cache,
                    partial
                );
                launch!(
                    "merge",
                    16 * b,
                    1,
                    256,
                    self.pos,
                    partial,
                    qkv,
                    att,
                    tiles as u64
                );
                quant!(att, 4096);
                mv!("attn_output", out, 4096, 2048);
            }
            launch!("q4_hc_add", 8, b, 256, streams, out, inject);
            hc!("hc_ffn");
            launch!("mvf", 64, b, 128, w("ffn_gate_inp.weight"), norm, route);
            launch!("route", 1, b, 256, route, ids);
            if i < self.plan.shared.len() {
                g.read(norm, &mut host);
            }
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
            if i < self.plan.shared.len() {
                let (x, selected) = host.split_at_mut(n * 2048);
                traffic += self.pool.batch_exact(self.weights.experts[i], x, selected);
                g.floats(sum, x);
            } else {
                // Attention scratch is no longer live. Keep the same FP32
                // expert products and rank order as single-token generation.
                let ex = partial;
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
                g.clear(sum, n * 2048);
                launch!("add_experts", 8, b, 256, sum, ex, ids);
            }
            launch!("shared_add", 8, b, 256, sum, out, share);
            launch!("q4_hc_add", 8, b, 256, streams, sum, inject);
        }
        g.copy(
            self.streams,
            streams + ((n - 1) * 8192 * 4) as u64,
            8192 * 4,
        );
        self.at += n;
        traffic
    }
}

impl Runner {
    // Only for explicit A/B sweeps. Compare live state, not unused cache
    // capacity. Treat packed FP16 cache data as bits, including NaN patterns.
    pub(super) fn verify_prompt(&self, reference: &mut Vec<u32>) {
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
            check("kv", self.kv + (i * WINDOW * 2048) as u64, self.at * 512);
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
        assert_eq!(mismatches, 0, "{cols}x{rows}");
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
    let input: Vec<_> = (0..5 * 2048).map(|i| (0.0021 * i as f32).cos()).collect();
    let mut ids = vec![0.; 5 * 16];
    for (row, choices) in ids.chunks_exact_mut(16).enumerate() {
        for rank in 0..8 {
            choices[rank] = ((row + rank) % 11) as f32;
            choices[8 + rank] = (rank + 1) as f32 / 36.;
        }
    }
    for threads in [1, 3, 4, 8] {
        let pool = Pool::new(weights.body.clone(), threads);
        for layer in [0, 8] {
            let experts = weights.experts[layer];
            let mut batch = input.clone();
            let bytes = pool.batch_exact(experts, &mut batch, &ids);
            assert!(bytes < experts.iter().map(|w| w.len / 256 * 8 * 5).sum());
            for row in 0..5 {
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
