use super::*;

// One pooled key cache per attention layer. Only the unfinished group
// needs raw keys. Projections, scores and selections are shared scratch.
pub(super) struct Sparse {
    pub(super) pooled: u64,
    pub(super) tail: u64,
    raw: u64,
    query: u64,
    scores: u64,
    selected: u64,
    pub(super) groups: usize,
    weights: [[u64; 4]; 10],
    serial: bool,
    tiled: bool,
    pub(super) grouped_prefill: bool,
}
impl Sparse {
    pub(super) fn bytes(ctx: usize, b: usize) -> usize {
        if ctx <= 2048 {
            return 0;
        }
        (10 * 384 + 10 * ctx.div_ceil(4) * 128 + b * (1152 + ctx.div_ceil(4))) * 4
    }
    pub(super) fn new(
        g: &Gpu,
        ctx: usize,
        b: usize,
        wt: impl Fn(&str, u32, &[u64]) -> u64,
    ) -> Self {
        let groups = ctx.div_ceil(4);
        let weights = std::array::from_fn(|i| {
            let get = |name: &str, kind, dims: &[u64]| {
                wt(
                    &format!("blk.{}.indexer.{name}.weight", 4 * i + 3),
                    kind,
                    dims,
                )
            };
            [
                get("q_proj", 30, &[2048, 512]),
                get("k_proj", 30, &[2048, 128]),
                get("q_norm", 0, &[128]),
                get("k_norm", 0, &[128]),
            ]
        });
        Self {
            groups,
            weights,
            pooled: g.alloc(10 * groups * 128 * 4),
            tail: g.alloc(10 * 384 * 4),
            raw: g.alloc(b * 128 * 4),
            query: g.alloc(b * 512 * 4),
            selected: g.alloc(b * 512 * 4),
            scores: g.alloc(b * groups * 4),
            serial: std::env::var_os("WARP_Q4_SERIAL_SELECT").is_some(),
            tiled: std::env::var_os("WARP_Q4_PLAIN_SCORE").is_none(),
            grouped_prefill: std::env::var("WARP_Q4_GROUP_ATTN").as_deref() != Ok("0"),
        }
    }
}

// During graph capture end is an upper bound. Kernels use the device
// position to mask future groups for each query independently.
pub(super) fn attend(
    g: &mut Gpu,
    sparse: Option<&Sparse>,
    layer: usize,
    b: u32,
    end: usize,
    pos: u64,
    mrope: Option<(u64, u64)>,
    norm: u64,
    temp: u64,
    cache: u64,
    partial: u64,
    qkv: u64,
    att: u64,
    rewind_raw: Option<u64>,
) {
    let tiles = end.div_ceil(64).min(33) as u32;
    if let Some(s) = sparse {
        let [qw, kw, qn, kn] = s.weights[layer];
        let pooled = s.pooled + (layer * s.groups * 128 * 4) as u64;
        let tail = s.tail + (layer * 384 * 4) as u64;
        if b >= 8 && s.grouped_prefill {
            g.launch("q4_bf16_rows", 4, b.div_ceil(8), 128, &mut [kw, norm, s.raw, b as u64]);
        } else {
            g.launch("q4_bf16", 32, b, 128, &mut [kw, norm, s.raw]);
        }
        if let Some(dst) = rewind_raw {
            g.copy(dst, s.raw, (b as usize) * 128 * 4);
        }
        if let Some((pos3, tail_pos3)) = mrope {
            g.launch(
                "qsa_pool_mrope",
                1,
                b,
                128,
                &mut [pos, pos3, tail_pos3, s.raw, tail, kn, pooled],
            );
        } else {
            g.launch(
                "qsa_pool_decode",
                1,
                b,
                128,
                &mut [pos, s.raw, tail, kn, pooled],
            );
        }
        g.launch("qsa_tail", 1, 1, 128, &mut [pos, s.raw, tail, b as u64]);
        if end >= 2052 {
            let stride = end.div_ceil(4) as u32;
            if b >= 8 && s.grouped_prefill {
                g.launch("q4_bf16_rows", 16, b.div_ceil(8), 128, &mut [qw, norm, s.query, b as u64]);
            } else {
                g.launch("q4_bf16", 128, b, 128, &mut [qw, norm, s.query]);
            }
            if let Some((pos3, _)) = mrope {
                g.launch("qsa_query_mrope", 4, b, 128, &mut [pos3, s.query, qn]);
            } else {
                g.launch("qsa_query", 4, b, 128, &mut [pos + 4, s.query, qn]);
            }
            if b >= 2 && s.tiled {
                g.launch(
                    "qsa_score_tile",
                    stride.div_ceil(32),
                    b.div_ceil(4),
                    256,
                    &mut [pos, s.query, pooled, s.scores, stride as u64, b as u64],
                );
            } else if b == 1 && s.tiled {
                g.launch(
                    "q4_qsa_score4",
                    stride.div_ceil(32),
                    1,
                    256,
                    &mut [pos, s.query, pooled, s.scores, stride as u64],
                );
            } else {
                g.launch(
                    "qsa_score",
                    stride.div_ceil(8),
                    b,
                    256,
                    &mut [pos, s.query, pooled, s.scores, stride as u64],
                );
            }
            g.launch(
                if !s.serial {
                    "qsa_choose_parallel"
                } else {
                    "qsa_choose"
                },
                b,
                1,
                512,
                &mut [pos, s.scores, stride as u64, s.selected],
            );
            if b == 1 || s.grouped_prefill {
                g.launch(
                    if b == 1 {
                        "q4_qsa_grouped"
                    } else {
                        "q4_qsa_batch"
                    },
                    tiles,
                    b * 2,
                    64,
                    &mut [pos, temp, cache, partial, s.selected],
                );
            } else {
                g.launch(
                    "qsa_attention",
                    tiles,
                    b * 16,
                    128,
                    &mut [pos, temp, cache, partial, s.selected],
                );
            }
            g.launch(
                "qsa_merge",
                16 * b,
                1,
                256,
                &mut [pos, partial, qkv, att, tiles as u64],
            );
            return;
        }
    }
    if b == 1 || sparse.is_some_and(|s| s.grouped_prefill) {
        g.launch(
            if b == 1 {
                "q4_attn_grouped"
            } else {
                "q4_attn_batch"
            },
            tiles,
            b * 2,
            64,
            &mut [pos, temp, cache, partial],
        );
    } else {
        g.launch(
            "attention",
            tiles,
            b * 16,
            128,
            &mut [pos, temp, cache, partial],
        );
    }
    g.launch(
        "merge",
        16 * b,
        1,
        256,
        &mut [pos, partial, qkv, att, tiles as u64],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::reference::selected_tokens;

    fn gpu() -> Gpu {
        Gpu::from_cubin(include_bytes!("../../../target/qwen4.cubin"))
    }
    fn upload(g: &Gpu, x: &[f32]) -> u64 {
        let p = g.alloc(x.len() * 4);
        g.floats(p, x);
        p
    }

    #[test]
    #[ignore = "requires Pascal GPU"]
    fn compare_batched_attention() {
        let mut g = gpu();
        let pos = g.alloc(4);
        const B: usize = 128;
        let mut state = 9u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let kv = g.alloc(100000 * 2048);
        let mut chunk = vec![0.; 1000 * 512];
        for i in 0..100 {
            for f in &mut chunk {
                *f = f32::from_bits((next() & 0x8fff8fff) | 0x30003000);
            }
            g.floats(kv + (i * 1000 * 2048) as u64, &chunk);
        }
        let q = upload(
            &g,
            &(0..B * 4096)
                .map(|_| (next() as i32 as f32) * 1e-9)
                .collect::<Vec<_>>(),
        );
        let ids = g.alloc(B * 512 * 4);
        let start = g.event();
        let stop = g.event();
        let partial = [
            g.alloc(B * 16 * 33 * 258 * 4),
            g.alloc(B * 16 * 33 * 258 * 4),
        ];
        for (end, n) in [
            (128usize, 128usize),
            (2048, 128),
            (2055, 7),
            (30000, 128),
            (50000, 128),
            (100000, 128),
        ] {
            let sparse = end >= 2052;
            let tiles = end.div_ceil(64).min(33);
            let count = n * 16 * tiles * 258;
            let selected: Vec<f32> = (0..n * 512)
                .map(|i| {
                    let visible = end - n + i / 512 + 1;
                    f32::from_bits(((i * 47 + i / 512 * 11) % (visible / 4).max(1)) as u32)
                })
                .collect();
            g.floats(ids, &selected);
            g.floats(pos, &[(end - n) as f32]);
            let mut times = [vec![], vec![]];
            for p in partial {
                g.clear(p, count);
            }
            let names = if sparse {
                ["qsa_attention", "q4_qsa_batch"]
            } else {
                ["attention", "q4_attn_batch"]
            };
            for pair in 0..8 {
                for pass in 0..2 {
                    let side = (pair + pass) % 2;
                    let mut params = [pos, q, kv, partial[side], ids];
                    g.record(&start);
                    g.launch(
                        names[side],
                        tiles as u32,
                        (n * [16, 2][side]) as u32,
                        [128, 64][side],
                        &mut params[..if sparse { 5 } else { 4 }],
                    );
                    g.record(&stop);
                    g.sync();
                    if pair > 0 {
                        times[side].push(g.elapsed_ms(&start, &stop));
                    }
                }
            }
            let [a, b] = partial.map(|ptr| {
                let mut v = vec![0.; count];
                g.read(ptr, &mut v);
                v
            });
            assert!(
                a.iter()
                    .zip(&b)
                    .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                "partial mismatch {end}"
            );
            let med = times.map(|mut t| {
                t.sort_by(f32::total_cmp);
                t[3]
            });
            println!(
                "attention {end} x{n}: baseline {:.4} ms grouped {:.4} ms, {count} exact words",
                med[0], med[1]
            );
        }
    }

    #[test]
    #[ignore = "requires Pascal GPU"]
    fn sparse_pool_boundaries() {
        let mut g = gpu();
        // Cross all four possible boundaries. Poison unused slots, so that
        // stale entries on reset or a branch cannot silently pass the test.
        let raw: Vec<_> = (0..31 * 128)
            .map(|i| ((i * 17 % 23) as f32 - 11.) / 8.)
            .collect();
        let input = upload(&g, &raw);
        let gamma = upload(&g, &[1.; 128]);
        let tail = upload(&g, &[f32::NAN; 384]);
        let pool = upload(&g, &[f32::NAN; 8 * 128]);
        let pos = g.alloc(4);
        let mut at = 0;
        for count in [1, 2, 1, 5, 1, 1, 2, 4, 14] {
            g.floats(pos, &[at as f32]);
            let src = input + at as u64 * 512;
            g.launch(
                "qsa_pool",
                1,
                count,
                128,
                &mut [pos, src, tail, gamma, pool],
            );
            g.launch("qsa_tail", 1, 1, 128, &mut [pos, src, tail, count as u64]);
            at += count as usize;
            let mut t = [0.; 384];
            g.read(tail, &mut t);
            let keep = at % 4 * 128;
            assert_eq!(t[384 - keep..], raw[at * 128 - keep..at * 128]);
            assert!(t[..384 - keep].iter().all(|x| *x == 0.));
            let mut keys = [0.; 1024];
            g.read(pool, &mut keys);
            assert!(keys[at / 4 * 128..].iter().all(|x| x.is_nan()));
            for j in 0..at / 4 {
                let v: [f32; 128] = std::array::from_fn(|d| {
                    (0..4).map(|r| raw[(j * 4 + r) * 128 + d]).sum::<f32>() * 0.25
                });
                let rms = (v.iter().map(|x| x * x).sum::<f32>() / 128. + 1e-6).sqrt();
                for d in 0..128 {
                    let mut expected = v[d];
                    if d < 64 {
                        let a = (j * 4) as f32 * 1e7f32.powf(-((d % 32) as f32) / 32.);
                        expected =
                            v[d] * a.cos() + v[d ^ 32] * a.sin() * if d < 32 { -1. } else { 1. };
                    }
                    assert!((keys[j * 128 + d] - expected / rms).abs() < 2e-5);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Pascal GPU"]
    fn compare_sparse_scores() {
        let mut g = gpu();
        let pos = g.alloc(4);
        let start = g.event();
        let stop = g.event();
        let data = |n: usize, scale| {
            (0..n)
                .map(|i| (((i * 3127 + i / 33 * 13) % 789) as f32 - 391.) * scale)
                .collect::<Vec<f32>>()
        };
        let query = upload(&g, &data(128 * 512, 0.01317));
        let keys = upload(&g, &data(32768 * 128, 0.0092));
        for (end, batch) in [
            (2055usize, 8usize),
            (12003, 3),
            (30000, 128),
            (50000, 128),
            (100000, 128),
            (131071, 127),
        ] {
            let groups = end.div_ceil(4);
            let mut host = [vec![-1.; batch * groups], vec![-1.; batch * groups]];
            let out = [upload(&g, &host[0]), upload(&g, &host[1])];
            g.floats(pos, &[(end - batch) as f32]);
            let mut times = [Vec::new(), Vec::new()];
            for rep in 0..8 {
                for i in [rep % 2, 1 - rep % 2] {
                    g.record(&start);
                    if i == 0 {
                        g.launch(
                            "qsa_score",
                            groups.div_ceil(8) as u32,
                            batch as u32,
                            256,
                            &mut [pos, query, keys, out[i], groups as u64],
                        );
                    } else {
                        g.launch(
                            "qsa_score_tile",
                            groups.div_ceil(32) as u32,
                            batch.div_ceil(4) as u32,
                            256,
                            &mut [pos, query, keys, out[i], groups as u64, batch as u64],
                        );
                    }
                    g.record(&stop);
                    g.sync();
                    if rep > 0 {
                        times[i].push(g.elapsed_ms(&start, &stop));
                    }
                }
            }
            for i in 0..2 {
                times[i].sort_by(f32::total_cmp);
                g.read(out[i], &mut host[i]);
            }
            println!(
                "scores {end} x{batch}: plain {:.4} ms tile {:.4} ms",
                times[0][3], times[1][3]
            );
            assert!(host[0]
                .iter()
                .zip(&host[1])
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    #[ignore = "requires Pascal GPU"]
    fn compare_sparse_selector() {
        let mut g = gpu();
        let pos = g.alloc(4);
        let names = ["qsa_choose", "qsa_choose_parallel"];
        let start = g.event();
        let end = g.event();
        let max = 32768;
        let scores = g.alloc(max * 128 * 4);
        let ids = g.alloc(512 * 128 * 4);
        for (groups, count) in [
            (513usize, 1usize),
            (7500, 1),
            (12500, 1),
            (25000, 1),
            (32768, 1),
            (25000, 128),
        ] {
            let input: Vec<f32> = (0..groups * count)
                .map(|i| {
                    if i / groups % 7 == 3 {
                        0.0
                    } else {
                        ((i * 197 + i / 13 * 3) % 1129) as f32 * 0.007
                    }
                })
                .collect();
            g.floats(scores, &input);
            g.floats(pos, &[(groups * 4 - count) as f32]);
            let mut results = [vec![0.; 512 * count], vec![0.; 512 * count]];
            let mut times = [Vec::new(), Vec::new()];
            let repeat = if count == 1 { 128 } else { 12 };
            for rep in 0..10 {
                for i in [rep % 2, 1 - rep % 2] {
                    g.record(&start);
                    for _ in 0..repeat {
                        g.launch(
                            names[i],
                            count as u32,
                            1,
                            512,
                            &mut [pos, scores, groups as u64, ids],
                        );
                    }
                    g.record(&end);
                    g.read(ids, &mut results[i]);
                    if rep > 0 {
                        times[i].push(g.elapsed_ms(&start, &end) * 1000. / repeat as f32);
                    }
                }
                assert!(results[0]
                    .iter()
                    .zip(&results[1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            for v in &mut times {
                v.sort_by(f32::total_cmp);
            }
            println!(
                "selector {} positions x{count}: serial {:.2} us parallel {:.2} us",
                groups * 4,
                times[0][4],
                times[1][4]
            );
        }
    }

    #[test]
    #[ignore = "requires Pascal GPU"]
    fn sparse_selection_and_attention() {
        let mut g = gpu();
        const MAX: usize = 131072;
        const B: usize = 8;
        let pos = g.alloc(4);
        let queries: Vec<[[f32; 128]; 4]> = (0..B)
            .map(|i| {
                std::array::from_fn(|h| {
                    let mut v = [0.; 128];
                    if i > 0 {
                        v[h] = (i * h + 1) as f32;
                    }
                    v
                })
            })
            .collect();
        let pooled: Vec<[f32; 128]> = (0..MAX / 4)
            .map(|i| {
                let mut v = [0.; 128];
                for h in 0..4 {
                    v[h] = ((i * (h + 7) * 41 + 3) % 1021) as f32 - 500.;
                }
                v
            })
            .collect();
        let query = upload(&g, queries.as_flattened().as_flattened());
        let keys = upload(&g, pooled.as_flattened());
        let scores = g.alloc(B * MAX);
        let ids = g.alloc(B * 512 * 4);
        let q = upload(&g, &vec![0.; 4096 * B]);
        let qg = upload(&g, &vec![0.; 8192 * B]);
        let scratch = g.alloc(B * 33 * 16 * 258 * 4);
        let out = g.alloc(4096 * B * 4);
        let kv = g.alloc(MAX * 2048);
        // With zero queries the result is the exact mean of the selected
        // values times sigmoid(0). Store binary values in FP16 and use
        // different patterns for both KV heads and the four group members.
        let mut cache = vec![0.; MAX * 512];
        for (i, row) in cache.chunks_exact_mut(512).enumerate() {
            for h in 0..2 {
                let on = (i * 37 + i / 11 + h * 13) % 23 < 9;
                if on {
                    row[256 + h * 128..384 + h * 128].fill(f32::from_bits(0x3c003c00));
                }
            }
        }
        g.floats(kv, &cache);
        for end in [2055, 2061, 30000, 50000, 100000, MAX] {
            let stride = end / 4;
            g.floats(pos, &[(end - B) as f32]);
            g.launch(
                "qsa_score",
                stride.div_ceil(8) as u32,
                B as u32,
                256,
                &mut [pos, query, keys, scores, stride as u64],
            );
            g.launch(
                "qsa_choose_parallel",
                B as u32,
                1,
                512,
                &mut [pos, scores, stride as u64, ids],
            );
            g.launch(
                "qsa_attention",
                33,
                (16 * B) as u32,
                128,
                &mut [pos, q, kv, scratch, ids],
            );
            g.launch(
                "qsa_merge",
                (16 * B) as u32,
                1,
                256,
                &mut [pos, scratch, qg, out, 33],
            );
            let mut got = vec![0.; B * 512];
            g.read(ids, &mut got);
            let mut values = vec![0.; B * 4096];
            g.read(out, &mut values);
            // Also verify single-token GQA-grouped sparse attention matches token 0 bit-for-bit.
            let out_grp = g.alloc(4096 * 4);
            let scratch_grp = g.alloc(33 * 16 * 258 * 4);
            g.launch(
                "q4_qsa_grouped",
                33,
                2,
                64,
                &mut [pos, q, kv, scratch_grp, ids],
            );
            g.launch(
                "qsa_merge",
                16,
                1,
                256,
                &mut [pos, scratch_grp, qg, out_grp, 33],
            );
            let mut grp_vals = vec![0.; 4096];
            g.read(out_grp, &mut grp_vals);
            for d in 0..4096 {
                assert_eq!(
                    grp_vals[d].to_bits(),
                    values[d].to_bits(),
                    "q4_qsa_grouped parity end={end} d={d}"
                );
            }
            for i in 0..B {
                let visible = end - B + i + 1;
                let rows = selected_tokens(&queries[i], &pooled, visible);
                if visible >= 2052 {
                    for j in 0..512 {
                        assert_eq!(
                            got[i * 512 + j].to_bits() as usize,
                            rows[j * 4] / 4,
                            "visible {visible}, rank {j}"
                        );
                    }
                }
                for h in 0..2 {
                    let sum = rows
                        .iter()
                        .filter(|&&t| cache[t * 512 + 256 + h * 128] != 0.)
                        .count();
                    let expected = sum as f32 * 0.5 / rows.len() as f32;
                    let offset = i * 4096 + h * 2048;
                    assert!(
                        values[offset..offset + 2048]
                            .iter()
                            .all(|v| (v - expected).abs() < 1e-6),
                        "visible {visible}, kv {h}"
                    );
                }
            }
        }
    }
}
