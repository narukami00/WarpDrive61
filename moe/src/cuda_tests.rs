//! Compare the tiled path with the original CUDA kernels. No checkpoint required.
use crate::gpu::Gpu;
macro_rules! launch {
    ($g:expr,$name:expr,$grid:expr,$y:expr,$block:expr,$($arg:expr),+)=>{$g.launch($name,($grid) as u32,($y) as u32,$block,&mut[$($arg as u64),+])}
}
fn compare(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1. + y.abs()),
            "index {i}: {x} vs {y}"
        );
    }
}
fn signal(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 71 + i / 7) % 255) as f32 / 128. - 127. / 128.)
        .collect()
}
#[test]
#[ignore = "requires the P4000"]
fn grouped_attention() {
    for off in [1019, 99_989] {
        check_attention(off);
    }
}
fn check_attention(off: usize) {
    let mut g = Gpu::new();
    let b = 29usize;
    let pitch = (off + b).next_multiple_of(1024);
    let kv = g.alloc((off + b) * 2048);
    let data: Vec<_> = (0..(off + b) * 1024)
        .flat_map(|i| (0x3000u16 + (i * 13 % 4096) as u16).to_le_bytes())
        .collect();
    g.upload(kv, &data);
    let q = g.alloc(4096 * b * 4);
    g.floats(q, &signal(4096 * b));
    let gate = g.alloc(8192 * b * 4);
    g.floats(gate, &signal(8192 * b));
    let pos = g.alloc(4);
    let tiles = (off + b).div_ceil(64);
    let tmp = g.alloc(tiles * 16 * 258 * 4);
    let scores = g.alloc(512 * (pitch + pitch / 128) * 4);
    let partial = g.alloc(512 * pitch);
    let out = g.alloc(b * 4096 * 4);
    let tq = g.alloc(32 * 4096 * 4);
    let tk = g.alloc(pitch * 1024);
    let stats = g.alloc(512 * 8);
    let mut expected = vec![0.; 4096 * b];
    let mut got = expected.clone();
    for (name, heads, threads, dst) in [
        ("attention", 16, 128, &mut expected),
        ("grouped", 2, 64, &mut got),
    ] {
        for j in 0..b {
            g.floats(pos, &[(off + j) as f32]);
            launch!(
                g,
                name,
                tiles,
                heads,
                threads,
                pos,
                q + (j * 4096 * 4) as u64,
                kv,
                tmp
            );
            launch!(
                g,
                if name == "grouped" {
                    "merge_long"
                } else {
                    "merge"
                },
                if name == "grouped" { 64 } else { 16 },
                1,
                if name == "grouped" { 64 } else { 256 },
                pos,
                tmp,
                gate + (j * 8192 * 4) as u64,
                out + (j * 4096 * 4) as u64,
                tiles
            );
        }
        g.read(out, dst);
    }
    compare(&got, &expected, 0.);
    launch!(g, "pack_queries", 32, 4, 256, q, tq, b);
    launch!(g, "pack_keys", 32, pitch / 64, 256, kv, tk, off + b);
    let mut direct = vec![];
    for (kernel, keys) in [("direct_scores", kv), ("scores", tk)] {
        launch!(
            g,
            kernel,
            pitch / 128,
            4,
            256,
            off,
            b,
            tq,
            keys,
            scores,
            pitch
        );
        launch!(g, "stats", 512, 1, 1024, off, b, scores, pitch, stats);
        launch!(
            g,
            "values",
            pitch / 512,
            4,
            256,
            off,
            b,
            scores,
            kv,
            partial,
            pitch,
            stats
        );
        launch!(
            g,
            "combine",
            16 * b,
            1,
            256,
            off,
            b,
            partial,
            out,
            pitch,
            gate
        );
        g.read(out, &mut got);
        compare(&got, &expected, 2e-5);
        if direct.is_empty() {
            direct = got.clone();
        } else {
            compare(&got, &direct, 0.);
        }
    }
}

#[test]
#[ignore = "requires the P4000"]
fn routed_products() {
    let mut g = Gpu::new();
    let batch = 37usize;
    let counts = g.alloc(1024);
    let queues = g.alloc(batch * 256 * 4);
    let tiles = g.alloc(300 * 4);
    let ids = g.alloc(batch * 64);
    let mut routes = vec![0f32; batch * 16];
    for j in 0..batch {
        for i in 0..8 {
            routes[16 * j + i] = ((i + j) % 8) as f32;
        }
    }
    g.floats(ids, &routes);
    g.clear(counts, 256);
    g.clear(tiles, 1);
    launch!(g, "enqueue", 2, 1, 256, ids, queues, counts, batch);
    launch!(g, "make_tiles", 1, 1, 256, counts, tiles);
    let w = g.alloc(8 * 4096 * 210);
    let x = g.alloc(batch * 4096 * 4);
    let pack = g.alloc(batch * 5120);
    let y = g.alloc(batch * 16384 * 4);
    for (kind, bytes, n) in [
        (12, 144, 2048),
        (13, 176, 2048),
        (13, 176, 512),
        (14, 210, 512),
    ] {
        let m = 1048576 / n;
        let mut raw: Vec<_> = (0..8 * 4096 * bytes)
            .map(|i| (i * 79 + i / 3) as u8)
            .collect();
        for row in raw.chunks_exact_mut(bytes) {
            if kind == 14 {
                row[208..].copy_from_slice(&0x0c00u16.to_le_bytes());
            } else {
                row[..4].copy_from_slice(&[0, 12, 0, 16]);
            }
        }
        g.upload(w, &raw);
        let rows = if n == 512 { 8 * batch } else { batch };
        let mut v = signal(n * rows);
        for a in v.chunks_mut(32) {
            a[0] = 127. / 128.;
        }
        g.floats(x, &v);
        launch!(g, "quant_rows", rows, n / 256, 256, x, pack, n);
        let mut expected = vec![0.; batch * 8 * m];
        let mut actual = expected.clone();
        for i in 0..batch {
            launch!(
                g,
                &format!("ex{kind}"),
                m / 4,
                8,
                128,
                w,
                x + (i * n * rows / batch * 4) as u64,
                ids + (i * 64) as u64,
                y + (i * m * 8 * 4) as u64,
                n
            );
        }
        g.read(y, &mut expected);
        g.clear(y, actual.len());
        launch!(
            g,
            &format!("mm{kind}"),
            m / 64,
            32,
            128,
            w,
            pack,
            y,
            m,
            n,
            batch,
            queues,
            counts,
            tiles
        );
        g.read(y, &mut actual);
        compare(&actual, &expected, 1e-5);
    }
}

#[cfg(feature = "qwen4")]
#[test]
#[ignore = "requires the P4000"]
fn hot_verify_v4_parity_and_bench() {
    const EXPERT_BYTES: usize = 1_900_544; // 589_824 (gate) + 589_824 (up) + 720_896 (down)
    const HOT_UP_OFF: usize = 589_824;
    const HOT_DOWN_OFF: usize = 1_179_648;
    const NUM_EXPERTS: usize = 16;
    const HOT_Q_STRIDE: usize = 2560;
    const HOT_H_STRIDE: usize = 640;

    let mut g = Gpu::from_cubin(include_bytes!("../target/qwen4.cubin"));
    let mut seed = 0x51a7_3c9du32;
    let mut next_u8 = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };

    // Single 29 MiB synthetic hot pool reused across Q4_K/Q5_K and IQ4_XS/Q5_K passes (<40 MiB total VRAM).
    let pool = g.alloc(NUM_EXPERTS * EXPERT_BYTES);
    let mut tbl_host = vec![0u64; 256];
    for e in 0..NUM_EXPERTS {
        tbl_host[e] = pool + (e * EXPERT_BYTES) as u64;
    }
    let tbl_gpu = g.alloc(256 * 8);
    let tbl_bytes = unsafe {
        std::slice::from_raw_parts(tbl_host.as_ptr().cast::<u8>(), 256 * 8)
    };
    g.upload(tbl_gpu, tbl_bytes);

    let max_n = 8usize;
    let norm = g.alloc(max_n * 2048 * 4);
    let hot_q = g.alloc(max_n * HOT_Q_STRIDE);
    let ids = g.alloc(max_n * 16 * 4);
    let queues = g.alloc(256 * max_n * 4);
    let counts = g.alloc(1024);
    let tiles = g.alloc((8 * max_n + 256) * 4);
    let eg_ref = g.alloc(max_n * 8 * 512 * 4);
    let eu_ref = g.alloc(max_n * 8 * 512 * 4);
    let eg_v4 = g.alloc(max_n * 8 * 512 * 4);
    let eu_v4 = g.alloc(max_n * 8 * 512 * 4);
    let hot_h = g.alloc(max_n * 8 * HOT_H_STRIDE);
    let ex_ref = g.alloc(max_n * 8 * 2048 * 4);
    let ex_v4 = g.alloc(max_n * 8 * 2048 * 4);

    let x: Vec<f32> = (0..max_n * 2048)
        .map(|i| ((i * 37 + 13) % 251) as f32 / 128.0 - 0.98)
        .collect();
    g.floats(norm, &x);
    launch!(g, "q4_hot_quant_rows", 8, max_n, 256, norm, hot_q);

    let ev0 = g.event();
    let ev1 = g.event();
    let median_us = |g: &mut Gpu, k: &str, gx: u32, gy: u32, args: &mut [u64]| -> f32 {
        for _ in 0..5 {
            g.launch(k, gx, gy, 128, args);
        }
        g.sync();
        let mut samples = Vec::with_capacity(31);
        for _ in 0..31 {
            g.record(&ev0);
            g.launch(k, gx, gy, 128, args);
            g.record(&ev1);
            g.sync();
            samples.push(g.elapsed_ms(&ev0, &ev1) * 1e3);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        samples[samples.len() / 2]
    };

    let build_routes = |n: usize, pattern: &str| -> Vec<f32> {
        let mut r = vec![0f32; n * 16];
        for t in 0..n {
            for slot in 0..8 {
                let e = match pattern {
                    // Realistic speculative verify: tokens share ~half their top-8 experts (valid=1..4)
                    "shared" => ((t / 2) * 3 + slot) % NUM_EXPERTS,
                    // Stress: every token hits the exact same 8 experts (valid=n, exercises 5..8 tail!)
                    "same" => slot % NUM_EXPERTS,
                    // High spread: mostly valid=1..2 across all 16 hot experts
                    _ => (t * 4 + slot) % NUM_EXPERTS,
                };
                r[t * 16 + slot] = e as f32;
                r[t * 16 + 8 + slot] = (slot + 1) as f32 / 36.0;
            }
        }
        r
    };

    let fill_experts = |g: &mut Gpu, is_iq4: bool, next_u8: &mut dyn FnMut() -> u8| {
        let mut buf = vec![0u8; EXPERT_BYTES];
        for e in 0..NUM_EXPERTS {
            for b in &mut buf {
                *b = next_u8();
            }
            // Keep FP16 block scales finite and modest.
            if is_iq4 {
                for off in [0usize, HOT_UP_OFF] {
                    for blk in buf[off..off + 557_056].chunks_exact_mut(136) {
                        blk[0] = next_u8();
                        blk[1] = 0x24 + (next_u8() & 3);
                    }
                }
            } else {
                for off in [0usize, HOT_UP_OFF] {
                    for blk in buf[off..off + HOT_UP_OFF].chunks_exact_mut(144) {
                        blk[0] = next_u8();
                        blk[1] = 0x24 + (next_u8() & 3);
                        blk[2] = next_u8();
                        blk[3] = 0x20 + (next_u8() & 3);
                    }
                }
            }
            for blk in buf[HOT_DOWN_OFF..].chunks_exact_mut(176) {
                blk[0] = next_u8();
                blk[1] = 0x24 + (next_u8() & 3);
                blk[2] = next_u8();
                blk[3] = 0x20 + (next_u8() & 3);
            }
            g.upload(pool + (e * EXPERT_BYTES) as u64, &buf);
        }
    };

    let assert_exact_bits = |g: &mut Gpu, a: u64, b: u64, len: usize, label: &str| {
        let mut va = vec![0f32; len];
        let mut vb = vec![0f32; len];
        g.read(a, &mut va);
        g.read(b, &mut vb);
        assert!(va.iter().all(|v| v.is_finite()), "{label}: non-finite baseline");
        assert!(vb.iter().all(|v| v.is_finite()), "{label}: non-finite v4");
        let diff = va
            .iter()
            .zip(&vb)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(diff, 0, "{label}: {diff}/{len} differing bits");
    };

    let mut total_diff = 0usize;
    let mut gu12_times = std::collections::BTreeMap::<(usize, &'static str), (f32, f32)>::new();
    let mut gu23_times = std::collections::BTreeMap::<(usize, &'static str), (f32, f32)>::new();
    let mut dn_times = std::collections::BTreeMap::<(usize, &'static str), (f32, f32)>::new();

    for (is_iq4, gu_base, gu_v4) in [
        (false, "q4_hot_gu12_grp", "q4_hot_gu12_v4"),
        (true, "q4_hot_gu23_grp", "q4_hot_gu23_v4"),
    ] {
        fill_experts(&mut g, is_iq4, &mut next_u8);
        for n in [2usize, 3, 4, 5, 8] {
            let max_tiles = (8 * n) as u32;
            for pat in ["shared", "spread", "same"] {
                let routes = build_routes(n, pat);
                g.floats(ids, &routes);
                g.clear(counts, 256);
                g.clear(tiles, 1);
                launch!(g, "q4_enqueue_hot", (8 * n).div_ceil(256), 1, 256, ids, tbl_gpu, queues, counts, n);
                launch!(g, "q4_make_tiles8", 1, 1, 256, counts, tiles);

                g.clear(eg_ref, n * 8 * 512);
                g.clear(eu_ref, n * 8 * 512);
                g.clear(eg_v4, n * 8 * 512);
                g.clear(eu_v4, n * 8 * 512);
                launch!(g, gu_base, 256, max_tiles, 128, tbl_gpu, hot_q, eg_ref, eu_ref, n, queues, counts, tiles);
                launch!(g, gu_v4, 256, max_tiles, 128, tbl_gpu, hot_q, eg_v4, eu_v4, n, queues, counts, tiles);
                assert_exact_bits(&mut g, eg_ref, eg_v4, n * 8 * 512, &format!("{gu_v4} eg n={n} {pat}"));
                assert_exact_bits(&mut g, eu_ref, eu_v4, n * 8 * 512, &format!("{gu_v4} eu n={n} {pat}"));

                if !is_iq4 {
                    launch!(g, "q4_hot_silu_quant_rows", 2, 8 * n, 256, tbl_gpu, ids, eg_ref, eu_ref, hot_h);
                    g.clear(ex_ref, n * 8 * 2048);
                    g.clear(ex_v4, n * 8 * 2048);
                    launch!(g, "q4_hot_down13_grp", 256, max_tiles, 128, tbl_gpu, hot_h, ex_ref, n, queues, counts, tiles);
                    launch!(g, "q4_hot_down13_v4", 256, max_tiles, 128, tbl_gpu, hot_h, ex_v4, n, queues, counts, tiles);
                    assert_exact_bits(&mut g, ex_ref, ex_v4, n * 8 * 2048, &format!("q4_hot_down13_v4 n={n} {pat}"));
                }

                if n <= 5 && matches!(pat, "shared" | "spread") {
                    let t_base = median_us(&mut g, gu_base, 256, max_tiles, &mut [tbl_gpu, hot_q, eg_ref, eu_ref, n as u64, queues, counts, tiles]);
                    let t_v4 = median_us(&mut g, gu_v4, 256, max_tiles, &mut [tbl_gpu, hot_q, eg_v4, eu_v4, n as u64, queues, counts, tiles]);
                    if is_iq4 {
                        gu23_times.insert((n, pat), (t_base, t_v4));
                    } else {
                        gu12_times.insert((n, pat), (t_base, t_v4));
                        let d_base = median_us(&mut g, "q4_hot_down13_grp", 256, max_tiles, &mut [tbl_gpu, hot_h, ex_ref, n as u64, queues, counts, tiles]);
                        let d_v4 = median_us(&mut g, "q4_hot_down13_v4", 256, max_tiles, &mut [tbl_gpu, hot_h, ex_v4, n as u64, queues, counts, tiles]);
                        dn_times.insert((n, pat), (d_base, d_v4));
                    }
                    total_diff += 0;
                }
            }
        }
    }

    eprintln!("=== P4000 Zero-RAM hot verify micro-bench (differing bits: {total_diff}) ===");
    for pat in ["shared", "spread"] {
        eprintln!("--- pattern={pat} ---");
        for n in 2..=5usize {
            let (g12b, g12v) = gu12_times[&(n, pat)];
            let (g23b, g23v) = gu23_times[&(n, pat)];
            let (dnb, dnv) = dn_times[&(n, pat)];
            // Qwen4 35B has 9 IQ4_XS layers (0..8) + 31 Q4_K layers (9..39) + 40 Q5_K down projections.
            let proj_base_ms = (9.0 * g23b + 31.0 * g12b + 40.0 * dnb) / 1000.0;
            let proj_v4_ms = (9.0 * g23v + 31.0 * g12v + 40.0 * dnv) / 1000.0;
            eprintln!(
                "n={n}: gu12 {:.2}->{:.2}us ({:.2}x) | gu23 {:.2}->{:.2}us ({:.2}x) | down13 {:.2}->{:.2}us ({:.2}x) | 40L {:.2}->{:.2}ms (delta {:+.2}ms)",
                g12b, g12v, g12b / g12v,
                g23b, g23v, g23b / g23v,
                dnb, dnv, dnb / dnv,
                proj_base_ms, proj_v4_ms, proj_v4_ms - proj_base_ms
            );
        }
    }
    assert_eq!(total_diff, 0);
}
