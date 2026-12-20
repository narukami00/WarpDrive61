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
