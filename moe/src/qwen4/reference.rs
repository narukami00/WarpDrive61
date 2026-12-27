//! Scalar oracles for future GPU parity checks. These accept projected
//! vectors or callbacks so tests need no model files and no CUDA context.

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Four streams in contiguous order. Projection callbacks apply GGUF matrices
/// (including any quantization), without activation or scale. The last mixer
/// omits injection and supplies only the low-rank projection.
pub fn mix(
    streams: &[f32],
    gamma: &[f32],
    final_head: bool,
    down: impl FnOnce(&[f32], &mut [f32]),
    up: impl FnOnce(&[f32], &mut [f32]),
) -> (Vec<f32>, [f32; 4]) {
    assert_eq!(streams.len(), 8192);
    assert_eq!(gamma.len(), 8192);
    let mut normalized = Vec::with_capacity(8192);
    for (x, g) in streams.chunks_exact(2048).zip(gamma.chunks_exact(2048)) {
        let scale = (x.iter().map(|a| a * a).sum::<f32>() / 2048.0 + 1e-6)
            .sqrt()
            .recip();
        normalized.extend(x.iter().zip(g).map(|(&v, &w)| v * scale * w));
    }
    let mut low = [0.0; 260];
    down(&normalized, &mut low[..if final_head { 256 } else { 260 }]);
    for v in &mut low[..256] {
        let x = *v * 0.25;
        *v = x * sigmoid(x);
    }
    let mut gates = vec![0.; 8192];
    up(&low[..256], &mut gates);
    let mut mixed = vec![0.; 2048];
    for i in 0..8192 {
        mixed[i % 2048] += normalized[i] * sigmoid(gates[i]) * 0.25;
    }
    (
        mixed,
        std::array::from_fn(|i| 2. * sigmoid(low[256 + i] * 0.25)),
    )
}

pub fn inject(streams: &mut [f32], output: &[f32], weights: [f32; 4]) {
    assert_eq!((streams.len(), output.len()), (8192, 2048));
    for (stream, w) in streams.chunks_exact_mut(2048).zip(weights) {
        for (x, &y) in stream.iter_mut().zip(output) {
            *x += w * y;
        }
    }
}

/// For one contiguous sequence, input keys are the means of complete
/// four-token blocks after RMS normalization and rotary embedding. Queries
/// are also normalized and rotated. An incomplete tail is always visible.
pub fn selected_tokens(
    query: &[[f32; 128]; 4],
    pooled: &[[f32; 128]],
    visible: usize,
) -> Vec<usize> {
    let full = visible / 4;
    assert!(full <= pooled.len());
    if full <= 512 {
        return (0..visible).collect();
    }
    let mut scores: Vec<_> = pooled[..full]
        .iter()
        .enumerate()
        .map(|(index, k)| {
            let score = query
                .iter()
                .map(|q| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.))
                .sum::<f32>()
                / 128f32.sqrt();
            (index, score)
        })
        .collect();
    // Retain exactly 512. Lower block ID wins a tie in this reference.
    scores.select_nth_unstable_by(512, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    scores.truncate(512);
    scores.sort_unstable_by_key(|s| s.0);
    scores
        .into_iter()
        .flat_map(|(i, _)| i * 4..i * 4 + 4)
        .chain(full * 4..visible)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indexed_causal_tail() {
        let mut q = [[0.; 128]; 4];
        q[0][0] = 1.;
        q[1][1] = 1.;
        let mut keys = vec![[0.; 128]; 514];
        for n in [0, 1, 2047, 2048, 2049, 2051] {
            assert_eq!(selected_tokens(&q, &keys, n), (0..n).collect::<Vec<_>>());
        }
        keys[512][0] = 1.;
        keys[512][1] = -100.;
        keys[513][0] = 500.;
        let chosen = selected_tokens(&q, &keys, 2055);
        assert_eq!(chosen.len(), 2051);
        assert!(!chosen.contains(&2044));
        assert_eq!(&chosen[2044..], &[2048, 2049, 2050, 2051, 2052, 2053, 2054]);
    }
    #[test]
    fn stream_gates() {
        let mut x = vec![1.; 8192];
        x[2048..4096].fill(-2.);
        let (out, w) = mix(
            &x,
            &vec![1.; 8192],
            false,
            |_, v| {
                v[0] = 4.;
                v[256] = 4.;
            },
            |v, _| assert!((v[0] - sigmoid(1.)).abs() < 1e-6),
        );
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!((w[0] - 2. * sigmoid(1.)).abs() < 1e-6);
        inject(&mut x, &out, w);
        assert!((x[2048] + 1.75).abs() < 1e-6);
    }
}
