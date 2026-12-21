//! CPU routed experts. Integer dots use unsigned weights and signed
//! activations. The Q6 offset is folded into the group sum correction.
use crate::gguf::{Map, Tensor};
use std::{
    arch::x86_64::*,
    sync::{
        mpsc::{self, Receiver, Sender},
        Arc,
    },
    thread,
};

#[inline(always)]
pub fn half(v: u16) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32))) }
}
#[repr(align(32))]
struct Block {
    q: [i8; 256],
    sum: [i16; 16],
    d: f32,
}
// The model loader checks AVX2. Keep the same per-256 maximum and
// ties-to-even quantization as the scalar reference.
fn quant(x: &[f32]) -> Vec<Block> {
    x.as_chunks::<256>()
        .0
        .iter()
        .map(|a| unsafe { quant_block(a) })
        .collect()
}
#[inline(always)]
unsafe fn quant_block(a: &[f32; 256]) -> Block {
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let mut peak = _mm256_setzero_ps();
    for i in 0..32 {
        let x = _mm256_loadu_ps(a.as_ptr().add(i * 8));
        peak = _mm256_max_ps(peak, _mm256_and_ps(x, abs));
    }
    let mut max = _mm_max_ps(
        _mm256_castps256_ps128(peak),
        _mm256_extractf128_ps::<1>(peak),
    );
    max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    let d = _mm_cvtss_f32(_mm_max_ss(max, _mm_shuffle_ps::<0x55>(max, max)));
    let factor = _mm256_set1_ps(if d > 0. { 127. / d } else { 0. });
    let mut b = Block {
        q: [0; 256],
        sum: [0; 16],
        d: d / 127.,
    };
    for i in 0..8 {
        let cvt = |j: usize| {
            _mm256_cvtps_epi32(_mm256_mul_ps(
                factor,
                _mm256_loadu_ps(a.as_ptr().add(32 * i + j)),
            ))
        };
        let lo = _mm256_packs_epi32(cvt(0), cvt(8));
        let hi = _mm256_packs_epi32(cvt(16), cvt(24));
        let q = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(lo, hi),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
        );
        _mm256_store_si256(b.q.as_mut_ptr().add(32 * i).cast(), q);
        let sums = _mm256_maddubs_epi16(_mm256_set1_epi8(1), q);
        let pair = _mm256_madd_epi16(sums, _mm256_set1_epi16(1));
        let t = _mm256_add_epi32(pair, _mm256_srli_si256::<8>(pair));
        let t = _mm256_add_epi32(t, _mm256_srli_si256::<4>(t));
        b.sum[2 * i] = _mm256_extract_epi32::<0>(t) as i16;
        b.sum[2 * i + 1] = _mm256_extract_epi32::<4>(t) as i16;
    }
    b
}
#[inline(always)]
unsafe fn hsum(x: __m256i) -> i32 {
    let t = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    let t = _mm_add_epi32(t, _mm_srli_si128::<8>(t));
    _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_srli_si128::<4>(t)))
}
// Reduce four independent AVX2 integer accumulators together. Each lower
// and upper half yields one sum per token before the final cross-lane add.
#[inline(always)]
unsafe fn four_sums(x: [__m256i; 4]) -> __m128 {
    let a = _mm256_hadd_epi32(x[0], x[1]);
    let b = _mm256_hadd_epi32(x[2], x[3]);
    let p = _mm256_hadd_epi32(a, b);
    _mm_cvtepi32_ps(_mm_add_epi32(
        _mm256_castsi256_si128(p),
        _mm256_extracti128_si256::<1>(p),
    ))
}

#[inline(always)]
// Reuse unpacked weights and scales across rows routed to one expert.
// Each lane of the array still has an independent, ordered FP32 dot.
unsafe fn dot_rows<const K: usize, const L: usize>(w: *const u8, b: [&Block; L]) -> [f32; L] {
    dot_impl::<K, L, true>(w, b)
}
#[inline(always)]
unsafe fn dot_impl<const K: usize, const L: usize, const FOUR: bool>(
    w: *const u8,
    b: [&Block; L],
) -> [f32; L] {
    let mut acc = [_mm256_setzero_si256(); L];
    let mask = _mm256_set1_epi8(15);
    if K == 23 {
        // IQ4_XS: eight signed six-bit scales and a nonlinear nibble codebook.
        let lut = _mm256_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113, -127, -104,
            -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        );
        let hi = w.add(2).cast::<u16>().read_unaligned() as i32;
        for j in 0..8 {
            let low = (*w.add(4 + j / 2) >> (4 * (j % 2))) & 15;
            let scale = (low as i32 | ((hi >> (2 * j)) & 3) << 4) - 32;
            let packed = _mm_loadu_si128(w.add(8 + j * 16).cast());
            let both = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
            let weights = _mm256_shuffle_epi8(lut, _mm256_and_si256(both, mask));
            for t in 0..L {
                let x = _mm256_loadu_si256(b[t].q.as_ptr().add(j * 32).cast());
                // Unsigned |x| includes 128. No LUT entry is -128, so negation
                // is exact and every pair fits in signed 16 bits.
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(weights, x));
                acc[t] = _mm256_add_epi32(
                    acc[t],
                    _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale as i16)),
                );
            }
        }
        let d = half(w.cast::<u16>().read_unaligned());
        if (L == 4 || L == 8) && FOUR {
            let mut out = [0.; L];
            for i in (0..L).step_by(4) {
                let acc = &acc[i..];
                let b = &b[i..];
                let sum = four_sums([acc[0], acc[1], acc[2], acc[3]]);
                let scales = _mm_setr_ps(b[0].d, b[1].d, b[2].d, b[3].d);
                _mm_storeu_ps(
                    out.as_mut_ptr().add(i),
                    _mm_mul_ps(_mm_mul_ps(sum, _mm_set1_ps(d)), scales),
                );
            }
            return out;
        }
        return std::array::from_fn(|t| hsum(acc[t]) as f32 * d * b[t].d);
    }
    if K == 14 {
        return std::array::from_fn(|t| {
            let b = b[t];
            let mut acc = _mm256_setzero_si256();
            // One signed scale per 16 weights. Fold the zero-point correction
            // into the vector before the horizontal reduction.
            let sc = _mm256_cvtepi8_epi16(_mm_loadu_si128(w.add(192).cast()));
            let sums = _mm256_loadu_si256(b.sum.as_ptr().cast());
            let bias = _mm256_madd_epi16(sc, sums);
            for j in 0..8 {
                let p = j / 4;
                let g = j % 4;
                let lo = _mm256_loadu_si256(w.add(p * 64 + (g % 2) * 32).cast());
                let hi = _mm256_loadu_si256(w.add(128 + p * 32).cast());
                let lo = _mm256_and_si256(
                    if g < 2 {
                        lo
                    } else {
                        _mm256_srli_epi16::<4>(lo)
                    },
                    mask,
                );
                let hi = _mm256_and_si256(
                    match g {
                        0 => _mm256_slli_epi16::<4>(hi),
                        1 => _mm256_slli_epi16::<2>(hi),
                        2 => hi,
                        _ => _mm256_srli_epi16::<2>(hi),
                    },
                    _mm256_set1_epi8(48),
                );
                let pair = _mm256_permutevar8x32_epi32(sc, _mm256_set1_epi32(j as i32));
                let scale = _mm256_shuffle_epi8(
                    pair,
                    _mm256_set_m128i(_mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100)),
                );
                let x = _mm256_load_si256(b.q.as_ptr().add(j * 32).cast());
                let pair = _mm256_maddubs_epi16(_mm256_or_si256(lo, hi), x);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pair, scale));
            }
            hsum(_mm256_sub_epi32(acc, _mm256_slli_epi32::<5>(bias))) as f32
                * half(w.add(208).cast::<u16>().read_unaligned())
                * b.d
        });
    }
    // Layout after unpacking is four scales, four minima, then the
    // remaining four scales and four minima. Pair the minima with both
    // 16-element activation sums in each 32-weight group.
    let a = w.add(4);
    let packed = _mm_loadu_si128(a.cast());
    let lo = _mm_and_si128(packed, _mm_set1_epi8(63));
    let bits = _mm_and_si128(_mm_srli_epi16::<2>(packed), _mm_set1_epi8(48));
    let tail = _mm_srli_si128::<8>(packed);
    let hi = _mm_or_si128(
        bits,
        _mm_and_si128(
            _mm_unpacklo_epi32(tail, _mm_srli_epi16::<4>(tail)),
            _mm_set1_epi8(15),
        ),
    );
    let params = _mm_shuffle_epi32::<0xd8>(_mm_unpacklo_epi64(lo, hi));
    let mins = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(params, params));

    let scales = _mm256_broadcastsi128_si256(params);
    for j in 0..8 {
        let sc = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x8000u16 as i16 | j as i16));
        let v = _mm256_loadu_si256(w.add(if K == 13 { 48 } else { 16 }).add(j / 2 * 32).cast());
        let mut q = _mm256_and_si256(
            if j % 2 == 0 {
                v
            } else {
                _mm256_srli_epi16::<4>(v)
            },
            mask,
        );
        if K == 13 {
            let h = _mm256_loadu_si256(w.add(16).cast());
            let bit = _mm256_set1_epi8((1u8 << j) as i8);
            let has = _mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit);
            q = _mm256_or_si256(q, _mm256_and_si256(has, _mm256_set1_epi8(16)));
        }
        for t in 0..L {
            let x = _mm256_load_si256(b[t].q.as_ptr().add(j * 32).cast());
            let pair = _mm256_maddubs_epi16(q, x);
            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pair, sc));
        }
    }
    let d = half(w.cast::<u16>().read_unaligned());
    let m = half(w.add(2).cast::<u16>().read_unaligned());
    if (L == 4 || L == 8) && FOUR {
        let mut out = [0.; L];
        for i in (0..L).step_by(4) {
            let acc = &acc[i..];
            let b = &b[i..];
            let sum = four_sums([acc[0], acc[1], acc[2], acc[3]]);
            let bias = four_sums(std::array::from_fn(|t| {
                _mm256_madd_epi16(_mm256_loadu_si256(b[t].sum.as_ptr().cast()), mins)
            }));
            let diff = _mm_sub_ps(
                _mm_mul_ps(sum, _mm_set1_ps(d)),
                _mm_mul_ps(bias, _mm_set1_ps(m)),
            );
            let scales = _mm_setr_ps(b[0].d, b[1].d, b[2].d, b[3].d);
            _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(diff, scales));
        }
        return out;
    }
    std::array::from_fn(|t| {
        let sums = _mm256_loadu_si256(b[t].sum.as_ptr().cast());
        let sub = hsum(_mm256_madd_epi16(sums, mins));
        (hsum(acc[t]) as f32 * d - sub as f32 * m) * b[t].d
    })
}
#[inline(always)]
unsafe fn dot<const K: usize>(w: *const u8, b: &Block) -> f32 {
    dot_rows::<K, 1>(w, [b])[0]
}
// Non-faulting x86 hint only. Never dereference the wrapping lookahead.
// Fetch every line of the block one page before we need it.
#[inline(always)]
unsafe fn prefetch_block<const HINT: i32>(ptr: *const u8, bytes: usize) {
    if HINT > 0 {
        let ahead = ptr.wrapping_add(4096);
        for line in 0..bytes.div_ceil(64) {
            _mm_prefetch::<HINT>(ahead.wrapping_add(line * 64).cast());
        }
    }
}
fn project<const K: usize, const N: usize, const PREFETCH: i32>(
    w: &[u8],
    x: &[Block],
    out: &mut [f32],
) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    assert_eq!(x.len(), N);
    assert_eq!(w.len(), bytes * N * out.len());
    for (i, o) in out.iter_mut().enumerate() {
        let mut v = 0.;
        for (j, b) in x.iter().enumerate() {
            // The length assertion covers every complete block. Byte loads from
            // the read-only mapping can be unaligned. Activation blocks are aligned.
            unsafe {
                let ptr = w.as_ptr().add((i * N + j) * bytes);
                prefetch_block::<PREFETCH>(ptr, bytes);
                v += dot::<K>(ptr, b);
            }
        }
        *o = v;
    }
}
fn mv<const N: usize, const PREFETCH: i32>(
    t: Tensor,
    map: &Map,
    id: usize,
    x: &[Block],
    out: &mut [f32],
) {
    let size = t.len / 256;
    let w = &t.bytes(map)[id * size..(id + 1) * size];
    match t.kind {
        12 => project::<12, N, PREFETCH>(w, x, out),
        13 => project::<13, N, PREFETCH>(w, x, out),
        14 => project::<14, N, PREFETCH>(w, x, out),
        23 => project::<23, N, PREFETCH>(w, x, out),
        _ => unreachable!(),
    }
}
struct Job {
    prefetch: i32,
    weights: [Tensor; 3],
    x: Vec<Block>,
    route: [f32; 16],
    hot: u8,
    rows: std::sync::OnceLock<Box<[f32; 8192]>>,
}
fn work(job: &Job, map: &Map, lane: usize, n: usize) -> Box<[f32; 2048]> {
    match job.prefetch {
        _MM_HINT_T0 => work_inner::<_MM_HINT_T0>(job, map, lane, n),
        _MM_HINT_T1 => work_inner::<_MM_HINT_T1>(job, map, lane, n),
        _ => work_inner::<0>(job, map, lane, n),
    }
}
fn work_inner<const PREFETCH: i32>(
    job: &Job,
    map: &Map,
    lane: usize,
    n: usize,
) -> Box<[f32; 2048]> {
    let mut sum = Box::new([0.; 2048]);
    let mut gate = [0.; 512];
    let mut up = [0.; 512];
    let mut down = [0.; 2048];
    for h in (lane..8).step_by(n) {
        let id = job.route[h] as usize;
        if job.hot & (1 << h) != 0 {
            let rows = &job.rows.get().expect("cached projection missing")[h * 1024..];
            gate.copy_from_slice(&rows[..512]);
            up.copy_from_slice(&rows[512..1024]);
        } else {
            mv::<8, PREFETCH>(job.weights[0], map, id, &job.x, &mut gate);
            mv::<8, PREFETCH>(job.weights[1], map, id, &job.x, &mut up);
        }
        for i in 0..512 {
            gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
        }
        let hidden = quant(&gate);
        mv::<2, PREFETCH>(job.weights[2], map, id, &hidden, &mut down);
        for i in 0..2048 {
            sum[i] += down[i] * job.route[8 + h];
        }
    }
    sum
}

// Keep adjacent routes through the same expert together. A worker loads one
// compressed block for up to eight tokens before advancing to the next block.
fn project_group<const K: usize, const N: usize, const L: usize, const M: usize>(
    w: &[u8],
    x: [&[Block]; L],
    out: &mut [[f32; M]; L],
) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    assert_eq!(w.len(), M * N * bytes);
    for (row, data) in w.chunks_exact(N * bytes).enumerate() {
        let mut sum = [0.; L];
        for (k, block) in data.chunks_exact(bytes).enumerate() {
            let ptr = block.as_ptr();
            let dots = unsafe { dot_rows::<K, L>(ptr, std::array::from_fn(|j| &x[j][k])) };
            for j in 0..L {
                sum[j] += dots[j];
            }
        }
        for j in 0..L {
            out[j][row] = sum[j];
        }
    }
}
fn batch_mv<const N: usize, const L: usize, const M: usize>(
    t: Tensor,
    map: &Map,
    id: usize,
    x: [&[Block]; L],
    out: &mut [[f32; M]; L],
) {
    let size = t.len / 256;
    let w = &t.bytes(map)[id * size..(id + 1) * size];
    match t.kind {
        12 => project_group::<12, N, L, M>(w, x, out),
        13 => project_group::<13, N, L, M>(w, x, out),
        14 => project_group::<14, N, L, M>(w, x, out),
        23 => project_group::<23, N, L, M>(w, x, out),
        _ => unreachable!(),
    }
}
use std::sync::atomic::{AtomicUsize, Ordering};
struct Group {
    weights: [Tensor; 3],
    input: Vec<Block>,
    optimized: bool,
    tasks: Vec<(usize, Vec<usize>)>,
    cursor: AtomicUsize,
}
type Partials = Vec<(usize, Box<[f32; 2048]>)>;
fn apply<const L: usize>(job: &Group, map: &Map, id: usize, slots: &[usize], parts: &mut Partials) {
    let x = std::array::from_fn(|i| &job.input[slots[i] / 8 * 8..][..8]);
    let mut gate = [[0.; 512]; L];
    let mut up = [[0.; 512]; L];
    if L == 1 && job.optimized {
        mv::<8, _MM_HINT_T0>(job.weights[0], map, id, x[0], &mut gate[0]);
        mv::<8, _MM_HINT_T0>(job.weights[1], map, id, x[0], &mut up[0]);
    } else {
        batch_mv::<8, L, 512>(job.weights[0], map, id, x, &mut gate);
        batch_mv::<8, L, 512>(job.weights[1], map, id, x, &mut up);
    }
    for j in 0..L {
        for i in 0..512 {
            let a = gate[j][i];
            gate[j][i] = a / (1. + (-a).exp()) * up[j][i];
        }
    }
    let h = quant(gate.as_flattened());
    let mut down = [[0.; 2048]; L];
    if L == 1 && job.optimized {
        mv::<2, _MM_HINT_T0>(job.weights[2], map, id, &h, &mut down[0]);
    } else {
        batch_mv::<2, L, 2048>(
            job.weights[2],
            map,
            id,
            std::array::from_fn(|j| &h[j * 2..][..2]),
            &mut down,
        );
    }
    for (slot, v) in slots.iter().zip(down) {
        parts.push((*slot, Box::new(v)));
    }
}
fn grouped(job: &Group, map: &Map) -> Partials {
    let mut parts = vec![];
    while let Some((id, slots)) = job.tasks.get(job.cursor.fetch_add(1, Ordering::Relaxed)) {
        match slots.len() {
            1 => apply::<1>(job, map, *id, slots, &mut parts),
            2 => apply::<2>(job, map, *id, slots, &mut parts),
            3 => apply::<3>(job, map, *id, slots, &mut parts),
            4 => apply::<4>(job, map, *id, slots, &mut parts),
            8 => apply::<8>(job, map, *id, slots, &mut parts),
            _ => unreachable!(),
        }
    }
    parts
}
enum Task {
    One(Arc<Job>, usize),
    Batch(Arc<Group>),
}
enum Reply {
    One(Box<[f32; 2048]>),
    Batch(Partials),
}
type Worker = (Sender<Task>, Receiver<Reply>);

pub struct Pool {
    pub prefetch: i32,
    #[cfg(feature = "qwen4")]
    wide: bool,
    map: Arc<Map>,
    threads: Vec<Worker>,
}
impl Pool {
    pub fn new(map: Arc<Map>, n: usize) -> Self {
        assert!((1..=8).contains(&n));
        let threads = (1..n)
            .map(|_| {
                let (tx, rx) = mpsc::channel::<Task>();
                let (ret, done) = mpsc::channel();
                let model = map.clone();
                thread::spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let reply = match job {
                            Task::One(j, lane) => Reply::One(work(&j, &model, lane, n)),
                            Task::Batch(j) => Reply::Batch(grouped(&j, &model)),
                        };
                        if ret.send(reply).is_err() {
                            break;
                        }
                    }
                });
                (tx, done)
            })
            .collect();
        Self {
            map,
            threads,
            prefetch: _MM_HINT_T0,
            #[cfg(feature = "qwen4")]
            wide: std::env::var("WARP_Q4_WIDE").as_deref() == Ok("1"),
        }
    }
    pub fn batch(
        &self,
        weights: [Tensor; 3],
        x: &mut [f32],
        ids: &[f32],
        optimized: bool,
    ) -> usize {
        self.batch_inner(weights, x, ids, optimized, 8, false)
    }
    // Single-token CPU workers sum their own ranks before the main thread
    // combines them. Preserve that association even with fewer than 8 workers.
    #[cfg(feature = "qwen4")]
    pub fn batch_exact(&self, weights: [Tensor; 3], x: &mut [f32], ids: &[f32]) -> usize {
        self.batch_inner(weights, x, ids, true, self.threads.len() + 1, self.wide)
    }
    fn batch_inner(
        &self,
        weights: [Tensor; 3],
        x: &mut [f32],
        ids: &[f32],
        optimized: bool,
        lanes: usize,
        wide: bool,
    ) -> usize {
        let mut by_expert = vec![vec![]; 256];
        for (row, v) in ids.as_chunks::<16>().0.iter().enumerate() {
            for i in 0..8 {
                by_expert[v[i] as usize].push(row * 8 + i);
            }
        }
        let mut tasks = vec![];
        for (id, mut slots) in by_expert.into_iter().enumerate() {
            // A three-token remainder used to cost two passes over the same weights.
            for count in [8, 4, 3, 2, 1] {
                if (count == 8 && !wide) || (count == 3 && !optimized) {
                    continue;
                }
                while slots.len() >= count {
                    tasks.push((id, slots.split_off(slots.len() - count)));
                }
            }
        }
        // Logical compressed bytes visited, not hardware DRAM counters.
        let bytes = tasks.len() * weights.iter().map(|t| t.len / 256).sum::<usize>();
        tasks.sort_by_key(|(_, s)| std::cmp::Reverse(s.len()));
        let job = Arc::new(Group {
            optimized,
            weights,
            input: quant(x),
            tasks,
            cursor: AtomicUsize::new(0),
        });
        for (tx, _) in &self.threads {
            tx.send(Task::Batch(job.clone())).unwrap();
        }
        let mut parts = grouped(&job, &self.map);
        for (_, rx) in &self.threads {
            let Reply::Batch(other) = rx.recv().unwrap() else {
                unreachable!()
            };
            parts.extend(other);
        }
        // Merge in top-k order regardless of which worker took each group.
        parts.sort_unstable_by_key(|p| p.0);
        x.fill(0.);
        if lanes < 8 {
            for (row, ranks) in parts.chunks_exact(8).enumerate() {
                let dst = &mut x[row * 2048..][..2048];
                for lane in 0..lanes {
                    let mut partial = [0f32; 2048];
                    for rank in (lane..8).step_by(lanes) {
                        let scale = ids[row * 16 + 8 + rank];
                        for (d, a) in partial.iter_mut().zip(ranks[rank].1.iter()) {
                            *d += a * scale;
                        }
                    }
                    for (d, a) in dst.iter_mut().zip(partial.iter()) {
                        *d += a;
                    }
                }
            }
            return bytes;
        }
        for (slot, v) in parts {
            let row = slot / 8;
            let scale = ids[row * 16 + 8 + slot % 8];
            for (dst, a) in x[row * 2048..][..2048].iter_mut().zip(v.iter()) {
                *dst += a * scale;
            }
        }
        bytes
    }
    // Eight threads own one top-k slot apiece. Start the misses first.
    // The calling thread collects GPU rows and handles the first cache hit.
    // Restore rank order before summing to keep greedy decoding identical.
    pub fn hybrid(
        &self,
        weights: [Tensor; 3],
        input: &[f32; 2064],
        out: &mut [f32; 2052],
        hot: u8,
        g: &crate::gpu::Gpu,
    ) {
        assert_eq!(self.threads.len(), 7);
        debug_assert_ne!(hot, 0);
        let main = hot.trailing_zeros() as usize;
        let job = Arc::new(Job {
            prefetch: self.prefetch,
            weights,
            x: quant(&input[..2048]),
            route: input[2048..].try_into().unwrap(),
            hot,
            rows: std::sync::OnceLock::new(),
        });
        let lane = |i: usize| if i + 1 == main { 0 } else { i + 1 };
        for (i, (tx, _)) in self.threads.iter().enumerate() {
            let h = lane(i);
            if hot & (1 << h) == 0 {
                tx.send(Task::One(job.clone(), h)).unwrap();
            }
        }
        assert!(job.rows.set(g.finish_hot()).is_ok());
        for (i, (tx, _)) in self.threads.iter().enumerate() {
            let h = lane(i);
            if hot & (1 << h) != 0 {
                tx.send(Task::One(job.clone(), h)).unwrap();
            }
        }
        let mut parts: [Option<Box<[f32; 2048]>>; 8] = Default::default();
        parts[main] = Some(work(&job, &self.map, main, 8));
        for (i, (_, rx)) in self.threads.iter().enumerate() {
            let Reply::One(v) = rx.recv().unwrap() else {
                unreachable!()
            };
            parts[lane(i)] = Some(v);
        }
        let mut v = parts[0].take().unwrap();
        for p in &parts[1..] {
            let a = p.as_ref().unwrap();
            for j in 0..2048 {
                v[j] += a[j];
            }
        }
        out[..2048].copy_from_slice(v.as_ref());
    }
    pub fn eval(&self, weights: [Tensor; 3], input: &[f32; 2064], out: &mut [f32; 2052]) {
        let job = Arc::new(Job {
            prefetch: self.prefetch,
            weights,
            x: quant(&input[..2048]),
            route: input[2048..].try_into().unwrap(),
            hot: 0,
            rows: std::sync::OnceLock::new(),
        });
        for (i, (tx, _)) in self.threads.iter().enumerate() {
            tx.send(Task::One(job.clone(), i + 1)).unwrap();
        }
        let mut v = work(&job, &self.map, 0, self.threads.len() + 1);
        for (_, rx) in &self.threads {
            let Reply::One(a) = rx.recv().unwrap() else {
                unreachable!()
            };
            for j in 0..2048 {
                v[j] += a[j];
            }
        }
        out[..2048].copy_from_slice(v.as_ref());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the P4000"]
    fn hot_projection() {
        let mut g = crate::gpu::Gpu::new();
        let mut seed = 7123u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let mut data = vec![0u8; 144 * 8 * 1024];
        for block in data.as_chunks_mut::<144>().0 {
            block.iter_mut().for_each(|b| *b = byte());
            block[1] = byte() % 18 + 4;
            block[3] = byte() % 18 + 4;
        }
        let w = g.alloc(data.len());
        g.upload(w, &data);
        let table = g.alloc(256 * 8);
        g.upload(table, &w.to_le_bytes());
        let ids = g.alloc(64);
        g.clear(ids, 16);
        let x = g.alloc(8192);
        let q = g.alloc(4096);
        let y = g.alloc(8192 * 4);
        for trial in 0..16 {
            let src: Vec<_> = (0..2048)
                .map(|i| {
                    if i < 256 {
                        0.
                    } else {
                        (byte() as f32 - 127.) / (trial + 1) as f32
                    }
                })
                .collect();
            g.floats(x, &src);
            g.launch("hot_quant", 8, 1, 256, &mut [x, q]);
            g.launch("hot_rows", 256, 8, 128, &mut [table, ids, q, y]);
            let mut result = vec![0.; 8192];
            g.read(y, &mut result);
            let mut expected = vec![0.; 1024];
            project::<12, 8, _MM_HINT_T1>(&data, &quant(&src), &mut expected);
            for (i, &v) in result.iter().enumerate() {
                assert_eq!(
                    v.to_bits(),
                    expected[i % 1024].to_bits(),
                    "row {i}: {v} vs {}",
                    expected[i % 1024]
                );
            }
        }
    }
    fn scalar<const K: usize>(w: &[u8], b: &Block) -> f32 {
        let mut product = 0i32;
        let mut offset = 0i32;
        for i in 0..256 {
            let q = b.q[i] as i32;
            if K == 23 {
                let g = i / 32;
                let hi = (w[2 + g / 4] >> (2 * (g % 4))) & 3;
                let lo = (w[4 + g / 2] >> (4 * (g % 2))) & 15;
                let idx = (w[8 + 16 * g + i % 16] >> (4 * ((i / 16) % 2))) & 15;
                let value = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ][idx as usize];
                product += (i32::from(hi * 16 + lo) - 32) * q * value;
            } else if K == 14 {
                let half = i / 128;
                let j = i % 128 / 32;
                let l = i % 32;
                let lo = (w[64 * half + 32 * (j % 2) + l] >> (4 * (j / 2))) & 15;
                let hi = (w[128 + half * 32 + l] >> (2 * j)) & 3;
                product += (lo as i32 + hi as i32 * 16 - 32) * w[192 + i / 16] as i8 as i32 * q;
            } else {
                let j = i / 32;
                let a = &w[4..16];
                let scale = if j < 4 {
                    a[j] & 63
                } else {
                    (a[j + 4] & 15) + ((a[j - 4] / 64) * 16)
                };
                let bias = if j < 4 {
                    a[j + 4] & 63
                } else {
                    (a[j + 4] / 16) + ((a[j] / 64) * 16)
                };
                let lo = (w[w.len() - 128 + j / 2 * 32 + i % 32] >> (4 * (j % 2))) & 15;
                let hi = if K == 13 {
                    (w[16 + i % 32] >> j) & 1
                } else {
                    0
                };
                product += (lo + 16 * hi) as i32 * scale as i32 * q;
                offset += bias as i32 * q;
            }
        }
        if K == 14 {
            product as f32 / 1024. * b.d
        } else {
            (product as f32 / 1024. - offset as f32 / 512.) * b.d
        }
    }
    fn check<const K: usize>() {
        let mut seed = 31u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for _ in 0..100 {
            let mut w = vec![
                0;
                match K {
                    12 => 144,
                    13 => 176,
                    23 => 136,
                    _ => 210,
                }
            ];
            w.iter_mut().for_each(|v| *v = byte());
            if K == 14 {
                w[208..].copy_from_slice(&0x1400u16.to_le_bytes());
            } else {
                w[..2].copy_from_slice(&0x1400u16.to_le_bytes());
                if K != 23 {
                    w[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
                }
            }
            let mut b = Block {
                q: [0; 256],
                sum: [0; 16],
                d: 1.,
            };
            for i in 0..256 {
                b.q[i] = (byte() % 255) as i16 as i8;
                b.sum[i / 16] += b.q[i] as i16;
            }
            let a = unsafe { dot::<K>(w.as_ptr(), &b) };
            let expected = scalar::<K>(&w, &b);
            assert_eq!(a.to_bits(), expected.to_bits(), "{K}: {a} vs {expected}");
            let mut out = [0.; 1];
            let input = std::slice::from_ref(&b);
            project::<K, 1, 0>(&w, input, &mut out);
            let baseline = out[0].to_bits();
            let vectors: Vec<f32> = (0..2048).map(|_| byte() as f32 - 127.).collect();
            let blocks = quant(&vectors);
            macro_rules! compare {
                ($l:literal) => {{
                    let inputs = std::array::from_fn(|i| &blocks[i..i + 1]);
                    let mut rows = [[0.; 1]; $l];
                    project_group::<K, 1, $l, 1>(&w, inputs, &mut rows);
                    for (i, row) in rows.iter().enumerate() {
                        assert_eq!(
                            row[0].to_bits(),
                            unsafe { dot::<K>(w.as_ptr(), &blocks[i]) }.to_bits()
                        );
                    }
                }};
            }
            compare!(2);
            compare!(3);
            compare!(4);
            compare!(8);
            project::<K, 1, _MM_HINT_T0>(&w, input, &mut out);
            assert_eq!(out[0].to_bits(), baseline);
            project::<K, 1, _MM_HINT_T1>(&w, input, &mut out);
            assert_eq!(out[0].to_bits(), baseline);
        }
    }
    #[test]
    fn compressed_dots() {
        check::<12>();
        check::<13>();
        check::<14>();
        check::<23>();
    }
    #[test]
    #[ignore = "isolated CPU expert throughput experiment"]
    fn bench_four() {
        fn run<const K: usize, const VECTOR: bool>(
            weights: &[u8],
            stride: usize,
            b: &[Block],
            dst: &mut [[f32; 4]],
        ) {
            for (row, v) in weights.chunks_exact(stride * 8).zip(dst) {
                let mut acc = [0.; 4];
                for (k, chunk) in row.chunks_exact(stride).enumerate() {
                    let q = unsafe {
                        dot_impl::<K, 4, VECTOR>(
                            chunk.as_ptr(),
                            std::array::from_fn(|t| &b[t * 8 + k]),
                        )
                    };
                    for j in 0..4 {
                        acc[j] += q[j];
                    }
                }
                *v = acc;
            }
        }
        fn bench<const K: usize>(stride: usize) {
            let mut seed = 13u32;
            let mut w = vec![0; stride * 8 * 8192];
            for block in w.chunks_exact_mut(stride) {
                for x in block.iter_mut() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *x = (seed >> 24) as u8;
                }
                block[1] = 0x1e;
                block[3] = 0x22;
            }
            let b = quant(
                &(0..8192)
                    .map(|i| ((i * 71 % 91) as f32 - 40.) * (1 + i / 2048) as f32)
                    .collect::<Vec<_>>(),
            );
            let mut results = [vec![[0.; 4]; 8192], vec![[0.; 4]; 8192]];
            let mut times = [vec![], vec![]];
            for j in 0..14 {
                for i in [j % 2, 1 - j % 2] {
                    let start = std::time::Instant::now();
                    for _ in 0..5 {
                        if i == 0 {
                            run::<K, false>(&w, stride, &b, &mut results[i])
                        } else {
                            run::<K, true>(&w, stride, &b, &mut results[i])
                        }
                        std::hint::black_box(&results[i]);
                    }
                    if j >= 3 {
                        times[i].push(start.elapsed().as_secs_f64() * 200.)
                    }
                }
                for (a, b) in results[0]
                    .as_flattened()
                    .iter()
                    .zip(results[1].as_flattened())
                {
                    assert!(a.is_finite() && a.to_bits() == b.to_bits(), "{K} {a} {b}");
                }
            }
            for x in &mut times {
                x.sort_by(f64::total_cmp)
            }
            println!(
                "kind {K}: original {:.3}ms, vector {:.3}ms",
                times[0][5], times[1][5]
            );
        }
        bench::<12>(144);
        bench::<13>(176);
        bench::<23>(136);
    }

    #[cfg(feature = "qwen4")]
    #[test]
    #[ignore = "CPU-only Qwen4 prefetch timings with WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE"]
    fn bench_qwen4_prefetch() {
        use std::{path::PathBuf, time::Instant};
        let body = PathBuf::from(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap());
        let table = PathBuf::from(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap());
        let weights = crate::qwen4::Weights::open(&body, &table).unwrap();
        let mut pool = Pool::new(weights.body.clone(), 8);
        // Same CPU placement as the 32K HTTP worker. Vary the top eight
        // ranks per layer and step. No GPU, attention, or live routing.
        let layers = &weights.experts[..32];
        let mut inputs = Vec::new();
        for step in 0..4 {
            for layer in 0..layers.len() {
                let mut row = [0f32; 2064];
                for (k, x) in row[..2048].iter_mut().enumerate() {
                    *x = ((k + 17 * step + 71 * layer) as f32 * 0.0123).cos();
                }
                for rank in 0..8 {
                    row[2048 + rank] = ((layer * 53 + step * 19 + rank * 37) % 256) as f32;
                    row[2056 + rank] = (8 - rank) as f32 / 36.;
                }
                inputs.push(row);
            }
        }
        let mut output = vec![[0f32; 2052]; inputs.len()];
        let mut reference = output.clone();
        let bytes: usize = layers.iter().flatten().map(|w| w.len / 256 * 8).sum();
        println!("logical expert MiB/step {:.2}", bytes as f64 / 1048576.);
        let mut ms = [vec![], vec![], vec![]];
        let orders = [
            [0, 1, 2],
            [2, 1, 0],
            [1, 2, 0],
            [0, 2, 1],
            [2, 0, 1],
            [1, 0, 2],
        ];
        for round in 0..13 {
            let order = if round == 0 {
                orders[0]
            } else {
                orders[(round - 1) % 6]
            };
            for i in order {
                pool.prefetch = [0, _MM_HINT_T0, _MM_HINT_T1][i];
                let start = Instant::now();
                for (j, (input, dst)) in inputs.iter().zip(&mut output).enumerate() {
                    pool.eval(layers[j % layers.len()], input, dst);
                }
                let elapsed = start.elapsed().as_secs_f64() * 1000. / 4.;
                if round == 0 && i == 0 {
                    reference.copy_from_slice(&output);
                }
                for (a, b) in reference.as_flattened().iter().zip(output.as_flattened()) {
                    assert!(a.is_finite() && a.to_bits() == b.to_bits());
                }
                if round > 0 {
                    ms[i].push(elapsed);
                }
            }
        }
        for (label, mut values) in ["off", "T0", "T1"].into_iter().zip(ms) {
            println!("{label} ms/step {values:.2?}");
            values.sort_by(f64::total_cmp);
            println!(
                "{label} median {:.3} ms/step",
                (values[5] + values[6]) * 0.5
            );
        }
    }

    #[cfg(feature = "qwen4")]
    #[test]
    #[ignore = "requires WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE"]
    fn bench_group_width() {
        use std::path::PathBuf;
        let body = PathBuf::from(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap());
        let table = PathBuf::from(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap());
        let weights = crate::qwen4::Weights::open(&body, &table).unwrap();
        let pool = Pool::new(weights.body.clone(), 8);
        let data: Vec<_> = (0..128 * 2048).map(|i| (0.0021 * i as f32).cos()).collect();
        // Fixed synthetic routes. Two frequently chosen ranks, six spread
        // across the remaining experts, no duplicates within one token.
        let mut ids = vec![0.; 128 * 16];
        for (row, choices) in ids.chunks_exact_mut(16).enumerate() {
            for rank in 0..8 {
                choices[rank] = if rank < 2 {
                    (row * 5 + rank) % 16
                } else {
                    16 + (row * 71 + rank * 37) % 240
                } as f32;
                choices[8 + rank] = (rank + 1) as f32 / 36.;
            }
        }
        let mut results = [data.clone(), data.clone()];
        let mut elapsed = [vec![], vec![]];
        let mut bytes = [0; 2];
        for round in 0..13 {
            for i in [round % 2, 1 - round % 2] {
                bytes[i] = 0;
                let start = std::time::Instant::now();
                for layer in [0, 8, 16, 24] {
                    results[i].copy_from_slice(&data);
                    bytes[i] += pool.batch_inner(
                        weights.experts[layer],
                        &mut results[i],
                        &ids,
                        true,
                        8,
                        i == 1,
                    );
                }
                if round >= 2 {
                    elapsed[i].push(start.elapsed().as_secs_f64() * 250.);
                }
            }
            for (a, b) in results[0].iter().zip(&results[1]) {
                assert!(a.is_finite() && a.to_bits() == b.to_bits());
            }
        }
        assert!(bytes[1] < bytes[0]);
        for i in 0..2 {
            elapsed[i].sort_by(f64::total_cmp);
            println!(
                "width {} estimated {:.2} MiB/token median {:.3} ms/layer",
                4 + 4 * i,
                bytes[i] as f64 / (4. * 128. * 1048576.),
                elapsed[i][5]
            );
        }
    }

    #[test]
    fn quant_matches_scalar() {
        let mut data = [0.; 256];
        for seed in 0..100 {
            for (i, x) in data.iter_mut().enumerate() {
                *x = (((seed + 7) * (i + 19) * 117) % 509) as f32 * 0.5 - 127.;
            }
            data[seed] = 127. + (seed % 2) as f32 * 51.5;
            let peak = data.iter().fold(0f32, |s, v| s.max(v.abs()));
            let block = quant(&data);
            let mut sums = [0i16; 16];
            for (i, x) in data.iter().enumerate() {
                let expected = (x * (127. / peak)).round_ties_even() as i8;
                assert_eq!(block[0].q[i], expected);
                sums[i / 16] += expected as i16;
            }
            assert_eq!(sums, block[0].sum);
            assert_eq!(block[0].d, peak / 127.);
        }
    }
    #[test]
    fn zero_block() {
        let b = quant(&[0.; 256]);
        assert_eq!(b[0].q, [0; 256]);
        assert_eq!(b[0].d, 0.);
    }
}
