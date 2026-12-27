//! CPU routed experts. Integer dots use unsigned weights and signed
//! activations. The Q6 offset is folded into the group sum correction.
use crate::gguf::{Map, Tensor};
use std::{
    arch::x86_64::*,
    cell::{Cell, UnsafeCell},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::Instant,
};

#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
extern "system" {
    fn WaitOnAddress(
        address: *const std::ffi::c_void,
        compare_address: *const std::ffi::c_void,
        address_size: usize,
        milliseconds: u32,
    ) -> i32;
    fn WakeByAddressSingle(address: *const std::ffi::c_void);
    fn WakeByAddressAll(address: *const std::ffi::c_void);
}

#[cfg(feature = "qwen4")]
#[derive(Default, Clone, Copy)]
pub struct EvalSample {
    pub total_ns: u64,
    pub prep_ns: u64,
    pub send_ns: u64,
    pub recv_wait_ns: u64,
    pub reduce_ns: u64,
    pub wake_max_ns: u64,
    pub wake_sum_ns: u64,
    pub work_min_ns: u64,
    pub work_max_ns: u64,
    pub work_sum_ns: u64,
    pub lanes: u32,
}

#[cfg(feature = "qwen4")]
#[derive(Default, Clone, Copy)]
pub struct BatchSample {
    pub total_ns: u64,
    pub prep_ns: u64,
    pub send_ns: u64,
    pub recv_wait_ns: u64,
    pub merge_ns: u64,
    pub wake_max_ns: u64,
    pub wake_sum_ns: u64,
    pub work_min_ns: u64,
    pub work_max_ns: u64,
    pub work_sum_ns: u64,
    pub lanes: u32,
    pub group_hist: [u64; 9],
}

struct WorkerTiming {
    dispatch: Instant,
    wake_ns: [AtomicU64; 8],
    work_ns: [AtomicU64; 8],
}
impl WorkerTiming {
    #[cfg(feature = "qwen4")]
    fn new() -> Arc<Self> {
        Arc::new(Self {
            dispatch: Instant::now(),
            wake_ns: std::array::from_fn(|_| AtomicU64::new(0)),
            work_ns: std::array::from_fn(|_| AtomicU64::new(0)),
        })
    }
}

#[inline(always)]
pub fn half(v: u16) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32))) }
}
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Block {
    q: [i8; 256],
    sum: [i16; 16],
    d: f32,
}
// The model loader checks AVX2. Keep the same per-256 maximum and
// ties-to-even quantization as the scalar reference.
#[cfg(test)]
fn quant(x: &[f32]) -> Vec<Block> {
    x.as_chunks::<256>()
        .0
        .iter()
        .map(|a| unsafe { quant_block(a) })
        .collect()
}
#[inline(always)]
fn quant_into(x: &[f32], dst: &mut Vec<Block>) {
    dst.clear();
    let chunks = x.as_chunks::<256>().0;
    dst.reserve(chunks.len());
    for a in chunks {
        dst.push(unsafe { quant_block(a) });
    }
}
#[inline(always)]
fn quant_fixed<const N: usize>(x: &[f32]) -> [Block; N] {
    let chunks = x.as_chunks::<256>().0;
    debug_assert_eq!(chunks.len(), N);
    std::array::from_fn(|i| unsafe { quant_block(&chunks[i]) })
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
    let h = if K == 13 {
        _mm256_loadu_si256(w.add(16).cast())
    } else {
        _mm256_setzero_si256()
    };
    let mut v = _mm256_setzero_si256();
    for j in 0..8 {
        let sc = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x8000u16 as i16 | j as i16));
        if j % 2 == 0 {
            v = _mm256_loadu_si256(w.add(if K == 13 { 48 } else { 16 }).add(j / 2 * 32).cast());
        }
        let mut q = _mm256_and_si256(
            if j % 2 == 0 {
                v
            } else {
                _mm256_srli_epi16::<4>(v)
            },
            mask,
        );
        if K == 13 {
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
// Pre-unpacked single 256-weight block reused across arbitrary token counts M.
// Preserves exact AVX2 integer dot + FP32 scale/bias reduction order of dot_impl.
#[repr(align(32))]
struct UnpackedBlock {
    q: [__m256i; 8],
    sc: [__m256i; 8],
    mins: __m256i,
    d: f32,
    m: f32,
}
#[inline(always)]
unsafe fn unpack_block<const K: usize>(w: *const u8) -> UnpackedBlock {
    let mask = _mm256_set1_epi8(15);
    let mut q = [_mm256_setzero_si256(); 8];
    let mut sc = [_mm256_setzero_si256(); 8];
    if K == 23 {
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
            q[j] = _mm256_shuffle_epi8(lut, _mm256_and_si256(both, mask));
            sc[j] = _mm256_set1_epi16(scale as i16);
        }
        return UnpackedBlock {
            q,
            sc,
            mins: _mm256_setzero_si256(),
            d: half(w.cast::<u16>().read_unaligned()),
            m: 0.,
        };
    }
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
    let h = if K == 13 {
        _mm256_loadu_si256(w.add(16).cast())
    } else {
        _mm256_setzero_si256()
    };
    let mut v = _mm256_setzero_si256();
    for j in 0..8 {
        sc[j] = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x8000u16 as i16 | j as i16));
        if j % 2 == 0 {
            v = _mm256_loadu_si256(w.add(if K == 13 { 48 } else { 16 }).add(j / 2 * 32).cast());
        }
        let mut qj = _mm256_and_si256(
            if j % 2 == 0 {
                v
            } else {
                _mm256_srli_epi16::<4>(v)
            },
            mask,
        );
        if K == 13 {
            let bit = _mm256_set1_epi8((1u8 << j) as i8);
            let has = _mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit);
            qj = _mm256_or_si256(qj, _mm256_and_si256(has, _mm256_set1_epi8(16)));
        }
        q[j] = qj;
    }
    UnpackedBlock {
        q,
        sc,
        mins,
        d: half(w.cast::<u16>().read_unaligned()),
        m: half(w.add(2).cast::<u16>().read_unaligned()),
    }
}
#[inline(always)]
unsafe fn dot_unpacked<const K: usize, const L: usize>(
    u: &UnpackedBlock,
    b: [&Block; L],
) -> [f32; L] {
    let mut acc = [_mm256_setzero_si256(); L];
    if K == 23 {
        for j in 0..8 {
            let wj = u.q[j];
            let sj = u.sc[j];
            for t in 0..L {
                let x = _mm256_loadu_si256(b[t].q.as_ptr().add(j * 32).cast());
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(wj, x));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pairs, sj));
            }
        }
        if L == 4 || L == 8 {
            let mut out = [0.; L];
            let dv = _mm_set1_ps(u.d);
            for i in (0..L).step_by(4) {
                let sum = four_sums([acc[i], acc[i + 1], acc[i + 2], acc[i + 3]]);
                let scales = _mm_setr_ps(b[i].d, b[i + 1].d, b[i + 2].d, b[i + 3].d);
                _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(_mm_mul_ps(sum, dv), scales));
            }
            return out;
        }
        return std::array::from_fn(|t| hsum(acc[t]) as f32 * u.d * b[t].d);
    }
    for j in 0..8 {
        let qj = u.q[j];
        let sj = u.sc[j];
        for t in 0..L {
            let x = _mm256_load_si256(b[t].q.as_ptr().add(j * 32).cast());
            let pair = _mm256_maddubs_epi16(qj, x);
            acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pair, sj));
        }
    }
    if L == 4 || L == 8 {
        let mut out = [0.; L];
        let dv = _mm_set1_ps(u.d);
        let mv = _mm_set1_ps(u.m);
        for i in (0..L).step_by(4) {
            let sum = four_sums([acc[i], acc[i + 1], acc[i + 2], acc[i + 3]]);
            let bias = four_sums(std::array::from_fn(|t| {
                _mm256_madd_epi16(_mm256_loadu_si256(b[i + t].sum.as_ptr().cast()), u.mins)
            }));
            let diff = _mm_sub_ps(_mm_mul_ps(sum, dv), _mm_mul_ps(bias, mv));
            let scales = _mm_setr_ps(b[i].d, b[i + 1].d, b[i + 2].d, b[i + 3].d);
            _mm_storeu_ps(out.as_mut_ptr().add(i), _mm_mul_ps(diff, scales));
        }
        return out;
    }
    std::array::from_fn(|t| {
        let sums = _mm256_loadu_si256(b[t].sum.as_ptr().cast());
        let sub = hsum(_mm256_madd_epi16(sums, u.mins));
        (hsum(acc[t]) as f32 * u.d - sub as f32 * u.m) * b[t].d
    })
}
#[inline(always)]
unsafe fn dot<const K: usize>(w: *const u8, b: &Block) -> f32 {
    dot_rows::<K, 1>(w, [b])[0]
}
// Non-faulting x86 hint only. Never dereference the wrapping lookahead.
// Fetch every line of the block ahead before we need it.
#[inline(always)]
unsafe fn prefetch_block<const HINT: i32, const DIST: usize>(ptr: *const u8, bytes: usize) {
    if HINT > 0 {
        let ahead = ptr.wrapping_add(DIST);
        for line in 0..bytes.div_ceil(64) {
            _mm_prefetch::<HINT>(ahead.wrapping_add(line * 64).cast());
        }
    }
}
fn project_dist<const K: usize, const N: usize, const PREFETCH: i32, const DIST: usize>(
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
                prefetch_block::<PREFETCH, DIST>(ptr, bytes);
                v += dot::<K>(ptr, b);
            }
        }
        *o = v;
    }
}
fn project<const K: usize, const N: usize, const PREFETCH: i32>(
    w: &[u8],
    x: &[Block],
    out: &mut [f32],
) {
    project_dist::<K, N, PREFETCH, 4096>(w, x, out);
}
#[cfg(feature = "qwen4")]
fn mv_slice<const N: usize, const PREFETCH: i32>(
    t: Tensor,
    map: &Map,
    id: usize,
    row_start: usize,
    x: &[Block],
    out: &mut [f32],
) {
    let bytes = match t.kind {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    let size = t.len / 256;
    let row_bytes = N * bytes;
    let start = id * size + row_start * row_bytes;
    let w = &t.bytes(map)[start..start + out.len() * row_bytes];
    match t.kind {
        12 => project::<12, N, PREFETCH>(w, x, out),
        13 => project::<13, N, PREFETCH>(w, x, out),
        14 => project::<14, N, PREFETCH>(w, x, out),
        23 => project::<23, N, PREFETCH>(w, x, out),
        _ => unreachable!(),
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
#[repr(align(64))]
struct AlignedRow([f32; 2048]);

struct OneJob {
    prefetch: i32,
    weights: [Tensor; 3],
    x: [Block; 8],
    route: [f32; 16],
    hot: u8,
    main_lane: usize,
    timing: Option<Arc<WorkerTiming>>,
}
fn work_into(
    job: &OneJob,
    rows: Option<&[f32; 8192]>,
    map: &Map,
    lane: usize,
    n: usize,
    sum: &mut [f32; 2048],
) {
    let start = job.timing.as_ref().map(|t| {
        if lane != job.main_lane {
            t.wake_ns[lane].store(t.dispatch.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Instant::now()
    });
    match job.prefetch {
        _MM_HINT_T0 => work_inner::<_MM_HINT_T0>(job, rows, map, lane, n, sum),
        _MM_HINT_T1 => work_inner::<_MM_HINT_T1>(job, rows, map, lane, n, sum),
        _ => work_inner::<0>(job, rows, map, lane, n, sum),
    }
    if let (Some(t), Some(s)) = (&job.timing, start) {
        t.work_ns[lane].store(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}
fn work_inner<const PREFETCH: i32>(
    job: &OneJob,
    rows: Option<&[f32; 8192]>,
    map: &Map,
    lane: usize,
    n: usize,
    sum: &mut [f32; 2048],
) {
    sum.fill(0.);
    let mut gate = [0.; 512];
    let mut up = [0.; 512];
    let mut down = [0.; 2048];
    for h in (lane..8).step_by(n) {
        let id = job.route[h] as usize;
        if job.hot & (1 << h) != 0 {
            let r = &rows.expect("cached projection missing")[h * 1024..];
            gate.copy_from_slice(&r[..512]);
            up.copy_from_slice(&r[512..1024]);
        } else {
            mv::<8, PREFETCH>(job.weights[0], map, id, &job.x, &mut gate);
            mv::<8, PREFETCH>(job.weights[1], map, id, &job.x, &mut up);
        }
        for i in 0..512 {
            gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
        }
        let hidden = quant_fixed::<2>(&gate);
        mv::<2, PREFETCH>(job.weights[2], map, id, &hidden, &mut down);
        let scale = job.route[8 + h];
        for i in 0..2048 {
            sum[i] += down[i] * scale;
        }
    }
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
            unsafe {
                prefetch_block::<_MM_HINT_T0, 4096>(ptr, bytes);
                let dots = dot_rows::<K, L>(ptr, std::array::from_fn(|j| &x[j][k]));
                for j in 0..L {
                    sum[j] += dots[j];
                }
            }
        }
        for j in 0..L {
            out[j][row] = sum[j];
        }
    }
}
#[cfg(feature = "qwen4")]
fn project_group_slice<const K: usize, const N: usize, const L: usize>(
    w: &[u8],
    x: [&[Block]; L],
    out: &mut [[f32; 256]; L],
) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    assert_eq!(w.len(), 256 * N * bytes);
    for (row, data) in w.chunks_exact(N * bytes).enumerate() {
        let mut sum = [0.; L];
        for (k, block) in data.chunks_exact(bytes).enumerate() {
            let ptr = block.as_ptr();
            unsafe {
                prefetch_block::<_MM_HINT_T0, 4096>(ptr, bytes);
                let dots = dot_rows::<K, L>(ptr, std::array::from_fn(|j| &x[j][k]));
                for j in 0..L {
                    sum[j] += dots[j];
                }
            }
        }
        for j in 0..L {
            out[j][row] = sum[j];
        }
    }
}
#[cfg(feature = "qwen4")]
fn mv_slice_group<const L: usize>(
    t: Tensor,
    map: &Map,
    id: usize,
    row_start: usize,
    x: [&[Block]; L],
    out: &mut [[f32; 256]; L],
) {
    let bytes = match t.kind {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    let size = t.len / 256;
    let row_bytes = 8 * bytes;
    let start = id * size + row_start * row_bytes;
    let w = &t.bytes(map)[start..start + 256 * row_bytes];
    match t.kind {
        12 => project_group_slice::<12, 8, L>(w, x, out),
        13 => project_group_slice::<13, 8, L>(w, x, out),
        14 => project_group_slice::<14, 8, L>(w, x, out),
        23 => project_group_slice::<23, 8, L>(w, x, out),
        _ => unreachable!(),
    }
}
#[cfg(feature = "qwen4")]
fn project_group_down_slice<const K: usize, const L: usize>(
    w: &[u8],
    x: [&[Block]; L],
    dsts: [*mut f32; L],
) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    assert_eq!(w.len(), 512 * 2 * bytes);
    for (row, data) in w.chunks_exact(2 * bytes).enumerate() {
        let mut sum = [0.; L];
        for (k, block) in data.chunks_exact(bytes).enumerate() {
            let ptr = block.as_ptr();
            unsafe {
                prefetch_block::<_MM_HINT_T0, 4096>(ptr, bytes);
                let dots = dot_rows::<K, L>(ptr, std::array::from_fn(|j| &x[j][k]));
                for j in 0..L {
                    sum[j] += dots[j];
                }
            }
        }
        unsafe {
            for j in 0..L {
                *dsts[j].add(row) = sum[j];
            }
        }
    }
}
#[cfg(feature = "qwen4")]
fn mv_down_slice_group<const L: usize>(
    t: Tensor,
    map: &Map,
    id: usize,
    row_start: usize,
    x: [&[Block]; L],
    dsts: [*mut f32; L],
) {
    let bytes = match t.kind {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    let size = t.len / 256;
    let row_bytes = 2 * bytes;
    let start = id * size + row_start * row_bytes;
    let w = &t.bytes(map)[start..start + 512 * row_bytes];
    match t.kind {
        12 => project_group_down_slice::<12, L>(w, x, dsts),
        13 => project_group_down_slice::<13, L>(w, x, dsts),
        14 => project_group_down_slice::<14, L>(w, x, dsts),
        23 => project_group_down_slice::<23, L>(w, x, dsts),
        _ => unreachable!(),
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
// The input row and output rank need not coincide. Hot-cache hits
// leave holes in the routes but never in the CPU-to-GPU transfer.
#[derive(Clone, Copy, Default)]
struct Slot {
    row: u32,
    dst: u32,
}
struct GroupJob {
    weights: [Tensor; 3],
    input: Vec<Block>,
    optimized: bool,
    single_pass: bool,
    // Each task is (expert_id, offset_in_slot_pool, len)
    tasks: Vec<(u16, u32, u16)>,
    slot_pool: Vec<Slot>,
    cursor: AtomicUsize,
    // Flat output buffer: slot * 2048 .. (slot + 1) * 2048. Every slot is unique.
    out_ptr: *mut f32,
    out_len: usize,
    timing: Option<Arc<WorkerTiming>>,
}
unsafe impl Send for GroupJob {}
unsafe impl Sync for GroupJob {}

const MAX_SINGLE_PASS: usize = 64;
const TILE_R: usize = 32;

struct ManyScratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    hidden: Vec<Block>,
    tile: [[f32; TILE_R]; MAX_SINGLE_PASS],
}
impl ManyScratch {
    fn new() -> Self {
        Self {
            gate: vec![0.; MAX_SINGLE_PASS * 512],
            up: vec![0.; MAX_SINGLE_PASS * 512],
            hidden: vec![
                Block {
                    q: [0; 256],
                    sum: [0; 16],
                    d: 0.,
                };
                MAX_SINGLE_PASS * 2
            ],
            tile: [[0.; TILE_R]; MAX_SINGLE_PASS],
        }
    }
}
thread_local! {
    static MANY_SCRATCH: std::cell::RefCell<ManyScratch> = std::cell::RefCell::new(ManyScratch::new());
}

// Single-pass projection for arbitrary M in 1..=MAX_SINGLE_PASS tokens routed to one expert.
// Reads each compressed weight row once from DRAM (with 4 KiB lookahead prefetch), unpacks
// each 256-weight block once across all M tokens, and writes contiguous 32-float (128 B) strips.
fn project_many_kind<const K: usize, const N: usize, const M_ROWS: usize>(
    w: &[u8],
    x_ptrs: &[*const Block],
    mut store_strip: impl FnMut(usize, usize, &[f32; TILE_R]),
    tile: &mut [[f32; TILE_R]; MAX_SINGLE_PASS],
) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => unreachable!(),
    };
    let m = x_ptrs.len();
    debug_assert!(m > 0 && m <= MAX_SINGLE_PASS && M_ROWS % TILE_R == 0);
    let row_bytes = N * bytes;
    assert_eq!(w.len(), M_ROWS * row_bytes);
    let mut row_acc = [0f32; MAX_SINGLE_PASS];
    for r0 in (0..M_ROWS).step_by(TILE_R) {
        for dr in 0..TILE_R {
            let row = r0 + dr;
            let row_ptr = unsafe { w.as_ptr().add(row * row_bytes) };
            for t in 0..m {
                row_acc[t] = 0.;
            }
            for k in 0..N {
                unsafe {
                    let blk_ptr = row_ptr.add(k * bytes);
                    prefetch_block::<_MM_HINT_T0, 4096>(blk_ptr, bytes);
                    if m <= 4 || K == 14 {
                        let mut off = 0;
                        while off < m {
                            match m - off {
                                r if r >= 4 => {
                                    let d = dot_rows::<K, 4>(
                                        blk_ptr,
                                        std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                                    );
                                    for j in 0..4 {
                                        row_acc[off + j] += d[j];
                                    }
                                    off += 4;
                                }
                                3 => {
                                    let d = dot_rows::<K, 3>(
                                        blk_ptr,
                                        std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                                    );
                                    for j in 0..3 {
                                        row_acc[off + j] += d[j];
                                    }
                                    off += 3;
                                }
                                2 => {
                                    let d = dot_rows::<K, 2>(
                                        blk_ptr,
                                        std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                                    );
                                    row_acc[off] += d[0];
                                    row_acc[off + 1] += d[1];
                                    off += 2;
                                }
                                _ => {
                                    row_acc[off] += dot::<K>(blk_ptr, &*x_ptrs[off].add(k));
                                    off += 1;
                                }
                            }
                        }
                    } else {
                        let u = unpack_block::<K>(blk_ptr);
                        let mut off = 0;
                        while off + 8 <= m {
                            let d = dot_unpacked::<K, 8>(
                                &u,
                                std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                            );
                            for j in 0..8 {
                                row_acc[off + j] += d[j];
                            }
                            off += 8;
                        }
                        if off + 4 <= m {
                            let d = dot_unpacked::<K, 4>(
                                &u,
                                std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                            );
                            for j in 0..4 {
                                row_acc[off + j] += d[j];
                            }
                            off += 4;
                        }
                        match m - off {
                            3 => {
                                let d = dot_unpacked::<K, 3>(
                                    &u,
                                    std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                                );
                                for j in 0..3 {
                                    row_acc[off + j] += d[j];
                                }
                            }
                            2 => {
                                let d = dot_unpacked::<K, 2>(
                                    &u,
                                    std::array::from_fn(|j| &*x_ptrs[off + j].add(k)),
                                );
                                row_acc[off] += d[0];
                                row_acc[off + 1] += d[1];
                            }
                            1 => {
                                row_acc[off] += dot_unpacked::<K, 1>(&u, [&*x_ptrs[off].add(k)])[0];
                            }
                            _ => {}
                        }
                    }
                }
            }
            for t in 0..m {
                tile[t][dr] = row_acc[t];
            }
        }
        for t in 0..m {
            store_strip(t, r0, &tile[t]);
        }
    }
}

fn batch_mv_many<const N: usize, const M_ROWS: usize>(
    t: Tensor,
    map: &Map,
    id: usize,
    x_ptrs: &[*const Block],
    store_strip: impl FnMut(usize, usize, &[f32; TILE_R]),
    tile: &mut [[f32; TILE_R]; MAX_SINGLE_PASS],
) {
    let size = t.len / 256;
    let w = &t.bytes(map)[id * size..(id + 1) * size];
    match t.kind {
        12 => project_many_kind::<12, N, M_ROWS>(w, x_ptrs, store_strip, tile),
        13 => project_many_kind::<13, N, M_ROWS>(w, x_ptrs, store_strip, tile),
        14 => project_many_kind::<14, N, M_ROWS>(w, x_ptrs, store_strip, tile),
        23 => project_many_kind::<23, N, M_ROWS>(w, x_ptrs, store_strip, tile),
        _ => unreachable!(),
    }
}

fn apply_many(job: &GroupJob, map: &Map, id: usize, slots: &[Slot]) {
    let m = slots.len();
    debug_assert!(m > 0 && m <= MAX_SINGLE_PASS);
    let mut x_ptrs = [std::ptr::null::<Block>(); MAX_SINGLE_PASS];
    for (i, s) in slots.iter().enumerate() {
        x_ptrs[i] = unsafe { job.input.as_ptr().add(s.row as usize * 8) };
    }
    MANY_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc = &mut *sc;
        let gate_ptr = sc.gate.as_mut_ptr();
        let up_ptr = sc.up.as_mut_ptr();
        batch_mv_many::<8, 512>(
            job.weights[0],
            map,
            id,
            &x_ptrs[..m],
            |t, r0, strip| unsafe {
                std::ptr::copy_nonoverlapping(strip.as_ptr(), gate_ptr.add(t * 512 + r0), TILE_R);
            },
            &mut sc.tile,
        );
        batch_mv_many::<8, 512>(
            job.weights[1],
            map,
            id,
            &x_ptrs[..m],
            |t, r0, strip| unsafe {
                std::ptr::copy_nonoverlapping(strip.as_ptr(), up_ptr.add(t * 512 + r0), TILE_R);
            },
            &mut sc.tile,
        );
        let mut h_ptrs = [std::ptr::null::<Block>(); MAX_SINGLE_PASS];
        for j in 0..m {
            let g = &mut sc.gate[j * 512..(j + 1) * 512];
            let u = &sc.up[j * 512..(j + 1) * 512];
            for i in 0..512 {
                let a = g[i];
                g[i] = a / (1. + (-a).exp()) * u[i];
            }
            let pair = quant_fixed::<2>(g);
            sc.hidden[j * 2] = pair[0];
            sc.hidden[j * 2 + 1] = pair[1];
            h_ptrs[j] = unsafe { sc.hidden.as_ptr().add(j * 2) };
        }
        let out_ptr = job.out_ptr;
        let out_len = job.out_len;
        batch_mv_many::<2, 2048>(
            job.weights[2],
            map,
            id,
            &h_ptrs[..m],
            |t, r0, strip| {
                let off = slots[t].dst as usize * 2048 + r0;
                debug_assert!(off + TILE_R <= out_len);
                unsafe {
                    std::ptr::copy_nonoverlapping(strip.as_ptr(), out_ptr.add(off), TILE_R);
                }
            },
            &mut sc.tile,
        );
    });
}

fn apply<const L: usize>(job: &GroupJob, map: &Map, id: usize, slots: &[Slot]) {
    let x = std::array::from_fn(|i| &job.input[slots[i].row as usize * 8..][..8]);
    let mut gate = [[0.; 512]; L];
    let mut up = [[0.; 512]; L];
    if L == 1 && job.optimized {
        mv::<8, _MM_HINT_T0>(job.weights[0], map, id, x[0], &mut gate[0]);
        mv::<8, _MM_HINT_T0>(job.weights[1], map, id, x[0], &mut up[0]);
    } else {
        batch_mv::<8, L, 512>(job.weights[0], map, id, x, &mut gate);
        batch_mv::<8, L, 512>(job.weights[1], map, id, x, &mut up);
    }
    let mut h = [Block {
        q: [0; 256],
        sum: [0; 16],
        d: 0.,
    }; 16];
    for j in 0..L {
        for i in 0..512 {
            let a = gate[j][i];
            gate[j][i] = a / (1. + (-a).exp()) * up[j][i];
        }
        let pair = quant_fixed::<2>(&gate[j]);
        h[j * 2] = pair[0];
        h[j * 2 + 1] = pair[1];
    }
    let mut down = [[0.; 2048]; L];
    if L == 1 && job.optimized {
        mv::<2, _MM_HINT_T0>(job.weights[2], map, id, &h[..2], &mut down[0]);
    } else {
        batch_mv::<2, L, 2048>(
            job.weights[2],
            map,
            id,
            std::array::from_fn(|j| &h[j * 2..][..2]),
            &mut down,
        );
    }
    for (&slot, v) in slots.iter().zip(&down) {
        let off = slot.dst as usize * 2048;
        debug_assert!(off + 2048 <= job.out_len);
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), job.out_ptr.add(off), 2048);
        }
    }
}
fn grouped(job: &GroupJob, map: &Map, lane: usize) {
    let start = job.timing.as_ref().map(|t| {
        if lane > 0 {
            t.wake_ns[lane].store(t.dispatch.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Instant::now()
    });
    while let Some(&(id, off, len)) = job.tasks.get(job.cursor.fetch_add(1, Ordering::Relaxed)) {
        let slots = &job.slot_pool[off as usize..off as usize + len as usize];
        match len {
            1 => apply::<1>(job, map, id as usize, slots),
            2 => apply::<2>(job, map, id as usize, slots),
            3 => apply::<3>(job, map, id as usize, slots),
            4 => apply::<4>(job, map, id as usize, slots),
            8 if !job.single_pass => apply::<8>(job, map, id as usize, slots),
            _ => apply_many(job, map, id as usize, slots),
        }
    }
    if let (Some(t), Some(s)) = (&job.timing, start) {
        t.work_ns[lane].store(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[cfg(feature = "qwen4")]
struct MaskedJob {
    prefetch: i32,
    weights: [Tensor; 3],
    x: [Block; 8],
    route: [f32; 16],
    ranks: [u8; 8],
    count: usize,  // number of miss experts (1..=8)
    split: usize,  // threads per miss expert (1, 2, or 4)
    active: usize, // total active threads (count * split, <= n)
    steal: bool,   // dynamic 8-thread 256-row gate/up + 512-row down work-stealing
    gu_cursor: AtomicUsize,
    dn_cursor: AtomicUsize,
    out_ptr: *mut f32,
    phase: [AtomicUsize; 8],
    q_ready: [AtomicBool; 4],
    pairs: bool,
    timing: Option<Arc<WorkerTiming>>,
}
#[cfg(feature = "qwen4")]
unsafe impl Send for MaskedJob {}
#[cfg(feature = "qwen4")]
unsafe impl Sync for MaskedJob {}

#[cfg(feature = "qwen4")]
struct SplitBuf {
    gate: [[f32; 512]; 8],
    up: [[f32; 512]; 8],
    hidden: [[Block; 2]; 8],
}
#[cfg(feature = "qwen4")]
impl SplitBuf {
    fn new() -> Self {
        Self {
            gate: [[0.; 512]; 8],
            up: [[0.; 512]; 8],
            hidden: [[Block {
                q: [0; 256],
                sum: [0; 16],
                d: 0.,
            }; 2]; 8],
        }
    }
}

#[cfg(feature = "qwen4")]
fn work_masked(job: &MaskedJob, map: &Map, split_buf: &UnsafeCell<SplitBuf>, lane: usize) {
    if lane >= job.active {
        return;
    }
    let start = job.timing.as_ref().map(|t| {
        if lane > 0 {
            t.wake_ns[lane].store(t.dispatch.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Instant::now()
    });
    if job.steal {
        // Dynamic work-stealing across all active CPU threads for count = 2..=8 misses:
        // Phase 1: 2*count independent 256-row gate+up+SiLU+quant_fixed::<1> tasks.
        // Phase 2: 4*count independent 512-row down-projection tasks, pipelined per expert.
        let sb = split_buf.get();
        let total_gu = job.count * 2;
        loop {
            let t = job.gu_cursor.fetch_add(1, Ordering::Relaxed);
            if t >= total_gu {
                break;
            }
            let exp_slot = t >> 1;
            let half = t & 1;
            let h = job.ranks[exp_slot] as usize;
            let id = job.route[h] as usize;
            let gu_start = half * 256;
            let (g_slice, u_slice) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        std::ptr::addr_of_mut!((*sb).gate[exp_slot]).cast::<f32>().add(gu_start),
                        256,
                    ),
                    std::slice::from_raw_parts_mut(
                        std::ptr::addr_of_mut!((*sb).up[exp_slot]).cast::<f32>().add(gu_start),
                        256,
                    ),
                )
            };
            match job.prefetch {
                _MM_HINT_T0 => {
                    mv_slice::<8, _MM_HINT_T0>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                    mv_slice::<8, _MM_HINT_T0>(job.weights[1], map, id, gu_start, &job.x, u_slice);
                }
                _MM_HINT_T1 => {
                    mv_slice::<8, _MM_HINT_T1>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                    mv_slice::<8, _MM_HINT_T1>(job.weights[1], map, id, gu_start, &job.x, u_slice);
                }
                _ => {
                    mv_slice::<8, 0>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                    mv_slice::<8, 0>(job.weights[1], map, id, gu_start, &job.x, u_slice);
                }
            }
            for i in 0..256 {
                g_slice[i] = g_slice[i] / (1. + (-g_slice[i]).exp()) * u_slice[i];
            }
            let [block] = quant_fixed::<1>(g_slice);
            unsafe {
                std::ptr::addr_of_mut!((*sb).hidden[exp_slot][half]).write(block);
            }
            job.phase[exp_slot].fetch_add(1, Ordering::Release);
        }
        let total_dn = job.count * 4;
        loop {
            let d = job.dn_cursor.fetch_add(1, Ordering::Relaxed);
            if d >= total_dn {
                break;
            }
            let exp_slot = d >> 2;
            let q = d & 3;
            let mut spins = 0u32;
            while job.phase[exp_slot].load(Ordering::Acquire) < 2 {
                if spins < 8192 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
            let h = job.ranks[exp_slot] as usize;
            let id = job.route[h] as usize;
            let d_start = q * 512;
            let (hidden_ref, d_slice) = unsafe {
                (
                    &(*sb).hidden[exp_slot],
                    std::slice::from_raw_parts_mut(job.out_ptr.add(h * 2048 + d_start), 512),
                )
            };
            match job.prefetch {
                _MM_HINT_T0 => {
                    mv_slice::<2, _MM_HINT_T0>(job.weights[2], map, id, d_start, hidden_ref, d_slice)
                }
                _MM_HINT_T1 => {
                    mv_slice::<2, _MM_HINT_T1>(job.weights[2], map, id, d_start, hidden_ref, d_slice)
                }
                _ => mv_slice::<2, 0>(job.weights[2], map, id, d_start, hidden_ref, d_slice),
            }
            let scale = job.route[8 + h];
            for v in d_slice.iter_mut() {
                *v *= scale;
            }
        }
    } else if job.split == 1 {
        // Each active lane processes 1 or more whole miss experts, writing
        // directly to out[h][0..2048] (disjoint ranks, zero reduction loop).
        let mut gate = [0.; 512];
        let mut up = [0.; 512];
        let mut down = [0.; 2048];
        for idx in (lane..job.count).step_by(job.active) {
            let h = job.ranks[idx] as usize;
            let id = job.route[h] as usize;
            match job.prefetch {
                _MM_HINT_T0 => {
                    mv::<8, _MM_HINT_T0>(job.weights[0], map, id, &job.x, &mut gate);
                    mv::<8, _MM_HINT_T0>(job.weights[1], map, id, &job.x, &mut up);
                }
                _MM_HINT_T1 => {
                    mv::<8, _MM_HINT_T1>(job.weights[0], map, id, &job.x, &mut gate);
                    mv::<8, _MM_HINT_T1>(job.weights[1], map, id, &job.x, &mut up);
                }
                _ => {
                    mv::<8, 0>(job.weights[0], map, id, &job.x, &mut gate);
                    mv::<8, 0>(job.weights[1], map, id, &job.x, &mut up);
                }
            }
            for i in 0..512 {
                gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
            }
            let hidden = quant_fixed::<2>(&gate);
            match job.prefetch {
                _MM_HINT_T0 => mv::<2, _MM_HINT_T0>(job.weights[2], map, id, &hidden, &mut down),
                _MM_HINT_T1 => mv::<2, _MM_HINT_T1>(job.weights[2], map, id, &hidden, &mut down),
                _ => mv::<2, 0>(job.weights[2], map, id, &hidden, &mut down),
            }
            let scale = job.route[8 + h];
            let dst = unsafe { std::slice::from_raw_parts_mut(job.out_ptr.add(h * 2048), 2048) };
            for i in 0..2048 {
                dst[i] = down[i] * scale;
            }
        }
    } else {
        // At most four concurrent expert pairs, or four lanes for a single miss.
        let exp_slot = lane / job.split;
        let sub = lane % job.split;
        let h = job.ranks[exp_slot] as usize;
        let id = job.route[h] as usize;
        let gu_chunk = 512 / job.split;
        let gu_start = sub * gu_chunk;
        let sb = split_buf.get();
        let (g_slice, u_slice) = unsafe {
            (
                std::slice::from_raw_parts_mut(
                    std::ptr::addr_of_mut!((*sb).gate[exp_slot]).cast::<f32>().add(gu_start),
                    gu_chunk,
                ),
                std::slice::from_raw_parts_mut(
                    std::ptr::addr_of_mut!((*sb).up[exp_slot]).cast::<f32>().add(gu_start),
                    gu_chunk,
                ),
            )
        };
        match job.prefetch {
            _MM_HINT_T0 => {
                mv_slice::<8, _MM_HINT_T0>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                mv_slice::<8, _MM_HINT_T0>(job.weights[1], map, id, gu_start, &job.x, u_slice);
            }
            _MM_HINT_T1 => {
                mv_slice::<8, _MM_HINT_T1>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                mv_slice::<8, _MM_HINT_T1>(job.weights[1], map, id, gu_start, &job.x, u_slice);
            }
            _ => {
                mv_slice::<8, 0>(job.weights[0], map, id, gu_start, &job.x, g_slice);
                mv_slice::<8, 0>(job.weights[1], map, id, gu_start, &job.x, u_slice);
            }
        }
        for i in 0..gu_chunk {
            g_slice[i] = g_slice[i] / (1. + (-g_slice[i]).exp()) * u_slice[i];
        }
        // Each half owns exactly one independent 256-element quantization
        // block. Publish both blocks before either lane reads the pair.
        let local = job.pairs && job.split == 2;
        if local {
            let [block] = quant_fixed::<1>(g_slice);
            unsafe { std::ptr::addr_of_mut!((*sb).hidden[exp_slot][sub]).write(block) };
        }
        job.phase[exp_slot].fetch_add(1, Ordering::AcqRel);
        if local || sub == 0 {
            let mut spins = 0u32;
            while job.phase[exp_slot].load(Ordering::Acquire) < job.split {
                if spins < 8192 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
            if !local {
                unsafe {
                    (*sb).hidden[exp_slot] = quant_fixed::<2>(&(*sb).gate[exp_slot]);
                }
                job.q_ready[exp_slot].store(true, Ordering::Release);
            }
        } else {
            let mut spins = 0u32;
            while !job.q_ready[exp_slot].load(Ordering::Acquire) {
                if spins < 8192 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::yield_now();
                }
            }
        }
        let d_chunk = 2048 / job.split;
        let d_start = sub * d_chunk;
        let (hidden_ref, d_slice) = unsafe {
            (
                &(*sb).hidden[exp_slot],
                std::slice::from_raw_parts_mut(job.out_ptr.add(h * 2048 + d_start), d_chunk),
            )
        };
        match job.prefetch {
            _MM_HINT_T0 => {
                mv_slice::<2, _MM_HINT_T0>(job.weights[2], map, id, d_start, hidden_ref, d_slice)
            }
            _MM_HINT_T1 => {
                mv_slice::<2, _MM_HINT_T1>(job.weights[2], map, id, d_start, hidden_ref, d_slice)
            }
            _ => mv_slice::<2, 0>(job.weights[2], map, id, d_start, hidden_ref, d_slice),
        }
        let scale = job.route[8 + h];
        for v in d_slice.iter_mut() {
            *v *= scale;
        }
    }
    if let (Some(t), Some(s)) = (&job.timing, start) {
        t.work_ns[lane].store(s.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[cfg(feature = "qwen4")]
struct StealBatchJob {
    weights: [Tensor; 3],
    input: Vec<Block>,
    tasks: Vec<(u16, u32, u16)>,
    slot_pool: Vec<Slot>,
    hidden_ptr: *mut Block,
    out_ptr: *mut f32,
    gu_cursor: AtomicUsize,
    dn_cursor: AtomicUsize,
    phase: [AtomicUsize; 64],
}
#[cfg(feature = "qwen4")]
unsafe impl Send for StealBatchJob {}
#[cfg(feature = "qwen4")]
unsafe impl Sync for StealBatchJob {}

#[cfg(feature = "qwen4")]
fn steal_batch_gu<const L: usize>(
    job: &StealBatchJob,
    map: &Map,
    id: usize,
    off: usize,
    half: usize,
) {
    let slots = &job.slot_pool[off..off + L];
    let x = std::array::from_fn(|j| &job.input[slots[j].row as usize * 8..][..8]);
    let mut gate = [[0.; 256]; L];
    let mut up = [[0.; 256]; L];
    let gu_start = half * 256;
    mv_slice_group::<L>(job.weights[0], map, id, gu_start, x, &mut gate);
    mv_slice_group::<L>(job.weights[1], map, id, gu_start, x, &mut up);
    for j in 0..L {
        for i in 0..256 {
            let a = gate[j][i];
            gate[j][i] = a / (1. + (-a).exp()) * up[j][i];
        }
        let [blk] = quant_fixed::<1>(&gate[j]);
        unsafe {
            job.hidden_ptr.add((off + j) * 2 + half).write(blk);
        }
    }
}

#[cfg(feature = "qwen4")]
fn steal_batch_dn<const L: usize>(
    job: &StealBatchJob,
    map: &Map,
    id: usize,
    off: usize,
    q: usize,
) {
    let slots = &job.slot_pool[off..off + L];
    let x = std::array::from_fn(|j| unsafe {
        std::slice::from_raw_parts(job.hidden_ptr.add((off + j) * 2), 2)
    });
    let d_start = q * 512;
    let dsts = std::array::from_fn(|j| unsafe {
        job.out_ptr.add(slots[j].dst as usize * 2048 + d_start)
    });
    mv_down_slice_group::<L>(job.weights[2], map, id, d_start, x, dsts);
}

#[cfg(feature = "qwen4")]
fn work_steal_batch(job: &StealBatchJob, map: &Map) {
    let n_tasks = job.tasks.len();
    let total_gu = n_tasks * 2;
    loop {
        let t = job.gu_cursor.fetch_add(1, Ordering::Relaxed);
        if t >= total_gu {
            break;
        }
        let task_idx = t >> 1;
        let half = t & 1;
        let (id, off, len) = job.tasks[task_idx];
        let (id, off, len) = (id as usize, off as usize, len as usize);
        match len {
            1 => steal_batch_gu::<1>(job, map, id, off, half),
            2 => steal_batch_gu::<2>(job, map, id, off, half),
            3 => steal_batch_gu::<3>(job, map, id, off, half),
            4 => steal_batch_gu::<4>(job, map, id, off, half),
            5 => steal_batch_gu::<5>(job, map, id, off, half),
            6 => steal_batch_gu::<6>(job, map, id, off, half),
            7 => steal_batch_gu::<7>(job, map, id, off, half),
            8 => steal_batch_gu::<8>(job, map, id, off, half),
            _ => unreachable!(),
        }
        job.phase[task_idx].fetch_add(1, Ordering::Release);
    }
    let total_dn = n_tasks * 4;
    loop {
        let d = job.dn_cursor.fetch_add(1, Ordering::Relaxed);
        if d >= total_dn {
            break;
        }
        let task_idx = d >> 2;
        let q = d & 3;
        let mut spins = 0u32;
        while job.phase[task_idx].load(Ordering::Acquire) < 2 {
            if spins < 8192 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        let (id, off, len) = job.tasks[task_idx];
        let (id, off, len) = (id as usize, off as usize, len as usize);
        match len {
            1 => steal_batch_dn::<1>(job, map, id, off, q),
            2 => steal_batch_dn::<2>(job, map, id, off, q),
            3 => steal_batch_dn::<3>(job, map, id, off, q),
            4 => steal_batch_dn::<4>(job, map, id, off, q),
            5 => steal_batch_dn::<5>(job, map, id, off, q),
            6 => steal_batch_dn::<6>(job, map, id, off, q),
            7 => steal_batch_dn::<7>(job, map, id, off, q),
            8 => steal_batch_dn::<8>(job, map, id, off, q),
            _ => unreachable!(),
        }
    }
}

enum SharedTask {
    Idle,
    One(OneJob),
    #[cfg(feature = "qwen4")]
    Masked(MaskedJob),
    #[cfg(feature = "qwen4")]
    StealBatch(StealBatchJob),
    Batch(GroupJob),
}

// Lock-free WaitOnAddress barrier between main thread and worker pool.
// Zero mutex contention on wake; workers park in kernel when idle (0% CPU).
struct Shared {
    map: Arc<Map>,
    n: usize,
    spin_ns: AtomicU64,
    epoch: AtomicU64,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    rows_ready: AtomicBool,
    rows: UnsafeCell<Option<Box<[f32; 8192]>>>,
    task: UnsafeCell<SharedTask>,
    partials: [UnsafeCell<AlignedRow>; 8],
    #[cfg(feature = "qwen4")]
    split_buf: UnsafeCell<SplitBuf>,
}
unsafe impl Sync for Shared {}

impl Shared {
    fn dispatch(&self, next_epoch: u64) {
        self.done.store(0, Ordering::Relaxed);
        self.epoch.store(next_epoch, Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) > 0 {
            unsafe {
                WakeByAddressAll((&self.epoch as *const AtomicU64).cast());
            }
        }
    }
    fn wait_workers(&self) {
        let target = self.n - 1;
        if target == 0 {
            return;
        }
        loop {
            let cur = self.done.load(Ordering::Acquire);
            if cur >= target {
                return;
            }
            unsafe {
                WaitOnAddress(
                    (&self.done as *const AtomicUsize).cast(),
                    (&cur as *const usize).cast(),
                    std::mem::size_of::<usize>(),
                    u32::MAX,
                );
            }
        }
    }
    fn worker_done(&self) {
        if self.done.fetch_add(1, Ordering::AcqRel) + 1 == self.n - 1 {
            unsafe {
                WakeByAddressSingle((&self.done as *const AtomicUsize).cast());
            }
        }
    }
    fn wait_hot_rows(&self) -> &[f32; 8192] {
        while !self.rows_ready.load(Ordering::Acquire) {
            let cur = false;
            unsafe {
                WaitOnAddress(
                    (&self.rows_ready as *const AtomicBool).cast(),
                    (&cur as *const bool).cast(),
                    1,
                    u32::MAX,
                );
            }
        }
        unsafe { (*self.rows.get()).as_ref().expect("cached projection missing") }
    }
}

struct BatchScratch {
    input: Vec<Block>,
    counts: [u32; 256],
    offsets: [u32; 257],
    cursor: [u32; 256],
    slot_pool: Vec<Slot>,
    tasks: Vec<(u16, u32, u16)>,
    out: Vec<f32>,
    #[cfg(feature = "qwen4")]
    slot_map: Vec<i32>,
    #[cfg(feature = "qwen4")]
    hidden: Vec<Block>,
}
impl BatchScratch {
    fn new() -> Self {
        Self {
            input: Vec::new(),
            counts: [0; 256],
            offsets: [0; 257],
            cursor: [0; 256],
            slot_pool: Vec::new(),
            tasks: Vec::new(),
            out: Vec::new(),
            #[cfg(feature = "qwen4")]
            slot_map: Vec::new(),
            #[cfg(feature = "qwen4")]
            hidden: Vec::new(),
        }
    }
}

pub struct Pool {
    pub prefetch: i32,
    #[cfg(feature = "qwen4")]
    wide: bool,
    #[cfg(feature = "qwen4")]
    pub(crate) single_pass: bool,
    #[cfg(feature = "qwen4")]
    pub(crate) direct_misses: bool,
    #[cfg(feature = "qwen4")]
    pub(crate) pairs: bool,
    #[cfg(feature = "qwen4")]
    pub(crate) steal_decode: bool,
    #[cfg(all(test, feature = "qwen4"))]
    adjacent_groups: bool,
    shared: Arc<Shared>,
    epoch: Cell<u64>,
    scratch: UnsafeCell<BatchScratch>,
    handles: Vec<JoinHandle<()>>,
}
impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        unsafe {
            WakeByAddressAll((&self.shared.epoch as *const AtomicU64).cast());
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
impl Pool {
    #[cfg(feature = "qwen4")]
    pub(crate) fn set_group_width(&mut self, wide: bool) {
        self.wide = wide;
    }

    pub fn new(map: Arc<Map>, n: usize) -> Self {
        assert!((1..=8).contains(&n));
        let spin_us = std::env::var("WARP_Q4_SPIN_US")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let shared = Arc::new(Shared {
            map,
            n,
            spin_ns: AtomicU64::new(spin_us.saturating_mul(1000)),
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            rows_ready: AtomicBool::new(false),
            rows: UnsafeCell::new(None),
            task: UnsafeCell::new(SharedTask::Idle),
            partials: std::array::from_fn(|_| UnsafeCell::new(AlignedRow([0.; 2048]))),
            #[cfg(feature = "qwen4")]
            split_buf: UnsafeCell::new(SplitBuf::new()),
        });
        let handles = (1..n)
            .map(|worker_idx| {
                let s = shared.clone();
                thread::spawn(move || {
                    let mut seen = 0u64;
                    loop {
                        let mut cur = s.epoch.load(Ordering::Acquire);
                        if cur == seen {
                            let limit_ns = s.spin_ns.load(Ordering::Relaxed);
                            if limit_ns > 0 {
                                let t0 = Instant::now();
                                let mut iters = 0u32;
                                while cur == seen && !s.shutdown.load(Ordering::Relaxed) {
                                    std::hint::spin_loop();
                                    cur = s.epoch.load(Ordering::Acquire);
                                    iters += 1;
                                    if iters & 63 == 0 && (t0.elapsed().as_nanos() as u64) >= limit_ns {
                                        break;
                                    }
                                }
                            }
                            if cur == seen && !s.shutdown.load(Ordering::Acquire) {
                                s.sleeping.fetch_add(1, Ordering::SeqCst);
                                loop {
                                    cur = s.epoch.load(Ordering::SeqCst);
                                    if cur != seen || s.shutdown.load(Ordering::SeqCst) {
                                        break;
                                    }
                                    unsafe {
                                        WaitOnAddress(
                                            (&s.epoch as *const AtomicU64).cast(),
                                            (&seen as *const u64).cast(),
                                            8,
                                            u32::MAX,
                                        );
                                    }
                                }
                                s.sleeping.fetch_sub(1, Ordering::SeqCst);
                            }
                        }
                        if s.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        seen = cur;
                        unsafe {
                            match &*s.task.get() {
                                SharedTask::One(job) => {
                                    let lane = if worker_idx == job.main_lane {
                                        0
                                    } else {
                                        worker_idx
                                    };
                                    let rows = if job.hot & (1 << lane) != 0 {
                                        Some(s.wait_hot_rows())
                                    } else {
                                        None
                                    };
                                    let dst = &mut (*s.partials[lane].get()).0;
                                    work_into(job, rows, &s.map, lane, s.n, dst);
                                }
                                #[cfg(feature = "qwen4")]
                                SharedTask::Masked(job) => {
                                    work_masked(job, &s.map, &s.split_buf, worker_idx);
                                }
                                #[cfg(feature = "qwen4")]
                                SharedTask::StealBatch(job) => {
                                    work_steal_batch(job, &s.map);
                                }
                                SharedTask::Batch(job) => {
                                    grouped(job, &s.map, worker_idx);
                                }
                                SharedTask::Idle => {}
                            }
                        }
                        s.worker_done();
                    }
                })
            })
            .collect();
        Self {
            shared,
            epoch: Cell::new(0),
            scratch: UnsafeCell::new(BatchScratch::new()),
            handles,
            prefetch: _MM_HINT_T0,
            #[cfg(feature = "qwen4")]
            direct_misses: std::env::var_os("WARP_Q4_DIRECT_MISSES").is_some(),
            #[cfg(feature = "qwen4")]
            pairs: std::env::var("WARP_Q4_PAIR_RANKS").as_deref() == Ok("1"),
            #[cfg(feature = "qwen4")]
            steal_decode: std::env::var("WARP_Q4_STEAL_DECODE").as_deref() != Ok("0"),
            #[cfg(all(test, feature = "qwen4"))]
            adjacent_groups: false,
            #[cfg(feature = "qwen4")]
            wide: std::env::var("WARP_Q4_WIDE").as_deref() != Ok("0"),
            #[cfg(feature = "qwen4")]
            single_pass: std::env::var("WARP_Q4_SINGLE_PASS").as_deref() != Ok("0"),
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
        self.batch_inner(weights, x, ids, true, self.shared.n, self.wide)
    }
    #[cfg(feature = "qwen4")]
    pub fn batch_exact_profiled(
        &self,
        weights: [Tensor; 3],
        x: &mut [f32],
        ids: &[f32],
    ) -> (usize, BatchSample) {
        let mut sample = BatchSample::default();
        let bytes = self.batch_inner_timed(
            weights,
            x,
            ids,
            true,
            self.shared.n,
            self.wide,
            Some(&mut sample),
        );
        (bytes, sample)
    }
    /// Non-blocking start for CPU light misses so the caller can simultaneously drive
    /// GPU streaming waves on `UploadStream` while worker threads compute CPU misses.
    /// Must be paired with `finish_masked_ranks_into`.
    #[cfg(feature = "qwen4")]
    pub fn start_masked_ranks_into(
        &self,
        weights: [Tensor; 3],
        x: &[f32],
        ids: &[f32],
        present: &[u64],
        dst_miss: &mut [f32],
    ) -> (usize, usize, usize, bool) {
        let rows = ids.as_chunks::<16>().0;
        let n_rows = rows.len();
        let total_slots = n_rows * 8;
        let sc = unsafe { &mut *self.scratch.get() };
        sc.counts.fill(0);
        sc.slot_map.resize(total_slots, -1);
        let mut miss_slots = 0usize;
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let e = v[i] as usize;
                let slot = row * 8 + i;
                if present[e] != 0 {
                    sc.slot_map[slot] = -1;
                } else {
                    sc.slot_map[slot] = miss_slots as i32;
                    sc.counts[e] += 1;
                    miss_slots += 1;
                }
            }
        }
        if miss_slots == 0 {
            return (0, 0, total_slots, false);
        }
        assert!(dst_miss.len() >= miss_slots * 2048);
        let mut acc = 0u32;
        for e in 0..256 {
            sc.offsets[e] = acc;
            sc.cursor[e] = acc;
            acc += sc.counts[e];
        }
        sc.offsets[256] = acc;
        sc.slot_pool.resize(miss_slots, Slot::default());
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let slot = row * 8 + i;
                let m = sc.slot_map[slot];
                if m >= 0 {
                    let e = v[i] as usize;
                    let pos = sc.cursor[e] as usize;
                    sc.slot_pool[pos] = Slot {
                        row: row as u32,
                        dst: m as u32,
                    };
                    sc.cursor[e] = (pos + 1) as u32;
                }
            }
        }
        sc.tasks.clear();
        for e in 0..256 {
            let base = sc.offsets[e];
            let mut rem = sc.counts[e];
            if self.single_pass {
                while rem > 0 {
                    let take = rem.min(MAX_SINGLE_PASS as u32);
                    rem -= take;
                    sc.tasks.push((e as u16, base + rem, take as u16));
                }
            } else {
                for count in [8u32, 4, 3, 2, 1] {
                    if count == 8 && !self.wide {
                        continue;
                    }
                    while rem >= count {
                        rem -= count;
                        sc.tasks.push((e as u16, base + rem, count as u16));
                    }
                }
            }
        }
        let bytes = sc.tasks.len() * weights.iter().map(|t| t.len / 256).sum::<usize>();
        sc.tasks.sort_by_key(|&(_, _, len)| std::cmp::Reverse(len));
        quant_into(x, &mut sc.input);
        let job = GroupJob {
            optimized: true,
            single_pass: self.single_pass,
            weights,
            input: std::mem::take(&mut sc.input),
            tasks: std::mem::take(&mut sc.tasks),
            slot_pool: std::mem::take(&mut sc.slot_pool),
            cursor: AtomicUsize::new(0),
            out_ptr: dst_miss.as_mut_ptr(),
            out_len: miss_slots * 2048,
            timing: None,
        };
        unsafe {
            *self.shared.task.get() = SharedTask::Batch(job);
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        self.shared.dispatch(next);
        (bytes, miss_slots, total_slots, true)
    }

    #[cfg(feature = "qwen4")]
    pub fn finish_masked_ranks_into(&self, total_slots: usize, dispatched: bool) -> &[i32] {
        let sc = unsafe { &mut *self.scratch.get() };
        if dispatched {
            unsafe {
                if let SharedTask::Batch(job) = &*self.shared.task.get() {
                    grouped(job, &self.shared.map, 0);
                }
            }
            self.shared.wait_workers();
            unsafe {
                if let SharedTask::Batch(job) =
                    std::mem::replace(&mut *self.shared.task.get(), SharedTask::Idle)
                {
                    sc.input = job.input;
                    sc.tasks = job.tasks;
                    sc.slot_pool = job.slot_pool;
                }
            }
        }
        &sc.slot_map[..total_slots]
    }

    /// Write CPU miss results directly into a caller-provided destination slice (e.g., pinned host RAM),
    /// eliminating both `copy_within` compaction and extra memcpy before async PCIe HtoD upload.
    #[cfg(feature = "qwen4")]
    pub fn batch_masked_ranks_into(
        &self,
        weights: [Tensor; 3],
        x: &[f32],
        ids: &[f32],
        present: &[u64],
        dst_miss: &mut [f32],
        mut sample: Option<&mut BatchSample>,
    ) -> (usize, usize, &[i32]) {
        let t_total = sample.as_ref().map(|_| Instant::now());
        let rows = ids.as_chunks::<16>().0;
        let n_rows = rows.len();
        let total_slots = n_rows * 8;
        let sc = unsafe { &mut *self.scratch.get() };
        sc.counts.fill(0);
        sc.slot_map.resize(total_slots, -1);
        let mut miss_slots = 0usize;
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let e = v[i] as usize;
                let slot = row * 8 + i;
                if present[e] != 0 {
                    sc.slot_map[slot] = -1;
                } else {
                    sc.slot_map[slot] = miss_slots as i32;
                    sc.counts[e] += 1;
                    miss_slots += 1;
                }
            }
        }
        if miss_slots == 0 {
            if let (Some(s), Some(t0)) = (sample.as_deref_mut(), t_total) {
                s.total_ns = t0.elapsed().as_nanos() as u64;
                s.prep_ns = s.total_ns;
                s.lanes = 0;
            }
            return (0, 0, &sc.slot_map[..total_slots]);
        }
        assert!(dst_miss.len() >= miss_slots * 2048);
        let mut acc = 0u32;
        for e in 0..256 {
            sc.offsets[e] = acc;
            sc.cursor[e] = acc;
            acc += sc.counts[e];
        }
        sc.offsets[256] = acc;
        sc.slot_pool.resize(miss_slots, Slot::default());
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let slot = row * 8 + i;
                let m = sc.slot_map[slot];
                if m >= 0 {
                    let e = v[i] as usize;
                    let pos = sc.cursor[e] as usize;
                    sc.slot_pool[pos] = Slot {
                        row: row as u32,
                        dst: m as u32,
                    };
                    sc.cursor[e] = (pos + 1) as u32;
                }
            }
        }
        sc.tasks.clear();
        for e in 0..256 {
            let base = sc.offsets[e];
            let mut rem = sc.counts[e];
            if self.single_pass {
                while rem > 0 {
                    let take = rem.min(MAX_SINGLE_PASS as u32);
                    rem -= take;
                    sc.tasks.push((e as u16, base + rem, take as u16));
                }
            } else {
                for count in [8u32, 4, 3, 2, 1] {
                    if count == 8 && !self.wide {
                        continue;
                    }
                    while rem >= count {
                        rem -= count;
                        sc.tasks.push((e as u16, base + rem, count as u16));
                    }
                }
            }
        }
        if let Some(s) = sample.as_deref_mut() {
            for &(_, _, len) in &sc.tasks {
                s.group_hist[(len as usize).min(8)] += 1;
            }
        }
        let bytes = sc.tasks.len() * weights.iter().map(|t| t.len / 256).sum::<usize>();
        sc.tasks.sort_by_key(|&(_, _, len)| std::cmp::Reverse(len));
        quant_into(x, &mut sc.input);
        if self.steal_decode && n_rows <= 8 && sc.tasks.len() <= 64 && sample.is_none() {
            let zero_blk = Block {
                q: [0; 256],
                sum: [0; 16],
                d: 0.,
            };
            sc.hidden.resize(miss_slots * 2, zero_blk);
            let job = StealBatchJob {
                weights,
                input: std::mem::take(&mut sc.input),
                tasks: std::mem::take(&mut sc.tasks),
                slot_pool: std::mem::take(&mut sc.slot_pool),
                hidden_ptr: sc.hidden.as_mut_ptr(),
                out_ptr: dst_miss.as_mut_ptr(),
                gu_cursor: AtomicUsize::new(0),
                dn_cursor: AtomicUsize::new(0),
                phase: std::array::from_fn(|_| AtomicUsize::new(0)),
            };
            unsafe {
                *self.shared.task.get() = SharedTask::StealBatch(job);
            }
            let next = self.epoch.get() + 1;
            self.epoch.set(next);
            self.shared.dispatch(next);
            unsafe {
                if let SharedTask::StealBatch(job) = &*self.shared.task.get() {
                    work_steal_batch(job, &self.shared.map);
                }
            }
            self.shared.wait_workers();
            unsafe {
                if let SharedTask::StealBatch(job) =
                    std::mem::replace(&mut *self.shared.task.get(), SharedTask::Idle)
                {
                    sc.input = job.input;
                    sc.tasks = job.tasks;
                    sc.slot_pool = job.slot_pool;
                }
            }
            return (bytes, miss_slots, &sc.slot_map[..total_slots]);
        }
        let timing = sample.as_ref().map(|_| WorkerTiming::new());
        if let (Some(s), Some(t0)) = (sample.as_deref_mut(), t_total) {
            s.prep_ns = t0.elapsed().as_nanos() as u64;
        }
        let job = GroupJob {
            optimized: true,
            single_pass: self.single_pass,
            weights,
            input: std::mem::take(&mut sc.input),
            tasks: std::mem::take(&mut sc.tasks),
            slot_pool: std::mem::take(&mut sc.slot_pool),
            cursor: AtomicUsize::new(0),
            out_ptr: dst_miss.as_mut_ptr(),
            out_len: miss_slots * 2048,
            timing: timing.clone(),
        };
        unsafe {
            *self.shared.task.get() = SharedTask::Batch(job);
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        let t_send = sample.as_ref().map(|_| Instant::now());
        self.shared.dispatch(next);
        if let (Some(s), Some(ts)) = (sample.as_deref_mut(), t_send) {
            s.send_ns = ts.elapsed().as_nanos() as u64;
        }
        unsafe {
            if let SharedTask::Batch(job) = &*self.shared.task.get() {
                grouped(job, &self.shared.map, 0);
            }
        }
        let t_recv = sample.as_ref().map(|_| Instant::now());
        self.shared.wait_workers();
        unsafe {
            if let SharedTask::Batch(job) =
                std::mem::replace(&mut *self.shared.task.get(), SharedTask::Idle)
            {
                sc.input = job.input;
                sc.tasks = job.tasks;
                sc.slot_pool = job.slot_pool;
            }
        }
        if let (Some(s), Some(tr)) = (sample.as_deref_mut(), t_recv) {
            s.recv_wait_ns = tr.elapsed().as_nanos() as u64;
        }
        if let (Some(s), Some(t), Some(t0)) = (sample.as_deref_mut(), timing, t_total) {
            s.merge_ns = 0;
            s.total_ns = t0.elapsed().as_nanos() as u64;
            let nw = self.shared.n;
            s.lanes = nw as u32;
            s.work_min_ns = u64::MAX;
            for lane in 0..nw {
                let w = t.work_ns[lane].load(Ordering::Relaxed);
                s.work_min_ns = s.work_min_ns.min(w);
                s.work_max_ns = s.work_max_ns.max(w);
                s.work_sum_ns += w;
                if lane > 0 {
                    let wk = t.wake_ns[lane].load(Ordering::Relaxed);
                    s.wake_max_ns = s.wake_max_ns.max(wk);
                    s.wake_sum_ns += wk;
                }
            }
        }
        (bytes, miss_slots, &sc.slot_map[..total_slots])
    }
    /// Evaluate ONLY uncached experts (where `present[id] == 0`), writing each miss
    /// slot densely into internal scratch (returned as `(&[i32], &[f32])` = `(slot_map, cpu_miss)`).
    /// Returns `(logical_bytes, miss_slots, sample)` where `slot_map[slot] == -1` for GPU hits
    /// and `0..miss_slots` for CPU misses. Preserves bit-exact rank order when merged on GPU.
    #[cfg(feature = "qwen4")]
    pub fn batch_masked_ranks(
        &self,
        weights: [Tensor; 3],
        x: &[f32],
        ids: &[f32],
        present: &[u64],
        mut sample: Option<&mut BatchSample>,
    ) -> (usize, usize, &[i32], &[f32]) {
        let t_total = sample.as_ref().map(|_| Instant::now());
        let rows = ids.as_chunks::<16>().0;
        let n_rows = rows.len();
        let total_slots = n_rows * 8;
        let sc = unsafe { &mut *self.scratch.get() };
        sc.counts.fill(0);
        sc.slot_map.resize(total_slots, -1);
        let mut miss_slots = 0usize;
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let e = v[i] as usize;
                let slot = row * 8 + i;
                if present[e] != 0 {
                    sc.slot_map[slot] = -1;
                } else {
                    sc.slot_map[slot] = miss_slots as i32;
                    sc.counts[e] += 1;
                    miss_slots += 1;
                }
            }
        }
        if miss_slots == 0 {
            if let (Some(s), Some(t0)) = (sample.as_deref_mut(), t_total) {
                s.total_ns = t0.elapsed().as_nanos() as u64;
                s.prep_ns = s.total_ns;
                s.lanes = 0;
            }
            return (0, 0, &sc.slot_map[..total_slots], &[]);
        }
        let mut acc = 0u32;
        for e in 0..256 {
            sc.offsets[e] = acc;
            sc.cursor[e] = acc;
            acc += sc.counts[e];
        }
        sc.offsets[256] = acc;
        sc.slot_pool.resize(miss_slots, Slot::default());
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let slot = row * 8 + i;
                let m = sc.slot_map[slot];
                if m >= 0 {
                    let e = v[i] as usize;
                    let pos = sc.cursor[e] as usize;
                    sc.slot_pool[pos] = Slot {
                        row: row as u32,
                        dst: if self.direct_misses { m as u32 } else { slot as u32 },
                    };
                    sc.cursor[e] = (pos + 1) as u32;
                }
            }
        }
        sc.tasks.clear();
        for e in 0..256 {
            let base = sc.offsets[e];
            let mut rem = sc.counts[e];
            if self.single_pass {
                while rem > 0 {
                    let take = rem.min(MAX_SINGLE_PASS as u32);
                    rem -= take;
                    sc.tasks.push((e as u16, base + rem, take as u16));
                }
            } else {
                for count in [8u32, 4, 3, 2, 1] {
                    if count == 8 && !self.wide {
                        continue;
                    }
                    while rem >= count {
                        rem -= count;
                        sc.tasks.push((e as u16, base + rem, count as u16));
                    }
                }
            }
        }
        if let Some(s) = sample.as_deref_mut() {
            for &(_, _, len) in &sc.tasks {
                s.group_hist[(len as usize).min(8)] += 1;
            }
        }
        let bytes = sc.tasks.len() * weights.iter().map(|t| t.len / 256).sum::<usize>();
        // Compare scheduling by total demand per expert against the normal
        // longest-group-first order. The stable sort keeps remainders close.
        #[cfg(test)]
        let adjacent = self.adjacent_groups;
        #[cfg(not(test))]
        let adjacent = false;
        sc.tasks.sort_by_key(|&(expert, _, len)| {
            std::cmp::Reverse(if adjacent {
                sc.counts[expert as usize]
            } else {
                len as u32
            })
        });
        quant_into(x, &mut sc.input);
        let need_out = if self.direct_misses { miss_slots } else { total_slots } * 2048;
        if sc.out.len() < need_out {
            sc.out.resize(need_out, 0.);
        }
        let timing = sample.as_ref().map(|_| WorkerTiming::new());
        if let (Some(s), Some(t0)) = (sample.as_deref_mut(), t_total) {
            s.prep_ns = t0.elapsed().as_nanos() as u64;
        }
        let job = GroupJob {
            optimized: true,
            single_pass: self.single_pass,
            weights,
            input: std::mem::take(&mut sc.input),
            tasks: std::mem::take(&mut sc.tasks),
            slot_pool: std::mem::take(&mut sc.slot_pool),
            cursor: AtomicUsize::new(0),
            out_ptr: sc.out.as_mut_ptr(),
            out_len: need_out,
            timing: timing.clone(),
        };
        unsafe {
            *self.shared.task.get() = SharedTask::Batch(job);
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        let t_send = sample.as_ref().map(|_| Instant::now());
        self.shared.dispatch(next);
        if let (Some(s), Some(ts)) = (sample.as_deref_mut(), t_send) {
            s.send_ns = ts.elapsed().as_nanos() as u64;
        }
        unsafe {
            if let SharedTask::Batch(job) = &*self.shared.task.get() {
                grouped(job, &self.shared.map, 0);
            }
        }
        let t_recv = sample.as_ref().map(|_| Instant::now());
        self.shared.wait_workers();
        unsafe {
            if let SharedTask::Batch(job) =
                std::mem::replace(&mut *self.shared.task.get(), SharedTask::Idle)
            {
                sc.input = job.input;
                sc.tasks = job.tasks;
                sc.slot_pool = job.slot_pool;
            }
        }
        if let (Some(s), Some(tr)) = (sample.as_deref_mut(), t_recv) {
            s.recv_wait_ns = tr.elapsed().as_nanos() as u64;
        }
        let t_merge = sample.as_ref().map(|_| Instant::now());
        if !self.direct_misses {
            // Compact miss slots in-place (m <= slot monotonically, so copy_within is overlap-safe).
            for slot in 0..total_slots {
                let m = sc.slot_map[slot];
                if m >= 0 {
                    let dst = m as usize;
                    if dst != slot {
                        sc.out.copy_within(slot * 2048..(slot + 1) * 2048, dst * 2048);
                    }
                }
            }
        }
        if let (Some(s), Some(t), Some(t0)) = (sample.as_deref_mut(), timing, t_total) {
            s.merge_ns = t_merge.unwrap().elapsed().as_nanos() as u64;
            s.total_ns = t0.elapsed().as_nanos() as u64;
            let nw = self.shared.n;
            s.lanes = nw as u32;
            s.work_min_ns = u64::MAX;
            for lane in 0..nw {
                let w = t.work_ns[lane].load(Ordering::Relaxed);
                s.work_min_ns = s.work_min_ns.min(w);
                s.work_max_ns = s.work_max_ns.max(w);
                s.work_sum_ns += w;
                if lane > 0 {
                    let wk = t.wake_ns[lane].load(Ordering::Relaxed);
                    s.wake_max_ns = s.wake_max_ns.max(wk);
                    s.wake_sum_ns += wk;
                }
            }
        }
        (
            bytes,
            miss_slots,
            &sc.slot_map[..total_slots],
            &sc.out[..miss_slots * 2048],
        )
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
        self.batch_inner_timed(weights, x, ids, optimized, lanes, wide, None)
    }
    fn batch_inner_timed(
        &self,
        weights: [Tensor; 3],
        x: &mut [f32],
        ids: &[f32],
        optimized: bool,
        lanes: usize,
        wide: bool,
        #[cfg(feature = "qwen4")] mut sample: Option<&mut BatchSample>,
        #[cfg(not(feature = "qwen4"))] _sample: Option<&mut ()>,
    ) -> usize {
        #[cfg(feature = "qwen4")]
        let t_total = sample.as_ref().map(|_| Instant::now());
        let rows = ids.as_chunks::<16>().0;
        let n_rows = rows.len();
        let total_slots = n_rows * 8;
        let sc = unsafe { &mut *self.scratch.get() };
        sc.counts.fill(0);
        for v in rows {
            for i in 0..8 {
                sc.counts[v[i] as usize] += 1;
            }
        }
        let mut acc = 0u32;
        for e in 0..256 {
            sc.offsets[e] = acc;
            sc.cursor[e] = acc;
            acc += sc.counts[e];
        }
        sc.offsets[256] = acc;
        sc.slot_pool.resize(total_slots, Slot::default());
        for (row, v) in rows.iter().enumerate() {
            for i in 0..8 {
                let e = v[i] as usize;
                let pos = sc.cursor[e] as usize;
                sc.slot_pool[pos] = Slot { row: row as u32, dst: (row * 8 + i) as u32 };
                sc.cursor[e] = (pos + 1) as u32;
            }
        }
        sc.tasks.clear();
        for e in 0..256 {
            let base = sc.offsets[e];
            let mut rem = sc.counts[e];
            #[cfg(feature = "qwen4")]
            let single = self.single_pass && optimized;
            #[cfg(not(feature = "qwen4"))]
            let single = false;
            if single {
                while rem > 0 {
                    let take = rem.min(MAX_SINGLE_PASS as u32);
                    rem -= take;
                    sc.tasks.push((e as u16, base + rem, take as u16));
                }
            } else {
                // A three-token remainder used to cost two passes over the same weights.
                for count in [8u32, 4, 3, 2, 1] {
                    if (count == 8 && !wide) || (count == 3 && !optimized) {
                        continue;
                    }
                    while rem >= count {
                        rem -= count;
                        sc.tasks.push((e as u16, base + rem, count as u16));
                    }
                }
            }
        }
        #[cfg(feature = "qwen4")]
        if let Some(s) = sample.as_deref_mut() {
            for &(_, _, len) in &sc.tasks {
                s.group_hist[(len as usize).min(8)] += 1;
            }
        }
        // Logical compressed bytes visited, not hardware DRAM counters.
        let bytes = sc.tasks.len() * weights.iter().map(|t| t.len / 256).sum::<usize>();
        sc.tasks.sort_by_key(|&(_, _, len)| std::cmp::Reverse(len));
        quant_into(x, &mut sc.input);
        let need_out = total_slots * 2048;
        if sc.out.len() < need_out {
            sc.out.resize(need_out, 0.);
        }
        #[cfg(feature = "qwen4")]
        let timing = sample.as_ref().map(|_| WorkerTiming::new());
        #[cfg(not(feature = "qwen4"))]
        let timing: Option<Arc<WorkerTiming>> = None;
        #[cfg(feature = "qwen4")]
        if let (Some(s), Some(t0)) = (sample.as_deref_mut(), t_total) {
            s.prep_ns = t0.elapsed().as_nanos() as u64;
        }
        #[cfg(feature = "qwen4")]
        let single_flag = self.single_pass && optimized;
        #[cfg(not(feature = "qwen4"))]
        let single_flag = false;
        let job = GroupJob {
            optimized,
            single_pass: single_flag,
            weights,
            input: std::mem::take(&mut sc.input),
            tasks: std::mem::take(&mut sc.tasks),
            slot_pool: std::mem::take(&mut sc.slot_pool),
            cursor: AtomicUsize::new(0),
            out_ptr: sc.out.as_mut_ptr(),
            out_len: need_out,
            timing: timing.clone(),
        };
        unsafe {
            *self.shared.task.get() = SharedTask::Batch(job);
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        #[cfg(feature = "qwen4")]
        let t_send = sample.as_ref().map(|_| Instant::now());
        self.shared.dispatch(next);
        #[cfg(feature = "qwen4")]
        if let (Some(s), Some(ts)) = (sample.as_deref_mut(), t_send) {
            s.send_ns = ts.elapsed().as_nanos() as u64;
        }
        unsafe {
            if let SharedTask::Batch(job) = &*self.shared.task.get() {
                grouped(job, &self.shared.map, 0);
            }
        }
        #[cfg(feature = "qwen4")]
        let t_recv = sample.as_ref().map(|_| Instant::now());
        self.shared.wait_workers();
        // Recover scratch vectors for reuse before merging.
        unsafe {
            if let SharedTask::Batch(job) =
                std::mem::replace(&mut *self.shared.task.get(), SharedTask::Idle)
            {
                sc.input = job.input;
                sc.tasks = job.tasks;
                sc.slot_pool = job.slot_pool;
            }
        }
        #[cfg(feature = "qwen4")]
        let t_merge = sample.as_deref_mut().map(|s| {
            s.recv_wait_ns = t_recv.unwrap().elapsed().as_nanos() as u64;
            Instant::now()
        });
        // Merge in top-k order regardless of which worker took each group.
        if lanes < 8 {
            x.fill(0.);
            for row in 0..n_rows {
                let dst = &mut x[row * 2048..][..2048];
                for lane in 0..lanes {
                    let mut partial = [0f32; 2048];
                    for rank in (lane..8).step_by(lanes) {
                        let scale = ids[row * 16 + 8 + rank];
                        let src = &sc.out[(row * 8 + rank) * 2048..][..2048];
                        for (d, &a) in partial.iter_mut().zip(src.iter()) {
                            *d += a * scale;
                        }
                    }
                    for (d, &a) in dst.iter_mut().zip(partial.iter()) {
                        *d += a;
                    }
                }
            }
        } else {
            x.fill(0.);
            for row in 0..n_rows {
                let dst = &mut x[row * 2048..][..2048];
                for rank in 0..8 {
                    let scale = ids[row * 16 + 8 + rank];
                    let src = &sc.out[(row * 8 + rank) * 2048..][..2048];
                    for (d, &a) in dst.iter_mut().zip(src.iter()) {
                        *d += a * scale;
                    }
                }
            }
        }
        #[cfg(feature = "qwen4")]
        if let (Some(s), Some(t), Some(tm), Some(t0)) = (sample, timing, t_merge, t_total) {
            let n = self.shared.n;
            s.merge_ns = tm.elapsed().as_nanos() as u64;
            s.total_ns = t0.elapsed().as_nanos() as u64;
            s.lanes = n as u32;
            s.work_min_ns = u64::MAX;
            for lane in 0..n {
                let w = t.work_ns[lane].load(Ordering::Relaxed);
                s.work_min_ns = s.work_min_ns.min(w);
                s.work_max_ns = s.work_max_ns.max(w);
                s.work_sum_ns += w;
                if lane > 0 {
                    let wk = t.wake_ns[lane].load(Ordering::Relaxed);
                    s.wake_max_ns = s.wake_max_ns.max(wk);
                    s.wake_sum_ns += wk;
                }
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
        assert_eq!(self.shared.n, 8);
        debug_assert_ne!(hot, 0);
        let main = hot.trailing_zeros() as usize;
        self.shared.rows_ready.store(false, Ordering::Relaxed);
        unsafe {
            *self.shared.rows.get() = None;
            *self.shared.task.get() = SharedTask::One(OneJob {
                prefetch: self.prefetch,
                weights,
                x: quant_fixed::<8>(&input[..2048]),
                route: input[2048..].try_into().unwrap(),
                hot,
                main_lane: main,
                timing: None,
            });
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        self.shared.dispatch(next);
        let rows = g.finish_hot();
        unsafe {
            *self.shared.rows.get() = Some(rows);
        }
        self.shared.rows_ready.store(true, Ordering::Release);
        unsafe {
            WakeByAddressAll((&self.shared.rows_ready as *const AtomicBool).cast());
        }
        unsafe {
            if let SharedTask::One(job) = &*self.shared.task.get() {
                let r = (*self.shared.rows.get()).as_deref();
                let dst = &mut (*self.shared.partials[main].get()).0;
                work_into(job, r, &self.shared.map, main, 8, dst);
            }
        }
        self.shared.wait_workers();
        unsafe {
            *self.shared.task.get() = SharedTask::Idle;
            *self.shared.rows.get() = None;
            for j in 0..2048 {
                let mut s = (*self.shared.partials[0].get()).0[j];
                for lane in 1..8 {
                    s += (*self.shared.partials[lane].get()).0[j];
                }
                out[j] = s;
            }
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn eval_masked(
        &self,
        weights: [Tensor; 3],
        input: &[f32; 2064],
        miss_mask: u8,
        out: &mut [[f32; 2048]; 8],
    ) {
        self.eval_masked_inner(weights, input, miss_mask, out, None);
    }
    #[cfg(feature = "qwen4")]
    pub fn eval_masked_profiled(
        &self,
        weights: [Tensor; 3],
        input: &[f32; 2064],
        miss_mask: u8,
        out: &mut [[f32; 2048]; 8],
    ) -> EvalSample {
        let mut s = EvalSample::default();
        self.eval_masked_inner(weights, input, miss_mask, out, Some(&mut s));
        s
    }
    #[cfg(feature = "qwen4")]
    fn eval_masked_inner(
        &self,
        weights: [Tensor; 3],
        input: &[f32; 2064],
        miss_mask: u8,
        out: &mut [[f32; 2048]; 8],
        sample: Option<&mut EvalSample>,
    ) {
        if miss_mask == 0 {
            return;
        }
        let t0 = sample.as_ref().map(|_| Instant::now());
        let mut ranks = [0u8; 8];
        let mut count = 0usize;
        for h in 0..8 {
            if (miss_mask & (1 << h)) != 0 {
                ranks[count] = h as u8;
                count += 1;
            }
        }
        let n = self.shared.n;
        let steal = self.steal_decode && count >= 2 && n >= 4;
        let (split, active) = if steal {
            (2, n)
        } else if count == 1 && n >= 4 {
            (4, 4)
        } else if count == 1 && n >= 2 {
            (2, 2)
        } else if (count == 2 || self.pairs) && 2 * count <= n {
            (2, 2 * count)
        } else {
            (1, count.min(n))
        };
        let x = quant_fixed::<8>(&input[..2048]);
        let timing = sample.as_ref().map(|_| WorkerTiming::new());
        let prep_ns = t0.map_or(0, |t| t.elapsed().as_nanos() as u64);
        unsafe {
            *self.shared.task.get() = SharedTask::Masked(MaskedJob {
                prefetch: self.prefetch,
                weights,
                x,
                route: input[2048..].try_into().unwrap(),
                ranks,
                count,
                split,
                active,
                steal,
                gu_cursor: AtomicUsize::new(0),
                dn_cursor: AtomicUsize::new(0),
                out_ptr: out.as_mut_ptr().cast::<f32>(),
                phase: std::array::from_fn(|_| AtomicUsize::new(0)),
                q_ready: std::array::from_fn(|_| AtomicBool::new(false)),
                pairs: self.pairs,
                timing: timing.clone(),
            });
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        let t_send = sample.as_ref().map(|_| Instant::now());
        self.shared.dispatch(next);
        let send_ns = t_send.map_or(0, |t| t.elapsed().as_nanos() as u64);
        unsafe {
            if let SharedTask::Masked(job) = &*self.shared.task.get() {
                work_masked(job, &self.shared.map, &self.shared.split_buf, 0);
            }
        }
        let t_recv = sample.as_ref().map(|_| Instant::now());
        self.shared.wait_workers();
        let recv_wait_ns = t_recv.map_or(0, |t| t.elapsed().as_nanos() as u64);
        if let (Some(s), Some(t), Some(t0)) = (sample, timing, t0) {
            s.total_ns = t0.elapsed().as_nanos() as u64;
            s.prep_ns = prep_ns;
            s.send_ns = send_ns;
            s.recv_wait_ns = recv_wait_ns;
            s.reduce_ns = 0;
            s.lanes = active as u32;
            s.work_min_ns = u64::MAX;
            for lane in 0..active {
                let w = t.work_ns[lane].load(Ordering::Relaxed);
                s.work_min_ns = s.work_min_ns.min(w);
                s.work_max_ns = s.work_max_ns.max(w);
                s.work_sum_ns += w;
                if lane > 0 {
                    let wk = t.wake_ns[lane].load(Ordering::Relaxed);
                    s.wake_max_ns = s.wake_max_ns.max(wk);
                    s.wake_sum_ns += wk;
                }
            }
        }
    }
    pub fn eval(&self, weights: [Tensor; 3], input: &[f32; 2064], out: &mut [f32; 2052]) {
        let n = self.shared.n;
        unsafe {
            *self.shared.task.get() = SharedTask::One(OneJob {
                prefetch: self.prefetch,
                weights,
                x: quant_fixed::<8>(&input[..2048]),
                route: input[2048..].try_into().unwrap(),
                hot: 0,
                main_lane: 0,
                timing: None,
            });
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        self.shared.dispatch(next);
        unsafe {
            if let SharedTask::One(job) = &*self.shared.task.get() {
                let dst = &mut (*self.shared.partials[0].get()).0;
                work_into(job, None, &self.shared.map, 0, n, dst);
            }
        }
        self.shared.wait_workers();
        unsafe {
            for j in 0..2048 {
                let mut s = (*self.shared.partials[0].get()).0[j];
                for lane in 1..n {
                    s += (*self.shared.partials[lane].get()).0[j];
                }
                out[j] = s;
            }
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn eval_profiled(
        &self,
        weights: [Tensor; 3],
        input: &[f32; 2064],
        out: &mut [f32; 2052],
    ) -> EvalSample {
        let n = self.shared.n;
        let t0 = Instant::now();
        let x = quant_fixed::<8>(&input[..2048]);
        let timing = WorkerTiming::new();
        let prep_ns = t0.elapsed().as_nanos() as u64;
        unsafe {
            *self.shared.task.get() = SharedTask::One(OneJob {
                prefetch: self.prefetch,
                weights,
                x,
                route: input[2048..].try_into().unwrap(),
                hot: 0,
                main_lane: 0,
                timing: Some(timing.clone()),
            });
        }
        let next = self.epoch.get() + 1;
        self.epoch.set(next);
        let t_send = Instant::now();
        self.shared.dispatch(next);
        let send_ns = t_send.elapsed().as_nanos() as u64;
        unsafe {
            if let SharedTask::One(job) = &*self.shared.task.get() {
                let dst = &mut (*self.shared.partials[0].get()).0;
                work_into(job, None, &self.shared.map, 0, n, dst);
            }
        }
        let t_recv = Instant::now();
        self.shared.wait_workers();
        let recv_wait_ns = t_recv.elapsed().as_nanos() as u64;
        let t_red = Instant::now();
        unsafe {
            for j in 0..2048 {
                let mut s = (*self.shared.partials[0].get()).0[j];
                for lane in 1..n {
                    s += (*self.shared.partials[lane].get()).0[j];
                }
                out[j] = s;
            }
        }
        let reduce_ns = t_red.elapsed().as_nanos() as u64;
        let mut sample = EvalSample {
            total_ns: t0.elapsed().as_nanos() as u64,
            prep_ns,
            send_ns,
            recv_wait_ns,
            reduce_ns,
            wake_max_ns: 0,
            wake_sum_ns: 0,
            work_min_ns: u64::MAX,
            work_max_ns: 0,
            work_sum_ns: 0,
            lanes: n as u32,
        };
        for lane in 0..n {
            let w = timing.work_ns[lane].load(Ordering::Relaxed);
            sample.work_min_ns = sample.work_min_ns.min(w);
            sample.work_max_ns = sample.work_max_ns.max(w);
            sample.work_sum_ns += w;
            if lane > 0 {
                let wk = timing.wake_ns[lane].load(Ordering::Relaxed);
                sample.wake_max_ns = sample.wake_max_ns.max(wk);
                sample.wake_sum_ns += wk;
            }
        }
        sample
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
        // Also test prefetch distances 2048, 4096, 8192, 16384 on 8 threads (single-layer sweep).
        let x_b = quant(&inputs[0][..2048]);
        let w_q4k = weights.experts[8][0];
        let w_q5k = weights.experts[8][2];
        let w_iq4 = weights.experts[0][0];
        let h_b = quant(&inputs[0][..512]);
        for (name, t, xb, m, n) in [
            ("IQ4_XS gate", w_iq4, &x_b[..], 512usize, 8usize),
            ("Q4_K   gate", w_q4k, &x_b[..], 512, 8),
            ("Q5_K   down", w_q5k, &h_b[..], 2048, 2),
        ] {
            let sz = t.len / 256;
            let mut out_v = vec![0f32; m];
            let mut res = Vec::new();
            for dist in [0usize, 2048, 4096, 8192, 16384] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t0 = Instant::now();
                    for e in 0..16 {
                        let w = &t.bytes(&weights.body)[e * sz..(e + 1) * sz];
                        match (t.kind, n, dist) {
                            (23, 8, 0) => project_dist::<23, 8, 0, 0>(w, xb, &mut out_v),
                            (23, 8, 2048) => project_dist::<23, 8, _MM_HINT_T0, 2048>(w, xb, &mut out_v),
                            (23, 8, 4096) => project_dist::<23, 8, _MM_HINT_T0, 4096>(w, xb, &mut out_v),
                            (23, 8, 8192) => project_dist::<23, 8, _MM_HINT_T0, 8192>(w, xb, &mut out_v),
                            (23, 8, 16384) => project_dist::<23, 8, _MM_HINT_T0, 16384>(w, xb, &mut out_v),
                            (12, 8, 0) => project_dist::<12, 8, 0, 0>(w, xb, &mut out_v),
                            (12, 8, 2048) => project_dist::<12, 8, _MM_HINT_T0, 2048>(w, xb, &mut out_v),
                            (12, 8, 4096) => project_dist::<12, 8, _MM_HINT_T0, 4096>(w, xb, &mut out_v),
                            (12, 8, 8192) => project_dist::<12, 8, _MM_HINT_T0, 8192>(w, xb, &mut out_v),
                            (12, 8, 16384) => project_dist::<12, 8, _MM_HINT_T0, 16384>(w, xb, &mut out_v),
                            (13, 2, 0) => project_dist::<13, 2, 0, 0>(w, xb, &mut out_v),
                            (13, 2, 2048) => project_dist::<13, 2, _MM_HINT_T0, 2048>(w, xb, &mut out_v),
                            (13, 2, 4096) => project_dist::<13, 2, _MM_HINT_T0, 4096>(w, xb, &mut out_v),
                            (13, 2, 8192) => project_dist::<13, 2, _MM_HINT_T0, 8192>(w, xb, &mut out_v),
                            (13, 2, 16384) => project_dist::<13, 2, _MM_HINT_T0, 16384>(w, xb, &mut out_v),
                            _ => unreachable!(),
                        }
                        std::hint::black_box(&out_v);
                    }
                    best = best.min(t0.elapsed().as_secs_f64() * 1000. / 16.);
                }
                res.push(format!("{dist}B:{best:.3}ms"));
            }
            println!("prefetch dist {name}: {}", res.join(" | "));
        }
    }

    #[cfg(feature = "qwen4")]
    #[test]
    #[ignore = "CPU-only row-parallel eval_masked parity and scaling benchmark"]
    fn bench_eval_masked() {
        use std::path::PathBuf;
        let body = PathBuf::from(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap());
        let table = PathBuf::from(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap());
        let weights = crate::qwen4::Weights::open(&body, &table).unwrap();
        let pool = Pool::new(weights.body.clone(), 8);
        let layers = &weights.experts[..32];
        let mut inputs = Vec::new();
        for layer in 0..32 {
            let mut row = [0f32; 2064];
            for (k, x) in row[..2048].iter_mut().enumerate() {
                *x = ((k + 71 * layer) as f32 * 0.0123).cos();
            }
            for rank in 0..8 {
                row[2048 + rank] = ((layer * 53 + rank * 37) % 256) as f32;
                row[2056 + rank] = (8 - rank) as f32 / 36.;
            }
            inputs.push(row);
        }
        // Verify bit-exact parity for every split size: mask + !mask vs full eval
        for mask in [0b0000_0001u8, 0b0000_0011, 0b0000_0111, 0b0000_1111, 0b0101_0101, 0xff] {
            for layer in [0usize, 8] {
                let mut full = [0f32; 2052];
                let mut a = [[0f32; 2048]; 8];
                let mut b = [[0f32; 2048]; 8];
                pool.eval(layers[layer], &inputs[layer], &mut full);
                pool.eval_masked(layers[layer], &inputs[layer], mask, &mut a);
                pool.eval_masked(layers[layer], &inputs[layer], !mask, &mut b);
                let mut diff = 0usize;
                for i in 0..2048 {
                    let mut s = 0f32;
                    for h in 0..8 {
                        s += if (mask & (1 << h)) != 0 { a[h][i] } else { b[h][i] };
                    }
                    if s.to_bits() != full[i].to_bits() {
                        diff += 1;
                    }
                }
                assert_eq!(diff, 0, "mask={mask:#x} layer={layer} diff_bits={diff}");
            }
        }
        let mut dst = [0f32; 2052];
        for (j, inp) in inputs.iter().enumerate() {
            pool.eval(layers[j], inp, &mut dst);
        }
        let mut ranks_dst = [[0f32; 2048]; 8];
        for misses in [0u8, 1, 2, 3, 4, 6, 8] {
            let mask = if misses == 8 { 0xff } else { (1u8 << misses) - 1 };
            let mut times = Vec::new();
            for _ in 0..7 {
                let t0 = Instant::now();
                for layer in 0..32 {
                    pool.eval_masked(layers[layer], &inputs[layer], mask, &mut ranks_dst);
                }
                times.push(t0.elapsed().as_secs_f64() * 1000.);
            }
            times.sort_by(f64::total_cmp);
            println!("eval_masked {misses}/8 misses (32 layers): median {:.2} ms/step", times[3]);
        }
    }

    #[cfg(feature = "qwen4")]
    #[test]
    #[ignore = "CPU-only pool wake/thread diagnostic"]
    fn bench_pool_diag() {
        use std::path::PathBuf;
        let body = PathBuf::from(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap());
        let table = PathBuf::from(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap());
        let weights = crate::qwen4::Weights::open(&body, &table).unwrap();
        let layers = &weights.experts[..32];
        let mut inputs = Vec::new();
        for step in 0..8 {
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
        let mut dst = [0f32; 2052];
        // Warm once
        let warm_pool = Pool::new(weights.body.clone(), 8);
        for (j, inp) in inputs.iter().enumerate() {
            warm_pool.eval(layers[j % layers.len()], inp, &mut dst);
        }
        drop(warm_pool);

        // Measure pure DRAM sequential read ceiling over the exact same 460 MiB slices
        for n_thr in [1usize, 4, 8] {
            let map = weights.body.clone();
            let ranges: Vec<(usize, usize)> = (0..32)
                .flat_map(|l| {
                    let row = &inputs[64 + l];
                    let ex = layers[l];
                    (0..8).flat_map(move |r| {
                        let id = row[2048 + r] as usize;
                        ex.into_iter().map(move |t| {
                            let sz = t.len / 256;
                            (t.start + id * sz, sz)
                        })
                    })
                })
                .collect();
            let total_bytes: usize = ranges.iter().map(|(_, s)| *s).sum();
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = Instant::now();
                thread::scope(|sc| {
                    for tid in 0..n_thr {
                        let m = &map;
                        let rs = &ranges;
                        sc.spawn(move || {
                            let mut acc = unsafe { _mm256_setzero_si256() };
                            let bytes = m.bytes();
                            for idx in (tid..rs.len()).step_by(n_thr) {
                                let (off, sz) = rs[idx];
                                let p = unsafe { bytes.as_ptr().add(off) };
                                let mut k = 0;
                                while k + 64 <= sz {
                                    unsafe {
                                        let a = _mm256_loadu_si256(p.add(k).cast());
                                        let b = _mm256_loadu_si256(p.add(k + 32).cast());
                                        acc = _mm256_xor_si256(acc, _mm256_add_epi64(a, b));
                                    }
                                    k += 64;
                                }
                            }
                            std::hint::black_box(acc);
                        });
                    }
                });
                best = best.min(t0.elapsed().as_secs_f64() * 1000.);
            }
            println!(
                "DRAM ceiling ({n_thr} thr, {:.1} MiB): {best:.2} ms/step ({:.2} GiB/s = {:.2} GB/s)",
                total_bytes as f64 / 1048576.,
                total_bytes as f64 / 1048576. / (best / 1000.) / 1024.,
                total_bytes as f64 / (best * 1e6)
            );
        }

        for threads in [4usize, 6, 7, 8] {
            let pool = Pool::new(weights.body.clone(), threads);
            // Warmup 2 steps
            for j in 0..64 {
                pool.eval(layers[j % 32], &inputs[j], &mut dst);
            }
            let mut tot_ns = 0u64;
            let mut send_ns = 0u64;
            let mut recv_ns = 0u64;
            let mut wake_max = 0u64;
            let mut wake_sum = 0u64;
            let mut work_min = 0u64;
            let mut work_max = 0u64;
            let mut work_sum = 0u64;
            let steps = 6u64;
            let calls = steps * 32;
            for j in 64..(64 + calls as usize) {
                let s = pool.eval_profiled(layers[j % 32], &inputs[j], &mut dst);
                tot_ns += s.total_ns;
                send_ns += s.send_ns;
                recv_ns += s.recv_wait_ns;
                wake_max += s.wake_max_ns;
                wake_sum += s.wake_sum_ns;
                work_min += s.work_min_ns;
                work_max += s.work_max_ns;
                work_sum += s.work_sum_ns;
            }
            let d = steps as f64 * 1e6;
            println!(
                "threads={threads}: total={:.2} ms/step | send={:.2} recv={:.2} | work min/mean/max={:.2}/{:.2}/{:.2} ms/step | wake mean/max={:.1}/{:.1} us/layer",
                tot_ns as f64 / d,
                send_ns as f64 / d,
                recv_ns as f64 / d,
                work_min as f64 / d,
                work_sum as f64 / (threads as f64 * d),
                work_max as f64 / d,
                wake_sum as f64 / ((threads - 1) as f64 * calls as f64 * 1e3),
                wake_max as f64 / (calls as f64 * 1e3),
            );
        }
    }

    #[cfg(feature = "qwen4")]
    #[test]
    #[ignore = "requires WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE"]
    fn bench_adjacent_groups() {
        let body = std::path::PathBuf::from(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap());
        let table = std::path::PathBuf::from(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap());
        let weights = crate::qwen4::Weights::open(&body, &table).unwrap();
        let mut pool = Pool::new(weights.body.clone(), 8);
        for n in [128usize, 256] {
            let x: Vec<_> = (0..n * 2048).map(|i| (0.0021 * i as f32).cos()).collect();
            let mut ids = vec![0.; n * 16];
            for (row, choices) in ids.chunks_exact_mut(16).enumerate() {
                // Four frequent, two medium, two infrequent ranks per row.
                for rank in 0..8 {
                    choices[rank] = match rank {
                        0..=3 => (row * 7 + rank) % 32,
                        4..=5 => 32 + (row * 11 + rank) % 64,
                        _ => 96 + (row * 13 + rank) % 160,
                    } as f32;
                }
            }
            let present: [u64; 256] = std::array::from_fn(|i| u64::from(i < 18 || i % 15 == 0));
            let mut times = [Vec::new(), Vec::new()];
            let mut wins = 0;
            for pair in 0..10 {
                let mut ms = [0.; 2];
                for layer in [0, 8, 16, 24] {
                    let mut reference = None;
                    for pass in 0..2 {
                        let side = (pass + pair) % 2;
                        pool.adjacent_groups = side == 1;
                        let start = Instant::now();
                        let (_, _, _, y) = pool.batch_masked_ranks(
                            weights.experts[layer],
                            &x,
                            &ids,
                            &present,
                            None,
                        );
                        ms[side] += start.elapsed().as_secs_f64() * 250.;
                        let bits = y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                        assert!(reference.get_or_insert_with(|| bits.clone()) == &bits);
                    }
                }
                if pair >= 2 {
                    wins += usize::from(ms[1] < ms[0]);
                    for i in 0..2 {
                        times[i].push(ms[i]);
                    }
                }
            }
            let med = times.map(|mut a| {
                a.sort_by(f64::total_cmp);
                (a[3] + a[4]) * 0.5
            });
            println!(
                "n={n} median ms/layer size {:.3} adjacent {:.3} wins {wins}/8",
                med[0], med[1]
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
        let mut pool = Pool::new(weights.body.clone(), 8);
        pool.single_pass = false;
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
