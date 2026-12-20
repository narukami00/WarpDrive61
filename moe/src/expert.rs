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
fn quant(x: &[f32]) -> Vec<Block> {
    x.as_chunks::<256>()
        .0
        .iter()
        .map(|a| {
            let peak = a.iter().fold(0f32, |s, v| s.max(v.abs()));
            let mul = if peak > 0. { 127. / peak } else { 0. };
            let mut b = Block {
                q: [0; 256],
                sum: [0; 16],
                d: peak / 127.,
            };
            for (j, t) in a.as_chunks::<16>().0.iter().enumerate() {
                let mut sum = 0;
                for (i, v) in t.iter().enumerate() {
                    let q = (v * mul).round_ties_even() as i8;
                    b.q[j * 16 + i] = q;
                    sum += q as i16;
                }
                b.sum[j] = sum;
            }
            b
        })
        .collect()
}
#[inline(always)]
unsafe fn hsum(x: __m256i) -> i32 {
    let t = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    let t = _mm_add_epi32(t, _mm_srli_si128::<8>(t));
    _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_srli_si128::<4>(t)))
}
#[inline(always)]
unsafe fn dot<const K: usize>(w: *const u8, b: &Block) -> f32 {
    let mut acc = _mm256_setzero_si256();
    let mut sub = 0;
    let mask = _mm256_set1_epi8(15);
    if K == 14 {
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
            let a = *w.add(192 + j * 2) as i8 as i16;
            let c = *w.add(193 + j * 2) as i8 as i16;
            let scale = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_set1_epi16(a)),
                _mm_set1_epi16(c),
            );
            let x = _mm256_load_si256(b.q.as_ptr().add(j * 32).cast());
            let pair = _mm256_maddubs_epi16(_mm256_or_si256(lo, hi), x);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pair, scale));
            sub += a as i32 * b.sum[j * 2] as i32 + c as i32 * b.sum[j * 2 + 1] as i32;
        }
        return (hsum(acc) - 32 * sub) as f32
            * half(w.add(208).cast::<u16>().read_unaligned())
            * b.d;
    }
    let a = w.add(4);
    for j in 0..8 {
        let sc = if j < 4 {
            *a.add(j) & 63
        } else {
            (*a.add(j + 4) & 15) | ((*a.add(j - 4) >> 6) << 4)
        };
        let z = if j < 4 {
            *a.add(j + 4) & 63
        } else {
            (*a.add(j + 4) >> 4) | ((*a.add(j) >> 6) << 4)
        };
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
        let x = _mm256_load_si256(b.q.as_ptr().add(j * 32).cast());
        let pair = _mm256_maddubs_epi16(q, x);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pair, _mm256_set1_epi16(sc as i16)));
        sub += (b.sum[2 * j] + b.sum[2 * j + 1]) as i32 * z as i32;
    }
    let d = half(w.cast::<u16>().read_unaligned());
    let m = half(w.add(2).cast::<u16>().read_unaligned());
    (hsum(acc) as f32 * d - sub as f32 * m) * b.d
}
fn project<const K: usize, const N: usize>(w: &[u8], x: &[Block], out: &mut [f32]) {
    let bytes = match K {
        12 => 144,
        13 => 176,
        14 => 210,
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
                v += dot::<K>(w.as_ptr().add((i * N + j) * bytes), b);
            }
        }
        *o = v;
    }
}
fn mv<const N: usize>(t: Tensor, map: &Map, id: usize, x: &[Block], out: &mut [f32]) {
    let size = t.len / 256;
    let w = &t.bytes(map)[id * size..(id + 1) * size];
    match t.kind {
        12 => project::<12, N>(w, x, out),
        13 => project::<13, N>(w, x, out),
        14 => project::<14, N>(w, x, out),
        _ => unreachable!(),
    }
}
struct Job {
    weights: [Tensor; 3],
    x: Vec<Block>,
    route: [f32; 16],
}
fn work(job: &Job, map: &Map, lane: usize, n: usize) -> Box<[f32; 2048]> {
    let mut sum = Box::new([0.; 2048]);
    let mut gate = [0.; 512];
    let mut up = [0.; 512];
    let mut down = [0.; 2048];
    for h in (lane..8).step_by(n) {
        let id = job.route[h] as usize;
        mv::<8>(job.weights[0], map, id, &job.x, &mut gate);
        mv::<8>(job.weights[1], map, id, &job.x, &mut up);
        for i in 0..512 {
            gate[i] = gate[i] / (1. + (-gate[i]).exp()) * up[i];
        }
        let hidden = quant(&gate);
        mv::<2>(job.weights[2], map, id, &hidden, &mut down);
        for i in 0..2048 {
            sum[i] += down[i] * job.route[8 + h];
        }
    }
    sum
}
type Worker = (Sender<Arc<Job>>, Receiver<Box<[f32; 2048]>>);
pub struct Pool {
    map: Arc<Map>,
    threads: Vec<Worker>,
}
impl Pool {
    pub fn new(map: Arc<Map>, n: usize) -> Self {
        assert!((1..=8).contains(&n));
        let threads = (1..n)
            .map(|i| {
                let (tx, rx) = mpsc::channel::<Arc<Job>>();
                let (ret, done) = mpsc::channel();
                let model = map.clone();
                thread::spawn(move || {
                    while let Ok(job) = rx.recv() {
                        if ret.send(work(&job, &model, i, n)).is_err() {
                            break;
                        }
                    }
                });
                (tx, done)
            })
            .collect();
        Self { map, threads }
    }
    pub fn eval(&self, weights: [Tensor; 3], input: &[f32; 2064], out: &mut [f32; 2052]) {
        let job = Arc::new(Job {
            weights,
            x: quant(&input[..2048]),
            route: input[2048..].try_into().unwrap(),
        });
        for (tx, _) in &self.threads {
            tx.send(job.clone()).unwrap();
        }
        let mut v = work(&job, &self.map, 0, self.threads.len() + 1);
        for (_, rx) in &self.threads {
            let a = rx.recv().unwrap();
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
    fn scalar<const K: usize>(w: &[u8], b: &Block) -> f32 {
        let mut ans = 0.;
        for i in 0..256 {
            let value = if K == 14 {
                let half = i / 128;
                let j = i % 128 / 32;
                let l = i % 32;
                let lo = (w[64 * half + 32 * (j % 2) + l] >> (4 * (j / 2))) & 15;
                let hi = (w[128 + half * 32 + l] >> (2 * j)) & 3;
                (lo as i32 + hi as i32 * 16 - 32) as f32 * w[192 + i / 16] as i8 as f32 / 1024.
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
                (lo + 16 * hi) as f32 * scale as f32 / 1024. - bias as f32 / 512.
            };
            ans += value * b.q[i] as f32;
        }
        ans * b.d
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
                    _ => 210,
                }
            ];
            w.iter_mut().for_each(|v| *v = byte());
            if K == 14 {
                w[208..].copy_from_slice(&0x1400u16.to_le_bytes());
            } else {
                w[..2].copy_from_slice(&0x1400u16.to_le_bytes());
                w[2..4].copy_from_slice(&0x1800u16.to_le_bytes());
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
            assert!((a - expected).abs() < 0.02, "{K}: {a} vs {expected}");
        }
    }
    #[test]
    fn compressed_dots() {
        check::<12>();
        check::<13>();
        check::<14>();
    }
    #[test]
    fn zero_block() {
        let b = quant(&[0.; 256]);
        assert_eq!(b[0].q, [0; 256]);
        assert_eq!(b[0].d, 0.);
    }
}
