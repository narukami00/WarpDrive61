use crate::gpu::{Gpu, Ptr};
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

pub struct Vocab {
    pub tokens: Vec<String>,
    ids: HashMap<String, u32>,
    ranks: HashMap<(u32, u32), (u32, u32)>,
}
impl Vocab {
    fn new(tokens: Vec<String>, merges: Vec<String>) -> Self {
        assert_eq!(tokens.len(), 262144);
        assert_eq!(tokens[238], "<0x00>");
        let ids: HashMap<_, _> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if let (Some(&x), Some(&y), Some(&z)) =
                    (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}")))
                {
                    ranks.insert((x, y), (i as u32, z));
                }
            }
        }
        Self { tokens, ids, ranks }
    }
    pub fn encode(&self, s: &str) -> Vec<u32> {
        let mut v = Vec::new();
        for c in s.replace(' ', "▁").chars() {
            let mut buf = [0; 4];
            let charstr = &*c.encode_utf8(&mut buf);
            if let Some(&i) = self.ids.get(charstr) {
                v.push(i)
            } else {
                v.extend(charstr.bytes().map(|b| 238 + b as u32))
            }
        }
        let n = v.len();
        if n == 0 {
            return v;
        }
        let mut prev: Vec<_> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let add = |h: &mut BinaryHeap<_>, i: usize, j: usize, v: &[u32]| {
            if i < n && j < n {
                if let Some(&(r, k)) = self.ranks.get(&(v[i], v[j])) {
                    h.push(Reverse((r, i, j, k, v[i], v[j])));
                }
            }
        };
        for (i, &j) in next.iter().enumerate() {
            add(&mut heap, i, j, &v)
        }
        while let Some(Reverse((_, i, j, k, a, b))) = heap.pop() {
            if v[i] != a || v[j] != b || next[i] != j {
                continue;
            }
            v[i] = k;
            v[j] = u32::MAX;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i
            }
            add(&mut heap, prev[i], i, &v);
            add(&mut heap, i, next[i], &v);
        }
        v.retain(|&i| i != u32::MAX);
        v
    }
    pub fn turn(&self, s: &str, first: bool) -> Vec<u32> {
        let mut v = if first { vec![2] } else { vec![106, 107] };
        v.push(105);
        v.extend(self.encode("user\n"));
        v.extend(self.encode(s.trim()));
        v.extend([106, 107, 105]);
        v.extend(self.encode("model\n"));
        v
    }
    pub fn bytes(&self, i: u32) -> Vec<u8> {
        if (238..494).contains(&i) {
            vec![(i - 238) as u8]
        } else {
            self.tokens[i as usize].replace('▁', " ").into_bytes()
        }
    }
}
type Reader = BufReader<File>;
fn read<const N: usize>(f: &mut Reader) -> [u8; N] {
    let mut b = [0; N];
    f.read_exact(&mut b).expect("truncated GGUF");
    b
}
fn u32le(f: &mut Reader) -> u32 {
    u32::from_le_bytes(read(f))
}
fn len(f: &mut Reader) -> usize {
    u64::from_le_bytes(read(f)) as usize
}
fn string(f: &mut Reader) -> String {
    let n = len(f);
    assert!(n < 16777216);
    let mut b = vec![0; n];
    f.read_exact(&mut b).unwrap();
    String::from_utf8(b).unwrap()
}
fn skip(f: &mut Reader, t: u32, n: usize) {
    match t {
        8 => {
            for _ in 0..n {
                let k = len(f);
                f.seek_relative(k as i64).unwrap();
            }
        }
        9 => {
            for _ in 0..n {
                let a = u32le(f);
                let k = len(f);
                skip(f, a, k)
            }
        }
        _ => {
            let size = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t as usize];
            f.seek_relative((size * n) as i64).unwrap();
        }
    }
}
pub struct Tensor {
    pub cols: u32,
    pub rows: u32,
    pub kind: u32,
    pub p: Ptr,
}
pub struct Model {
    pub vocab: Vocab,
    pub tensors: HashMap<String, Tensor>,
    pub ple: Vec<u8>,
}
pub const PLE_ROW: usize = 42 * 210;
impl Model {
    pub fn get(&self, key: &str) -> &Tensor {
        &self.tensors[&format!("{key}.weight")]
    }
    pub fn load(path: &Path, gpu: &mut Gpu) -> Self {
        let mut f = BufReader::with_capacity(
            1024 * 1024,
            File::open(path).expect("cannot open Gemma GGUF"),
        );
        assert_eq!(&read::<4>(&mut f), b"GGUF");
        assert_eq!(u32le(&mut f), 3);
        let (nt, nm) = (len(&mut f), len(&mut f));
        let (mut tokens, mut merges) = (vec![], vec![]);
        for _ in 0..nm {
            let k = string(&mut f);
            let t = u32le(&mut f);
            match k.as_str() {
                "general.architecture" => assert_eq!(string(&mut f), "gemma4"),
                "gemma4.block_count" => assert_eq!(u32le(&mut f), 42),
                "gemma4.attention.shared_kv_layers" => assert_eq!(u32le(&mut f), 18),
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" => {
                    assert_eq!(t, 9);
                    assert_eq!(u32le(&mut f), 8);
                    let v = (0..len(&mut f)).map(|_| string(&mut f)).collect();
                    if k.ends_with("tokens") {
                        tokens = v
                    } else {
                        merges = v
                    }
                }
                _ => skip(&mut f, t, 1),
            }
        }
        let mut entries = Vec::new();
        for _ in 0..nt {
            let name = string(&mut f);
            let nd = u32le(&mut f);
            assert!((1..=2).contains(&nd));
            let cols = len(&mut f);
            let rows = if nd == 2 { len(&mut f) } else { 1 };
            let kind = u32le(&mut f);
            let off = len(&mut f);
            entries.push((off, name, cols, rows, kind));
        }
        let base = (f.stream_position().unwrap() + 31) & !31;
        let vocab = Vocab::new(tokens, merges);
        entries.sort_unstable();
        let mut tensors = HashMap::new();
        let mut ple = vec![];
        let scratch = gpu.alloc(32 << 20);
        let mut buf = vec![0; 64 << 20];
        for (off, name, cols, rows, kind) in entries {
            f.seek(SeekFrom::Start(base + off as u64)).unwrap();
            assert!(cols <= 10752 && rows <= 262144 && cols > 0 && rows > 0);
            let count = cols * rows;
            if name == "per_layer_token_embd.weight" {
                assert_eq!((cols, rows, kind), (10752, 262144, 14));
                ple.resize(PLE_ROW * rows, 0);
                f.read_exact(&mut ple).unwrap();
                continue;
            }
            let bytes = match kind {
                0 => count * 4,
                30 => count * 2,
                12 => count / 32 * 20 + count / 256 * 20,
                14 => count / 16 * 14 + count / 256 * 18,
                _ => panic!("unsupported tensor {name} type {kind}"),
            };
            let p = gpu.alloc(bytes);
            if kind == 12 || kind == 14 {
                assert_eq!(cols % 256, 0);
                let bs = if kind == 12 { 144 } else { 210 };
                let mut offset = 0;
                while offset < count {
                    let n = (count - offset).min(256 * 131072);
                    let src = &mut buf[..n / 256 * bs];
                    f.read_exact(src).unwrap();
                    gpu.upload(scratch, src);
                    gpu.launch(
                        if kind == 12 { "pack4" } else { "pack6" },
                        (n / 256) as u32,
                        1,
                        64,
                        &mut [scratch, p, offset as u64, count as u64],
                    );
                    gpu.sync();
                    offset += n;
                }
            } else {
                let src = &mut buf[..bytes];
                f.read_exact(src).unwrap();
                gpu.upload(p, src);
            }
            tensors.insert(
                name,
                Tensor {
                    cols: cols as u32,
                    rows: rows as u32,
                    kind,
                    p,
                },
            );
        }
        assert!(!ple.is_empty());
        let model = Self {
            vocab,
            tensors,
            ple,
        };
        let verify = |key: &str, cols, rows, kind| {
            let w = model.get(key);
            assert_eq!(
                (w.cols, w.rows, w.kind),
                (cols, rows, kind),
                "Unexpected tensor {key}"
            );
        };
        verify("output_norm", 2560, 1, 0);
        verify("rope_freqs", 256, 1, 0);
        verify("token_embd", 2560, 262144, 14);
        verify("per_layer_model_proj", 2560, 10752, 30);
        verify("per_layer_proj_norm", 256, 1, 0);
        for i in 0..42 {
            for key in [
                "attn_norm",
                "ffn_norm",
                "post_norm",
                "post_ffw_norm",
                "post_attention_norm",
            ] {
                verify(&format!("blk.{i}.{key}"), 2560, 1, 0);
            }
            for key in ["attn_k_norm", "attn_q_norm"] {
                verify(
                    &format!("blk.{i}.{key}"),
                    if i % 6 == 5 { 512 } else { 256 },
                    1,
                    0,
                );
            }
            verify(&format!("blk.{i}.layer_output_scale"), 1, 1, 0);
        }
        model
    }
}
