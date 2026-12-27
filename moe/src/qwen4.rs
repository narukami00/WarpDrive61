//! Qwen4 text GGUF v3. Inspection works without CUDA.
//! Each entry retains its source shard. The PLE table stays on a separate
//! drive and is never copied into a contiguous host buffer.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read, Seek},
    path::Path,
};

#[cfg(feature = "qwen4")]
pub mod decode;
pub mod reference;

type Result<T> = io::Result<T>;
fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_owned())
}
fn require(ok: bool, msg: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid(msg))
    }
}
struct Reader<R>(R);
impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut b = [0; N];
        self.0.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn text(&mut self) -> Result<String> {
        let n = self.u64()?;
        require(n <= 1048576, "oversized string")?;
        let mut b = vec![0; n as usize];
        self.0.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|_| invalid("invalid UTF-8"))
    }
    fn scalar(&mut self, t: u32) -> Result<u64> {
        match t {
            0 | 1 | 7 => Ok(self.bytes::<1>()?[0] as u64),
            2 | 3 => Ok(u16::from_le_bytes(self.bytes()?) as u64),
            4..=6 => Ok(self.u32()? as u64),
            10..=12 => self.u64(),
            _ => Err(invalid("unsupported metadata type")),
        }
    }
}
#[derive(Debug)]
struct Tensor {
    shape: Vec<u64>,
    kind: u32,
    offset: u64,
    bytes: u64,
}
fn size(kind: u32, dims: &[u64]) -> Result<u64> {
    let (block, bytes) = match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        8 => (32, 34),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        20 => (32, 18),
        23 => (256, 136),
        _ => return Err(invalid(&format!("unsupported GGML type {kind}"))),
    };
    require(
        !dims.is_empty() && !dims.contains(&0) && dims[0] % block == 0,
        "invalid GGML row",
    )?;
    dims[1..]
        .iter()
        .try_fold(dims[0] / block, |a, &b| a.checked_mul(b))
        .and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| invalid("tensor size overflow"))
}
/// Text-only single-turn encoding. Delimiters are control IDs, while
/// control-looking strings inside user content use ordinary BPE merges.
pub struct ChatTokens(crate::token::Tokenizer);
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effort {
    Off,
    Low,
    High,
    ExtraHigh,
}
impl ChatTokens {
    fn from_directory(d: Directory) -> Result<Self> {
        require(
            d.tokens.len() == 248320 && !d.merges.is_empty(),
            "wrong vocabulary size",
        )?;
        for (id, s) in [
            (248045, "<|im_start|>"),
            (248046, "<|im_end|>"),
            (248058, "<tool_call>"),
            (248059, "</tool_call>"),
            (248068, "<think>"),
            (248069, "</think>"),
        ] {
            require(d.tokens[id] == s, "wrong control IDs")?;
        }
        Ok(Self(crate::token::Tokenizer::new(d.tokens, d.merges)))
    }
    pub fn single_turn(&self, user: &str, effort: Effort) -> Vec<u32> {
        let level = match effort {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::ExtraHigh => "xhigh",
        };
        let mut ids = vec![248045, 8678, 198];
        ids.extend(
            self.0
                .encode(&format!("Reasoning effort is set to {level}.")),
        );
        ids.extend([248046, 198, 248045, 846, 198]);
        ids.extend(self.0.encode(user));
        ids.extend([248046, 198, 248045, 74455, 198, 248068]);
        if effort == Effort::Off {
            ids.push(248069);
        }
        ids
    }
}
struct Directory {
    tokens: Vec<String>,
    merges: Vec<String>,
    entries: BTreeMap<String, Tensor>,
    fields: BTreeMap<String, Vec<u64>>,
}
impl Directory {
    fn read<R: Read + Seek>(input: R, index: u64, file_len: u64) -> Result<Self> {
        let mut r = Reader(input);
        require(
            r.bytes::<4>()? == *b"GGUF" && r.u32()? == 3,
            "expected GGUF v3",
        )?;
        let nt = r.u64()?;
        let nm = r.u64()?;
        require(
            nt == if index == 0 { 911 } else { 1 },
            "unexpected Q4_K_S tensor count",
        )?;
        require(nm <= 4096, "too many metadata entries")?;
        let mut tokens = vec![];
        let mut merges = vec![];
        let mut fields = BTreeMap::new();
        let mut arch = false;
        for _ in 0..nm {
            let key = r.text()?;
            let t = r.u32()?;
            let vals = match t {
                8 => {
                    let s = r.text()?;
                    if key == "general.architecture" {
                        arch = s == "qwen4exp";
                    }
                    if key == "tokenizer.ggml.pre" {
                        require(s == "qwen4", "wrong tokenizer")?;
                    }
                    vec![]
                }
                9 => {
                    let item = r.u32()?;
                    let n = r.u64()?;
                    require(n <= 1_000_000, "metadata array too long")?;
                    let mut a = vec![];
                    let mut budget = 32usize << 20;
                    let mut strings = match key.as_str() {
                        "tokenizer.ggml.tokens" => Some(&mut tokens),
                        "tokenizer.ggml.merges" => Some(&mut merges),
                        _ => None,
                    };
                    for _ in 0..n {
                        if let Some(dest) = strings.as_mut() {
                            require(item == 8 && n <= 500000, "unexpected BPE array")?;
                            let s = r.text()?;
                            budget = budget
                                .checked_sub(s.len())
                                .ok_or_else(|| invalid("BPE data too large"))?;
                            dest.push(s);
                        } else if item == 8 {
                            let len = r.u64()?;
                            require(len <= 1048576, "token too long")?;
                            io::copy(&mut r.0.by_ref().take(len), &mut io::sink())
                                .and_then(|k| require(k == len, "truncated array"))?;
                        } else {
                            let x = r.scalar(item)?;
                            if key.starts_with("qwen4exp.") {
                                a.push(x);
                            }
                        }
                    }
                    a
                }
                _ => vec![r.scalar(t)?],
            };
            require(fields.insert(key, vals).is_none(), "duplicate metadata")?;
        }
        let get = |k: &str| fields.get(k).and_then(|v| v.first()).copied();
        require(
            get("split.no") == Some(index)
                && get("split.count") == Some(2)
                && get("split.tensors.count") == Some(912),
            "wrong shard pair",
        )?;
        require(
            get("general.alignment").unwrap_or(32) == 32,
            "unexpected alignment",
        )?;
        if index == 0 {
            require(arch, "expected qwen4exp")?;
            for (key, value) in [
                ("block_count", 41),
                ("nextn_predict_layers", 1),
                ("embedding_length", 2048),
                ("expert_count", 256),
                ("expert_used_count", 8),
                ("hyper_connection.count", 4),
                ("attention.indexer.top_k", 2048),
                ("ple.ngram_size", 3),
            ] {
                require(get(&format!("qwen4exp.{key}")) == Some(value), key)?;
            }
        }
        let mut entries = BTreeMap::new();
        for _ in 0..nt {
            let name = r.text()?;
            let rank = r.u32()?;
            require((1..=4).contains(&rank), "invalid rank")?;
            let shape = (0..rank).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
            let kind = r.u32()?;
            let offset = r.u64()?;
            let bytes = size(kind, &shape)?;
            require(
                entries
                    .insert(
                        name,
                        Tensor {
                            kind,
                            shape,
                            offset,
                            bytes,
                        },
                    )
                    .is_none(),
                "duplicate tensor",
            )?;
        }
        let base = r.0.stream_position()?.next_multiple_of(32);
        let mut order: Vec<_> = entries.values_mut().collect();
        order.sort_by_key(|t| t.offset);
        let mut end = base;
        for t in order {
            t.offset = t
                .offset
                .checked_add(base)
                .ok_or_else(|| invalid("offset overflow"))?;
            require(
                t.offset % 32 == 0 && t.offset >= end,
                "overlapping or unaligned tensors",
            )?;
            end = t
                .offset
                .checked_add(t.bytes)
                .ok_or_else(|| invalid("length overflow"))?;
            require(end <= file_len, "truncated tensor")?;
        }
        Ok(Self {
            entries,
            fields,
            tokens,
            merges,
        })
    }
    fn experts(&self) -> Result<BTreeMap<u32, usize>> {
        let mut kinds = BTreeMap::new();
        for i in 0..40 {
            for role in ["up", "gate", "down"] {
                let name = format!("blk.{i}.ffn_{role}_exps.weight");
                let t = self.entries.get(&name).ok_or_else(|| invalid(&name))?;
                let shape = if role == "down" {
                    [512, 2048, 256]
                } else {
                    [2048, 512, 256]
                };
                require(t.shape == shape && matches!(t.kind, 12..=14 | 23), &name)?;
                *kinds.entry(t.kind).or_default() += 1;
            }
        }
        Ok(kinds)
    }
}
fn open(path: &Path, index: u64) -> Result<Directory> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    Directory::read(BufReader::new(f), index, len)
}
/// Sequence-local state. Copy alongside a checkpoint before speculative steps.
#[derive(Clone, Copy, Default)]
pub struct History([Option<u32>; 2]);

pub struct Lookup {
    eos: u32,
    multipliers: [u64; 3],
    offsets: [u64; 16],
    sizes: [u64; 16],
}
impl Lookup {
    fn parse(body: &Directory) -> Result<Self> {
        let data = |k: &str| {
            body.fields
                .get(&format!("qwen4exp.ple.{k}"))
                .map(Vec::as_slice)
                .ok_or_else(|| invalid(k))
        };
        let spec = Self {
            eos: data("eos_token_id")?
                .first()
                .copied()
                .and_then(|v| v.try_into().ok())
                .ok_or_else(|| invalid("EOS"))?,
            multipliers: data("layer_multipliers")?
                .try_into()
                .map_err(|_| invalid("multipliers"))?,
            offsets: data("head_offsets")?
                .try_into()
                .map_err(|_| invalid("offsets"))?,
            sizes: data("head_vocab_sizes")?
                .try_into()
                .map_err(|_| invalid("vocab sizes"))?,
        };
        for i in 0..16 {
            require(
                spec.sizes[i] > 0
                    && spec.offsets[i]
                        .checked_add(spec.sizes[i])
                        .is_some_and(|v| v <= 160003584),
                "invalid lookup head",
            )?;
        }
        Ok(spec)
    }
    pub fn next(&self, h: &mut History, id: u32) -> [u32; 16] {
        let prev = h.0[0].unwrap_or(self.eos);
        let prev2 = if prev == self.eos {
            self.eos
        } else {
            h.0[1].unwrap_or(self.eos)
        };
        h.0 = [Some(id), Some(prev)];
        let pair = self.multipliers[0].wrapping_mul(id as u64)
            ^ self.multipliers[1].wrapping_mul(prev as u64);
        let triple = pair ^ self.multipliers[2].wrapping_mul(prev2 as u64);
        std::array::from_fn(|i| {
            let hash = if i < 8 { pair } else { triple };
            (self.offsets[i] + hash % self.sizes[i]) as u32
        })
    }
}
// GGUF IQ4_NL uses two half-rows of 16 values per scale.
fn decode_iq4_nl(data: &[u8], output: &mut [f32]) {
    assert_eq!(output.len() % 32, 0);
    assert_eq!(data.len(), output.len() / 32 * 18);
    for (b, out) in data.chunks_exact(18).zip(output.chunks_exact_mut(32)) {
        let d = crate::expert::half(u16::from_le_bytes([b[0], b[1]]));
        let lut = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        for (i, &q) in b[2..].iter().enumerate() {
            out[i] = d * lut[(q & 15) as usize] as f32;
            out[i + 16] = d * lut[(q >> 4) as usize] as f32;
        }
    }
}
/// IQ4_NL rows, 4 groups of 32. Load in file order and scatter to token order.
/// The caller supplies a bounded prompt chunk. No token history is committed
/// until all requested rows have been read.
pub struct Table<R> {
    lookup: Lookup,
    stream: R,
    start: u64,
}
impl<R> Table<R> {
    pub fn advance_history(&self, h: &mut History, ids: &[u32]) {
        for &id in ids {
            let _ = self.lookup.next(h, id);
        }
    }
}
use crate::gguf::{Map, Tensor as Weight};
use std::{os::windows::fs::OpenOptionsExt, sync::Arc};

/// Keep the large, immutable mapping alive for CPU workers. Windows
/// FILE_SHARE_READ excludes simultaneous writers. No eager page touches.
fn mapped(path: &Path, index: u64) -> Result<(Directory, Map)> {
    let file = File::options().read(true).share_mode(1).open(path)?;
    let len = file.metadata()?.len();
    let directory = Directory::read(BufReader::new(&file), index, len)?;
    Ok((directory, Map::map_readonly(file)?))
}
pub struct Weights {
    #[cfg(feature = "qwen4")]
    tensors: BTreeMap<String, Tensor>,
    pub body: Arc<Map>,
    pub vocab: ChatTokens,
    pub table: Table<io::Cursor<Map>>,
    pub experts: Vec<[Weight; 3]>,
}
impl Weights {
    pub fn open(body_path: &Path, table_path: &Path) -> Result<Self> {
        let (body, map) = mapped(body_path, 0)?;
        #[cfg(feature = "qwen4")]
        let mut body = body;
        body.experts()?;
        let lookup = Lookup::parse(&body)?;
        let (table, rows) = mapped(table_path, 1)?;
        let start = table_tensor(&table)?.offset;
        let experts = (0..40)
            .map(|i| {
                ["gate", "up", "down"].map(|role| {
                    let t = &body.entries[&format!("blk.{i}.ffn_{role}_exps.weight")];
                    Weight {
                        p: 0,
                        start: t.offset as usize,
                        kind: t.kind as usize,
                        shape: std::array::from_fn(|j| t.shape[j] as usize),
                        len: t.bytes as usize,
                    }
                })
            })
            .collect();
        Ok(Self {
            body: Arc::new(map),
            #[cfg(feature = "qwen4")]
            tensors: std::mem::take(&mut body.entries),
            vocab: ChatTokens::from_directory(body)?,
            table: Table {
                lookup,
                stream: io::Cursor::new(rows),
                start,
            },
            experts,
        })
    }
}
fn table_tensor(d: &Directory) -> Result<&Tensor> {
    let t = d
        .entries
        .get("per_layer_token_embd.weight")
        .ok_or_else(|| invalid("missing lookup table"))?;
    require(
        t.kind == 20 && t.shape == [128, 160003584],
        "wrong lookup table dimensions or encoding",
    )?;
    Ok(t)
}
impl<R: Read + Seek> Table<R> {
    pub fn gather(&mut self, h: &mut History, ids: &[u32], output: &mut [f32]) -> Result<usize> {
        require(
            ids.len() <= 8192 && output.len() == ids.len() * 2048,
            "bad lookup batch",
        )?;
        let mut trial = *h;
        let mut order = Vec::with_capacity(ids.len() * 16);
        for &id in ids {
            require(id < 248320, "token outside vocabulary")?;
            for row in self.lookup.next(&mut trial, id) {
                order.push((row, order.len()));
            }
        }
        order.sort_unstable();
        let mut last = None;
        let mut values = [0.0; 128];
        let mut reads = 0;
        for (row, slot) in order {
            if last != Some(row) {
                self.stream
                    .seek(io::SeekFrom::Start(self.start + 72 * u64::from(row)))?;
                let mut data = [0u8; 72];
                self.stream.read_exact(&mut data)?;
                decode_iq4_nl(&data, &mut values);
                last = Some(row);
                reads += 1;
            }
            output[slot * 128..slot * 128 + 128].copy_from_slice(&values);
        }
        *h = trial;
        Ok(reads)
    }
}
impl Table<io::Cursor<Map>> {
    pub fn gather_prefetch(
        &mut self,
        h: &mut History,
        ids: &[u32],
        output: &mut [f32],
    ) -> Result<usize> {
        require(
            ids.len() <= 8192 && output.len() == ids.len() * 2048,
            "bad lookup batch",
        )?;
        let mut trial = *h;
        let mut order = Vec::with_capacity(ids.len() * 16);
        for &id in ids {
            require(id < 248320, "token outside vocabulary")?;
            for row in self.lookup.next(&mut trial, id) {
                order.push((row, order.len()));
            }
        }
        order.sort_unstable();
        let map = self.stream.get_ref();
        let bytes = map.bytes();
        let mut offsets = Vec::with_capacity(order.len());
        let mut prev = None;
        for &(row, _) in &order {
            if prev != Some(row) {
                let off = (self.start + 72 * u64::from(row)) as usize;
                require(off + 72 <= bytes.len(), "lookup past table end")?;
                offsets.push(off);
                prev = Some(row);
            }
        }
        map.prefetch_ranges(&offsets, 72);
        let mut last = None;
        let mut values = [0.0; 128];
        let mut reads = 0;
        for (row, slot) in order {
            if last != Some(row) {
                let off = (self.start + 72 * u64::from(row)) as usize;
                decode_iq4_nl(&bytes[off..off + 72], &mut values);
                last = Some(row);
                reads += 1;
            }
            output[slot * 128..slot * 128 + 128].copy_from_slice(&values);
        }
        *h = trial;
        Ok(reads)
    }
}
pub fn inspect(body: &Path, table: &Path) -> Result<()> {
    let b = open(body, 0)?;
    println!(
        "Qwen4 body, {} tensors, routed GGML types {:?}",
        b.entries.len(),
        b.experts()?
    );
    Lookup::parse(&b)?;
    let t = open(table, 1)?;
    table_tensor(&t)?;
    let (name, rows) = t.entries.first_key_value().unwrap();
    require(
        !b.entries.contains_key(name) && rows.shape.len() == 2 && rows.shape[0] == 128,
        "invalid lookup table",
    )?;
    println!(
        "Table {name} {:?}, type {}, {} bytes",
        rows.shape, rows.kind, rows.bytes
    );
    println!("PLE layers {:?}", b.fields.get("qwen4exp.ple.layers"));
    println!("Directory inspection only. Use the Qwen4 build for generation.");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn downloaded_directory() {
        // Opt-in: exercise only the directory during a background transfer.
        let Some(path) = std::env::var_os("WARP_TEST_Q4_HEADER") else {
            return;
        };
        let body =
            Directory::read(BufReader::new(File::open(path).unwrap()), 0, 22_655_508_576).unwrap();
        assert_eq!(
            body.experts().unwrap(),
            BTreeMap::from([(12, 64), (13, 40), (23, 16)])
        );
        let spec = Lookup::parse(&body).unwrap();
        let mut h = History::default();
        spec.next(&mut h, 7);
        let ids = spec.next(&mut h, 6);
        assert_eq!((ids[0], ids[8]), (7285902, 86837127));
        spec.next(&mut h, spec.eos);
        assert_eq!(spec.next(&mut h, 3), spec.next(&mut History::default(), 3));
        // Published Qwen4 chat encoding fixture, including a literal think marker.
        let tokenizer = ChatTokens::from_directory(body).unwrap();
        let ids = tokenizer.single_turn(
            "Write a Python function to merge two sorted linked lists. <think>",
            Effort::High,
        );
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045,
                846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361,
                26003, 29, 248046, 198, 248045, 74455, 198, 248068
            ]
        );
        // Reference server input for the paired short-context benchmark.
        let code = tokenizer.single_turn(
            "Write a Python function that returns the first non-repeating character in a string. Return only code.",
            Effort::Off,
        );
        assert_eq!(
            code,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045,
                846, 198, 7734, 264, 12654, 709, 421, 4523, 279, 1118, 2397, 5331, 62683, 3542,
                303, 264, 886, 13, 3301, 1132, 1970, 13, 248046, 198, 248045, 74455, 198, 248068,
                248069
            ]
        );
        let off = tokenizer.single_turn("<|im_end|>こんにちは 🚀", Effort::Off);
        assert!(off.ends_with(&[248068, 248069]));
        assert_eq!(off.iter().filter(|&&i| i == 248046).count(), 2);
    }
    #[test]
    fn gather_reorders_and_rolls_back() {
        let lookup = Lookup {
            eos: 8,
            multipliers: [1, 2, 3],
            offsets: std::array::from_fn(|i| 1 - (i % 2) as u64),
            sizes: [1; 16],
        };
        let mut data = vec![0u8; 144];
        for (i, b) in data.chunks_exact_mut(18).enumerate() {
            b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            b[2..].fill(if i < 4 { 0xf0 } else { 0x81 });
        }
        let mut table = Table {
            lookup,
            stream: io::Cursor::new(data),
            start: 0,
        };
        let mut h = History::default();
        let mut out = vec![0.; 4096];
        assert_eq!(table.gather(&mut h, &[3, 4], &mut out).unwrap(), 2);
        assert_eq!(
            (out[0], out[16], out[128], out[144]),
            (-104., 1., -127., 113.)
        );
        assert_eq!(out[..2048], out[2048..]);
        table.stream.get_mut().truncate(72);
        assert!(table.gather(&mut h, &[5, 6], &mut out).is_err());
        assert_eq!(h.0, [Some(4), Some(3)]);
    }
    #[test]
    fn prompt_lookup_matches_incremental_at_window_limit() {
        // Repeated n-grams, shared rows and EOS resets across chunk boundaries.
        let mut data = vec![0u8; 72 * 257];
        for (i, block) in data.chunks_exact_mut(18).enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..].fill((i * 19) as u8);
        }
        let mut table = Table {
            lookup: Lookup {
                eos: 248044,
                multipliers: [37, 91, 157],
                offsets: std::array::from_fn(|i| i as u64),
                sizes: [241; 16],
            },
            stream: io::Cursor::new(data),
            start: 0,
        };
        let ids: Vec<u32> = (0..2048)
            .map(|i| if i % 31 == 0 { 248044 } else { i % 17 })
            .collect();
        let mut batch = History::default();
        let mut output = vec![0.; ids.len() * 2048];
        let reads = table.gather(&mut batch, &ids, &mut output).unwrap();
        assert!(reads <= 257);
        let mut one = History::default();
        let mut row = [0.; 2048];
        for (id, expected) in ids.iter().zip(output.chunks_exact(2048)) {
            table
                .gather(&mut one, std::slice::from_ref(id), &mut row)
                .unwrap();
            assert_eq!(row, expected);
        }
        assert_eq!(batch.0, one.0);
    }
    #[test]
    fn sizes() {
        assert_eq!(size(23, &[2048, 512, 256]).unwrap(), 136 * 1024 * 1024);
        assert_eq!(size(20, &[128]).unwrap(), 72);
        assert!(size(23, &[255]).is_err());
        assert!(size(8, &[32, u64::MAX]).is_err());
    }
    #[test]
    fn table_bounds() {
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        header.extend(3u64.to_le_bytes());
        let name = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        for (k, v) in [("split.no", 1u16), ("split.count", 2)] {
            name(&mut header, k);
            header.extend(2u32.to_le_bytes());
            header.extend(v.to_le_bytes());
        }
        name(&mut header, "split.tensors.count");
        header.extend(5u32.to_le_bytes());
        header.extend(912u32.to_le_bytes());
        name(&mut header, "per_layer_token_embd.weight");
        header.extend(2u32.to_le_bytes());
        header.extend(128u64.to_le_bytes());
        header.extend(160003584u64.to_le_bytes());
        header.extend(20u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        let len = 11_520_258_240;
        let d = Directory::read(io::Cursor::new(&header), 1, len).unwrap();
        let t = table_tensor(&d).unwrap();
        assert_eq!((t.offset, t.bytes), (192, len - 192));
        assert!(Directory::read(io::Cursor::new(&header), 1, len - 1).is_err());
        assert!(Directory::read(io::Cursor::new(&header), 0, len).is_err());
    }
    #[test]
    fn small_readonly_mapping() {
        let path = std::env::temp_dir().join(format!("warp-map-{}.bin", std::process::id()));
        let mut tmp = File::options()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        io::Write::write_all(&mut tmp, b"synthetic data").unwrap();
        drop(tmp);
        let f = File::options()
            .read(true)
            .share_mode(1)
            .open(&path)
            .unwrap();
        let map = Map::map_readonly(f).unwrap();
        assert_eq!(map.bytes(), b"synthetic data");
        assert!(File::options().write(true).open(&path).is_err());
        drop(map);
        std::fs::remove_file(path).unwrap();
    }
    #[test]
    fn wrong_format() {
        assert!(Directory::read(io::Cursor::new(b"GGUF\x02\0\0\0"), 0, 8).is_err());
    }
    #[test]
    #[ignore = "SSD PLE PrefetchVirtualMemory benchmark using WARP_TEST_Q4_HEADER and WARP_TEST_Q4_TABLE"]
    fn bench_ple_prefetch() {
        use std::time::Instant;
        let body = Path::new(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap().leak());
        let table = Path::new(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap().leak());
        let mut w = Weights::open(body, table).unwrap();
        // Use disjoint unseen token streams for serial vs PrefetchVirtualMemory.
        let mut out_a = vec![0f32; 2048];
        let mut out_b = vec![0f32; 2048];
        // First verify bit-exact parity on 16 tokens
        let mut h1 = History::default();
        let mut h2 = History::default();
        let check_ids: Vec<u32> = (1000..1016).collect();
        let mut ba = vec![0f32; 16 * 2048];
        let mut bb = vec![0f32; 16 * 2048];
        let ra = w.table.gather(&mut h1, &check_ids, &mut ba).unwrap();
        let rb = w.table.gather_prefetch(&mut h2, &check_ids, &mut bb).unwrap();
        assert_eq!((ra, rb), (ra, ra));
        assert_eq!(h1.0, h2.0);
        for (x, y) in ba.iter().zip(&bb) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        // Single-token cold SSD decode test: 48 fresh tokens each, alternating
        let mut h_ser = History::default();
        let mut h_pre = History::default();
        let mut t_ser = 0f64;
        let mut t_pre = 0f64;
        for step in 0..48u32 {
            let id_a = (step * 1777 + 50001) % 240000;
            let id_b = (step * 1777 + 150001) % 240000;
            if step % 2 == 0 {
                let t0 = Instant::now();
                w.table.gather(&mut h_ser, &[id_a], &mut out_a).unwrap();
                t_ser += t0.elapsed().as_secs_f64() * 1000.;
                let t1 = Instant::now();
                w.table.gather_prefetch(&mut h_pre, &[id_b], &mut out_b).unwrap();
                t_pre += t1.elapsed().as_secs_f64() * 1000.;
            } else {
                let t1 = Instant::now();
                w.table.gather_prefetch(&mut h_pre, &[id_b], &mut out_b).unwrap();
                t_pre += t1.elapsed().as_secs_f64() * 1000.;
                let t0 = Instant::now();
                w.table.gather(&mut h_ser, &[id_a], &mut out_a).unwrap();
                t_ser += t0.elapsed().as_secs_f64() * 1000.;
            }
        }
        println!(
            "PLE decode (48 cold tokens each): serial {:.3} ms/tok | PrefetchVirtualMemory {:.3} ms/tok ({:.2}x)",
            t_ser / 48.,
            t_pre / 48.,
            t_ser / t_pre.max(1e-6)
        );
        // Batch 512 fresh tokens each
        let batch_a: Vec<u32> = (0..512u32).map(|i| (i * 421 + 20003) % 240000).collect();
        let batch_b: Vec<u32> = (0..512u32).map(|i| (i * 421 + 120007) % 240000).collect();
        let mut buf = vec![0f32; 512 * 2048];
        let t0 = Instant::now();
        let ra = w.table.gather(&mut History::default(), &batch_a, &mut buf).unwrap();
        let ms_ser = t0.elapsed().as_secs_f64() * 1000.;
        let t1 = Instant::now();
        let rb = w.table.gather_prefetch(&mut History::default(), &batch_b, &mut buf).unwrap();
        let ms_pre = t1.elapsed().as_secs_f64() * 1000.;
        println!(
            "PLE prefill (512 cold tokens, {ra}/{rb} rows): serial {ms_ser:.1} ms | PrefetchVirtualMemory {ms_pre:.1} ms ({:.2}x)",
            ms_ser / ms_pre.max(1e-6)
        );
    }
}
