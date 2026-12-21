use crate::gpu::{Gpu, Ptr};
use crate::token::Tokenizer;
use std::{collections::HashMap, fs::File, os::windows::io::AsRawHandle, path::Path, sync::Arc};

#[derive(Clone, Copy)]
#[repr(C)]
struct MemoryRangeEntry {
    addr: *const u8,
    len: usize,
}
#[link(name = "kernel32")]
extern "system" {
    fn CreateFileMappingW(
        f: usize,
        attr: usize,
        prot: u32,
        high: u32,
        low: u32,
        name: usize,
    ) -> usize;
    fn MapViewOfFile(m: usize, access: u32, hi: u32, lo: u32, bytes: usize) -> *const u8;
    fn UnmapViewOfFile(p: *const u8) -> i32;
    fn GlobalMemoryStatusEx(info: *mut u64) -> i32;
    fn CloseHandle(h: usize) -> i32;
    fn GetCurrentProcess() -> usize;
    fn PrefetchVirtualMemory(
        process: usize,
        count: usize,
        entries: *const MemoryRangeEntry,
        flags: u32,
    ) -> i32;
}
pub struct Map {
    ptr: *const u8,
    len: usize,
    _file: File,
}
// Read-only view held by Arc until all inference workers have exited.
unsafe impl Send for Map {}
unsafe impl Sync for Map {}
impl Map {
    fn open(path: &Path) -> Self {
        let file = File::open(path).expect("Cannot open coder GGUF");
        Self::from_file(file)
    }
    fn from_file(file: File) -> Self {
        let len = file.metadata().unwrap().len() as usize;
        assert_eq!(
            len, 22_749_880_640,
            "expected the Cyber-Tiel-Coder UD-Q4_K_XL build"
        );
        Self::map_readonly(file).expect("Cannot map Cyber-Tiel GGUF")
    }
    pub(crate) fn map_readonly(file: File) -> std::io::Result<Self> {
        let len = file.metadata()?.len() as usize;
        if len == 0 || len > isize::MAX as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bad mapping size",
            ));
        }
        unsafe {
            let h = CreateFileMappingW(file.as_raw_handle() as usize, 0, 2, 0, 0, 0);
            if h == 0 {
                return Err(std::io::Error::last_os_error());
            }
            let ptr = MapViewOfFile(h, 4, 0, 0, 0);
            let err = ptr.is_null().then(std::io::Error::last_os_error);
            CloseHandle(h);
            if let Some(e) = err {
                return Err(e);
            }
            Ok(Self {
                ptr,
                len,
                _file: file,
            })
        }
    }
    #[cfg(feature = "qwen4")]
    pub(crate) fn fresh_view(&self) -> std::io::Result<Self> {
        Self::map_readonly(self._file.try_clone()?)
    }
    #[cfg(feature = "qwen4")]
    pub(crate) fn available_ram_bytes() -> usize {
        let mut info = [0u64; 8];
        info[0] = 64;
        if unsafe { GlobalMemoryStatusEx(info.as_mut_ptr()) } != 0 {
            info[2] as usize
        } else {
            0
        }
    }
    pub(crate) fn warm_experts(&self, mut tensors: Vec<&Tensor>) {
        tensors.sort_by_key(|t| t.start);
        let total: usize = tensors.iter().map(|t| t.len).sum();
        let mut info = [0u64; 8];
        info[0] = 64;
        // Avoid aggressively paging other applications out on busy machines.
        let budget = if unsafe { GlobalMemoryStatusEx(info.as_mut_ptr()) } != 0 {
            (info[2] as usize).saturating_sub(1536 << 20)
        } else {
            0
        };
        if budget < total {
            eprintln!("Available RAM below preload target. Warming up to {} MiB and loading other experts on demand.",budget>>20);
        }
        eprintln!(
            "Reading {} MiB of CPU weights into the Windows file cache",
            total.min(budget) >> 20
        );
        let mut done = 0;
        let mut last = 0;
        for t in tensors {
            if done + t.len > budget {
                break;
            }
            for block in t.bytes(self).chunks(4096) {
                std::hint::black_box(block[0]);
            }
            done += t.len;
            if done - last >= 2 << 30 {
                eprintln!("Read {} MiB", done >> 20);
                last = done;
            }
        }
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn prefetch_ranges(&self, offsets: &[usize], entry_len: usize) {
        if offsets.is_empty() {
            return;
        }
        let proc = unsafe { GetCurrentProcess() };
        let mut batch = [MemoryRangeEntry {
            addr: std::ptr::null(),
            len: 0,
        }; 512];
        for chunk in offsets.chunks(batch.len()) {
            let mut n = 0;
            for &off in chunk {
                if off + entry_len <= self.len {
                    batch[n] = MemoryRangeEntry {
                        addr: unsafe { self.ptr.add(off) },
                        len: entry_len,
                    };
                    n += 1;
                }
            }
            if n > 0 {
                unsafe {
                    PrefetchVirtualMemory(proc, n, batch.as_ptr(), 0);
                }
            }
        }
    }
}
impl AsRef<[u8]> for Map {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}
impl Drop for Map {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.ptr);
        }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = self.at;
        self.at = s.checked_add(n).unwrap();
        &self.data[s..self.at]
    }
    fn long(&mut self) -> usize {
        u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize
    }
    fn int(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }
    fn string(&mut self) -> &'a str {
        let n = self.long();
        std::str::from_utf8(self.take(n)).unwrap()
    }
    fn skip(&mut self, kind: usize, n: usize) {
        match kind {
            8 => {
                for _ in 0..n {
                    let l = self.long();
                    self.take(l);
                }
            }
            9 => {
                let t = self.int();
                let m = self.long();
                assert!(t != 9);
                self.skip(t, m);
            }
            _ => {
                self.take(
                    [1usize, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind]
                        .checked_mul(n)
                        .unwrap(),
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    pub p: Ptr,
    pub start: usize,
    pub kind: usize,
    pub shape: [usize; 3],
    pub len: usize,
}
impl Tensor {
    pub fn bytes(self, map: &Map) -> &[u8] {
        &map.bytes()[self.start..self.start + self.len]
    }
}
pub struct Model {
    pub map: Arc<Map>,
    pub vocab: Tokenizer,
    pub ts: HashMap<String, Tensor>,
}
impl Model {
    pub fn load(path: &Path) -> Self {
        let map = Arc::new(Map::open(path));
        let mut f = Reader {
            data: map.bytes(),
            at: 0,
        };
        assert_eq!(f.take(4), b"GGUF");
        assert_eq!(f.int(), 3);
        let nt = f.long();
        let nm = f.long();
        assert_eq!(nt, 753);
        let mut tokens = vec![];
        let mut merges = vec![];
        for _ in 0..nm {
            let name = f.string();
            let kind = f.int();
            match name {
                "general.architecture" => assert_eq!(f.string(), "qwen35moe"),
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" => {
                    assert_eq!((kind, f.int()), (9, 8));
                    let n = f.long();
                    assert!(n < 500000);
                    let strings = (0..n).map(|_| f.string().to_owned()).collect();
                    if name.ends_with("tokens") {
                        tokens = strings
                    } else {
                        merges = strings
                    }
                }
                _ => f.skip(kind, 1),
            }
        }
        let mut ts = HashMap::new();
        for _ in 0..nt {
            let name = f.string().to_string();
            let dim = f.int();
            assert!((1..=3).contains(&dim));
            let mut shape = [1; 3];
            for v in &mut shape[..dim] {
                *v = f.long();
            }
            let kind = f.int();
            let start = f.long();
            let elements = shape
                .iter()
                .try_fold(1usize, |s, &x| s.checked_mul(x))
                .unwrap();
            let (group, size) = match kind {
                0 => (1, 4),
                8 => (32, 34),
                11 => (256, 110),
                12 => (256, 144),
                13 => (256, 176),
                14 => (256, 210),
                _ => panic!("unexpected format {kind}"),
            };
            assert_eq!(elements % group, 0);
            let len = (elements / group).checked_mul(size).unwrap();
            assert!(ts
                .insert(
                    name,
                    Tensor {
                        p: 0,
                        start,
                        kind,
                        shape,
                        len
                    }
                )
                .is_none());
        }
        let base = f.at.next_multiple_of(32);
        assert_eq!(base, 11013952);
        for t in ts.values_mut() {
            t.start = t.start.checked_add(base).unwrap();
            assert!(t.start.checked_add(t.len).unwrap() <= map.len);
        }
        Self {
            map,
            vocab: Tokenizer::new(tokens, merges),
            ts,
        }
    }
    fn on_device(name: &str, t: &Tensor, cpu: usize) -> bool {
        !name.starts_with("blk.40.")
            && name != "token_embd.weight"
            && (t.shape[2] == 1 || name.split('.').nth(1).unwrap().parse::<usize>().unwrap() >= cpu)
    }
    pub fn device_bytes(&self, cpu: usize) -> usize {
        self.ts
            .iter()
            .filter(|(k, t)| Self::on_device(k, t, cpu))
            .map(|(_, t)| t.len.next_multiple_of(256))
            .sum()
    }
    pub fn prepare(&mut self, g: &mut Gpu, cpu: usize) {
        // Individual small driver allocations cost much more than their payload.
        // Pack them into one arena and upload tensors in GGUF file order.
        let scratch = g.alloc(18 << 20);
        let mut next = g.alloc(self.device_bytes(cpu));
        let mut order: Vec<_> = self
            .ts
            .iter_mut()
            .filter(|(k, t)| Self::on_device(k, t, cpu))
            .map(|(_, t)| t)
            .collect();
        order.sort_by_key(|t| t.start);
        for t in order {
            assert!(t.len > 0 && t.len < 600_000_000);
            let data = t.bytes(&self.map);
            t.p = next;
            next += t.len.next_multiple_of(256) as u64;
            if t.kind == 8 {
                // All Q8 tensors fit the device in packed form. Stage one slab at a time.
                let blocks = t.len / 34;
                for off in (0..blocks).step_by(524288) {
                    let count = (blocks - off).min(524288);
                    g.upload(scratch, &data[off * 34..(off + count) * 34]);
                    g.launch(
                        "pack8",
                        count.div_ceil(8) as u32,
                        1,
                        256,
                        &mut [scratch, t.p, blocks as u64, off as u64, count as u64],
                    );
                    g.sync();
                }
            } else {
                for (i, part) in data.chunks(16 << 20).enumerate() {
                    g.upload(t.p + (i << 24) as u64, part);
                }
            }
        }
    }
    // Drop all GPU upload pages from this process's working set before
    // faulting in routed CPU weights. Reuse the open file to avoid a path race.
    pub fn remap(&mut self) {
        self.map = Arc::new(Map::from_file(self.map._file.try_clone().unwrap()));
    }
    pub fn warm(&self) {
        let tensors: Vec<_> = self
            .ts
            .iter()
            .filter(|(name, t)| t.shape[2] == 256 && t.p == 0 && !name.starts_with("blk.40."))
            .map(|(_, t)| t)
            .collect();
        self.map.warm_experts(tensors);
    }
    pub fn get(&self, name: &str, shape: [usize; 3], kind: usize) -> Tensor {
        let t = self.ts[name];
        assert_eq!((t.shape, t.kind), (shape, kind), "{name}");
        t
    }
    pub fn embed(&self, id: u32, x: &mut [f32; 2052]) {
        let t = self.get("token_embd.weight", [2048, 248320, 1], 8);
        let start = id as usize * 64 * 34;
        let raw = &t.bytes(&self.map)[start..start + 64 * 34];
        for (group, row) in raw.as_chunks::<34>().0.iter().enumerate() {
            let d = crate::expert::half(u16::from_le_bytes([row[0], row[1]]));
            for j in 0..32 {
                x[group * 32 + j] = d * (row[2 + j] as i8 as f32);
            }
        }
    }
}
