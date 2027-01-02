//! Local inference checkpoints. Only the latest state in each slot is
//! published. KV is append-only, so an interrupted save leaves its previous
//! committed prefix readable. No prompt strings or device pointers on disk.
use super::{encode_mm, Anchor, Backend, Plan};
#[cfg(feature = "qwen4")]
use std::env;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

const SLOTS: usize = 12;
const MIB: u64 = 1 << 20;
const HEADER: usize = 128;
#[cfg(windows)]
fn room(dir: &Path, extra: u64) -> bool {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path: Vec<_> = dir.as_os_str().encode_wide().chain([0]).collect();
    let mut n = 0;
    unsafe {
        GetDiskFreeSpaceExW(
            path.as_ptr(),
            &mut n,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ) != 0
            && n >= extra + 2048 * MIB
    }
}
#[cfg(not(windows))]
fn room(_: &Path, _: u64) -> bool {
    false
}
type Digest = [u8; 32];
pub fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid prefix checkpoint")
}

#[cfg(windows)]
fn hash(bytes: &[u8]) -> io::Result<Digest> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptOpenAlgorithmProvider(
            h: *mut usize,
            id: *const u16,
            provider: *const u16,
            flags: u32,
        ) -> i32;
        fn BCryptHash(
            h: usize,
            secret: *const u8,
            n: u32,
            data: *const u8,
            len: u32,
            out: *mut u8,
            size: u32,
        ) -> i32;
        fn BCryptCloseAlgorithmProvider(h: usize, flags: u32) -> i32;
    }
    let mut h = 0;
    let mut out = [0; 32];
    unsafe {
        if BCryptOpenAlgorithmProvider(
            &mut h,
            "SHA256\0".encode_utf16().collect::<Vec<_>>().as_ptr(),
            std::ptr::null(),
            0,
        ) != 0
        {
            return Err(invalid());
        }
        let rc = BCryptHash(
            h,
            std::ptr::null(),
            0,
            bytes.as_ptr(),
            bytes.len() as u32,
            out.as_mut_ptr(),
            32,
        );
        BCryptCloseAlgorithmProvider(h, 0);
        if rc != 0 {
            return Err(invalid());
        }
    }
    Ok(out)
}
#[cfg(not(windows))]
fn hash(_: &[u8]) -> io::Result<Digest> {
    Err(invalid())
}

// For accidental corruption only. All supported CPUs have SSE4.2.
fn crc(mut c: u32, mut data: &[u8]) -> u32 {
    use std::arch::x86_64::_mm_crc32_u64;
    // Three independent CRC32C streams hide the dependency latency of
    // crc32q. Combine them in original byte order, with the same seed and
    // no final XOR, so old checkpoints remain readable in both directions.
    const N: usize = 8192;
    type Shift = [[u32; 256]; 4];
    static TABLE: std::sync::OnceLock<Shift> = std::sync::OnceLock::new();
    if data.len() >= 3 * N {
        let table = TABLE.get_or_init(|| {
            // CRC(c, A || B) = CRC(CRC(c, A), zeros(len(B))) ^ CRC(0, B).
            let mut shift = [[0; 256]; 4];
            for (lane, values) in shift.iter_mut().enumerate() {
                for bit in 0..8 {
                    let mut v = 1u64 << (8 * lane + bit);
                    for _ in 0..N / 8 {
                        v = unsafe { _mm_crc32_u64(v, 0) };
                    }
                    for lo in 0..1 << bit {
                        values[lo | (1 << bit)] = values[lo] ^ v as u32;
                    }
                }
            }
            shift
        });
        let advance = |x: u32| {
            let [a, b, d, e] = x.to_le_bytes();
            table[0][a as usize]
                ^ table[1][b as usize]
                ^ table[2][d as usize]
                ^ table[3][e as usize]
        };
        while let Some((block, rest)) = data.split_at_checked(3 * N) {
            let block: &[u8; 3 * N] = block.try_into().unwrap();
            let (mut x, mut y, mut z) = (c as u64, 0u64, 0u64);
            let word = |i: usize| u64::from_le_bytes(block[i..i + 8].try_into().unwrap());
            for i in (0..N).step_by(8) {
                unsafe {
                    x = _mm_crc32_u64(x, word(i));
                    y = _mm_crc32_u64(y, word(i + N));
                    z = _mm_crc32_u64(z, word(i + 2 * N));
                }
            }
            c = advance(advance(x as u32) ^ y as u32) ^ z as u32;
            data = rest;
        }
    }
    crc_serial(c, data)
}

fn crc_serial(mut c: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut chunks = data.chunks_exact(8);
    unsafe {
        for b in &mut chunks {
            c = _mm_crc32_u64(c as u64, u64::from_le_bytes(b.try_into().unwrap())) as u32;
        }
        for &b in chunks.remainder() {
            c = _mm_crc32_u8(c, b);
        }
    }
    c
}
pub(super) type Ticket = (std::sync::Arc<std::sync::atomic::AtomicUsize>, usize);
pub struct Stream {
    compare: bool,
    ticket: Option<Ticket>,
    file: File,
    checksum: u32,
}
impl Stream {
    pub fn put(&mut self, b: &[u8]) -> io::Result<()> {
        self.checksum = crc(self.checksum, b);
        if self.compare {
            // Diagnostic: compare a hydrated GPU prefix with every byte of
            // the committed KV segments without modifying the checkpoint.
            let mut original = vec![0; b.len()];
            self.file.read_exact(&mut original)?;
            if original != b {
                return Err(invalid());
            }
            return Ok(());
        }
        self.file.write_all(b)
    }
    fn check_ticket(&self) -> io::Result<()> {
        if self
            .ticket
            .as_ref()
            .is_some_and(|(latest, id)| latest.load(std::sync::atomic::Ordering::Relaxed) != *id)
        {
            return Err(io::ErrorKind::Interrupted.into());
        }
        Ok(())
    }
    pub fn get(&mut self, b: &mut [u8]) -> io::Result<()> {
        self.check_ticket()?;
        self.file.read_exact(b)?;
        self.checksum = crc(self.checksum, b);
        Ok(())
    }
    pub(crate) fn segments(
        &mut self,
        pos: usize,
        mut load: impl FnMut(&mut Self, usize, usize) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut from = 0;
        while from < pos {
            let to = self.get32()? as usize;
            if to <= from || to > pos {
                return Err(invalid());
            }
            load(self, from, to)?;
            from = to;
        }
        Ok(())
    }
    #[cfg(feature = "qwen4")]
    pub(crate) fn upload(
        &mut self,
        pair: &mut crate::gpu::UploadPair<'_>,
        dst: u64,
        size: usize,
    ) -> io::Result<()> {
        self.check_ticket()?;
        let bytes = pair.read_upload(&mut self.file, dst, size)?;
        self.checksum = crc(self.checksum, bytes);
        Ok(())
    }
    pub fn put32(&mut self, v: u32) -> io::Result<()> {
        self.put(&v.to_le_bytes())
    }
    pub fn get32(&mut self) -> io::Result<u32> {
        let mut b = [0; 4];
        self.get(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    #[cfg(feature = "qwen4")]
    pub fn put_floats(&mut self, b: &[f32]) -> io::Result<()> {
        self.put(unsafe { std::slice::from_raw_parts(b.as_ptr().cast(), std::mem::size_of_val(b)) })
    }
    #[cfg(feature = "qwen4")]
    pub fn get_floats(&mut self, b: &mut [f32]) -> io::Result<()> {
        self.get(unsafe {
            std::slice::from_raw_parts_mut(b.as_mut_ptr().cast(), std::mem::size_of_val(b))
        })
    }
}

#[derive(Clone)]
struct Entry {
    older: Option<Box<Entry>>,
    shared: bool,
    slot: usize,
    tag: Digest,
    base: Digest,
    tail: Digest,
    len: usize,
    skip: usize,
    pos: usize,
    bytes: u64,
    sum: u32,
    // Total slot cost, including the previous snapshot but never its shared KV twice.
    size: u64,
    used: SystemTime,
}
fn tokens(ids: &[u32]) -> io::Result<Digest> {
    hash(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast(), std::mem::size_of_val(ids)) })
}
fn tail_digest(ids: &[u32], tail_images: &[(usize, usize, usize, String)]) -> io::Result<Digest> {
    if tail_images.is_empty() {
        return tokens(ids);
    }
    let id_bytes = unsafe {
        std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), std::mem::size_of_val(ids))
    };
    let mut buf = Vec::with_capacity(id_bytes.len() + 1 + tail_images.len() * 48);
    buf.extend_from_slice(id_bytes);
    buf.push(0xFF);
    for (start, nx, ny, sha) in tail_images {
        buf.extend_from_slice(&(*start as u32).to_le_bytes());
        buf.extend_from_slice(&(*nx as u32).to_le_bytes());
        buf.extend_from_slice(&(*ny as u32).to_le_bytes());
        buf.extend_from_slice(&(sha.len() as u32).to_le_bytes());
        buf.extend_from_slice(sha.as_bytes());
    }
    hash(&buf)
}
impl Entry {
    fn snapshot_bytes(&self) -> u64 {
        self.size - self.bytes - self.older.as_ref().map_or(0, |v| v.snapshot_bytes())
    }

    fn header(&self) -> [u8; HEADER] {
        let mut b = [0; HEADER];
        b[..32].copy_from_slice(&self.tag);
        b[32..64].copy_from_slice(&self.base);
        b[64..96].copy_from_slice(&self.tail);
        for (i, v) in [self.len, self.skip, self.pos, self.sum as usize]
            .into_iter()
            .enumerate()
        {
            b[96 + i * 4..100 + i * 4].copy_from_slice(&(v as u32).to_le_bytes());
        }
        b[112..120].copy_from_slice(&self.bytes.to_le_bytes());
        b[124] = self.shared as u8;
        let c = crc(b[124] as u32, &b[..120]);
        b[120..124].copy_from_slice(&c.to_le_bytes());
        b
    }
    #[cfg(any(feature = "qwen4", test))]
    fn read(dir: &Path, slot: usize, ext: &str) -> io::Result<Self> {
        let mut f = File::open(dir.join(format!("slot-{slot}.{ext}")))?;
        let mut b = [0; HEADER];
        f.read_exact(&mut b)?;
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let bytes = u64::from_le_bytes(b[112..120].try_into().unwrap());
        let pos = word(104) as usize;
        if crc(b[124] as u32, &b[..120]) != word(120)
            || !(512..=131072).contains(&pos)
            || word(100) as usize > pos
            || bytes > 3 * 1024 * MIB
        {
            return Err(invalid());
        }
        let meta = f.metadata()?;
        if meta.len() > 65 * MIB || fs::metadata(dir.join(format!("slot-{slot}.kv")))?.len() < bytes
        {
            return Err(invalid());
        }
        Ok(Self {
            older: None,
            shared: b[124] != 0,
            slot,
            tag: b[..32].try_into().unwrap(),
            base: b[32..64].try_into().unwrap(),
            tail: b[64..96].try_into().unwrap(),
            len: word(96) as usize,
            skip: word(100) as usize,
            pos,
            bytes,
            sum: word(108),
            size: bytes + meta.len(),
            used: meta.modified()?,
        })
    }
}
#[derive(Clone, Copy)]
pub(super) struct Hit {
    slot: usize,
    older: bool,
}
pub struct Store {
    _lock: File,
    dir: PathBuf,
    tag: Digest,
    limit: u64,
    live_limit: bool,
    entries: Vec<Entry>,
    active: Option<usize>,
    parked: Option<(usize, [u8; HEADER])>,
    host: Vec<f32>,
}
impl Store {
    // A live operator preference may change between requests. Never use
    // a torn or invalid value to shrink a running store.
    fn preference(dir: &Path) -> Option<u64> {
        let mut buf = [0; 16];
        let mut f = File::open(dir.join("limit-mib")).ok()?;
        let n = usize::try_from(f.metadata().ok()?.len()).ok()?;
        let data = buf.get_mut(..n)?;
        f.read_exact(data).ok()?;
        let mib: u64 = std::str::from_utf8(data).ok()?.trim().parse().ok()?;
        matches!(mib, 4096 | 6144 | 8192 | 12288 | 16384).then(|| mib * MIB)
    }
    #[cfg(feature = "qwen4")]
    pub fn open(body: &Path, table: &Path, sparse: bool) -> Option<Self> {
        let limit = env::var("WARP_Q4_CACHE_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4096)
            .min(65536)
            * MIB;
        if limit < 80 * MIB || !cfg!(windows) || !is_x86_feature_detected!("sse4.2") {
            return None;
        }
        let dir = env::var_os("WARP_Q4_CACHE_DIR")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("LOCALAPPDATA").map(|s| PathBuf::from(s).join("WarpDrive61"))
            })?;
        let mut key = format!("q4-cache-v2/{sparse}");
        for p in [body, table] {
            let m = p.metadata().ok()?;
            key.push_str(&format!(
                "/{:?}/{}/{:?}",
                p.canonicalize().ok()?,
                m.len(),
                m.modified().ok()?
            ));
        }
        if let Some(mp) = env::var_os("WARP_Q4_MMPROJ").filter(|s| !s.is_empty()) {
            let p = PathBuf::from(mp);
            if let (Ok(canon), Ok(m)) = (p.canonicalize(), p.metadata()) {
                if let Ok(mod_t) = m.modified() {
                    key.push_str(&format!("/mmproj/{canon:?}/{}/{mod_t:?}", m.len()));
                }
            }
        }
        let dir = dir.join("prefix-v1");
        let live_limit = env::var_os("WARP_Q4_CACHE_MIB").is_none_or(|v| v.is_empty());
        let limit = if live_limit {
            Self::preference(&dir).unwrap_or(limit)
        } else {
            limit
        };
        match Self::init(dir, hash(key.as_bytes()).ok()?, limit) {
            Ok(mut s) => {
                s.live_limit = live_limit;
                eprintln!(
                    "Prefix SSD cache: {} slots ready, {} MiB limit, prefetch-v1",
                    s.entries.len(),
                    limit / MIB
                );
                Some(s)
            }
            Err(err) => {
                eprintln!("Prefix SSD cache unavailable: {err}");
                None
            }
        }
    }
    #[cfg(any(feature = "qwen4", test))]
    fn init(dir: PathBuf, tag: Digest, limit: u64) -> io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let mut opt = OpenOptions::new();
        opt.create(true).truncate(false).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            opt.share_mode(0);
        }
        let lock = opt.open(dir.join("writer.lock"))?;
        let mut s = Self {
            _lock: lock,
            dir,
            tag,
            limit,
            live_limit: false,
            entries: vec![],
            active: None,
            parked: None,
            host: vec![],
        };
        let _ = fs::remove_file(s.dir.join("next.tmp"));
        for slot in 0..SLOTS {
            if let Ok(mut entry) = Entry::read(&s.dir, slot, "snap") {
                OpenOptions::new()
                    .write(true)
                    .open(s.path(slot, "kv"))?
                    .set_len(entry.bytes)?;
                if let Some(old) = Entry::read(&s.dir, slot, "prev")
                    .ok()
                    .filter(|o| o.tag == entry.tag && o.pos < entry.pos && o.bytes < entry.bytes)
                {
                    entry.size += old.snapshot_bytes();
                    entry.older = Some(Box::new(old));
                } else {
                    let _ = fs::remove_file(s.path(slot, "prev"));
                }
                s.entries.push(entry);
            } else {
                s.discard(slot);
            }
        }
        s.trim(0, None);
        Ok(s)
    }
    fn path(&self, i: usize, ext: &str) -> PathBuf {
        self.dir.join(format!("slot-{i}.{ext}"))
    }
    fn discard(&mut self, i: usize) {
        if self.parked.as_ref().is_some_and(|(slot, _)| *slot == i) {
            self.parked = None;
            self.host = vec![];
        }
        self.entries.retain(|v| v.slot != i);
        if self.active == Some(i) {
            self.active = None;
        }
        for ext in ["snap", "kv", "prev"] {
            let _ = fs::remove_file(self.path(i, ext));
        }
    }
    fn trim(&mut self, extra: u64, keep: Option<usize>) {
        loop {
            let others = self.entries.iter().filter(|v| Some(v.slot) != keep);
            let required = others.clone().map(|v| v.size).sum::<u64>() + extra;
            let full = extra != 0 && keep.is_none() && self.entries.len() == SLOTS;
            if required <= self.limit && !full {
                return;
            }
            let mut victims: Vec<_> = others
                .map(|v| {
                    let pinned = self.path(v.slot, "pin").exists();
                    (
                        pinned,
                        v.used,
                        v.slot,
                        v.older.as_ref().map_or(0, |o| o.snapshot_bytes()),
                    )
                })
                .collect();
            victims.sort_unstable();
            let Some(&(pinned, _, slot, _)) = victims.first() else {
                return;
            };
            // A previous cut costs a full recurrent snapshot, but shares all
            // KV rows. Only sacrifice it if that can save an entire project.
            // Never disturb pinned histories ahead of unpinned projects.
            if !full {
                let eligible = victims.iter().filter(|v| v.0 == pinned && v.3 > 0);
                if eligible.clone().map(|v| v.3).sum::<u64>() >= required - self.limit {
                    let mut reclaimed = 0;
                    for &(_, _, i, bytes) in eligible {
                        if fs::remove_file(self.path(i, "prev")).is_err() {
                            continue;
                        }
                        let v = self.entries.iter_mut().find(|v| v.slot == i).unwrap();
                        v.older = None;
                        v.size -= bytes;
                        reclaimed += bytes;
                        eprintln!("SSD cache: released previous cut slot={i} bytes={bytes}");
                        if reclaimed >= required - self.limit {
                            return;
                        }
                    }
                }
            }
            eprintln!("SSD cache: evict slot={slot} slot_limit={full} pinned={pinned}");
            self.discard(slot);
        }
    }
    // A sealed conversation is keyed by its full native bytes. On a switch
    // we can prove a match and tokenize only the new suffix. Never prefer
    // it over a possibly better RAM hit, or skip a longer token-based cut.
    pub(super) fn sealed<E: Backend>(
        &self,
        e: &E,
        prompt: &str,
        ram_upper: usize,
    ) -> Option<(Plan, Hit)> {
        let mut p = Plan {
            anchor: None,
            base_len: 0,
            pos: ram_upper,
            skip: 0,
            ids: vec![],
            images: vec![],
        };
        let hit = self.find(e, prompt, &mut p, true)?;
        Some((p, hit))
    }
    pub(super) fn lookup<E: Backend>(&self, e: &E, prompt: &str, p: &mut Plan) -> Option<Hit> {
        self.find(e, prompt, p, false)
    }
    fn find<E: Backend>(
        &self,
        e: &E,
        prompt: &str,
        p: &mut Plan,
        sealed_only: bool,
    ) -> Option<Hit> {
        if self.entries.is_empty() {
            return None;
        }
        let mut candidates: Vec<_> = self
            .entries
            .iter()
            .flat_map(|v| std::iter::once((v, false)).chain(v.older.as_deref().map(|o| (o, true))))
            .filter(|(v, _)| v.tag == self.tag && v.pos > p.pos && v.pos < e.ctx())
            .collect();
        candidates.sort_by_key(|(v, _)| std::cmp::Reverse(v.pos));
        for (v, older) in candidates {
            let Some(base) = prompt.get(..v.len) else {
                continue;
            };
            if hash(base.as_bytes()).ok()? != v.base {
                continue;
            }
            if sealed_only && (v.len == 0 || v.skip != 0) {
                return None;
            }
            // Reuse the tokenization already performed by the RAM planner.
            let enc = (v.len != p.base_len).then(|| encode_mm(e, &prompt[v.len..]));
            let ids = enc.as_ref().map_or(&p.ids, |t| &t.ids);
            let images = enc.as_ref().map_or(&p.images, |t| &t.images);
            let splits_image = images
                .iter()
                .any(|im| v.skip > im.start && v.skip < im.start + im.count);
            let tail_imgs: Vec<(usize, usize, usize, String)> = images
                .iter()
                .filter(|im| im.start < v.skip)
                .map(|im| (im.start, im.nx, im.ny, im.sha.clone()))
                .collect();
            if splits_image
                || ids.len() <= v.skip
                || v.pos + ids.len() - v.skip >= e.ctx()
                || tail_digest(&ids[..v.skip], &tail_imgs).ok()? != v.tail
            {
                continue;
            }
            if let Some(t) = enc {
                p.ids = t.ids;
                p.images = t.images;
            }
            p.anchor = None;
            p.pos = v.pos;
            p.base_len = v.len;
            p.skip = v.skip;
            return Some(Hit {
                slot: v.slot,
                older,
            });
        }
        None
    }
    pub(super) fn release_stale<E: Backend>(&mut self, e: &mut E) {
        let rows = self
            .parked
            .as_ref()
            .and_then(|(slot, _)| self.entries.iter().find(|v| v.slot == *slot).map(|v| v.pos));
        if !e.keep_exchange(
            rows.filter(|_| self.active.is_some()).unwrap_or(0),
            self.host.len(),
        ) {
            self.parked = None;
            self.host = vec![];
        }
    }
    pub fn rewind(&mut self, pos: usize) {
        if self
            .entries
            .iter()
            .any(|v| Some(v.slot) == self.active && v.pos > pos)
        {
            self.active = None;
        }
    }
    // Speculation can only select a complete, sealed, native conversation.
    // Demand loads retain their ordinary longest-prefix / token-tail checks.
    pub(super) fn prediction(&self, base: &str, ctx: usize) -> Option<(Hit, usize)> {
        let key = hash(base.as_bytes()).ok()?;
        let tail = tail_digest(&[], &[]).ok()?;
        let v = self.entries.iter().find(|v| {
            v.tag == self.tag
                && !v.shared
                && v.skip == 0
                && v.len == base.len()
                && v.base == key
                && v.tail == tail
                && v.pos >= 8192
                && v.pos < ctx
        })?;
        Some((
            Hit {
                slot: v.slot,
                older: false,
            },
            v.pos,
        ))
    }
    pub(super) fn can_displace(&self, pos: usize, hit: Hit) -> bool {
        pos == 0
            || self.entries.iter().any(|v| {
                Some(v.slot) == self.active
                    && v.slot != hit.slot
                    && v.pos <= pos
                    && pos - v.pos < 64
            })
    }
    pub(super) fn restore<E: Backend>(&mut self, e: &mut E, hit: Hit) -> io::Result<E::Snapshot> {
        self.restore_checked(e, hit, None)
    }
    pub(super) fn restore_checked<E: Backend>(
        &mut self,
        e: &mut E,
        hit: Hit,
        ticket: Option<Ticket>,
    ) -> io::Result<E::Snapshot> {
        // Take ownership before any fallible read. If a cancelled transfer
        // overwrites even one row, neither working copy may be advertised.
        let active = self.active.take();
        let parked = self.parked.take();
        let slot = hit.slot;
        let v = self
            .entries
            .iter()
            .find(|v| v.slot == slot)
            .ok_or_else(invalid)?;
        let (v, ext) = if hit.older {
            (v.older.as_deref().ok_or_else(invalid)?, "prev")
        } else {
            (v, "snap")
        };
        let mut state = Stream {
            compare: false,
            ticket: ticket.clone(),
            file: File::open(self.path(slot, ext))?,
            checksum: 0,
        };
        let mut header = [0; HEADER];
        state.get(&mut header)?;
        if header != v.header() {
            return Err(invalid());
        }
        let snap = e.read_state(&mut state, v.pos)?;
        let sum = state.checksum;
        if state.get32()? != sum {
            return Err(invalid());
        }
        let mut kv = Stream {
            compare: false,
            ticket,
            file: File::open(self.path(slot, "kv"))?,
            checksum: 0,
        };
        let outgoing = self.entries.iter().find(|old| {
            Some(old.slot) == active
                && old.slot != slot
                && !old.shared
                && !hit.older
                && !v.shared
                && old.tag == v.tag
        });
        let old_pos = outgoing.map_or(0, |o| o.pos);
        let ready = parked == Some((slot, header)) && kv.file.metadata()?.len() == v.bytes;
        let (reused, saved) =
            e.exchange_kv(&mut self.host, old_pos, v.pos, ready, &|| kv.check_ticket())?;
        e.reserve_restore(v.pos);
        if reused {
            if std::env::var_os("WARP_Q4_RESIDENT_VERIFY").is_some() {
                kv.compare = true;
                kv.segments(v.pos, |s, from, to| e.transfer(s, from, to, false))
                    .expect("parked KV differs from SSD");
                assert_eq!((kv.checksum, kv.file.stream_position()?), (v.sum, v.bytes));
                eprintln!("Resident KV verified: {} tokens", v.pos);
            }
            eprintln!(
                "Resident KV exchange: {} tokens, {} MiB host",
                v.pos,
                self.host.len() >> 18
            );
        } else {
            e.load_kv(&mut kv, v.pos)?;
            if kv.checksum != v.sum || kv.file.stream_position()? != v.bytes {
                return Err(invalid());
            }
        }
        kv.check_ticket()?;
        if saved {
            self.parked = outgoing.map(|old| (old.slot, old.header()));
        }
        self.active = (!v.shared && !hit.older).then_some(slot);
        let now = SystemTime::now();
        let _ = OpenOptions::new()
            .write(true)
            .open(self.path(slot, "snap"))
            .and_then(|f| f.set_modified(now));
        self.entries
            .iter_mut()
            .find(|v| v.slot == slot)
            .unwrap()
            .used = now;
        Ok(snap)
    }
    pub(super) fn failed(&mut self, hit: Hit) {
        self.discard(hit.slot);
        self.active = None;
    }
    // On a project switch, seal the completed reply in the departing
    // slot. Keep its previous cut for retries. Never evict the incoming
    // slot or invalidate a count's lookup while saving the outgoing state.
    pub(super) fn leave<E: Backend>(
        &mut self,
        e: &E,
        pos: usize,
        history: &str,
        incoming: Option<Hit>,
        reuse: usize,
    ) -> io::Result<()> {
        let Some(active) = self.active else {
            return Ok(());
        };
        if incoming.is_some_and(|h| h.slot == active) || pos < 512 || !e.can_seal(pos) {
            return Ok(());
        }
        let Some(last) = self.entries.iter().find(|v| v.slot == active) else {
            return Ok(());
        };
        if (incoming.is_none() && reuse >= last.pos)
            || pos < last.pos + 64
            || history.contains('\u{fffd}')
            || std::env::var("WARP_Q4_SEAL").as_deref() == Ok("0")
        {
            return Ok(());
        }
        let a = Anchor {
            base: history.to_owned(),
            tail: vec![],
            tail_images: vec![],
            pos,
            state: e.snapshot(),
        };
        self.publish(e, &a, false, true)
    }
    pub(super) fn save<E: Backend>(
        &mut self,
        e: &E,
        a: &Anchor<E::Snapshot>,
        shared: bool,
    ) -> io::Result<()> {
        self.publish(e, a, shared, false)
    }
    fn publish<E: Backend>(
        &mut self,
        e: &E,
        a: &Anchor<E::Snapshot>,
        shared: bool,
        leaving: bool,
    ) -> io::Result<()> {
        if a.pos < 512 {
            return Ok(());
        }
        let prev = self
            .entries
            .iter()
            .find(|v| Some(v.slot) == self.active)
            .cloned();
        let from = prev.as_ref().map_or(0, |v| v.pos);
        if from > 0 && a.pos < from + if leaving { 64 } else { 512 } {
            return Ok(());
        }
        let tail_hash = tail_digest(&a.tail, &a.tail_images)?;
        if from == 0
            && self.entries.iter().any(|v| {
                v.tag == self.tag
                    && v.pos == a.pos
                    && hash(a.base.as_bytes()).ok() == Some(v.base)
                    && tail_hash == v.tail
            })
        {
            return Ok(());
        }
        if self.live_limit {
            if let Some(limit) = Self::preference(&self.dir) {
                self.limit = limit;
            }
        }
        let bytes = prev.as_ref().map_or(0, |v| v.bytes);
        let upper = bytes + 4 + (a.pos - from) as u64 * 21760 + 1280 + 65 * MIB;
        if upper > self.limit || !room(&self.dir, upper - bytes) {
            return Ok(());
        }
        if leaving {
            let others: u64 = self
                .entries
                .iter()
                .filter(|v| Some(v.slot) != self.active)
                .map(|v| v.size)
                .sum();
            if others + upper + 65 * MIB > self.limit {
                return Ok(());
            }
        } else {
            self.trim(upper, self.active);
        }
        let slot = self.active.unwrap_or_else(|| {
            (0..SLOTS)
                .find(|i| self.entries.iter().all(|v| v.slot != *i))
                .unwrap()
        });
        let path = self.path(slot, "kv");
        let mut kv = Stream {
            compare: false,
            ticket: None,
            file: OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(path)?,
            checksum: prev.as_ref().map_or(0, |v| v.sum),
        };
        kv.file.seek(SeekFrom::Start(bytes))?;
        kv.put32(a.pos as u32)?;
        e.transfer(&mut kv, from, a.pos, false)?;
        let end = kv.file.stream_position()?;
        kv.file.set_len(end)?;
        let mut entry = Entry {
            older: None,
            shared,
            slot,
            tag: self.tag,
            base: hash(a.base.as_bytes())?,
            tail: tail_hash,
            len: a.base.len(),
            skip: a.tail.len(),
            pos: a.pos,
            bytes: end,
            sum: kv.checksum,
            size: upper,
            used: SystemTime::now(),
        };
        let temp = self.dir.join("next.tmp");
        let mut state = Stream {
            compare: false,
            ticket: None,
            file: File::create(&temp)?,
            checksum: 0,
        };
        state.put(&entry.header())?;
        e.write_state(&mut state, &a.state)?;
        state.put32(state.checksum)?;
        // Use exact committed sizes for subsequent decisions, just as a
        // freshly opened store does. The admission bound above stays conservative.
        entry.size = end + state.file.metadata()?.len();
        drop(state);
        // Keep one earlier cut for late edits. Both snapshots refer to the
        // same immutable KV prefix. Never evict another session for this.
        let previous = self.path(slot, "prev");
        let _ = fs::remove_file(&previous);
        let others: u64 = self
            .entries
            .iter()
            .filter(|v| v.slot != slot)
            .map(|v| v.size)
            .sum();
        if let Some(mut old) =
            prev.filter(|v| others + entry.size + v.snapshot_bytes() <= self.limit)
        {
            if fs::hard_link(self.path(slot, "snap"), previous).is_ok() {
                let cost = old.snapshot_bytes();
                old.older = None;
                old.size = old.bytes + cost;
                entry.size += cost;
                entry.older = Some(Box::new(old));
            }
        }
        fs::rename(temp, self.path(slot, "snap"))?;
        self.entries.retain(|v| v.slot != slot);
        self.entries.push(entry);
        self.active = (!shared).then_some(slot);
        Ok(())
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct DummyBackend {
        vocab: crate::token::Tokenizer,
        kv: RefCell<Vec<u32>>,
        mpos: usize,
    }
    impl DummyBackend {
        fn new() -> Self {
            Self {
                vocab: crate::token::Tokenizer::byte_test(),
                kv: RefCell::new(vec![0; 4096]),
                mpos: 0,
            }
        }
    }
    impl Backend for DummyBackend {
        type Snapshot = (usize, u32);
        fn can_seal(&self, _pos: usize) -> bool {
            true
        }
        fn snapshot(&self) -> Self::Snapshot {
            (self.mpos, 0xCAFE_BABE)
        }
        fn restore(&mut self, state: &Self::Snapshot) {
            self.mpos = state.0;
        }
        fn read_state(&self, s: &mut Stream, at: usize) -> io::Result<Self::Snapshot> {
            let mpos = s.get32()? as usize;
            let magic = s.get32()?;
            if mpos == 0 || mpos > at {
                return Err(invalid());
            }
            Ok((mpos, magic))
        }
        fn write_state(&self, s: &mut Stream, state: &Self::Snapshot) -> io::Result<()> {
            s.put32(state.0 as u32)?;
            s.put32(state.1)
        }
        fn transfer(&self, s: &mut Stream, from: usize, to: usize, load: bool) -> io::Result<()> {
            let mut kv = self.kv.borrow_mut();
            for i in from..to {
                if load {
                    kv[i] = s.get32()?;
                } else {
                    s.put32(kv[i])?;
                }
            }
            Ok(())
        }
        fn ctx(&self) -> usize {
            4096
        }
        fn batch(&self) -> usize {
            128
        }
        fn vocab(&self) -> &crate::token::Tokenizer {
            &self.vocab
        }
        fn reset_state(&mut self) {
            self.mpos = 0;
        }
        fn mpos(&self) -> usize {
            self.mpos
        }
        fn ingest(&mut self, _ids: &[u32], _pos: usize, _last: bool) -> u32 {
            0
        }
        fn next_token(&mut self, _id: u32, _pos: usize) -> u32 {
            0
        }
    }

    #[test]
    fn lost_ownership_drops_parked_identity_before_io() {
        use std::sync::{atomic::AtomicUsize, Arc};
        let dir = std::env::temp_dir().join(format!("warp-owner-{}", std::process::id()));
        let mut s = Store::init(dir.clone(), hash(b"owner").unwrap(), 256 * MIB).unwrap();
        let mut backend = DummyBackend::new();
        backend.mpos = 1024;
        for slot in 0..2 {
            s.rewind(0);
            backend.kv.borrow_mut().fill(slot + 1);
            s.save(
                &backend,
                &Anchor {
                    base: format!("project {slot}"),
                    tail: vec![],
                    tail_images: vec![],
                    pos: 1024,
                    state: backend.snapshot(),
                },
                false,
            )
            .unwrap();
        }
        let a = Hit {
            slot: 0,
            older: false,
        };
        s.parked = Some((0, s.entries[0].header()));
        s.host = vec![42.; 16];
        let cancelled = Some((Arc::new(AtomicUsize::new(0)), 1));
        assert!(s.restore_checked(&mut backend, a, cancelled).is_err());
        assert!(s.active.is_none() && s.parked.is_none());
        s.release_stale(&mut backend);
        assert_eq!(s.host.capacity(), 0);
        s.restore(&mut backend, a).unwrap();
        assert!(backend.kv.borrow()[..1024].iter().all(|&x| x == 1));
        s.parked = Some((1, s.entries[1].header()));
        s.host = vec![1.; 4];
        s.discard(1);
        assert!(s.parked.is_none() && s.host.is_empty());
        drop(s);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cancelled_predictions_preserve_checkpoints_and_require_exact_bases() {
        use std::sync::{atomic::AtomicUsize, Arc};
        let dir = std::env::temp_dir().join(format!("warp-prefetch-{}", std::process::id()));
        let mut s = Store::init(dir.clone(), hash(b"fixture").unwrap(), 256 * MIB).unwrap();
        let mut backend = DummyBackend::new();
        backend.kv.borrow_mut().resize(8192, 123);
        backend.mpos = 8192;
        let base = "p".repeat(8192);
        let anchor = Anchor {
            base: base.clone(),
            tail: vec![],
            tail_images: vec![],
            pos: 8192,
            state: backend.snapshot(),
        };
        s.save(&backend, &anchor, false).unwrap();
        assert!(s.prediction(&base, 8192).is_none());
        assert!(s.prediction(&"x".repeat(8192), 16384).is_none());
        let (hit, pos) = s.prediction(&base, 16384).unwrap();
        assert_eq!(pos, 8192);
        assert!(!s.can_displace(pos, hit));
        assert!(s.can_displace(0, hit));
        s.rewind(0);
        let ticket = Arc::new(AtomicUsize::new(2));
        let error = s
            .restore_checked(&mut backend, hit, Some((ticket.clone(), 1)))
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        assert!(s.active.is_none());
        let state = s
            .restore_checked(&mut backend, hit, Some((ticket, 2)))
            .unwrap();
        assert_eq!(state.0, 8192);
        assert_eq!(backend.kv.borrow()[8191], 123);
        drop(s);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn crc_matches_legacy_at_segment_and_upload_boundaries() {
        let mut random = 987654321u32;
        let bytes: Vec<_> = (0..(2 << 20) + 4)
            .map(|_| {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                (random >> 24) as u8
            })
            .collect();
        for n in [0, 7, 8, 8192, 24575, 24576, 24577, 49152, 65539, 2 << 20] {
            let data = &bytes[3..3 + n];
            for seed in [0, 0xdeadbeef, u32::MAX] {
                let expected = crc_serial(seed, data);
                assert_eq!(crc(seed, data), expected);
                assert_eq!(data.chunks(33333).fold(seed, crc), expected);
            }
        }
    }

    #[test]
    fn budget_updates_on_publish_without_reopening() {
        let dir = std::env::temp_dir().join(format!("warp-budget-{}", std::process::id()));
        let mut store = Store::init(dir.clone(), hash(b"limits").unwrap(), 4096 * MIB).unwrap();
        let mut backend = DummyBackend::new();
        for (pos, raw, live, expected) in [
            (512, "8192", false, 4096),
            (1024, "8192", true, 8192),
            (1536, "0", true, 8192),
            (2048, "999999999999999999999999", true, 8192),
            (2560, "4096", true, 4096),
        ] {
            fs::write(dir.join("limit-mib"), raw).unwrap();
            store.live_limit = live;
            backend.mpos = pos;
            store
                .save(
                    &backend,
                    &Anchor {
                        base: "x".repeat(pos),
                        tail: vec![],
                        tail_images: vec![],
                        pos,
                        state: backend.snapshot(),
                    },
                    false,
                )
                .unwrap();
            assert_eq!(store.limit, expected * MIB);
        }
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn pressure_preserves_primary_cuts_across_reopen() {
        let dir = std::env::temp_dir().join(format!("warp-trim-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let tag = hash(b"trim").unwrap();
        let mut store = Store::init(dir.clone(), tag, 512 * MIB).unwrap();
        let mut backend = DummyBackend::new();
        for project in ["alpha", "bravo", "cedar"] {
            store.rewind(0);
            for pos in [512, 1024, 1536] {
                backend.mpos = pos;
                store
                    .save(
                        &backend,
                        &Anchor {
                            base: project.repeat(pos),
                            tail: vec![],
                            tail_images: vec![],
                            pos,
                            state: backend.snapshot(),
                        },
                        false,
                    )
                    .unwrap();
            }
        }
        let cost = |s: &Store| s.entries.iter().map(|v| v.size).sum::<u64>();
        let bytes = cost(&store);
        let cut = store.entries[0].snapshot_bytes();
        assert_eq!(cut, HEADER as u64 + 12);
        assert_eq!(bytes, 3 * (1536 * 4 + 12 + 2 * cut));
        File::create(store.path(0, "pin")).unwrap();
        let keep = store.entries[2].size;
        store.limit = bytes - 1;
        store.trim(keep, Some(2));
        assert_eq!(cost(&store), bytes - cut);
        assert!(store.path(0, "prev").exists() && store.path(2, "prev").exists());
        assert!(!store.path(1, "prev").exists());
        drop(store);

        let mut store = Store::init(dir.clone(), tag, bytes - cut).unwrap();
        assert_eq!(cost(&store), bytes - cut);
        assert_eq!(store.entries.len(), 3);
        for slot in 0..3 {
            let state = store
                .restore(&mut backend, Hit { slot, older: false })
                .unwrap();
            assert_eq!(state.0, 1536);
        }
        // If no eligible cut can make room, the whole unpinned slot must go.
        store.limit -= 1;
        store.trim(keep, Some(2));
        assert_eq!(store.entries.len(), 2);
        assert!(!store.path(1, "kv").exists());
        assert!(store.path(0, "prev").exists() && store.path(2, "prev").exists());
        drop(store);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn multimodal_ssd_save_restore_and_image_isolation() {
        let dir = std::env::temp_dir().join(format!("warp-mm-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let tag = hash(b"mm-test-v2").unwrap();
        let mut backend = DummyBackend::new();
        let prompt_a = format!(
            "{}\x01I0123456789abcdef,4,4;{}tail",
            "a".repeat(300),
            "b".repeat(260)
        );
        let enc_a = encode_mm(&backend, &prompt_a);
        // Cut after the image (300 + 16 + 260 = 576 tokens), leaving "tail" uncached.
        let cut = 300 + 16 + 260;
        assert_eq!(enc_a.images.len(), 1);
        assert_eq!(enc_a.images[0].start, 300);
        assert_eq!(enc_a.images[0].count, 16);
        for i in 0..cut {
            backend.kv.borrow_mut()[i] = (i as u32).wrapping_mul(31) ^ 0x5A;
        }
        // Image has 4x4=16 tokens but advances mpos by max(4,4)=4 -> mpos = 300 + 4 + 260 = 564 < 576.
        backend.mpos = 564;
        {
            let mut store = Store::init(dir.clone(), tag, 256 * MIB).unwrap();
            let anchor = Anchor {
                base: String::new(),
                tail: enc_a.ids[..cut].to_vec(),
                tail_images: vec![(300, 4, 4, "0123456789abcdef".into())],
                pos: cut,
                state: backend.snapshot(),
            };
            store.save(&backend, &anchor, false).unwrap();
        }
        // Fresh store simulates process restart.
        let mut store2 = Store::init(dir.clone(), tag, 256 * MIB).unwrap();
        let mut backend2 = DummyBackend::new();
        // 1. Exact same multimodal prompt + new suffix MUST hit SSD cache and restore mpos=564 & KV.
        let mut p_hit = Plan {
            anchor: None,
            base_len: 0,
            pos: 0,
            skip: 0,
            ids: enc_a.ids.clone(),
            images: enc_a.images.clone(),
        };
        let hit = store2
            .lookup(&backend2, &prompt_a, &mut p_hit)
            .expect("expected multimodal SSD hit");
        assert_eq!(p_hit.pos, cut);
        assert_eq!(p_hit.skip, cut);
        let snap = store2.restore(&mut backend2, hit).unwrap();
        backend2.restore(&snap);
        assert_eq!(backend2.mpos, 564);
        assert_eq!(backend2.kv.borrow()[305], (305u32).wrapping_mul(31) ^ 0x5A);

        // 2. Different image SHA with identical (4x4) token count MUST MISS (zero poisoning!).
        let prompt_b = format!(
            "{}\x01Ifedcba9876543210,4,4;{}tail",
            "a".repeat(300),
            "b".repeat(260)
        );
        let enc_b = encode_mm(&backend2, &prompt_b);
        let mut p_miss = Plan {
            anchor: None,
            base_len: 0,
            pos: 0,
            skip: 0,
            ids: enc_b.ids,
            images: enc_b.images,
        };
        assert!(
            store2.lookup(&backend2, &prompt_b, &mut p_miss).is_none(),
            "different image SHA must not collide on SSD prefix slot"
        );

        // 3. leave() seals multimodal history containing \x01I...; and restores across switch.
        let full_pos = cut + 120;
        for i in cut..full_pos {
            backend2.kv.borrow_mut()[i] = (i as u32) ^ 0xA5;
        }
        backend2.mpos = 564 + 120;
        let full_hist = format!("{prompt_a}{}", "c".repeat(116));
        store2
            .leave(&backend2, full_pos, &full_hist, None, 0)
            .unwrap();
        drop(store2);

        let store3 = Store::init(dir.clone(), tag, 256 * MIB).unwrap();
        let next_prompt = format!("{full_hist}next");
        let enc_next = encode_mm(&backend2, &next_prompt);
        let mut p_leave = Plan {
            anchor: None,
            base_len: 0,
            pos: 0,
            skip: 0,
            ids: enc_next.ids,
            images: enc_next.images,
        };
        assert!(
            store3
                .lookup(&backend2, &next_prompt, &mut p_leave)
                .is_some(),
            "sealed multimodal leave() slot should hit on next turn"
        );
        assert_eq!(p_leave.pos, full_pos);
        let (p, _) = store3.sealed(&backend2, &next_prompt, 0).unwrap();
        assert_eq!((p.pos, p.base_len, p.skip), (full_pos, full_hist.len(), 0));
        assert_eq!(p.ids, p_leave.ids);
        assert!(store3.sealed(&backend2, &next_prompt, full_pos).is_none());
        assert!(store3.sealed(&backend2, &full_hist, 0).is_none());
        let wrong = next_prompt.replace("0123456789abcdef", "fedcba9876543210");
        assert!(store3.sealed(&backend2, &wrong, 0).is_none());
        drop(store3);
        let _ = fs::remove_dir_all(&dir);
    }
}
