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
fn crc(mut c: u32, data: &[u8]) -> u32 {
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
pub struct Stream {
    file: File,
    checksum: u32,
}
impl Stream {
    pub fn put(&mut self, b: &[u8]) -> io::Result<()> {
        self.checksum = crc(self.checksum, b);
        self.file.write_all(b)
    }
    pub fn get(&mut self, b: &mut [u8]) -> io::Result<()> {
        self.file.read_exact(b)?;
        self.checksum = crc(self.checksum, b);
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
    entries: Vec<Entry>,
    active: Option<usize>,
}
impl Store {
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
        match Self::init(dir.join("prefix-v1"), hash(key.as_bytes()).ok()?, limit) {
            Ok(s) => {
                eprintln!(
                    "Prefix SSD cache: {} slots ready, {} MiB limit",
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
            entries: vec![],
            active: None,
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
    pub(super) fn lookup<E: Backend>(&self, e: &E, prompt: &str, p: &mut Plan) -> Option<Hit> {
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
    pub fn rewind(&mut self, pos: usize) {
        if self
            .entries
            .iter()
            .any(|v| Some(v.slot) == self.active && v.pos > pos)
        {
            self.active = None;
        }
    }
    pub(super) fn restore<E: Backend>(&mut self, e: &mut E, hit: Hit) -> io::Result<E::Snapshot> {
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
        e.reserve_restore(v.pos);
        let mut kv = Stream {
            file: File::open(self.path(slot, "kv"))?,
            checksum: 0,
        };
        let mut from = 0;
        while from < v.pos {
            let to = kv.get32()? as usize;
            if to <= from || to > v.pos {
                return Err(invalid());
            }
            e.transfer(&mut kv, from, to, true)?;
            from = to;
        }
        if kv.checksum != v.sum || kv.file.stream_position()? != v.bytes {
            return Err(invalid());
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
        let _ = fs::remove_dir_all(&dir);
    }
}
