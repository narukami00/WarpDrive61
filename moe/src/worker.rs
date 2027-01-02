//! Private pipe protocol. A request is a length-prefixed UTF-8 prompt with
//! explicit control tokens. Only the HTTP adapter inserts these boundaries.
use crate::engine::Engine;
pub(crate) mod cache;
use std::{
    collections::{HashMap, VecDeque},
    io::{self, BufRead, Write},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc,
    },
    time::Instant,
};

// Both backends share scheduling, cancellation, budget and exact-prefix
// reuse. Only the backend knows how to advance its persistent state.
pub trait Backend {
    type Snapshot;
    fn snapshot(&self) -> Self::Snapshot;
    fn restore(&mut self, state: &Self::Snapshot);
    fn reserve_restore(&mut self, _at: usize) {}
    fn keep_exchange(&mut self, _rows: usize, _words: usize) -> bool {
        false
    }
    // (restored incoming from host, saved outgoing to host)
    fn exchange_kv(
        &mut self,
        _: &mut Vec<f32>,
        _: usize,
        _: usize,
        _: bool,
        _: &dyn Fn() -> io::Result<()>,
    ) -> io::Result<(bool, bool)> {
        Ok((false, false))
    }
    fn read_state(&self, _: &mut cache::Stream, _: usize) -> io::Result<Self::Snapshot> {
        Err(cache::invalid())
    }
    fn write_state(&self, _: &mut cache::Stream, _: &Self::Snapshot) -> io::Result<()> {
        Err(cache::invalid())
    }
    fn transfer(&self, _: &mut cache::Stream, _: usize, _: usize, _: bool) -> io::Result<()> {
        Err(cache::invalid())
    }
    fn load_kv(&self, s: &mut cache::Stream, pos: usize) -> io::Result<()> {
        s.segments(pos, |s, from, to| self.transfer(s, from, to, true))
    }
    fn ctx(&self) -> usize;
    fn batch(&self) -> usize;
    fn vocab(&self) -> &crate::token::Tokenizer;
    fn reset_state(&mut self);
    fn mpos(&self) -> usize {
        0
    }
    fn ingest(&mut self, ids: &[u32], pos: usize, last: bool) -> u32;
    fn ingest_mm(
        &mut self,
        ids: &[u32],
        _pos3: &[[i32; 3]],
        _embds: &[Option<&[f32]>],
        _mpos_after: usize,
        pos: usize,
        last: bool,
    ) -> u32 {
        self.ingest(ids, pos, last)
    }
    fn begin_reply(&mut self, _pos: usize, _n: usize) {}
    fn next_token(&mut self, id: u32, pos: usize) -> u32;
    // Optional greedy blocks. Only the last element is pending ingestion.
    // All earlier elements must have been committed to the backend.
    fn prepare_copy(&mut self, _prompt: &str, _limit: usize) {}
    fn copy_block(&mut self, _ids: &[u32], _pos: usize, _left: usize) -> Option<Vec<u32>> {
        None
    }
    fn end_reply(&mut self) {}
    // A speculative block can run ahead of the last emitted token.
    fn can_seal(&self, _pos: usize) -> bool {
        false
    }
}
impl Backend for Engine {
    type Snapshot = Vec<f32>;
    fn snapshot(&self) -> Self::Snapshot {
        self.recurrent_snapshot()
    }
    fn restore(&mut self, state: &Self::Snapshot) {
        self.restore_recurrent(state)
    }
    fn ctx(&self) -> usize {
        self.ctx
    }
    fn batch(&self) -> usize {
        self.batch
    }
    fn vocab(&self) -> &crate::token::Tokenizer {
        &self.model.vocab
    }
    fn reset_state(&mut self) {
        self.reset()
    }
    fn ingest(&mut self, ids: &[u32], pos: usize, last: bool) -> u32 {
        self.prefill(ids, pos, last, false)
    }
    fn begin_reply(&mut self, pos: usize, n: usize) {
        self.start_decode(pos, n, false)
    }
    fn next_token(&mut self, id: u32, pos: usize) -> u32 {
        self.step(id, pos, true)
    }
    fn end_reply(&mut self) {
        self.finish_decode()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageRef {
    pub start: usize,
    pub count: usize,
    pub nx: usize,
    pub ny: usize,
    pub sha: String,
}
pub(crate) struct Encoded {
    pub ids: Vec<u32>,
    pub images: Vec<ImageRef>,
}
pub(crate) fn encode_mm(e: &impl Backend, prompt: &str) -> Encoded {
    let mut ids = vec![];
    let mut images = vec![];
    for (i, part) in prompt.split('\x01').enumerate() {
        let text = if i == 0 {
            part
        } else {
            match part.as_bytes()[0] {
                b'S' => {
                    ids.push(248045);
                    &part[1..]
                }
                b'E' => {
                    ids.push(248046);
                    &part[1..]
                }
                b'T' => {
                    ids.push(248068);
                    &part[1..]
                }
                b'F' => {
                    ids.push(248069);
                    &part[1..]
                }
                b'C' => {
                    ids.push(248058);
                    &part[1..]
                }
                b'D' => {
                    ids.push(248059);
                    &part[1..]
                }
                b'R' => {
                    ids.push(248066);
                    &part[1..]
                }
                b'Z' => {
                    ids.push(248067);
                    &part[1..]
                }
                b'V' => {
                    ids.push(248053);
                    &part[1..]
                }
                b'W' => {
                    ids.push(248054);
                    &part[1..]
                }
                b'I' => {
                    let rest = &part[1..];
                    let semi = rest.find(';').expect("invalid image marker");
                    let mut it = rest[..semi].split(',');
                    let sha = it.next().expect("image sha").to_owned();
                    let nx: usize = it.next().expect("image nx").parse().unwrap();
                    let ny: usize = it.next().expect("image ny").parse().unwrap();
                    let count = nx * ny;
                    images.push(ImageRef {
                        start: ids.len(),
                        count,
                        nx,
                        ny,
                        sha,
                    });
                    ids.extend(std::iter::repeat_n(248056, count));
                    &rest[semi + 1..]
                }
                _ => panic!("invalid control"),
            }
        };
        if !text.is_empty() {
            ids.extend(e.vocab().encode(text));
        }
    }
    Encoded { ids, images }
}
pub(crate) fn encode(e: &impl Backend, prompt: &str) -> Vec<u32> {
    encode_mm(e, prompt).ids
}

// Preserve 15k answer tokens for large explicit presets. Small windows and
// automatic reasoning keep the conservative one-third ceiling.
fn budget(ctx: usize, available: usize, requested: usize) -> usize {
    let ceiling = available.saturating_sub(1) / 3;
    let desired = if requested == usize::MAX {
        (ctx / 32).clamp(64, 2048)
    } else {
        requested
    };
    let preset_room = available.saturating_sub(15_000).min(8_192);
    desired.min(ceiling.max(preset_room))
}

// Snapshots share the current KV timeline. Rewind only to a verified
// prefix and discard every later snapshot before overwriting its KV rows.
// Match the original generated bytes first (BPE regeneration can change
// the token split), then compare the exact input IDs within a prefill.
struct Anchor<S> {
    base: String,
    tail: Vec<u32>,
    tail_images: Vec<(usize, usize, usize, String)>,
    pos: usize,
    state: S,
}
struct Plan {
    anchor: Option<usize>,
    base_len: usize,
    pos: usize,
    skip: usize,
    ids: Vec<u32>,
    images: Vec<ImageRef>,
}
fn plan<S>(
    anchors: &[Anchor<S>],
    live: &str,
    pos: usize,
    prompt: &str,
    encode: impl Fn(&str) -> Encoded,
) -> Plan {
    if pos > 0 && prompt.len() > live.len() && prompt.starts_with(live) {
        let enc = encode(&prompt[live.len()..]);
        return Plan {
            anchor: None,
            base_len: live.len(),
            pos,
            skip: 0,
            ids: enc.ids,
            images: enc.images,
        };
    }
    // Several anchors from the same long prompt share a base. A late
    // edit must not tokenize that entire prompt once per checkpoint.
    let mut encoded: Option<(usize, Encoded)> = None;
    for (i, a) in anchors.iter().enumerate().rev() {
        if let Some(suffix) = prompt.strip_prefix(&a.base) {
            if encoded.as_ref().is_none_or(|(len, _)| *len != a.base.len()) {
                encoded = Some((a.base.len(), encode(suffix)));
            }
            let enc = &encoded.as_ref().unwrap().1;
            let imgs_ok = a.tail_images.iter().eq(enc
                .images
                .iter()
                .filter(|im| im.start < a.tail.len())
                .map(|im| (im.start, im.nx, im.ny, im.sha.clone()))
                .collect::<Vec<_>>()
                .iter());
            // Re-evaluate at least one input to produce the first prediction.
            if enc.ids.len() > a.tail.len() && enc.ids.starts_with(&a.tail) && imgs_ok {
                let enc = encoded.unwrap().1;
                return Plan {
                    anchor: Some(i),
                    base_len: a.base.len(),
                    pos: a.pos,
                    skip: a.tail.len(),
                    ids: enc.ids,
                    images: enc.images,
                };
            }
        }
    }
    let enc = match encoded {
        Some((0, enc)) => enc,
        _ => encode(prompt),
    };
    Plan {
        anchor: None,
        base_len: 0,
        pos: 0,
        skip: 0,
        ids: enc.ids,
        images: enc.images,
    }
}

// Keep the existing chunk boundaries. On an initial long read the last
// assistant-header checkpoint alone cannot survive edits inside the prompt.
fn crossed_checkpoint(total: usize, cached: usize, before: usize, after: usize) -> bool {
    let tail = (total / 8).min(2048);
    cached == 0
        && total >= 2048
        && [total / 2, total - tail.max(512), total - tail]
            .into_iter()
            .any(|cut| before < cut && cut <= after)
}

fn save<E: Backend>(
    anchors: &mut Vec<Anchor<E::Snapshot>>,
    e: &E,
    base: &str,
    tail: &[u32],
    tail_images: Vec<(usize, usize, usize, String)>,
    pos: usize,
) {
    // Four host checkpoints cost about 253 MiB independent of context.
    if anchors.last().is_some_and(|a| a.pos == pos) {
        return;
    }
    if anchors.len() == 4 {
        anchors.remove(0);
    }
    anchors.push(Anchor {
        base: base.to_owned(),
        tail: tail.to_vec(),
        tail_images,
        pos,
        state: e.snapshot(),
    });
}

struct ImageBlob {
    sha: String,
    nx: usize,
    ny: usize,
    embd: Vec<f32>,
}

pub fn serve(e: impl Backend) {
    serve_cached(e, None)
}
pub fn serve_cached(mut e: impl Backend, mut disk: Option<cache::Store>) {
    let cancel = Arc::new(AtomicUsize::new(0));
    let flag = cancel.clone();
    let latest = Arc::new(AtomicUsize::new(0));
    let intent = latest.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = io::stdin().lock();
        let mut prediction = Vec::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 {
                break;
            }
            let mut fields = line.split_whitespace().map(|v| v.parse::<usize>().unwrap());
            let seq = fields.next().unwrap();
            let Some(limit) = fields.next() else {
                flag.store(seq, Ordering::Relaxed);
                continue;
            };
            let mut data = vec![0; fields.next().unwrap()];
            let requested = fields.next().unwrap();
            let n_images = fields.next().unwrap_or(0);
            let prefetch = fields.next() == Some(1) && limit == 0 && n_images == 0;
            io::Read::read_exact(&mut reader, &mut data).unwrap();
            if prefetch {
                intent.store(seq, Ordering::Relaxed);
                prediction.clone_from(&data);
            } else if limit > 0 && !prediction.is_empty() {
                // Join a matching in-flight read. A different foreground
                // request supersedes it at the next bounded I/O chunk.
                if !data.starts_with(&prediction) {
                    intent.store(0, Ordering::Relaxed);
                }
                prediction.clear();
            }
            let mut blobs = Vec::with_capacity(n_images);
            for _ in 0..n_images {
                let mut hdr = [0u8; 24];
                io::Read::read_exact(&mut reader, &mut hdr).unwrap();
                let nx = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
                let ny = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                let sha = String::from_utf8(hdr[8..24].to_vec()).unwrap();
                let floats = nx * ny * 2048;
                let mut raw = vec![0u8; floats * 4];
                io::Read::read_exact(&mut reader, &mut raw).unwrap();
                let embd: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                blobs.push(ImageBlob { sha, nx, ny, embd });
            }
            if tx
                .send((
                    seq,
                    limit,
                    requested,
                    String::from_utf8(data).unwrap(),
                    blobs,
                    prefetch,
                ))
                .is_err()
            {
                break;
            }
        }
        intent.store(0, Ordering::Relaxed);
    });
    let mut out = io::stdout().lock();
    writeln!(out, "ready {}", e.ctx()).unwrap();
    let mut history = String::new();
    let mut anchors = Vec::new();
    let mut image_cache: HashMap<String, (usize, usize, Vec<f32>)> = HashMap::new();
    let mut image_lru: VecDeque<String> = VecDeque::new();
    let mut pos = 0;
    // Pi often sends an exact count immediately before generation. A count
    // never changes the timeline, so its token IDs and slot can be reused.
    let mut counted: Option<(String, Plan, Option<cache::Hit>)> = None;
    for (seq, limit, requested, prompt, blobs, prefetch) in rx {
        if let Some(store) = &mut disk {
            store.release_stale(&mut e);
        }
        if prefetch {
            let started = Instant::now();
            let mut tokens = 0;
            let status = (|| {
                if latest.load(Ordering::Relaxed) != seq || prompt.is_empty() {
                    return "cancelled";
                }
                if (pos > 0 && history == prompt)
                    || anchors
                        .last()
                        .is_some_and(|a: &Anchor<_>| a.base == prompt && a.tail.is_empty())
                {
                    return "resident";
                }
                let Some(store) = disk.as_mut() else {
                    return "disabled";
                };
                let Some((hit, at)) = store.prediction(&prompt, e.ctx()) else {
                    return "miss";
                };
                if store.leave(&e, pos, &history, Some(hit), 0).is_err()
                    || !store.can_displace(pos, hit)
                {
                    return "protected";
                }
                // Once the first KV row is overwritten, no previous live
                // state or cached token-count plan may be reused.
                anchors.clear();
                counted = None;
                history.clear();
                pos = 0;
                match store.restore_checked(&mut e, hit, Some((latest.clone(), seq))) {
                    Ok(state) => {
                        // The normal RAM planner still requires byte-for-byte
                        // equality and at least one fresh token on demand.
                        anchors.push(Anchor {
                            base: prompt,
                            tail: vec![],
                            tail_images: vec![],
                            pos: at,
                            state,
                        });
                        tokens = at;
                        "ready"
                    }
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => "cancelled",
                    Err(_) => "rejected",
                }
            })();
            writeln!(
                out,
                "prefetch {seq} {status} {tokens} {:.5}",
                started.elapsed().as_secs_f64()
            )
            .unwrap();
            continue;
        }
        for b in blobs {
            if !image_cache.contains_key(&b.sha) {
                if image_lru.len() >= 64 {
                    if let Some(old) = image_lru.pop_front() {
                        image_cache.remove(&old);
                    }
                }
                image_lru.push_back(b.sha.clone());
            }
            image_cache.insert(b.sha, (b.nx, b.ny, b.embd));
        }
        let (mut selected, slot) =
            if let Some((_, p, slot)) = counted.take().filter(|(s, _, _)| s == &prompt) {
                (p, slot)
            } else if let Some((p, hit)) = disk.as_ref().and_then(|s| {
                if prompt.len() < 32768 || (pos > 0 && prompt.starts_with(&history)) {
                    return None;
                }
                let upper = anchors
                    .iter()
                    .filter(|a: &&Anchor<_>| prompt.starts_with(&a.base))
                    .map(|a| a.pos)
                    .max()
                    .unwrap_or(0);
                s.sealed(&e, &prompt, upper)
            }) {
                (p, Some(hit))
            } else {
                let mut p = plan(&anchors, &history, pos, &prompt, |text| encode_mm(&e, text));
                let slot = disk.as_ref().and_then(|s| s.lookup(&e, &prompt, &mut p));
                (p, slot)
            };
        if limit == 0 {
            let total = selected.pos + selected.ids.len() - selected.skip;
            writeln!(out, "count {total}").unwrap();
            if total <= e.ctx() && prompt.len() <= 4 << 20 {
                counted = Some((prompt, selected, slot));
            }
            continue;
        }
        let start = Instant::now();
        let mut hydrated = false;
        if let Some(store) = disk.as_mut() {
            let total = selected.pos + selected.ids.len() - selected.skip;
            let n = limit.min(e.ctx().saturating_sub(total));
            if n > 0 && (requested == 0 || budget(e.ctx(), n, requested) > 0) {
                if let Err(err) = store.leave(&e, pos, &history, slot, selected.pos) {
                    eprintln!("Keeping previous SSD checkpoint: {err}");
                }
            }
            if let Some(slot) = slot {
                if n > 0 && (requested == 0 || budget(e.ctx(), n, requested) > 0) {
                    // Even an unsuccessful load may overwrite old KV rows.
                    anchors.clear();
                    pos = 0;
                    history.clear();
                    match store.restore(&mut e, slot) {
                        Ok(state) => {
                            let restored_imgs = selected
                                .images
                                .iter()
                                .filter(|im| im.start < selected.skip)
                                .map(|im| (im.start, im.nx, im.ny, im.sha.clone()))
                                .collect();
                            anchors.push(Anchor {
                                base: prompt[..selected.base_len].to_owned(),
                                tail: selected.ids[..selected.skip].to_vec(),
                                tail_images: restored_imgs,
                                pos: selected.pos,
                                state,
                            });
                            selected.anchor = Some(0);
                            hydrated = true;
                            eprintln!(
                                "SSD prefix hit: {} tokens in {:.3}s",
                                selected.pos,
                                start.elapsed().as_secs_f64()
                            );
                        }
                        Err(err) => {
                            store.failed(slot);
                            eprintln!("SSD prefix rejected, replaying: {err}");
                            selected =
                                plan(&anchors, &history, pos, &prompt, |text| encode_mm(&e, text));
                        }
                    }
                }
            }
        }
        let plan = selected;
        let ids = &plan.ids[plan.skip..];
        let cached = plan.pos;
        let total = cached + ids.len();
        if cached + ids.len() >= e.ctx() || ids.is_empty() {
            writeln!(out, "overflow {}", cached + ids.len()).unwrap();
            continue;
        }
        let n = limit.min(e.ctx() - total);
        let cap = budget(e.ctx(), n, requested);
        if requested > 0 && cap == 0 {
            writeln!(out, "overflow {total}").unwrap();
            continue;
        }
        writeln!(out, "begin {total} {cached} {cap} {n}").unwrap();
        let stopped = || cancel.load(Ordering::Relaxed) == seq;
        if let Some(store) = disk.as_mut() {
            store.rewind(cached);
        }
        if let Some(i) = plan.anchor {
            anchors.truncate(i + 1);
            e.restore(&anchors[i].state);
            if !hydrated {
                eprintln!("Rewound to {cached} tokens");
            }
        } else if cached == 0 {
            anchors.clear();
            e.reset_state();
        }
        pos = cached;
        let base = &prompt[..plan.base_len];
        // A completed reply usually ends just before the next user/tool
        // turn. Save it before overwriting any recurrent state.
        if pos >= 256 && plan.anchor.is_none() {
            save(&mut anchors, &e, base, &[], vec![], pos);
        }
        let mut id = 248046;
        let mut done = 0;
        let suffix_images: Vec<&ImageRef> = plan
            .images
            .iter()
            .filter(|im| im.start >= plan.skip)
            .collect();
        let use_mm = !suffix_images.is_empty() || e.mpos() != pos;
        let (mm_pos3, mm_embds, mm_mpos_after) = if use_mm {
            let mut pos3 = vec![[0i32; 3]; ids.len()];
            let mut embds: Vec<Option<&[f32]>> = vec![None; ids.len()];
            let mut mpos_after = vec![0usize; ids.len()];
            let mut cur_mpos = e.mpos();
            let mut img_idx = 0usize;
            let mut k = 0usize;
            while k < ids.len() {
                if img_idx < suffix_images.len() && suffix_images[img_idx].start - plan.skip == k {
                    let im = suffix_images[img_idx];
                    img_idx += 1;
                    let (nx, ny, data) = image_cache
                        .get(&im.sha)
                        .unwrap_or_else(|| panic!("missing cached image {}", im.sha));
                    assert_eq!((*nx, *ny), (im.nx, im.ny));
                    let m0 = cur_mpos as i32;
                    let next_mpos = cur_mpos + im.nx.max(im.ny);
                    for y in 0..im.ny {
                        for x in 0..im.nx {
                            let off = y * im.nx + x;
                            pos3[k + off] = [m0, m0 + y as i32, m0 + x as i32];
                            embds[k + off] = Some(&data[off * 2048..(off + 1) * 2048]);
                            mpos_after[k + off] = next_mpos;
                        }
                    }
                    cur_mpos = next_mpos;
                    k += im.count;
                } else {
                    let m = cur_mpos as i32;
                    pos3[k] = [m, m, m];
                    cur_mpos += 1;
                    mpos_after[k] = cur_mpos;
                    k += 1;
                }
            }
            (pos3, embds, mpos_after)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let in_image = |abs_tok: usize| -> bool {
            plan.images
                .iter()
                .any(|im| abs_tok > im.start && abs_tok < im.start + im.count)
        };
        let tail_imgs_before = |abs_tok: usize| -> Vec<(usize, usize, usize, String)> {
            plan.images
                .iter()
                .filter(|im| im.start < abs_tok)
                .map(|im| (im.start, im.nx, im.ny, im.sha.clone()))
                .collect()
        };
        // For a large new prompt, keep an anchor just before the final
        // assistant header. A stopped Pi turn may append a second user
        // message instead of replaying that assistant header. Leave a
        // few tokens to compute the first logits on identical retries.
        let split = if total >= 256
            && ids.len() > 8
            && anchors.last().is_none_or(|a| total - a.pos > 512)
        {
            ids.len() - 8
        } else {
            ids.len()
        };
        // Capture the common tool schema independently of project-specific
        // messages. Never cut a tool definition or image at a byte offset.
        let shared = if disk.is_some() && cached == 0 && prompt.starts_with("\x01Ssystem\n") {
            ids.iter()
                .position(|&id| id == 248046)
                .map(|i| i + 1)
                .filter(|&n| n >= 512 && n < split && plan.images.iter().all(|im| im.start >= n))
        } else {
            None
        };
        while done < ids.len() && !stopped() {
            let left = ids.len() - done;
            let span = if let Some(n) = shared.filter(|&n| done < n) {
                n - done
            } else if done < split {
                split - done
            } else {
                left
            };
            let count = span.div_ceil(span.div_ceil(e.batch()));
            id = if use_mm {
                e.ingest_mm(
                    &ids[done..done + count],
                    &mm_pos3[done..done + count],
                    &mm_embds[done..done + count],
                    mm_mpos_after[done + count - 1],
                    pos,
                    count == left,
                )
            } else {
                e.ingest(&ids[done..done + count], pos, count == left)
            };
            done += count;
            pos += count;
            let common = shared == Some(done);
            // Persist progress on long reads, including a suffix after reuse.
            let durable = disk.is_some() && done / 8192 > (done - count) / 8192;
            if done < ids.len()
                && !in_image(plan.skip + done)
                && (common
                    || durable
                    || done == split
                    || crossed_checkpoint(total, cached, done - count, done))
            {
                save(
                    &mut anchors,
                    &e,
                    base,
                    &plan.ids[..plan.skip + done],
                    tail_imgs_before(plan.skip + done),
                    pos,
                );
                if common || durable || (done == split && n >= 512) {
                    persist(&mut disk, &e, anchors.last(), common);
                }
            }
            writeln!(out, "progress {pos}").unwrap();
        }
        if stopped() && done > 0 && done < ids.len() && !in_image(plan.skip + done) {
            save(
                &mut anchors,
                &e,
                base,
                &plan.ids[..plan.skip + done],
                tail_imgs_before(plan.skip + done),
                pos,
            );
        }
        let pre = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut reasoning = cap > 0;
        e.begin_reply(pos, n);
        let mut generated = vec![];
        let mut steps = 0;
        let mut predictions = vec![id];
        if !stopped() {
            e.prepare_copy(&prompt, n);
        }
        while steps < n && !stopped() {
            id = predictions[steps];
            if reasoning && id != 248069 && (steps + 1 >= cap || matches!(id, 248044..=248046)) {
                // Feed the boundary through the model, preserving its recurrent state.
                id = 248069;
                predictions[steps] = id;
                writeln!(out, "forced").unwrap();
            }
            if matches!(id, 248044..=248046) {
                break;
            }
            if id == 248069 {
                reasoning = false;
            }

            let bytes = e.vocab().bytes(id);
            generated.extend_from_slice(bytes);
            write!(out, "token ").unwrap();
            for b in bytes {
                write!(out, "{b:02x}").unwrap();
            }
            writeln!(out).unwrap();
            // Keep cancellation and protocol events token-granular. A
            // cancelled reply invalidates live state below. Its pre-reply
            // checkpoints remain usable even if the GPU ran ahead.
            if predictions.len() == steps + 1 {
                let left = n - steps;
                let spec_left = if reasoning {
                    (cap - 1).saturating_sub(steps)
                } else {
                    left
                };
                let block = if id == 248069 || spec_left < 2 {
                    None
                } else {
                    e.copy_block(&predictions, pos, spec_left)
                };
                if let Some(block) = block {
                    assert!((1..=spec_left).contains(&block.len()));
                    predictions.extend(block);
                } else {
                    predictions.push(e.next_token(id, pos));
                }
            }
            steps += 1;
            pos += 1;
        }
        e.end_reply();
        history = prompt;
        if stopped() {
            pos = 0
        } else {
            history.push_str(
                &String::from_utf8_lossy(&generated)
                    .replace("</think>", "\x01F")
                    .replace("<tool_call>", "\x01C")
                    .replace("</tool_call>", "\x01D"),
            );
        }
        writeln!(
            out,
            "end {steps} {} {pre:.5} {:.5}",
            usize::from(steps == n),
            start.elapsed().as_secs_f64()
        )
        .unwrap();
        persist(&mut disk, &e, anchors.last(), false);
    }
    // A normal EOF is a project departure too. Leave the pre-reply cut
    // intact for retries. Cancelled replies invalidate pos above.
    if let Some(store) = disk.as_mut() {
        if let Err(err) = store.leave(&e, pos, &history, None, 0) {
            eprintln!("Keeping previous SSD checkpoint on shutdown: {err}");
        }
    }
}
fn persist<E: Backend>(
    disk: &mut Option<cache::Store>,
    e: &E,
    anchor: Option<&Anchor<E::Snapshot>>,
    shared: bool,
) {
    if let (Some(store), Some(a)) = (disk.as_mut(), anchor) {
        if let Err(err) = store.save(e, a, shared) {
            eprintln!("Disabling SSD cache for this worker: {err}");
            *disk = None;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_recovery() {
        let encode = |s: &str| Encoded {
            ids: s.bytes().map(u32::from).collect::<Vec<_>>(),
            images: vec![],
        };
        let saved = vec![
            Anchor {
                base: "first".into(),
                tail: vec![],
                tail_images: vec![],
                pos: 1234,
                state: (),
            },
            Anchor {
                base: "first".into(),
                tail: encode(" second").ids,
                tail_images: vec![],
                pos: 1241,
                state: (),
            },
        ];
        // Simulate a cancelled generation, a discarded malformed reply
        // and a successful full extension. Probe plans must not mutate KV.
        for (live, at) in [("", 0), ("first second bad", 1245)] {
            let p = plan(&saved, live, at, "first second retry", encode);
            assert_eq!((p.anchor, p.pos), (Some(1), 1241));
            assert_eq!(&p.ids[p.skip..], encode(" retry").ids);
        }
        let p = plan(&saved, "first second", 1241, "first second end", encode);
        assert_eq!((p.anchor, p.pos, p.ids), (None, 1241, encode(" end").ids));
        assert_eq!(plan(&saved, "", 0, "first edited", encode).pos, 1234);
        assert_eq!(plan(&saved, "", 0, "first second", encode).pos, 1234);
        assert_eq!(plan(&saved, "", 0, "First second", encode).pos, 0);
        assert_eq!(saved.len(), 2);
    }
    #[test]
    fn long_prompt_edit() {
        assert!(crossed_checkpoint(3200, 0, 1500, 1628));
        assert!(crossed_checkpoint(3200, 0, 2770, 2898));
        assert!(!crossed_checkpoint(3200, 500, 1500, 1628));
        assert!(!crossed_checkpoint(1024, 0, 480, 600));
        assert!(crossed_checkpoint(100000, 0, 97900, 98028));
        let calls = std::cell::Cell::new(0);
        let encode = |s: &str| {
            calls.set(calls.get() + 1);
            Encoded {
                ids: s.bytes().map(u32::from).collect::<Vec<_>>(),
                images: vec![],
            }
        };
        let anchors = [1600, 2800, 3192].map(|pos| Anchor {
            base: String::new(),
            tail: vec![97; pos],
            tail_images: vec![],
            pos,
            state: (),
        });
        let edited = "a".repeat(2900) + "b";
        let p = plan(&anchors, "", 0, &edited, encode);
        assert_eq!((p.pos, calls.get()), (2800, 1));
        assert_eq!(plan(&anchors, "", 0, "different", encode).pos, 0);
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn reserves_answer_space() {
        assert_eq!(budget(32768, 15000, usize::MAX), 1024);
        assert_eq!(budget(102400, 15000, usize::MAX), 2048);
        for cap in [512, 2048, 4096, 8192] {
            assert_eq!(budget(32768, 15000 + cap, cap), cap);
        }
        assert_eq!(budget(32768, 476, 8192), 158);
        assert_eq!(budget(32768, 61, 512), 20);
        assert_eq!(budget(32768, 2, 512), 0);
        assert_eq!(budget(32768, 5000, 0), 0);
    }
}
