//! Direct long-context measurements on one growing prefix. Each reply
//! branches from exactly the same state as the next prefix extension.
use super::*;
use crate::worker::cache::{invalid, Stream};

// Serialize only complete pooled groups. Partial groups are in the mutable
// tail. Recompute layer strides for the current context allocation.
pub(super) fn transfer(
    r: &Runner,
    s: &mut Stream,
    from: usize,
    to: usize,
    load: bool,
) -> std::io::Result<()> {
    let mut buf = vec![0.; (to - from).min(4096) * 512];
    let mut copy = |mut addr: u64, mut n: usize| -> std::io::Result<()> {
        while n > 0 {
            let count = buf.len().min(n);
            let data = &mut buf[..count];
            if load {
                s.get_floats(data)?;
                r.g.floats(addr, data);
            } else {
                r.g.read(addr, data);
                s.put_floats(data)?;
            }
            addr += (count * 4) as u64;
            n -= count;
        }
        Ok(())
    };
    spans(r, from, to, &mut copy)
}

pub(super) fn load_kv(r: &Runner, s: &mut Stream, pos: usize) -> std::io::Result<()> {
    const BLOCK: usize = 2 << 20;
    if pos >= 8192 && std::env::var("WARP_Q4_RESTORE_PIPE").as_deref() != Ok("0") {
        if let Some(mut pipe) = crate::gpu::UploadPair::new(&r.g, BLOCK) {
            return s.segments(pos, |s, from, to| {
                spans(r, from, to, |addr, floats| {
                    for offset in (0..floats * 4).step_by(BLOCK) {
                        let size = BLOCK.min(floats * 4 - offset);
                        s.upload(&mut pipe, addr + offset as u64, size)?;
                    }
                    Ok(())
                })
            });
        }
    }
    s.segments(pos, |s, from, to| transfer(r, s, from, to, true))
}

// One layout for saves, serial restores and pipelined restores.
fn spans(
    r: &Runner,
    from: usize,
    to: usize,
    mut copy: impl FnMut(u64, usize) -> std::io::Result<()>,
) -> std::io::Result<()> {
    for i in 0..10 {
        copy(r.kv + ((i * r.ctx + from) * 2048) as u64, (to - from) * 512)?;
        if let Some(sp) = &r.sparse {
            copy(
                sp.pooled + ((i * sp.groups + from / 4) * 512) as u64,
                (to / 4 - from / 4) * 128,
            )?;
        }
    }
    Ok(())
}
// Two-context exchange. Hold just the overlap plus growth space in RAM.
// Layout is ten fixed-stride KV + pooled pairs, independent of which
// direction we switch. A long suffix can stay at its original device
// addresses while a shorter conversation owns the low rows.
pub(super) const WORDS_PER_ROW: usize = 10 * (512 + 32);

fn capacity(old: usize, next: usize, prior: usize, budget: usize, ctx: usize) -> usize {
    let small = old.min(next);
    let max_rows = (budget / (WORDS_PER_ROW * 4)).min(ctx) / 4 * 4;
    if small < 8192 || max_rows < small {
        return 0;
    }
    if prior >= small && prior <= max_rows {
        return prior;
    }
    // With a larger operator budget, park all rows to keep the full
    // elastic expert cache available even during a short project turn.
    let large = old.max(next);
    let target = if large <= max_rows { large } else { small };
    (target + 2048).next_multiple_of(1024).min(max_rows)
}

#[cfg(test)]
#[test]
fn exchange_never_parks_overlapping_suffixes_or_partial_groups() {
    for (a, b) in [(54057, 104042), (104042, 54057), (99999, 100001), (8192, 8192)] {
        let need = a.min(b);
        let width = capacity(a, b, 0, 4096 << 20, 126976);
        assert!(width >= need && width % 4 == 0 && width <= 126976);
        assert_eq!(capacity(b, a, width, 4096 << 20, 126976), width);
        assert_eq!(capacity(a, b, width, (need - 1) * WORDS_PER_ROW * 4, 126976), 0);
    }
    assert_eq!(capacity(54057, 104042, 0, 1536 << 20, 126976), 56320);
    assert!(capacity(54057, 104042, 0, 2560 << 20, 126976) >= 104042);
    assert_eq!(capacity(8191, 54057, 0, 1536 << 20, 126976), 0);
    assert_eq!(capacity(104042, 54057, 0, 0, 126976), 0);
}

pub(super) fn exchange(
    r: &mut Runner,
    host: &mut Vec<f32>,
    old: usize,
    next: usize,
    ready: bool,
    check: &dyn Fn() -> std::io::Result<()>,
) -> std::io::Result<(bool, bool)> {
    let prior = host.len() / WORDS_PER_ROW;
    let tail = r.hot.as_mut().and_then(|h| h.parked.take());
    let limit = std::env::var("WARP_Q4_RESIDENT_MIB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1536)
        .min(4096)
        << 20;
    let available = crate::gguf::Map::available_ram_bytes();
    // Keep a margin for the desktop and other checkpoint allocations.
    // Hysteresis prevents churn if available memory dips after admission.
    let floor_mib = if prior < old.min(next) { 1536 } else { 1280 };
    let room = (available + host.len() * 4).saturating_sub(floor_mib << 20);
    let cut = capacity(old, next, prior, limit.min(room), r.ctx);
    if cut == 0 || (prior > 0 && cut < prior) || r.hot.is_none() || r.sparse.is_none() {
        *host = vec![];
        return Ok((false, false));
    }
    let reuse = ready && prior == cut && (next <= cut || tail == Some((cut, next)));
    if prior != cut {
        *host = vec![];
        check()?;
        if host.try_reserve_exact(cut * WORDS_PER_ROW).is_err() {
            return Ok((false, false));
        }
        // Initialize incrementally to bound the cancellation delay.
        while host.len() < cut * WORDS_PER_ROW {
            if let Err(err) = check() {
                *host = vec![];
                return Err(err);
            }
            host.resize((host.len() + (2 << 20)).min(cut * WORDS_PER_ROW), 0.);
        }
    }
    check()?;
    let hot = r.hot.as_mut().unwrap();
    hot.reserve_kv(&r.g, old.max(next));
    hot.drain(&r.g);
    // Do not let the incoming upload overwrite the outgoing data before
    // capturing it. All span sizes include only complete pooled groups.
    let layout = |rows: usize| {
        let mut parts = Vec::with_capacity(20);
        spans(r, 0, rows.min(cut), |p, n| {
            parts.push((p, n));
            Ok(())
        })?;
        Ok::<_, std::io::Error>(parts)
    };
    let from = layout(old)?;
    let to = layout(if reuse { next } else { 0 })?;
    let strides = layout(cut)?;
    const BLOCK: usize = 512 << 10; // 2 MiB in f32 words
    let mut pipe = crate::gpu::ExchangePipe::new(&r.g, BLOCK);
    let mut scratch = vec![0.; if reuse && pipe.is_none() { BLOCK } else { 0 }];
    let mut offset = 0;
    for ((&(addr, n), &(_, m)), &(_, stride)) in from.iter().zip(&to).zip(&strides) {
        let buf = &mut host[offset..offset + stride];
        for at in (0..n.max(m)).step_by(BLOCK) {
            check()?;
            let src = addr + (at * 4) as u64;
            let save = n.saturating_sub(at).min(BLOCK);
            let load = m.saturating_sub(at).min(BLOCK);
            if let Some(p) = &mut pipe {
                p.exchange(src, &mut buf[at..], save, load);
            } else if load == 0 {
                r.g.read(src, &mut buf[at..at + save]);
            } else {
                if save > 0 {
                    r.g.read(src, &mut scratch[..save]);
                }
                r.g.floats(src, &buf[at..at + load]);
                buf[at..at + save].copy_from_slice(&scratch[..save]);
            }
        }
        offset += stride;
    }
    drop(pipe);
    debug_assert_eq!(offset, host.len());
    if old > cut {
        r.hot.as_mut().unwrap().parked = Some((cut, old));
    }
    Ok((reuse, true))
}

pub(super) struct Checkpoint {
    history: History,
    at: usize,
    mpos: usize,
    tail_pos3: [[i32; 3]; 3],
    buffers: Vec<(u64, Vec<f32>)>,
}
impl Checkpoint {
    pub(super) fn write(&self, s: &mut Stream) -> std::io::Result<()> {
        for v in self.history.0 {
            s.put32(v.unwrap_or(u32::MAX))?;
        }
        s.put32(self.mpos as u32)?;
        for v in self.tail_pos3.iter().flatten() {
            s.put32(*v as u32)?;
        }
        for (_, v) in &self.buffers {
            s.put_floats(v)?;
        }
        Ok(())
    }
    pub(super) fn read(r: &Runner, s: &mut Stream, at: usize) -> std::io::Result<Self> {
        let mut history = History([None; 2]);
        for id in &mut history.0 {
            let v = s.get32()?;
            if v != u32::MAX {
                if v >= 248320 {
                    return Err(invalid());
                }
                *id = Some(v);
            }
        }
        let mpos = s.get32()? as usize;
        if mpos == 0 || mpos > at {
            return Err(invalid());
        }
        let mut tail_pos3 = [[0; 3]; 3];
        for v in tail_pos3.iter_mut().flatten() {
            *v = s.get32()? as i32;
        }
        let mut buffers = Vec::new();
        for (ptr, n) in Self::regions(r) {
            let mut v = vec![0.; n];
            s.get_floats(&mut v)?;
            buffers.push((ptr, v));
        }
        Ok(Self {
            history,
            at,
            mpos,
            tail_pos3,
            buffers,
        })
    }
    fn regions(r: &Runner) -> Vec<(u64, usize)> {
        // KV and complete groups are append-only, and causal bounds hide
        // stale suffixes after rewind. Save only mutable state.
        let mut regions = vec![(r.recurrent, STATE), (r.ple_state, 10 * 8192)];
        if let Some(s) = &r.sparse {
            regions.push((s.tail, 10 * 384));
        }
        regions
    }
    pub(super) fn save(r: &Runner) -> Self {
        let buffers = Self::regions(r)
            .into_iter()
            .map(|(ptr, n)| {
                let mut buf = vec![0.; n];
                r.g.read(ptr, &mut buf);
                (ptr, buf)
            })
            .collect();
        Self {
            history: r.history,
            at: r.at,
            mpos: r.mpos,
            tail_pos3: r.tail_pos3,
            buffers,
        }
    }
    pub(super) fn restore(&self, r: &mut Runner) {
        if let Some(hot) = r.hot.as_mut() {
            hot.drain(&r.g);
        }
        for (ptr, buf) in &self.buffers {
            r.g.floats(*ptr, buf)
        }
        r.at = self.at;
        r.mpos = self.mpos;
        r.tail_pos3 = self.tail_pos3;
        r.history = self.history;
        if let Some(m) = r.mtp.as_mut() {
            m.reset();
        }
        r.g.sync();
    }
}
pub(super) fn run(r: &mut Runner, probes: &[usize], batch: usize, n: usize) {
    let pairs = std::env::var("WARP_Q4_PROBE_MV").ok().map(|v| {
        let pairs = v.parse::<usize>().expect("number of warm pairs");
        assert!((1..=20).contains(&pairs) && n >= 2);
        pairs
    });
    let v = &r.weights.vocab;
    let mut corpus = v.single_turn("", Effort::Off);
    let closing = corpus.split_off(corpus.len() - 7);
    corpus.extend(v.0.encode("Read this operations archive. Keep the recovery phrase for project Juniper in mind for the final request.\nProject Juniper recovery phrase: amber falcon.\n"));
    let mut suffix=v.0.encode("\nEnd of archive.\nWhat is the recovery phrase for project Juniper? Give it on line one, then write a Python function returning the first non-repeating character in a string and explain its time complexity.");
    suffix.extend(closing);
    let mut seed = 709u32;
    while corpus.len() < *probes.last().unwrap() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let site = [
            "Miami", "Dubai", "London", "Oslo", "Dhaka", "Tokyo", "Lima", "Paris",
        ][seed as usize % 8];
        let job = [
            "rebuilt the cache",
            "checked the daily report",
            "verified the backup",
            "replaced a sensor",
            "reviewed access logs",
            "updated the dashboard",
            "rotated the logs",
            "completed the inventory",
        ][seed as usize / 256 % 8];
        corpus.extend(v.0.encode(&format!(
            "Log {}: the {} team {} for unit {}. No action needed.\n",
            seed % 100000,
            site,
            job,
            seed / 2048 % 999
        )));
    }
    r.reset();
    let mut seconds = 0.;
    for &total in probes {
        let end = total - suffix.len();
        while r.at < end {
            let to = end.min(r.at + 2048);
            let t = Instant::now();
            r.extend(&corpus[r.at..to], batch);
            let dt = t.elapsed().as_secs_f64();
            seconds += dt;
            eprintln!(
                "prefix {} in {seconds:.2}s ({:.2} tok/s), last chunk {dt:.2}s",
                r.at,
                r.at as f64 / seconds
            );
        }
        let cp = Checkpoint::save(r);
        let t = Instant::now();
        let (mut id, _) = r.extend(&suffix, batch);
        let pp = seconds + t.elapsed().as_secs_f64();
        assert_eq!(r.at, total);
        let mut logits = vec![0.; 248320];
        r.g.read(r.logits, &mut logits);
        let first = id;
        let t = Instant::now();
        let mut reply = Vec::new();
        let mut ordinary_ids = Vec::with_capacity(n);
        let mut steps = 0;
        for i in 0..n {
            ordinary_ids.push(id);
            if matches!(id, 248044 | 248046) {
                break;
            }
            reply.extend_from_slice(r.weights.vocab.0.bytes(id));
            if i + 1 < n {
                id = r.advance(id);
                steps += 1;
            }
        }
        let tg = t.elapsed().as_secs_f64();
        let output = String::from_utf8_lossy(&reply);
        eprintln!("probe {total}: pp {pp:.3}s {:.2} tok/s, decode {steps} in {tg:.3}s {:.2} tok/s, recall={}\n{output}",total as f64/pp,steps as f64/tg,output.to_lowercase().contains("amber falcon"));
        cp.restore(r);
        let (single, _) = r.extend(&suffix, 1);
        let mut check = vec![0.; 248320];
        r.g.read(r.logits, &mut check);
        let diff = check
            .iter()
            .zip(&logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "suffix replay {} tokens: first {first}/{single}, different logits {diff}, finite={}",
            suffix.len(),
            check.iter().chain(&logits).all(|x| x.is_finite())
        );
        assert!(
            first == single && diff == 0 && check.iter().chain(&logits).all(|x| x.is_finite()),
            "sparse suffix parity failed at {total}"
        );
        if std::env::var("WARP_Q4_PROBE_SPEC").as_deref() == Ok("1") && r.mtp.is_some() && r.mtp_k > 0 {
            cp.restore(r);
            let (mut sid, _) = r.extend(&suffix, batch);
            assert_eq!(sid, first, "spec suffix first token mismatch at {total}");
            let mut prompt_tail = Vec::with_capacity(suffix.len() + 256);
            prompt_tail.extend_from_slice(&corpus[end.saturating_sub(256)..end]);
            prompt_tail.extend_from_slice(&suffix);
            let mut copier = copy::Copier::with_min(&prompt_tail, 24.min(batch), 8);
            let mut verified = Vec::new().into_iter();
            let mut spec_ids = Vec::with_capacity(n);
            let ts = Instant::now();
            loop {
                spec_ids.push(sid);
                if matches!(sid, 248044 | 248046) || spec_ids.len() == n {
                    break;
                }
                let rem = n - spec_ids.len();
                sid = if verified.len() > 0 {
                    verified.next().unwrap()
                } else if let Some(pred) = copier.try_next(r, &spec_ids, rem) {
                    verified = pred.into_iter();
                    verified.next().unwrap()
                } else {
                    verified = r.mtp_next(sid, rem).into_iter();
                    verified.next().unwrap()
                };
            }
            let stg = ts.elapsed().as_secs_f64();
            let ssteps = spec_ids.len() - 1;
            assert_eq!(spec_ids, ordinary_ids, "probe spec token mismatch at {total}");
            if let Some(m) = r.mtp.as_ref() {
                m.report();
            }
            eprintln!(
                "probe_spec {total}: decode {ssteps} in {stg:.3}s {:.2} tok/s exact_match=true",
                ssteps as f64 / stg
            );
        }
        if let Some(pairs) = pairs {
            compare_mv(r, &cp, &suffix, batch, n, pairs);
        }
        cp.restore(r);
    }
}

// Alternate the two decode graphs at a real context depth without
// repeating the archive prefill. The suffix recreates the final streams
// and logits, which are intentionally not part of the rewind checkpoint.
fn compare_mv(
    r: &mut Runner,
    cp: &Checkpoint,
    suffix: &[u32],
    batch: usize,
    n: usize,
    pairs: usize,
) {
    let mut other = r.lab_graphs.pop().expect("tuned projection graph");
    let mut active = 0;
    let mut expected = None;
    let mut seconds = [0.; 2];
    let mut steps = [0; 2];
    for pair in 0..=pairs {
        let mut reference = Vec::new();
        for k in 0..2 {
            let side = (pair + k) % 2;
            if side != active {
                std::mem::swap(&mut r.plan, &mut other);
                active = side;
            }
            cp.restore(r);
            let (mut id, _) = r.extend(suffix, batch);
            let mut ids = Vec::with_capacity(n);
            ids.push(id);
            let start = Instant::now();
            while ids.len() < n && !matches!(id, 248044 | 248046) {
                id = r.advance(id);
                ids.push(id);
            }
            let elapsed = start.elapsed().as_secs_f64();
            let total = cp.at + suffix.len();
            let count = ids.len() - 1;
            assert!(count > 0);
            let state = (ids, r.history.0, r.at, r.mpos, r.tail_pos3);
            assert_eq!(
                expected.get_or_insert_with(|| state.clone()),
                &state,
                "branch mismatch"
            );
            r.verify_suffix(cp.at, &mut reference);
            if pair > 0 {
                steps[side] += count;
                seconds[side] += elapsed;
            }
            eprintln!(
                "mv depth={total} pair={pair} tuned={} steps={count} time={elapsed:.4}s",
                side == 1
            );
        }
    }
    if active != 0 {
        std::mem::swap(&mut r.plan, &mut other);
    }
    r.lab_graphs.push(other);
    eprintln!(
        "mv depth={} steps/side={} split {:.2} tuned {:.2} tok/s, verified",
        cp.at + suffix.len(),
        steps[0],
        steps[0] as f64 / seconds[0],
        steps[1] as f64 / seconds[1]
    );
}
