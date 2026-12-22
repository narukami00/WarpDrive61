//! Direct long-context measurements on one growing prefix. Each reply
//! branches from exactly the same state as the next prefix extension.
use super::*;
pub(super) struct Checkpoint {
    history: History,
    at: usize,
    mpos: usize,
    tail_pos3: [[i32; 3]; 3],
    buffers: Vec<(u64, Vec<f32>)>,
}
impl Checkpoint {
    pub(super) fn save(r: &Runner) -> Self {
        // KV and complete groups are append-only, and causal bounds hide
        // stale suffixes after rewind. Save only mutable state.
        let mut regions = vec![(r.recurrent, STATE), (r.ple_state, 10 * 8192)];
        if let Some(s) = &r.sparse {
            regions.push((s.tail, 10 * 384));
        }
        let buffers = regions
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
        let mut steps = 0;
        for i in 0..n {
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
