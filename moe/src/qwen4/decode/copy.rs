//! Prompt-copy experiment for the standalone greedy CLI. The prompt supplies
//! candidates only. Every returned ID comes from the target vocabulary head.
use super::*;
use std::collections::HashMap;

const MIN_MATCH: usize = 5;
const MAX_MATCH: usize = 48;
const MAX_ROWS: usize = 32;
pub(super) const BACKUP: usize = (STATE + 10 * 8192 + 10 * 384) * 4;

pub(super) struct Copier {
    prompt: Vec<u32>,
    ends: HashMap<[u32; MIN_MATCH], Vec<usize>>,
    rows: usize,
    min_req: usize,
    proposed: usize,
    accepted: usize,
    attempts: usize,
    replays: usize,
    cooldown: usize,
}

impl Copier {
    pub(super) fn new(prompt: &[u32], rows: usize) -> Self {
        Self::with_min(prompt, rows, MIN_MATCH)
    }

    pub(super) fn with_min(prompt: &[u32], rows: usize, min_req: usize) -> Self {
        let mut ends: HashMap<_, Vec<_>> = HashMap::new();
        for (i, key) in prompt.windows(MIN_MATCH).enumerate() {
            let k: [u32; MIN_MATCH] = key.try_into().unwrap();
            ends.entry(k).or_default().push(i + MIN_MATCH);
        }
        Self {
            prompt: prompt.to_vec(),
            ends,
            rows,
            min_req: min_req.max(MIN_MATCH),
            proposed: 0,
            accepted: 0,
            attempts: 0,
            replays: 0,
            cooldown: 0,
        }
    }

    fn continuation(&self, output: &[u32], limit: usize) -> &[u32] {
        if limit < 2 || output.len() < self.min_req {
            return &[];
        }
        let key: &[u32; MIN_MATCH] = output.last_chunk().unwrap();
        let Some(ends) = self.ends.get(key) else {
            return &[];
        };
        let mut best = self.min_req - 1;
        let mut found = &[][..];
        // Prefer the latest match among equal-length prefixes. Cap the
        // search on highly repetitive inputs, never the model context.
        for &end in ends.iter().rev().take(64) {
            let len = self.prompt[..end]
                .iter()
                .rev()
                .zip(output.iter().rev())
                .take(MAX_MATCH)
                .take_while(|(a, b)| a == b)
                .count();
            if len <= best {
                continue;
            }
            let tail = &self.prompt[end..];
            let n = tail
                .iter()
                .take(limit - 1)
                .take_while(|&&id| id < 248044)
                .count();
            if n == 0 {
                continue;
            }
            best = len;
            found = &tail[..n];
        }
        found
    }

    /// Attempt prompt-copy speculation if a prompt continuation matches; returns None
    /// on cooldown or no match so a unified caller can fall back to blk.40 MTP drafting.
    pub(super) fn try_next(
        &mut self,
        r: &mut Runner,
        output: &[u32],
        remaining: usize,
    ) -> Option<Vec<u32>> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        let draft = self.continuation(output, self.rows.min(remaining));
        if draft.is_empty() {
            return None;
        }
        let current = *output.last().unwrap();
        let mut inputs = Vec::with_capacity(draft.len() + 1);
        inputs.push(current);
        inputs.extend_from_slice(draft);
        let predictions = verify(r, &inputs);
        let proposed = draft.len();
        self.attempts += 1;
        self.proposed += proposed;
        self.accepted += predictions.len() - 1;
        if predictions.len() < inputs.len() {
            self.replays += 1;
            if predictions.len() <= 3 {
                self.cooldown = 8;
            }
        }
        Some(predictions)
    }

    pub(super) fn next(&mut self, r: &mut Runner, output: &[u32], remaining: usize) -> Vec<u32> {
        let current = *output.last().unwrap();
        self.try_next(r, output, remaining)
            .unwrap_or_else(|| vec![r.advance(current)])
    }

    pub(super) fn worker_block(
        &mut self,
        r: &mut Runner,
        output: &[u32],
        left: usize,
    ) -> Option<Vec<u32>> {
        // Require a longer match for the worker. Short formulaic chat
        // fragments rarely offset a rejected verification batch.
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        if self.attempts >= 2 && self.accepted < self.attempts * 3 {
            return None;
        }
        if output.len() < 8 || left < 4 {
            return None;
        }
        let key: &[u32; MIN_MATCH] = output.last_chunk().unwrap();
        if !self.ends.get(key).is_some_and(|ends| {
            ends.iter()
                .rev()
                .take(64)
                .any(|&end| end >= 8 && self.prompt[end - 8..end] == output[output.len() - 8..])
        }) {
            return None;
        }
        Some(self.next(r, output, left))
    }

    pub(super) fn report(&self) {
        eprintln!(
            "prompt-copy rows={} attempts={} accepted={}/{} replay={}",
            self.rows, self.attempts, self.accepted, self.proposed, self.replays
        );
    }
}

// Back up only non-append-only state on device. KV and completed pooled
// rows are masked by position. Speculative rows are overwritten on reuse.
// Store the snapshot in the unused end of the prefill arena. Neither the
// single-token graph nor the head uses this arena.
pub(super) fn checkpoint(r: &Runner, backup: u64, restore: bool) {
    let mut offset = backup;
    let mut transfer = |address, bytes| {
        if restore {
            r.g.copy(address, offset, bytes)
        } else {
            r.g.copy(offset, address, bytes)
        }
        offset += bytes as u64;
    };
    transfer(r.recurrent, STATE * 4);
    transfer(r.ple_state, 10 * 8192 * 4);
    if let Some(s) = &r.sparse {
        transfer(s.tail, 10 * 384 * 4);
    }
    debug_assert!(offset <= backup + BACKUP as u64);
}

// Reuse the tiled vocabulary weights across four positions. The residual
// rows remain at the front of the prefill workspace until all heads finish.
fn heads(r: &mut Runner, streams: u64, backup: u64, n: usize) -> (Vec<u32>, u64) {
    let b = n as u32;
    let mut p = streams + (n * 8192 * 4) as u64;
    let mut alloc = |width: usize| {
        let a = p;
        p += (n * width * 4).next_multiple_of(256) as u64;
        a
    };
    let xn = alloc(8192);
    let packed = alloc(2560);
    let gate = alloc(8192);
    let low = alloc(256);
    let act = alloc(256);
    let norm = alloc(2048);
    let results = alloc(2);
    let logits = alloc(248320);
    assert!(p <= backup);
    let g = &mut r.g;
    let w = &r.device;
    g.launch(
        "q4_stream_norm",
        4,
        b,
        256,
        &mut [streams, w["output_hc_norm.weight"], xn],
    );
    g.launch("quant_rows", b, 32, 256, &mut [xn, packed, 8192]);
    g.launch(
        "q4_mm8",
        4,
        b.div_ceil(8),
        128,
        &mut [w["output_hc_down.weight"], packed, low, 8192, 256, n as u64],
    );
    g.launch("q4_hc_low", 1, b, 256, &mut [low, act, 0]);
    g.launch("quant_rows", b, 1, 256, &mut [act, packed, 256]);
    g.launch(
        "q4_mm8",
        128,
        b.div_ceil(8),
        128,
        &mut [w["output_hc_up.weight"], packed, gate, 256, 8192, n as u64],
    );
    g.launch("q4_hc_mix", 8, b, 256, &mut [xn, gate, norm]);
    let (head_k, head_y) = match b {
        2 => ("q4_copy_head2", 1u32),
        3 => ("q4_copy_head3", 1u32),
        4 => ("q4_copy_head4", 1u32),
        5 => ("q4_copy_head5", 1u32),
        6 => ("q4_copy_head6", 1u32),
        7 => ("q4_copy_head7", 1u32),
        _ => ("q4_copy_head4", b.div_ceil(4)),
    };
    g.launch(
        head_k,
        248320 / 8,
        head_y,
        256,
        &mut [
            w["output.weight"],
            norm,
            logits,
            HEAD_BLOCKS as u64,
            n as u64,
        ],
    );
    for i in 0..n as u64 {
        g.launch(
            "argmax",
            1,
            1,
            1024,
            &mut [logits + i * 248320 * 4, results + i * 8, 248320],
        );
    }
    let mut top = vec![0.; n * 2];
    g.read(results, &mut top);
    let ids: Vec<_> = top
        .chunks_exact(2)
        .map(|pair| {
            assert!((0.0..248320.).contains(&pair[0]) && pair[1].is_finite());
            pair[0] as u32
        })
        .collect();
    if std::env::var_os("WARP_Q4_AUDIT_COPY").is_some() {
        let mut reference = vec![0.; 248320];
        let mut actual = vec![0.; 248320];
        for (i, id) in ids.iter().enumerate() {
            r.g.copy(r.streams, streams + (i * 8192 * 4) as u64, 8192 * 4);
            assert_eq!(*id, r.predict());
            r.g.read(r.logits, &mut reference);
            r.g.read(logits + (i * 248320 * 4) as u64, &mut actual);
            assert!(
                reference
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                "candidate logit mismatch at row {i}"
            );
        }
        eprintln!("copy head audit: {n} rows matched all logits");
    }
    r.g.copy(r.logits, logits + ((n - 1) * 248320 * 4) as u64, 248320 * 4);
    (ids, logits)
}

pub(super) fn verify(r: &mut Runner, inputs: &[u32]) -> Vec<u32> {
    let n = inputs.len();
    assert!((2..=MAX_ROWS).contains(&n) && r.at + n <= r.ctx);
    let rewind_bytes = prefill::RewindTrace::bytes(n);
    let use_fast_rewind = r.mpos == r.at
        && std::env::var_os("WARP_Q4_SLOW_REWIND").is_none()
        && ((n + 1) << 20) + BACKUP + rewind_bytes <= r.workspace.bytes;
    let grouped = std::env::var_os("WARP_Q4_COMPACT_HEAD").is_none()
        && std::env::var_os("WARP_Q4_COPY_SERIAL").is_none();
    let use_vgraph = use_fast_rewind
        && grouped
        && n <= 8
        && r.profile.is_none()
        && std::env::var_os("WARP_Q4_AUDIT_COPY").is_none()
        && std::env::var_os("WARP_Q4_NO_VGRAPH").is_none();
    let (start, start_mpos, start_tail, history) = (r.at, r.mpos, r.tail_pos3, r.history);
    if use_vgraph {
        let hot_min = if std::env::var_os("WARP_Q4_NO_HOT_PREFILL").is_none() {
            r.hot.as_ref().map_or(40, HotCache::min_layer)
        } else {
            40
        };
        let sp_grp = r.sparse.as_ref().is_some_and(|s| s.grouped_prefill);
        let key = (n, hot_min, sp_grp);
        if !r.vgraphs.contains_key(&key) {
            if let Some(vg) = vgraph::VerifyGraph::capture(r, n) {
                if std::env::var_os("WARP_Q4_MEM_LOG").is_some() {
                    eprintln!("mem_log event=after_vgraph_capture n={n} free_mib={}", r.g.free() >> 20);
                }
                r.vgraphs.insert(key, vg);
            }
        }
        let log_rewind = std::env::var_os("WARP_Q4_REWIND_TIMES").is_some();
        if let Some(vg) = r.vgraphs.remove(&key) {
            let ids = vg.run(r, inputs);
            let mut output = Vec::with_capacity(n);
            for row in 0..n {
                let id = ids[row];
                output.push(id);
                if row + 1 < n && inputs[row + 1] != id {
                    let used = row + 1;
                    let rw_t0 = log_rewind.then(|| {
                        r.g.sync();
                        Instant::now()
                    });
                    r.g.copy(r.streams, vg.streams + (row * 8192 * 4) as u64, 8192 * 4);
                    r.g.copy(r.logits, vg.logits + (row * 248320 * 4) as u64, 248320 * 4);
                    checkpoint(r, vg.backup, true);
                    r.at = start;
                    r.mpos = start_mpos;
                    r.tail_pos3 = start_tail;
                    r.history = history;
                    r.weights.table.advance_history(&mut r.history, &inputs[..used]);
                    let old = start_tail;
                    for j in 0..3 {
                        let idx = used as isize - 3 + j as isize;
                        r.tail_pos3[j] = if idx < 0 {
                            old[(3 + idx) as usize]
                        } else {
                            [(start_mpos + idx as usize) as i32; 3]
                        };
                    }
                    r.apply_rewind(&vg.rewind, start, start_mpos, used);
                    if let Some(t0) = rw_t0 {
                        r.g.sync();
                        eprintln!(
                            "rewind_ms path=vgraph n={n} used={used} ms={:.3}",
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    r.at = start + used;
                    r.mpos = start_mpos + used;
                    if let Some(hot) = r.hot.as_mut() {
                        hot.pump_verify_uploads(&r.g, &r.weights.experts, used);
                    }
                    r.vgraphs.insert(key, vg);
                    return output;
                }
            }
            if let Some(hot) = r.hot.as_mut() {
                hot.pump_verify_uploads(&r.g, &r.weights.experts, n);
            }
            r.vgraphs.insert(key, vg);
            return output;
        }
    }
    let (streams, backup, rewind) = if use_fast_rewind {
        let (s, tail) = r.workspace.draft_space(n, BACKUP + rewind_bytes);
        (s, tail + rewind_bytes as u64, Some(prefill::RewindTrace::at(tail, n)))
    } else {
        let (s, b) = r.workspace.draft_space(n, BACKUP);
        (s, b, None)
    };
    let head_limit = if let Some(tr) = rewind { tr.qkv } else { backup };
    checkpoint(r, backup, false);
    if let Some(tr) = rewind {
        r.ingest_prompt_rewind(inputs, &tr);
    } else {
        r.ingest_prompt(inputs, n);
    }
    let predictions = grouped.then(|| heads(r, streams, head_limit, n));
    let mut output = Vec::with_capacity(n);
    // A successful batch commits n inputs and yields n next IDs including
    // the bonus prediction. On rejection, keep only the matching prefix
    // and the first corrected prediction. Never emit an unchecked ID.
    for row in 0..n {
        let id = if let Some((ids, _)) = &predictions {
            ids[row]
        } else {
            r.g.copy(r.streams, streams + (row * 8192 * 4) as u64, 8192 * 4);
            r.predict()
        };
        output.push(id);
        if row + 1 < n && inputs[row + 1] != id {
            let used = row + 1;
            let log_rewind = std::env::var_os("WARP_Q4_REWIND_TIMES").is_some();
            if let Some(tr) = rewind {
                // Fast bit-exact rewind: copy accepted row's streams & logits BEFORE
                // apply_rewind reuses workspace.base as scratch, restore backup, and roll
                // only DeltaNet + PLE + sparse tail forward by `used` tokens.
                let rw_t0 = log_rewind.then(|| {
                    r.g.sync();
                    Instant::now()
                });
                r.g.copy(r.streams, streams + (row * 8192 * 4) as u64, 8192 * 4);
                if let Some((_, logits_ptr)) = &predictions {
                    r.g.copy(r.logits, logits_ptr + (row * 248320 * 4) as u64, 248320 * 4);
                }
                checkpoint(r, backup, true);
                r.at = start;
                r.mpos = start_mpos;
                r.tail_pos3 = start_tail;
                r.history = history;
                r.weights.table.advance_history(&mut r.history, &inputs[..used]);
                let old = start_tail;
                for j in 0..3 {
                    let idx = used as isize - 3 + j as isize;
                    r.tail_pos3[j] = if idx < 0 {
                        old[(3 + idx) as usize]
                    } else {
                        [(start_mpos + idx as usize) as i32; 3]
                    };
                }
                r.apply_rewind(&tr, start, start_mpos, used);
                if let Some(t0) = rw_t0 {
                    r.g.sync();
                    eprintln!(
                        "rewind_ms path=fast n={n} used={used} ms={:.3}",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                r.at = start + used;
                r.mpos = start_mpos + used;
            } else {
                let rw_t0 = log_rewind.then(|| {
                    r.g.sync();
                    Instant::now()
                });
                checkpoint(r, backup, true);
                r.at = start;
                r.mpos = start_mpos;
                r.tail_pos3 = start_tail;
                r.history = history;
                let replay = if used == 1 {
                    r.advance(inputs[0])
                } else {
                    r.extend(&inputs[..used], used).0
                };
                if let Some(t0) = rw_t0 {
                    r.g.sync();
                    eprintln!(
                        "rewind_ms path=slow n={n} used={used} ms={:.3}",
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                assert_eq!(id, replay, "rejected prefix changed greedy prediction");
            }
            if let Some(hot) = r.hot.as_mut() {
                hot.pump_verify_uploads(&r.g, &r.weights.experts, used);
            }
            return output;
        }
    }
    if let Some(hot) = r.hot.as_mut() {
        hot.pump_verify_uploads(&r.g, &r.weights.experts, n);
    }
    output
}

pub(super) fn worker(r: &Runner, text: &str, limit: usize) -> Option<Copier> {
    let rows = if let Ok(v) = std::env::var("WARP_Q4_WORK_COPY") {
        v.parse::<usize>().ok()?
    } else if std::env::var("WARP_Q4_WORK_SPEC").as_deref() != Ok("0") {
        24usize
    } else {
        return None;
    };
    if !(2..=MAX_ROWS).contains(&rows) || limit < 16 || text.len() < 128 {
        return None;
    }
    if rows > r.workspace.capacity || ((rows + 1) << 20) + BACKUP > r.workspace.bytes {
        eprintln!("prompt-copy disabled for this batch allocation");
        return None;
    }
    // Bound the index rebuild for repeated Pi tool calls. Only the source
    // of hints is limited. The model still receives the entire context.
    let mut start = text.len().saturating_sub(32768);
    if start > 0 {
        while !text.is_char_boundary(start) {
            start += 1;
        }
        // Align to a newline so we never slice inside a \x01 control or image marker.
        if let Some(off) = text[start..].find('\n') {
            start += off + 1;
        }
    }
    let ids = crate::worker::encode(r, &text[start..]);
    Some(Copier::new(&ids, rows))
}

pub(super) fn options(batch: usize, r: &Runner) -> Option<usize> {
    let rows = std::env::var("WARP_Q4_COPY")
        .ok()?
        .parse::<usize>()
        .expect("WARP_Q4_COPY must be a row count");
    if rows == 0 {
        return None;
    }
    assert!(
        (2..=MAX_ROWS).contains(&rows) && rows <= batch,
        "use WARP_Q4_COPY=2..32 and --batch 128"
    );
    r.workspace.draft_space(rows, BACKUP);
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_copy_bounds_and_match() {
        let c = Copier::new(&[9, 1, 2, 3, 4, 5, 6, 7, 248046, 1, 2, 3, 4, 5, 8, 9], 16);
        assert_eq!(c.continuation(&[9, 1, 2, 3, 4, 5], 16), &[6, 7]);
        assert_eq!(c.continuation(&[1, 2, 3, 4, 5], 2), &[8]);
        assert!(c.continuation(&[1, 2, 3, 4, 5], 1).is_empty());
        assert!(c.continuation(&[1, 2, 3, 4], 16).is_empty());
        assert!(c.continuation(&[2, 3, 4, 5, 8, 9], 16).is_empty());
        assert!(c.continuation(&[3, 4, 5, 6, 7], 16).is_empty());
    }
}
