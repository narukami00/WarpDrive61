//! Prompt-copy experiment for the standalone greedy CLI. The prompt supplies
//! candidates only. Every returned ID comes from the target vocabulary head.
use super::*;
use std::collections::HashMap;

const MIN_MATCH: usize = 5;
const MAX_MATCH: usize = 48;
const MAX_ROWS: usize = 32;
const BACKUP: usize = (STATE + 10 * 8192 + 10 * 384) * 4;

pub(super) struct Copier {
    prompt: Vec<u32>,
    ends: HashMap<[u32; MIN_MATCH], Vec<usize>>,
    rows: usize,
    proposed: usize,
    accepted: usize,
    attempts: usize,
    replays: usize,
    cooldown: usize,
}

impl Copier {
    pub(super) fn new(prompt: &[u32], rows: usize) -> Self {
        let mut ends: HashMap<_, Vec<_>> = HashMap::new();
        for (i, key) in prompt.windows(MIN_MATCH).enumerate() {
            let k: [u32; MIN_MATCH] = key.try_into().unwrap();
            ends.entry(k).or_default().push(i + MIN_MATCH);
        }
        Self {
            prompt: prompt.to_vec(),
            ends,
            rows,
            proposed: 0,
            accepted: 0,
            attempts: 0,
            replays: 0,
            cooldown: 0,
        }
    }

    fn continuation(&self, output: &[u32], limit: usize) -> &[u32] {
        if limit < 2 || output.len() < MIN_MATCH {
            return &[];
        }
        let key: &[u32; MIN_MATCH] = output.last_chunk().unwrap();
        let Some(ends) = self.ends.get(key) else {
            return &[];
        };
        let mut best = 0;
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

    pub(super) fn next(&mut self, r: &mut Runner, output: &[u32], remaining: usize) -> Vec<u32> {
        let current = *output.last().unwrap();
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return vec![r.advance(current)];
        }
        let draft = self.continuation(output, self.rows.min(remaining));
        if draft.is_empty() {
            return vec![r.advance(current)];
        }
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
        predictions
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
fn checkpoint(r: &Runner, backup: u64, restore: bool) {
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
fn heads(r: &mut Runner, streams: u64, backup: u64, n: usize) -> Vec<u32> {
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
    g.launch(
        "q4_copy_head4",
        248320 / 8,
        b.div_ceil(4),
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
    ids
}

fn verify(r: &mut Runner, inputs: &[u32]) -> Vec<u32> {
    let n = inputs.len();
    assert!((2..=MAX_ROWS).contains(&n) && r.at + n <= r.ctx);
    let (streams, backup) = r.workspace.draft_space(n, BACKUP);
    let (start, start_mpos, start_tail, history) = (r.at, r.mpos, r.tail_pos3, r.history);
    checkpoint(r, backup, false);
    r.ingest_prompt(inputs, n);
    let grouped = std::env::var_os("WARP_Q4_COMPACT_HEAD").is_none()
        && std::env::var_os("WARP_Q4_COPY_SERIAL").is_none();
    let predictions = grouped.then(|| heads(r, streams, backup, n));
    let mut output = Vec::with_capacity(n);
    // A successful batch commits n inputs and yields n next IDs including
    // the bonus prediction. On rejection, keep only the matching prefix
    // and the first corrected prediction. Never emit an unchecked ID.
    for row in 0..n {
        let id = if let Some(ids) = &predictions {
            ids[row]
        } else {
            r.g.copy(r.streams, streams + (row * 8192 * 4) as u64, 8192 * 4);
            r.predict()
        };
        output.push(id);
        if row + 1 < n && inputs[row + 1] != id {
            checkpoint(r, backup, true);
            r.at = start;
            r.mpos = start_mpos;
            r.tail_pos3 = start_tail;
            r.history = history;
            let used = row + 1;
            let replay = if used == 1 {
                r.advance(inputs[0])
            } else {
                r.extend(&inputs[..used], used).0
            };
            assert_eq!(id, replay, "rejected prefix changed greedy prediction");
            return output;
        }
    }
    if let Some(hot) = r.hot.as_mut() {
        hot.pump_uploads(&r.g, &r.weights.experts, true);
    }
    output
}

pub(super) fn worker(r: &Runner, text: &str, limit: usize) -> Option<Copier> {
    let rows = std::env::var("WARP_Q4_WORK_COPY")
        .ok()?
        .parse::<usize>()
        .ok()?;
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
