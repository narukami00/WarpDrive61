//! Private pipe protocol. A request is a length-prefixed UTF-8 prompt with
//! explicit control tokens. Only the HTTP adapter inserts these boundaries.
use crate::engine::Engine;
use std::{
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
    fn ctx(&self) -> usize;
    fn batch(&self) -> usize;
    fn vocab(&self) -> &crate::token::Tokenizer;
    fn reset_state(&mut self);
    fn ingest(&mut self, ids: &[u32], pos: usize, last: bool) -> u32;
    fn begin_reply(&mut self, _pos: usize, _n: usize) {}
    fn next_token(&mut self, id: u32, pos: usize) -> u32;
    fn end_reply(&mut self) {}
}
impl Backend for Engine {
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
fn encode(e: &impl Backend, prompt: &str) -> Vec<u32> {
    let mut ids = vec![];
    for (i, part) in prompt.split('\x01').enumerate() {
        let text = if i == 0 {
            part
        } else {
            ids.push(match part.as_bytes()[0] {
                b'S' => 248045,
                b'E' => 248046,
                b'T' => 248068,
                b'F' => 248069,
                b'C' => 248058,
                b'D' => 248059,
                b'R' => 248066,
                b'Z' => 248067,
                _ => panic!("invalid control"),
            });
            &part[1..]
        };
        ids.extend(e.vocab().encode(text));
    }
    ids
}

// Budget includes the closing token. Keep at least two thirds of the
// actual reply window for content, even near the context boundary.
fn budget(ctx: usize, available: usize, requested: usize) -> usize {
    let ceiling = available.saturating_sub(1) / 3;
    let desired = if requested == usize::MAX {
        (ctx / 32).clamp(64, 2048)
    } else {
        requested
    };
    desired.min(ceiling)
}

pub fn serve(mut e: impl Backend) {
    let cancel = Arc::new(AtomicUsize::new(0));
    let flag = cancel.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = io::stdin().lock();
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
            io::Read::read_exact(&mut reader, &mut data).unwrap();
            if tx
                .send((seq, limit, requested, String::from_utf8(data).unwrap()))
                .is_err()
            {
                break;
            }
        }
    });
    let mut out = io::stdout().lock();
    writeln!(out, "ready {}", e.ctx()).unwrap();
    let mut history = String::new();
    let mut pos = 0;
    for (seq, limit, requested, prompt) in rx {
        let reuse = pos > 0 && prompt.len() > history.len() && prompt.starts_with(&history);
        let suffix = if reuse {
            &prompt[history.len()..]
        } else {
            &prompt
        };
        let ids = encode(&e, suffix);
        let cached = if reuse { pos } else { 0 };
        let total = cached + ids.len();
        if limit == 0 {
            writeln!(out, "count {total}").unwrap();
            continue;
        }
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
        if !reuse {
            e.reset_state();
            pos = 0
        }
        let stopped = || cancel.load(Ordering::Relaxed) == seq;
        let start = Instant::now();
        let mut id = 248046;
        let mut done = 0;
        while done < ids.len() && !stopped() {
            let left = ids.len() - done;
            let count = left.div_ceil(left.div_ceil(e.batch()));
            id = e.ingest(&ids[done..done + count], pos, count == left);
            done += count;
            pos += count;
            writeln!(out, "progress {pos}").unwrap();
        }
        let pre = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut reasoning = cap > 0;
        e.begin_reply(pos, n);
        let mut generated = vec![];
        let mut steps = 0;
        while steps < n && !stopped() {
            if reasoning && id != 248069 && (steps + 1 >= cap || matches!(id, 248044..=248046)) {
                // Feed the boundary through the model, preserving its recurrent state.
                id = 248069;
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
            id = e.next_token(id, pos);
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
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserves_answer_space() {
        assert_eq!(budget(32768, 15000, usize::MAX), 1024);
        assert_eq!(budget(102400, 15000, usize::MAX), 2048);
        assert_eq!(budget(32768, 476, 8192), 158);
        assert_eq!(budget(32768, 61, 512), 20);
        assert_eq!(budget(32768, 2, 512), 0);
        assert_eq!(budget(32768, 5000, 0), 0);
    }
}
