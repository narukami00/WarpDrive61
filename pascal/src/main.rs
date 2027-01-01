mod engine;
mod gguf;
mod gpu;
use engine::Engine;
use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};
fn default_path() -> PathBuf {
    PathBuf::from(std::env::var_os("USERPROFILE").expect("USERPROFILE")).join(".lmstudio/models/llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic-GGUF/gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf")
}
// Match a three-token suffix, preferring the longest recent continuation.
fn draft(history: &[u32], id: u32) -> Option<[u32; 4]> {
    if history.len() < 5 {
        return None;
    }
    let end = history.len();
    let mut best = 2;
    let mut found = None;
    for j in (2..=end - 3).rev() {
        if history[j] != id || history[j - 2..j] != history[end - 2..] {
            continue;
        }
        let mut len = 3;
        while len <= j && len < 16 && history[j - len] == history[end - len] {
            len += 1;
        }
        if len > best {
            best = len;
            found = Some([
                id,
                history[j + 1],
                history[j + 2],
                if j + 3 == end { id } else { history[j + 3] },
            ]);
            if len >= 12 {
                break;
            }
        }
    }
    found
}
fn main() {
    let mut path = default_path();
    let mut args = std::env::args().skip(1);
    let mut prompt = None;
    let mut ctx = 4096;
    let mut max = 512;
    let mut repeat = 1u32;
    let mut bench = false;
    let mut verbose = false;
    let mut serial = false;
    let mut sweep = false;
    let mut lookup = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--file" => {
                prompt = Some(
                    std::fs::read_to_string(args.next().expect("expected prompt file"))
                        .expect("Cannot read UTF-8 prompt"),
                )
            }
            "--model" => path = args.next().unwrap().into(),
            "--ctx" => ctx = args.next().unwrap().parse().unwrap(),
            "-p" | "--prompt" => prompt = args.next(),
            "-n" => max = args.next().unwrap().parse().unwrap(),
            "--repeat" => repeat = args.next().expect("expected count").parse().unwrap(),
            "--lookup" => lookup = true,
            "--sweep" => sweep = true,
            "--serial" => serial = true,
            "--bench" => bench = true,
            "--tokens" => verbose = true,
            _ => {
                println!("pascal [--model FILE] [--ctx 4096] [-n 512] [-p PROMPT | --file FILE] [--bench] [--sweep] [--repeat N] [--serial] [--lookup] [--tokens]");
                return;
            }
        }
    }
    if !(1..=131072).contains(&ctx) || max == 0 || repeat == 0 || (!bench && repeat > 1) {
        eprintln!("Use --ctx 1..131072, positive -n and --repeat. Repeats require --bench.");
        std::process::exit(2)
    }
    if sweep && (!bench || lookup || serial || repeat != 1) {
        eprintln!("Use --sweep with --bench, one pass, batched prompts and greedy decoding.");
        std::process::exit(2);
    }
    let start = Instant::now();
    let mut e = Engine::new(&path, ctx);
    e.prepare();
    if lookup {
        e.enable_lookup();
    }
    eprintln!("Loaded in {:.2}s", start.elapsed().as_secs_f64());
    let interactive = prompt.is_none() && !bench;
    if bench && prompt.is_none() {
        prompt=Some("Explain how a CPU executes an instruction in a way that makes sense to a first-year engineering student. Start with a concrete example of two numbers being added, then follow the instruction through the processor. Explain what the program counter does, how the instruction is decoded, how registers are used, and what happens when the data is missing from the cache. After that, compare the simple example with a modern out-of-order CPU. Include a discussion of branch prediction and speculative execution. Use clear section headings and end with a short glossary of technical terms. Give enough detail for someone to build a simple simulator.".into());
    }
    if interactive {
        println!("Gemma 4 E4B  |  {ctx} tokens  |  /file PATH   /context   /reset   /quit");
    }
    let mut pos = 0;
    let mut input = String::new();
    loop {
        if interactive {
            print!("\nYou> ");
            io::stdout().flush().unwrap();
            input.clear();
            if io::stdin().read_line(&mut input).unwrap() == 0 || input.trim() == "/quit" {
                break;
            }
            if input.trim() == "/reset" {
                pos = 0;
                continue;
            }
            if input.trim().is_empty() {
                continue;
            }
            if input.trim() == "/context" {
                println!(
                    "Used {pos} of {ctx} positions. {} remain for input and output.",
                    ctx - pos
                );
                continue;
            }
            if let Some(name) = input.trim().strip_prefix("/file ") {
                let path = name.trim().trim_matches('"');
                let mut document = match std::fs::read_to_string(path) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("Cannot open {path} as UTF-8 text ({e}).");
                        continue;
                    }
                };
                print!("Question or instruction for this file (Enter to use file alone)> ");
                io::stdout().flush().unwrap();
                input.clear();
                if io::stdin().read_line(&mut input).unwrap() == 0 {
                    break;
                }
                if !input.trim().is_empty() {
                    document.push_str("\n\n");
                    document.push_str(input.trim());
                }
                input = document;
            }
        } else {
            input = prompt.clone().unwrap()
        }
        let ids = e.model.vocab.turn(&input, pos == 0);
        if bench && (ids.len() as u64 + max as u64 > ctx as u64) {
            eprintln!(
                "Benchmark requires at least {} context positions",
                ids.len() as u64 + max as u64
            );
            std::process::exit(2)
        }
        if verbose {
            eprintln!("prompt {ids:?}")
        }
        if ids.len() >= (ctx - pos) as usize {
            eprintln!("This message needs {} tokens, with {} positions left for input and output. Use /reset or a larger --ctx.",ids.len(),ctx-pos);
            if interactive {
                continue;
            } else {
                break;
            }
        }
        if interactive && ids.len() > 512 {
            eprintln!(
                "Reading {} tokens. {} positions will remain after the prompt.",
                ids.len(),
                ctx - pos - ids.len() as u32
            );
        }
        let mut pre = 0.0;
        let wall = Instant::now();
        if sweep {
            // Checkpoints use distinct slices of the same prompt. Probe continuations
            // never advance pos. The next slice overwrites their temporary KV slots.
            for limit in [8192, 16384, 32768, 65536, 90112] {
                if ids.len() < limit + 256 {
                    break;
                }
                let start = Instant::now();
                let mut probe = e.prefill(&ids[pos as usize..limit], &mut pos, false);
                pre += start.elapsed().as_secs_f64();
                let start = Instant::now();
                for j in 0..64 {
                    probe = e.step(probe, pos + j, true);
                }
                let secs = start.elapsed().as_secs_f64();
                eprintln!("checkpoint {pos}: prefill {pre:.3} s ({:.2} tok/s), 64 greedy steps {secs:.3} s ({:.2} tok/s)",pos as f64/pre,64./secs);
            }
        }
        let start = Instant::now();
        let mut id = e.prefill(
            &ids[if sweep { pos as usize } else { 0 }..],
            &mut pos,
            serial,
        );
        pre += start.elapsed().as_secs_f64();
        if sweep {
            eprintln!(
                "prompt wall time including checkpoint probes {:.3} s",
                wall.elapsed().as_secs_f64()
            );
        }
        let start = Instant::now();
        let mut steps = 0;
        let mut buf = Vec::new();
        if interactive {
            print!("Gemma> ")
        }
        let count = ids.len();
        let mut history = ids;
        let (mut tried, mut accepted) = (0, 0);
        let mut pending = [0; 4];
        let mut start_at = 0;
        let mut stop_at = 0;
        while steps < max {
            if !bench && matches!(id, 1 | 106) {
                break;
            }
            if pos >= ctx {
                break;
            }
            buf.extend(e.model.vocab.bytes(id));
            match std::str::from_utf8(&buf) {
                Ok(s) => {
                    print!("{s}");
                    io::stdout().flush().unwrap();
                    buf.clear();
                }
                Err(err) if err.error_len().is_some() => {
                    print!("{}", String::from_utf8_lossy(&buf));
                    buf.clear();
                }
                Err(_) => {}
            }
            if start_at == stop_at {
                let predicted = if lookup && pos + 4 <= ctx && steps + 4 <= max {
                    draft(&history, id)
                } else {
                    None
                };
                if let Some(d) = predicted {
                    pending = e.verify(d, pos);
                    stop_at = 1;
                    while stop_at < 4
                        && d[stop_at] == pending[stop_at - 1]
                        && (bench || !matches!(d[stop_at], 1 | 106))
                    {
                        stop_at += 1;
                    }
                    tried += 3;
                    accepted += stop_at - 1;
                } else {
                    pending[0] = e.step(id, pos, true);
                    stop_at = 1;
                }
                start_at = 0;
            }
            if lookup {
                history.push(id)
            }
            id = pending[start_at];
            start_at += 1;
            pos += 1;
            steps += 1;
        }
        let secs = start.elapsed().as_secs_f64();
        println!("{}", String::from_utf8_lossy(&buf));
        eprintln!(
            "prompt {} in {:.3}s ({:.2} tok/s) | decode {} in {:.3}s ({:.2} tok/s) | position {}",
            count,
            pre,
            count as f64 / pre,
            steps,
            secs,
            steps as f64 / secs,
            pos
        );
        if lookup {
            eprintln!("lookup accepted {accepted} / {tried} draft tokens");
        }
        if !interactive {
            repeat -= 1;
            if repeat == 0 {
                break;
            }
            pos = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuation_requires_a_match() {
        assert_eq!(draft(&[1, 2, 3, 4, 5, 6, 1, 2], 3), Some([3, 4, 5, 6]));
        assert_eq!(draft(&[1, 2, 3, 4, 5, 6, 1, 2], 4), None);
    }
    #[test]
    fn gpu_smoke() {
        let path = default_path();
        let mut e = Engine::new(&path, 1024);
        e.prepare();
        let v = &e.model.vocab;
        for text in ["Hello world!", "Multiple   spaces\n\n\n123", "বাংলা 🧪 你好"] {
            let back: Vec<u8> = v
                .encode(text)
                .into_iter()
                .flat_map(|i| v.bytes(i))
                .collect();
            assert_eq!(back, text.as_bytes());
        }
        let paris = v.turn("What is the capital of France?", true);
        assert_eq!(
            paris,
            [
                2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236881, 106, 107, 105, 4368,
                107
            ]
        );
        fn generate(e: &mut Engine, ids: &[u32], serial: bool, n: usize) -> Vec<u32> {
            let mut pos = 0;
            let mut id = e.prefill(ids, &mut pos, serial);
            let mut out = vec![];
            for _ in 0..n {
                out.push(id);
                if id == 106 {
                    break;
                }
                id = e.step(id, pos, true);
                pos += 1;
            }
            out
        }
        let a = generate(&mut e, &paris, false, 20);
        assert_eq!(a, generate(&mut e, &paris, true, 20));
        let answer: String = a
            .iter()
            .map(|&i| e.model.vocab.tokens[i as usize].as_str())
            .collect();
        assert!(
            answer.contains("Paris") && a.last() == Some(&106),
            "{answer}"
        );
        let mut pos = 0;
        let first = e.model.vocab.turn("My dog's name is Luna. Reply OK.", true);
        let mut id = e.prefill(&first, &mut pos, false);
        for _ in 0..32 {
            if id == 106 {
                break;
            }
            id = e.step(id, pos, true);
            pos += 1;
        }
        let second = e
            .model
            .vocab
            .turn("What is my dog's name? Only the name.", false);
        id = e.prefill(&second, &mut pos, false);
        let mut answer = String::new();
        for _ in 0..12 {
            if id == 106 {
                break;
            }
            answer.push_str(&e.model.vocab.tokens[id as usize]);
            id = e.step(id, pos, true);
            pos += 1;
        }
        assert!(answer.contains("Luna"), "{answer}");
        let long = e.model.vocab.turn(
            &format!(
                "My secret word is banana. {} What is my secret word? Give just the word.",
                "red blue yellow green ".repeat(140)
            ),
            true,
        );
        assert!(long.len() > 520 && long.len() < 1000);
        let b = generate(&mut e, &long, false, 12);
        let answer: String = b
            .iter()
            .map(|&i| e.model.vocab.tokens[i as usize].as_str())
            .collect();
        eprintln!("{} tokens, retrieved {answer}", long.len());
        assert!(answer.to_lowercase().contains("banana"));
        assert_eq!(b, generate(&mut e, &long, true, 12));
        // Verify that speculative writes can be discarded at the local ring
        // boundary, and every accepted draft uses the same greedy next token.
        e.enable_lookup();
        let mut pos = 0;
        let current = e.prefill(&long, &mut pos, false);
        let block = [current, 107, 4368, 107];
        let results = e.verify(block, pos);
        for (j, id) in block.into_iter().enumerate() {
            let next = e.step(id, pos + j as u32, true);
            assert_eq!(results[j], next, "verification position {j}");
        }
        // Reuse allocations with a smaller attention slice and compare the first output.
        e.attention_chunk = 8;
        e.prepare();
        assert_eq!(e.prefill(&long, &mut 0, false), current);
    }
}
