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
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic-GGUF/gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf")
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
            "--serial" => serial = true,
            "--bench" => bench = true,
            "--tokens" => verbose = true,
            _ => {
                println!("pascal [--model FILE] [--ctx 4096] [-n 512] [-p PROMPT | --file FILE] [--bench] [--repeat N] [--serial] [--tokens]");
                return;
            }
        }
    }
    if !(1..=131072).contains(&ctx) || max == 0 || repeat == 0 || (!bench && repeat > 1) {
        eprintln!("Use --ctx 1..131072, positive -n and --repeat. Repeats require --bench.");
        std::process::exit(2)
    }
    let start = Instant::now();
    let mut e = Engine::new(&path, ctx);
    e.prepare();
    eprintln!("Loaded in {:.2}s", start.elapsed().as_secs_f64());
    let interactive = prompt.is_none() && !bench;
    if bench && prompt.is_none() {
        prompt=Some("Explain how a CPU executes an instruction in a way that makes sense to a first-year engineering student. Start with a concrete example of two numbers being added, then follow the instruction through the processor. Explain what the program counter does, how the instruction is decoded, how registers are used, and what happens when the data is missing from the cache. After that, compare the simple example with a modern out-of-order CPU. Include a discussion of branch prediction and speculative execution. Use clear section headings and end with a short glossary of technical terms. Give enough detail for someone to build a simple simulator.".into());
    }
    if interactive {
        println!("Gemma 4 E4B    /reset clears chat    /quit exits");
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
        if pos + ids.len() as u32 >= ctx {
            eprintln!("Context full. Use /reset or a larger --ctx.");
            if interactive {
                continue;
            } else {
                break;
            }
        }
        let start = Instant::now();
        let mut id = e.prefill(&ids, &mut pos, serial);
        let pre = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut steps = 0;
        let mut buf = Vec::new();
        if interactive {
            print!("Gemma> ")
        }
        for _ in 0..max {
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
            id = e.step(id, pos, true);
            pos += 1;
            steps += 1;
        }
        let secs = start.elapsed().as_secs_f64();
        println!("{}", String::from_utf8_lossy(&buf));
        eprintln!(
            "prompt {} in {:.3}s ({:.2} tok/s) | decode {} in {:.3}s ({:.2} tok/s) | position {}",
            ids.len(),
            pre,
            ids.len() as f64 / pre,
            steps,
            secs,
            steps as f64 / secs,
            pos
        );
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
    }
}
