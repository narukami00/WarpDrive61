mod engine;
mod expert;
mod gguf;
mod gpu;
mod token;
use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};
fn main() {
    let mut path=PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP/Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf");
    let mut args = std::env::args().skip(1);
    let mut ctx = 8192;
    let mut n = 128usize;
    let mut threads = vec![8usize];
    let mut gpu_layers = None;
    let mut repeat = 1;
    let mut prompt = None;
    let mut raw = false;
    let mut inspect = false;
    let mut warm = true;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model" => path = args.next().unwrap().into(),
            "--ctx" => ctx = args.next().unwrap().parse().unwrap(),
            "--gpu-layers" => gpu_layers = Some(args.next().unwrap().parse().unwrap()),
            "--threads" => {
                threads = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|v| v.parse::<usize>().expect("invalid thread count"))
                    .collect()
            }
            "-n" => n = args.next().unwrap().parse().unwrap(),
            "--repeat" => repeat = args.next().unwrap().parse().unwrap(),
            "--raw" => raw = true,
            "--tokens" => inspect = true,
            "--lazy" => warm = false,
            "-p" | "--prompt" => prompt = args.next(),
            "--file" => prompt = Some(std::fs::read_to_string(args.next().unwrap()).unwrap()),
            _ => {
                println!("warp-moe [--model PATH] [--ctx 8192] [--gpu-layers COUNT] [--threads 8] [-n 128] [-p TEXT | --file PATH] [--lazy] [--raw] [--repeat N] [--tokens]");
                return;
            }
        }
    }
    assert!(n > 0 && repeat > 0);
    if inspect {
        let model = gguf::Model::load(&path);
        let p = prompt.as_deref().unwrap_or("Hello world!");
        let v = &model.vocab;
        println!("{:?}", if raw { v.encode(p) } else { v.turn(p, true) });
        for s in [p, "return x + 23;\n   // hello", "こんにちは 🚀"] {
            assert_eq!(
                s.as_bytes(),
                v.encode(s)
                    .iter()
                    .flat_map(|i| v.bytes(*i).iter().copied())
                    .collect::<Vec<u8>>()
            );
        }
        return;
    }
    let start = Instant::now();
    assert!(threads.iter().all(|n| (1..=8).contains(n)));
    if threads.len() > 1 {
        assert!(
            prompt.is_some() && repeat == 1,
            "use a single -p prompt with a thread sweep"
        );
        repeat = threads.len();
    }
    let mut e = engine::Engine::new(&path, ctx, gpu_layers, threads[0]);
    if warm {
        e.model.warm();
    }
    eprintln!("Prepared in {:.2}s.", start.elapsed().as_secs_f64());
    let chat = prompt.is_none();
    let mut pos = 0;
    if chat {
        println!("WarpDrive61 • Cyber-Tiel-Coder • {ctx} positions • /reset /context /quit");
    }
    loop {
        if threads.len() > 1 {
            let n = threads[threads.len() - repeat];
            e.threads(n);
            eprintln!("CPU thread sweep: {n}");
        }
        let mut input = String::new();
        if let Some(ref s) = prompt {
            input.push_str(s);
        } else {
            print!("You> ");
            io::stdout().flush().unwrap();
            if io::stdin().read_line(&mut input).unwrap() == 0 {
                break;
            }
            match input.trim() {
                "/quit" => break,
                "/reset" => {
                    pos = 0;
                    e.reset();
                    continue;
                }
                "/context" => {
                    println!("{pos} of {ctx} used");
                    continue;
                }
                "" => continue,
                _ => {}
            }
        }
        let v = &e.model.vocab;
        let ids = if raw {
            v.encode(&input)
        } else {
            v.turn(&input, pos == 0)
        };
        if ids.is_empty() || pos + ids.len() >= ctx {
            eprintln!(
                "Need {} input positions plus space for generation, {} available",
                ids.len(),
                ctx - pos
            );
            if chat {
                continue;
            }
            std::process::exit(2)
        }
        let start = Instant::now();
        let mut id = 0;
        for (j, t) in ids.iter().enumerate() {
            id = e.step(*t, pos, j + 1 == ids.len());
            pos += 1;
            if j == 0 || (j + 1) % 128 == 0 {
                eprintln!(
                    "prefill {}/{} {:.2}s",
                    j + 1,
                    ids.len(),
                    start.elapsed().as_secs_f64()
                );
            }
        }
        let pre = start.elapsed().as_secs_f64();
        let mut steps = 0;
        let mut buf = vec![];
        if chat {
            print!("Coder> ");
        }
        let start = Instant::now();
        while steps < n && pos < ctx && !matches!(id, 248044..=248046) {
            buf.extend(v.bytes(id));
            if let Ok(s) = std::str::from_utf8(&buf) {
                print!("{s}");
                io::stdout().flush().unwrap();
                buf.clear();
            }
            id = e.step(id, pos, true);
            pos += 1;
            steps += 1;
        }
        println!("{}", String::from_utf8_lossy(&buf));
        let secs = start.elapsed().as_secs_f64();
        eprintln!("prompt {} in {pre:.3}s ({:.2} tok/s) | decode {steps} in {secs:.3}s ({:.2} tok/s) | position {pos}",ids.len(),ids.len() as f64/pre,steps as f64/secs.max(1e-9));
        if !chat {
            repeat -= 1;
            if repeat == 0 {
                break;
            }
            pos = 0;
            e.reset();
        }
    }
}
