mod engine;
mod expert;
mod gguf;
mod gpu;
pub mod qwen4;
mod token;
mod worker;
use std::{
    io::{self, Write},
    path::PathBuf,
    time::Instant,
};
fn main() {
    let cyber = "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP/Cyber-Tiel-Coder-35B-A3B-MTP-UD-Q4_K_XL.gguf";
    let mut path = PathBuf::from("F:/AI Models").join(cyber);
    if !path.is_file() {
        if let Some(home) = std::env::var_os("USERPROFILE") {
            let alternate = PathBuf::from(home).join(".lmstudio/models").join(cyber);
            if alternate.is_file() {
                path = alternate;
            }
        }
    }
    let mut args = std::env::args().skip(1);
    let mut table: Option<PathBuf> = None;
    #[cfg(feature = "qwen4")]
    let mut q4 = None;
    #[cfg(feature = "qwen4")]
    let mut q4_prompts = Vec::new();
    let mut ctx: Option<usize> = None;
    let mut n = 128usize;
    let mut threads = vec![8usize];
    let mut gpu_layers = None;
    let mut repeat = 1;
    let mut prompt = None;
    let mut raw = false;
    let mut inspect = false;
    let mut warm = true;
    let mut batches = Vec::<usize>::new();
    let mut probes: Vec<usize> = vec![];
    let mut mode = engine::DecodeMode::None;
    let mut profile = false;
    let mut worker = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            #[cfg(feature = "qwen4")]
            "--qwen4" => q4 = Some(PathBuf::from(args.next().expect("missing lookup table"))),
            #[cfg(feature = "qwen4")]
            "--qwen4-prompt" => q4_prompts.push(args.next().expect("missing prompt")),
            "--inspect-qwen4" => table = Some(args.next().expect("missing table path").into()),
            "--worker" => worker = true,
            "--batch" => {
                batches = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|s| s.parse().expect("invalid batch"))
                    .collect()
            }
            "--compare-decode" | "--compare-experts" | "--compare-prefetch"
            | "--compare-pipeline" | "--expert-cache" => {
                assert!(mode == engine::DecodeMode::None, "choose one decode mode");
                mode = match a.as_str() {
                    "--compare-decode" => engine::DecodeMode::Attention,
                    "--compare-pipeline" => engine::DecodeMode::Pipeline,
                    "--compare-prefetch" => engine::DecodeMode::Prefetch,
                    "--compare-experts" => engine::DecodeMode::Experts,
                    _ => engine::DecodeMode::Cache,
                };
            }
            "--profile" => profile = true,
            "--probe" => {
                probes = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(|s| s.parse::<usize>().unwrap())
                    .collect()
            }
            "--model" => path = args.next().unwrap().into(),
            "--ctx" => ctx = Some(args.next().unwrap().parse().unwrap()),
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
                #[cfg(feature = "qwen4")]
                println!("warp-qwen4 --model BODY --qwen4 TABLE [--batch 128] [--compare-decode] [-p TEXT | --file PATH] [--qwen4-prompt TEXT] [-n 128] [--threads 8] [--gpu-layers COUNT] [--repeat N] [--lazy]");
                println!("warp-moe [--model PATH] [--inspect-qwen4 TABLE] [--ctx 8192] [--batch N] [--profile] [--expert-cache | --compare-decode | --compare-experts | --compare-prefetch | --compare-pipeline] [--probe 30000,50000,75000] [--gpu-layers COUNT] [--threads 8] [-n 128] [-p TEXT | --file PATH] [--lazy] [--raw] [--repeat N] [--tokens]");
                return;
            }
        }
    }
    #[cfg(feature = "qwen4")]
    {
        assert!(
            q4.is_some() || q4_prompts.is_empty(),
            "--qwen4-prompt requires --qwen4"
        );
        if q4.is_some() {
            assert!(
                !inspect && table.is_none(),
                "choose inspection or generation"
            );
            assert!(
                ctx.unwrap_or(2048) == 2048,
                "Qwen4 currently has a fixed 2048-position window"
            );
        }
    }
    let ctx = ctx.unwrap_or(8192);
    if let Some(table) = table {
        if let Err(e) = qwen4::inspect(&path, &table) {
            eprintln!("Qwen4 preflight failed: {e}");
            std::process::exit(2);
        }
        return;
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
    #[cfg(feature = "qwen4")]
    if let Some(t) = q4 {
        assert!(
            !worker
                && !raw
                && threads.len() == 1
                && probes.is_empty()
                && !profile
                && matches!(
                    mode,
                    engine::DecodeMode::None | engine::DecodeMode::Attention
                ),
            "Qwen4 supports independent greedy prompts only"
        );
        if let Some(text) = prompt {
            q4_prompts.insert(0, text);
        }
        qwen4::decode::run(
            &path,
            &t,
            &q4_prompts,
            &batches,
            mode == engine::DecodeMode::Attention,
            n,
            threads[0],
            gpu_layers,
            repeat,
            warm,
        );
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
    if batches.is_empty() {
        batches.push(
            if ctx > 8192 || prompt.as_ref().is_some_and(|p| p.len() > 512) {
                5120
            } else {
                128
            },
        );
    }
    assert!(batches.iter().all(|v| (1..=8192).contains(v)));
    if batches.len() > 1 {
        assert!(
            prompt.is_some() && threads.len() == 1 && repeat == 1,
            "use a single -p prompt with a batch sweep"
        );
        repeat = batches.len();
    }
    let compare = matches!(
        mode,
        engine::DecodeMode::Attention
            | engine::DecodeMode::Experts
            | engine::DecodeMode::Prefetch
            | engine::DecodeMode::Pipeline
    );
    let batch = *batches.iter().max().unwrap();
    if matches!(
        mode,
        engine::DecodeMode::Experts | engine::DecodeMode::Cache
    ) {
        assert_eq!(threads, [8], "cache requires eight threads");
        assert!(
            batch >= 192 && n >= 64,
            "cache needs --batch >= 192 and -n >= 64"
        );
    }
    assert!(probes.is_empty() || (prompt.is_some() && probes.windows(2).all(|w| w[0] < w[1])));
    assert!(
        !compare || (ctx > 8192 && prompt.is_some()),
        "paired decode needs a one-shot prompt and --ctx above 8192"
    );
    let mut e = engine::Engine::new(
        &path,
        ctx,
        gpu_layers,
        threads[0],
        batch,
        !probes.is_empty() || compare,
        mode,
    );
    if warm {
        e.model.warm();
    }
    eprintln!("Prepared in {:.2}s.", start.elapsed().as_secs_f64());
    if worker {
        return worker::serve(e);
    }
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
        let limit = if batches.len() > 1 {
            batches[batches.len() - repeat]
        } else {
            batch
        };
        if batches.len() > 1 {
            eprintln!("Prefill batch sweep: {limit}");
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
        assert!(
            probes.last().is_none_or(|&p| p < ids.len() && p + n <= ctx) && !probes.contains(&0),
            "invalid probe or no room for its output"
        );
        assert!(
            !compare || n <= ctx - pos - ids.len(),
            "not enough space for paired decode"
        );
        let mut pre = 0.;
        let mut id = 0;
        let mut done = 0;
        let mut chunk = 0;
        for end in probes.iter().copied().chain(std::iter::once(ids.len())) {
            assert!(
                done < end && end <= ids.len(),
                "probes must be inside the prompt"
            );
            while done < end {
                let left = end - done;
                // Balance each interval to avoid streaming a layer for a tiny tail.
                let count = left.div_ceil(left.div_ceil(limit));
                let span = &ids[done..done + count];
                let predict = done + count == end;
                let dt;
                if mode == engine::DecodeMode::Pipeline {
                    (id, dt) = e.compare_prompt(span, pos, predict, chunk % 2 == 0);
                    chunk += 1;
                } else {
                    let now = Instant::now();
                    id = e.prefill(span, pos, predict, profile);
                    dt = now.elapsed().as_secs_f64();
                }
                done += count;
                pos += count;
                pre += dt;
                if limit >= 32 || done % 128 == 0 || done == end {
                    eprintln!(
                        "prefill {done}/{} {pre:.3}s ({:.2} tok/s, latest {:.2})",
                        ids.len(),
                        done as f64 / pre,
                        count as f64 / dt
                    );
                }
            }
            if compare {
                e.compare_decode(id, pos, n);
            }
            if end < ids.len() {
                e.probe(id, pos, n, profile);
            }
        }
        e.start_decode(pos, n.min(ctx - pos), false);
        let mut steps = 0;
        let mut buf = vec![];
        if chat {
            print!("Coder> ");
        }
        let start = Instant::now();
        let mut cpu = std::time::Duration::ZERO;
        while steps < n && pos < ctx && !matches!(id, 248044..=248046) {
            buf.extend(e.model.vocab.bytes(id));
            if let Ok(s) = std::str::from_utf8(&buf) {
                print!("{s}");
                io::stdout().flush().unwrap();
                buf.clear();
            }
            id = e.step_timed(id, pos, true, profile.then_some(&mut cpu));
            pos += 1;
            steps += 1;
        }
        println!("{}", String::from_utf8_lossy(&buf));
        e.finish_decode();
        let secs = start.elapsed().as_secs_f64();
        if profile && steps > 0 {
            e.cache_report();
            eprintln!(
                "CPU experts at {}: {:.3} ms/token",
                pos - steps,
                cpu.as_secs_f64() * 1000. / steps as f64
            );
        }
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

#[cfg(test)]
mod cuda_tests;
