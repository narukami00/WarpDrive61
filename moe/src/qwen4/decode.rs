//! Single-sequence greedy Qwen4. Up to 2048 tokens all complete pools fit
//! the indexer budget, so standard causal attention is exact for this window.
use super::*;
mod prefill;
use crate::{expert::Pool, gpu::Gpu};
use std::{io::Write, time::Instant};

// One warp for each of eight state rows per block.
const DELTA_THREADS: u32 = 8 * 32;
const WINDOW: usize = 2048;
const HEAD_BLOCKS: usize = 248320 * 8;
const HEAD_EXTRA: usize = HEAD_BLOCKS * (274 - 210);
const STATE: usize = 30 * (4096 * 128 + 3 * 8192);
struct Graphs {
    fused: bool,
    segments: Vec<usize>,
    shared: Vec<usize>,
    head: usize,
}
struct Runner {
    g: Gpu,
    weights: Weights,
    device: BTreeMap<String, u64>,
    workspace: prefill::Workspace,
    kv: u64,
    streams: u64,
    logits: u64,
    pos: u64,
    pool: Pool,
    plan: Graphs,
    alternate: Option<Graphs>,
    recurrent: u64,
    ple_state: u64,
    ple_input: u64,
    history: History,
    at: usize,
}

fn resident(name: &str, cpu: usize) -> bool {
    if name == "token_embd.weight" || name.starts_with("blk.40.") || name.contains(".indexer.") {
        return false;
    }
    !name.contains("_exps.") || name.split('.').nth(1).unwrap().parse::<usize>().unwrap() >= cpu
}
fn build(
    mut model: Weights,
    threads: usize,
    layers: Option<usize>,
    warm: bool,
    max_batch: usize,
    compare: bool,
) -> Runner {
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let free = g.free();
    let device_bytes = |cpu| {
        model
            .tensors
            .iter()
            .filter(|(k, _)| resident(k, cpu))
            .map(|(_, v)| (v.bytes as usize).next_multiple_of(256))
            .sum::<usize>()
    };
    let cpu = match layers {
        Some(n) => {
            assert!(n <= 32);
            40 - n
        }
        None => (8..=40)
            .find(|&n| device_bytes(n) + (540 << 20) < free)
            .expect("insufficient VRAM"),
    };
    // Choose placement first. Never drop a GPU expert layer for the head.
    let fast_head = device_bytes(cpu) + HEAD_EXTRA + (540 << 20) < free
        && std::env::var_os("WARP_Q4_COMPACT_HEAD").is_none();
    let size = device_bytes(cpu) + if fast_head { HEAD_EXTRA } else { 0 };
    eprintln!(
        "Q6_K head layout: {}",
        if fast_head { "expanded" } else { "compact" }
    );
    assert!(size + (300 << 20) < free, "reduce --gpu-layers");
    eprintln!(
        "Qwen4: {cpu} CPU and {} GPU expert layers; {} MiB device weights, {} MiB available",
        40 - cpu,
        size >> 20,
        free >> 20
    );
    let mut next = g.alloc(size);
    let stage = g.alloc(18 << 20);
    let mut order: Vec<_> = model
        .tensors
        .iter()
        .filter(|(name, _)| resident(name, cpu))
        .collect();
    order.sort_by_key(|(_, w)| w.offset);
    let mut ptrs = BTreeMap::new();
    for (key, w) in order {
        let src = &model.body.bytes()[w.offset as usize..(w.offset + w.bytes) as usize];
        ptrs.insert(key.clone(), next);
        if fast_head && key == "output.weight" {
            assert_eq!((w.kind, src.len()), (14, HEAD_BLOCKS * 210));
            for off in (0..HEAD_BLOCKS).step_by(65536) {
                let count = (HEAD_BLOCKS - off).min(65536);
                g.upload(stage, &src[off * 210..(off + count) * 210]);
                g.launch(
                    "q4_pack_head",
                    count.div_ceil(8) as u32,
                    1,
                    256,
                    &mut [stage, next, HEAD_BLOCKS as u64, off as u64, count as u64],
                );
                g.sync();
            }
            next += HEAD_EXTRA as u64;
        } else if w.kind == 8 {
            let blocks = src.len() / 34;
            for off in (0..blocks).step_by(524288) {
                let count = (blocks - off).min(524288);
                g.upload(stage, &src[off * 34..(off + count) * 34]);
                g.launch(
                    "pack8",
                    count.div_ceil(8) as u32,
                    1,
                    256,
                    &mut [stage, next, blocks as u64, off as u64, count as u64],
                );
                g.sync();
            }
        } else {
            for (i, data) in src.chunks(16 << 20).enumerate() {
                g.upload(next + (i << 24) as u64, data);
            }
        }
        next += w.bytes.next_multiple_of(256);
    }
    let wt = |k: &str, kind: u32, dims: &[u64]| {
        let w = &model.tensors[k];
        assert_eq!((w.kind, w.shape.as_slice()), (kind, dims), "{k}");
        ptrs[k]
    };
    let emb = &model.tensors["token_embd.weight"];
    assert_eq!((emb.kind, emb.shape.as_slice()), (20, &[2048, 248320][..]));
    eprintln!("Device weights ready. {} MiB free", g.free() >> 20);
    // Release uploaded GPU pages before warming routed weights. Use the same
    // open file handle to keep the already validated offsets valid.
    model.body = Arc::new(model.body.fresh_view().expect("remap Qwen4 body"));
    if warm {
        // Include the small input embedding in the same disk-order pass.
        // Otherwise an unseen token can trigger a random HDD read in decode.
        let embedding = Weight {
            start: emb.offset as usize,
            len: emb.bytes as usize,
            kind: emb.kind as usize,
            shape: [2048, 248320, 1],
            p: 0,
        };
        let mut warm: Vec<_> = model.experts[..cpu].iter().flatten().collect();
        warm.push(&embedding);
        model.body.warm_experts(warm);
    }
    let pool = Pool::new(model.body.clone(), threads);
    let recurrent = g.alloc(STATE * 4);
    let kv = g.alloc(WINDOW * 20480);
    let ple_state = g.alloc(10 * 8192 * 4);
    let arena = g.alloc(8 << 20);
    let mut next = arena;
    let mut alloc = |n: u64| {
        let p = next;
        next += (n * 4).next_multiple_of(256);
        assert!(next <= arena + (8 << 20));
        p
    };
    let input = alloc(2052);
    let pos = alloc(1);
    let streams = alloc(8192);
    let xn = alloc(8192);
    let low = alloc(260);
    let act = alloc(256);
    let inject = alloc(4);
    let gate = alloc(8192);
    let norm = alloc(2064);
    let ids = norm + 8192;
    let packed = alloc(8192);
    let qkv = alloc(12288);
    let ba = alloc(64);
    let temp = alloc(4096);
    let att = alloc(4096);
    let k = alloc(512);
    let v = alloc(512);
    let out = alloc(2048);
    let route = alloc(256);
    let share = alloc(1);
    let eg = alloc(4096);
    let eu = alloc(4096);
    let ex = alloc(16384);
    let logits = alloc(248320);
    let result = alloc(2);
    let partial = alloc(32 * 16 * 258);
    let ple_input = alloc(2048);
    let ple_key = alloc(8192);
    let ple_val = alloc(2048);
    let ple_q = alloc(8192);
    let ple_k = alloc(8192);
    let ple_gated = alloc(8192);
    let ple_shift = alloc(9 * 8192);
    let mut capture = |fused: bool| {
        let mut segments = Vec::new();
        let mut shared = Vec::new();
        macro_rules! launch {($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$blocks,$rows,$threads,&mut[$($arg),+])}}
        macro_rules! quant {
            ($ptr:expr,$n:expr) => {
                launch!("qact", $n / 256, 1, 256, $ptr, packed, $n)
            };
        }
        macro_rules! proj {
            ($name:expr,$dst:expr,$n:expr,$m:expr) => {
                launch!(
                    "mv8",
                    ($m + 15) / 16,
                    1,
                    128,
                    wt($name, 8, &[$n, $m]),
                    packed,
                    $dst,
                    $n,
                    $m
                )
            };
        }
        macro_rules! hc {
            ($base:expr,$last:expr) => {{
                let prefix = $base;
                launch!(
                    "q4_stream_norm",
                    4,
                    1,
                    256,
                    streams,
                    wt(&format!("{prefix}_norm.weight"), 0, &[8192]),
                    xn
                );
                quant!(xn, 8192);
                if $last {
                    proj!(&format!("{prefix}_down.weight"), low, 8192, 256);
                } else {
                    proj!(&format!("{prefix}_down_inject.weight"), low, 8192, 260);
                }
                if fused {
                    launch!(
                        "q4_low_packed",
                        1,
                        1,
                        256,
                        low,
                        packed,
                        if $last { 0 } else { inject }
                    );
                } else {
                    launch!(
                        "q4_hc_low",
                        1,
                        1,
                        256,
                        low,
                        act,
                        if $last { 0 } else { inject }
                    );
                    quant!(act, 256);
                }
                proj!(&format!("{prefix}_up.weight"), gate, 256, 8192);
                if fused && !$last {
                    launch!("q4_mix_packed", 8, 1, 256, xn, gate, norm, packed);
                } else {
                    launch!("q4_hc_mix", 8, 1, 256, xn, gate, norm);
                }
            }};
        }
        g.begin();
        g.capture_input(input);
        launch!("q4_expand", 32, 1, 256, input, streams, pos);
        let mut linear = 0;
        for i in 0..40 {
            macro_rules! w {
                ($s:expr,$kind:expr,$shape:expr) => {
                    wt(&format!("blk.{i}.{}", $s), $kind, $shape)
                };
            }
            macro_rules! mv {
                ($s:expr,$dst:expr,$n:expr,$m:expr) => {
                    proj!(&format!("blk.{i}.{}.weight", $s), $dst, $n, $m)
                };
            }
            if i == 1 {
                launch!(
                    "q4_bf16",
                    2048,
                    1,
                    128,
                    w!("ple_key.weight", 30, &[2048, 8192]),
                    ple_input,
                    ple_key
                );
                launch!(
                    "q4_bf16",
                    512,
                    1,
                    128,
                    w!("ple_value.weight", 30, &[2048, 2048]),
                    ple_input,
                    ple_val
                );
                launch!(
                    "q4_stream_norm",
                    4,
                    1,
                    256,
                    ple_key,
                    w!("ple_norm_key.weight", 0, &[8192]),
                    ple_k
                );
                launch!(
                    "q4_stream_norm",
                    4,
                    1,
                    256,
                    streams,
                    w!("ple_norm_query.weight", 0, &[8192]),
                    ple_q
                );
                launch!(
                    "q4_ple_gate",
                    4,
                    1,
                    256,
                    ple_k,
                    ple_q,
                    ple_val,
                    w!("ple_norm_conv.weight", 0, &[8192]),
                    ple_gated,
                    ple_state + 9 * 8192 * 4
                );
                launch!(
                    "q4_ple_conv",
                    32,
                    1,
                    256,
                    streams,
                    ple_gated,
                    ple_state,
                    w!("ple_conv1d.weight", 1, &[4, 8192])
                );
                g.copy(ple_shift, ple_state + 8192 * 4, 9 * 8192 * 4);
                g.copy(ple_state, ple_shift, 9 * 8192 * 4);
            }
            hc!(format!("blk.{i}.hc_attn"), false);
            if !fused {
                quant!(norm, 2048);
            }
            if i % 4 != 3 {
                let h = recurrent + linear * (4096 * 128 + 3 * 8192) * 4;
                linear += 1;
                mv!("attn_qkv_gate", qkv, 2048, 12288);
                mv!("ssm_beta_alpha", ba, 2048, 64);
                launch!(
                    "conv",
                    32,
                    1,
                    256,
                    qkv,
                    w!("ssm_conv1d.weight", 0, &[4, 8192]),
                    h
                );
                launch!("l2", 32, 1, 128, qkv);
                launch!(
                    "delta",
                    512,
                    1,
                    DELTA_THREADS,
                    h + 3 * 8192 * 4,
                    qkv,
                    w!("ssm_a", 0, &[32]),
                    w!("ssm_dt.bias", 0, &[32]),
                    ba + 128,
                    ba,
                    temp
                );
                if fused {
                    launch!(
                        "q4_gated_packed",
                        32,
                        1,
                        128,
                        temp,
                        w!("ssm_norm.weight", 0, &[128]),
                        qkv + 8192 * 4,
                        packed
                    );
                } else {
                    launch!(
                        "q4_gated_norm",
                        32,
                        1,
                        128,
                        temp,
                        w!("ssm_norm.weight", 0, &[128]),
                        qkv + 8192 * 4
                    );
                    quant!(temp, 4096);
                }
                mv!("ssm_out", out, 4096, 2048);
            } else {
                let cache = kv + (i / 4 * WINDOW * 2048) as u64;
                mv!("attn_q", qkv, 2048, 8192);
                mv!("attn_k", k, 2048, 512);
                mv!("attn_v", v, 2048, 512);
                launch!(
                    "heads",
                    18,
                    1,
                    256,
                    pos,
                    w!("attn_q_norm.weight", 0, &[256]),
                    w!("attn_k_norm.weight", 0, &[256]),
                    qkv,
                    k,
                    v,
                    temp,
                    cache
                );
                launch!("attention", 32, 16, 128, pos, temp, cache, partial);
                launch!("merge", 16, 1, 256, pos, partial, qkv, att, 32);
                quant!(att, 4096);
                mv!("attn_output", out, 4096, 2048);
            }
            launch!("q4_hc_add", 8, 1, 256, streams, out, inject);
            hc!(format!("blk.{i}.hc_ffn"), false);
            launch!(
                "mvf",
                64,
                1,
                128,
                w!("ffn_gate_inp.weight", 0, &[2048, 256]),
                norm,
                route
            );
            launch!("route", 1, 1, 256, route, ids);
            if i < cpu {
                g.capture_result(norm, 8256);
                segments.push(g.end());
                g.begin();
            }
            launch!(
                "shared_gate",
                1,
                1,
                256,
                w!("ffn_gate_inp_shexp.weight", 0, &[2048]),
                norm,
                share
            );
            if !fused {
                quant!(norm, 2048);
            }
            mv!("ffn_gate_shexp", eg, 2048, 512);
            mv!("ffn_up_shexp", eu, 2048, 512);
            launch!("gated", 2, 1, 256, eg, eu);
            quant!(eg, 512);
            mv!("ffn_down_shexp", out, 512, 2048);
            if i < cpu {
                shared.push(g.end());
                g.begin();
                g.capture_input(input);
            } else {
                if !fused {
                    g.clear(input, 2048);
                }
                for (j, (key, x, y)) in [("gate", norm, eg), ("up", norm, eu), ("down", eg, ex)]
                    .into_iter()
                    .enumerate()
                {
                    if j == 2 {
                        launch!("gated", 16, 1, 256, eg, eu);
                    }
                    let t = model.experts[i][j];
                    assert!(matches!(t.kind, 12 | 13));
                    launch!(
                        &format!("ex{}", t.kind),
                        (t.shape[1] / 4) as u32,
                        8,
                        128,
                        ptrs[format!("blk.{i}.ffn_{key}_exps.weight").as_str()],
                        x,
                        ids,
                        y,
                        t.shape[0] as u64
                    );
                }
                if !fused {
                    launch!("add_experts", 8, 1, 256, input, ex, ids);
                }
            }
            if fused {
                launch!(
                    "q4_finish_ffn",
                    8,
                    1,
                    256,
                    streams,
                    input,
                    if i < cpu { 0 } else { ex },
                    ids,
                    out,
                    share,
                    inject
                );
            } else {
                launch!("shared_add", 8, 1, 256, input, out, share);
                launch!("q4_hc_add", 8, 1, 256, streams, input, inject);
            }
        }
        segments.push(g.end());
        g.begin();
        hc!("output_hc", true);
        let vocab = wt("output.weight", 14, &[2048, 248320]);
        if fast_head {
            launch!(
                "q4_fast_head",
                248320 / 4,
                1,
                128,
                vocab,
                norm,
                logits,
                HEAD_BLOCKS as u64
            );
        } else {
            launch!("q4_head", 248320 / 4, 1, 128, vocab, norm, logits);
        }
        launch!("argmax", 1, 1, 1024, logits, result, 248320);
        g.capture_result(result, 8);
        let head = g.end();
        Graphs {
            segments,
            shared,
            head,
            fused,
        }
    };
    let plan = capture(!compare && std::env::var_os("WARP_Q4_UNFUSED").is_none());
    let alternate = compare.then(|| capture(true));
    let workspace = prefill::Workspace::new(&g, max_batch);
    Runner {
        workspace,
        device: ptrs,
        kv,
        streams,
        logits,
        pos,
        g,
        weights: model,
        pool,
        plan,
        alternate,
        recurrent,
        ple_state,
        ple_input,
        history: History::default(),
        at: 0,
    }
}

impl Runner {
    fn reset(&mut self) {
        self.at = 0;
        self.history = History::default();
        self.g.clear(self.recurrent, STATE);
        self.g.clear(self.ple_state, 10 * 8192);
        self.g.sync();
    }
    fn embedding(&self, id: u32, dst: &mut [f32]) {
        let offset = self.weights.tensors["token_embd.weight"].offset as usize + id as usize * 1152;
        decode_iq4_nl(&self.weights.body.bytes()[offset..offset + 1152], dst);
    }
    fn step(&mut self, id: u32, ple: &[f32], predict: bool) -> Option<u32> {
        assert!(self.at < WINDOW && id < 248320);
        let mut input = [0f32; 2052];
        let mut routed = [0f32; 2064];
        assert_eq!(ple.len(), 2048);
        self.g.floats(self.ple_input, ple);
        self.embedding(id, &mut input[..2048]);
        input[2048] = self.at as f32;
        for (i, &graph) in self.plan.segments.iter().enumerate() {
            self.g.run(graph, &input, &mut routed);
            if i < self.plan.shared.len() {
                self.g.replay(self.plan.shared[i]);
                self.pool.eval(self.weights.experts[i], &routed, &mut input);
            }
        }
        self.at += 1;
        if !predict {
            return None;
        }
        Some(self.predict())
    }
    fn predict(&self) -> u32 {
        let mut routed = [0.; 2064];
        self.g.run(self.plan.head, &[0.; 2052], &mut routed);
        assert!(
            routed[1].is_finite() && routed[0] >= 0. && routed[0] < 248320.,
            "bad logits"
        );
        routed[0] as u32
    }
}
pub fn run(
    body: &Path,
    table: &Path,
    prompts: &[String],
    batches: &[usize],
    compare: bool,
    n: usize,
    threads: usize,
    layers: Option<usize>,
    repeat: usize,
    warm: bool,
) {
    assert!((1..=8).contains(&threads), "choose 1 to 8 CPU threads");
    assert!((1..=WINDOW).contains(&n), "output must fit 2048 positions");
    assert!(
        !prompts.is_empty() || repeat == 1,
        "--repeat requires a prompt"
    );
    let batches = if batches.is_empty() {
        &[128][..]
    } else {
        batches
    };
    assert!(
        batches.iter().all(|b| (1..=prefill::MAX_BATCH).contains(b)),
        "choose --batch 1 through 256"
    );
    assert!(
        batches.len() == 1 || !prompts.is_empty(),
        "batch sweeps require a prompt"
    );
    assert!(
        !compare || !prompts.is_empty(),
        "--compare-decode requires a prompt"
    );
    let start = Instant::now();
    let model = Weights::open(body, table).expect("Qwen4 weights");
    let sequences: Vec<_> = prompts
        .iter()
        .map(|prompt| {
            let ids = model.vocab.single_turn(prompt, Effort::Off);
            assert!(
                n <= WINDOW && ids.len() <= WINDOW + 1 - n,
                "prompt + generation exceeds short-context Qwen4 path"
            );
            eprintln!("Qwen4 greedy · {} prompt tokens", ids.len());
            ids
        })
        .collect();
    let verify = std::env::var_os("WARP_Q4_VERIFY").is_some() && (batches.len() > 1 || compare);
    let mut runner = build(
        model,
        threads,
        layers,
        warm,
        *batches.iter().max().unwrap(),
        compare,
    );
    if batches.len() > 1 {
        assert!(
            batches.iter().all(|&b| b <= runner.workspace.capacity),
            "insufficient VRAM for requested sweep"
        );
    }
    eprintln!("Loaded in {:.2}s", start.elapsed().as_secs_f64());
    if sequences.is_empty() {
        eprintln!("Independent prompts, no retained chat history. Type /quit to exit.");
        loop {
            eprint!("> ");
            let mut line = String::new();
            if io::stdin().read_line(&mut line).unwrap() == 0 || line.trim() == "/quit" {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            let ids = runner
                .weights
                .vocab
                .single_turn(line.trim_end(), Effort::Off);
            if n > WINDOW || ids.len() > WINDOW + 1 - n {
                eprintln!(
                    "{} prompt tokens plus reply exceed the 2048-position window",
                    ids.len()
                );
                continue;
            }
            generate(&mut runner, &ids, n, false, batches[0], None);
        }
    } else {
        for round in 0..repeat {
            for ids in &sequences {
                let mut check = Vec::new();
                let mut expected = None;
                let mut final_state = Vec::new();
                for &batch in batches {
                    for pass in 0..if compare { 2 } else { 1 } {
                        if compare && runner.plan.fused != ((round + pass) % 2 == 1) {
                            std::mem::swap(&mut runner.plan, runner.alternate.as_mut().unwrap());
                        }
                        eprintln!("decode fusion={}", runner.plan.fused);
                        let tokens = generate(
                            &mut runner,
                            ids,
                            n,
                            true,
                            batch,
                            verify.then_some(&mut check),
                        );
                        if verify && compare {
                            runner.verify_prompt(&mut final_state);
                        }
                        if let Some(ref first) = expected {
                            assert_eq!(first, &tokens, "batch {batch} changed greedy output");
                        } else {
                            expected = Some(tokens);
                        }
                    }
                }
            }
        }
    }
}
fn generate(
    runner: &mut Runner,
    ids: &[u32],
    n: usize,
    trace: bool,
    batch: usize,
    check: Option<&mut Vec<u32>>,
) -> Vec<u32> {
    runner.reset();
    let begin = Instant::now();
    // The prompt is known. Read distinct lookup rows in file order in one
    // pass, keeping the causal history for the first generated token.
    let mut rows = vec![0.; ids.len() * 2048];
    runner
        .weights
        .table
        .gather(&mut runner.history, ids, &mut rows)
        .expect("prompt lookup");
    let (mut id, bytes) = runner.prompt(ids, &rows, batch);
    let pp = begin.elapsed().as_secs_f64();
    if let Some(reference) = check {
        runner.verify_prompt(reference);
    }
    if trace {
        eprintln!(
            "batch={} CPU expert weight estimate={:.2} MiB/token",
            batch.min(runner.workspace.capacity),
            bytes as f64 / ids.len() as f64 / 1048576.
        );
    }
    let gen = Instant::now();
    let mut tokens = Vec::new();
    let mut pending = Vec::new();
    let mut output = io::stdout().lock();
    loop {
        tokens.push(id);
        if matches!(id, 248044 | 248046) {
            break;
        }
        // Windows console writes require complete UTF-8, even when the
        // tokenizer has split a character across multiple tokens.
        pending.extend_from_slice(runner.weights.vocab.0.bytes(id));
        if std::str::from_utf8(&pending).is_ok() {
            output.write_all(&pending).unwrap();
            output.flush().unwrap();
            pending.clear();
        }
        if tokens.len() == n {
            break;
        }
        let ple = &mut rows[..2048];
        runner
            .weights
            .table
            .gather(&mut runner.history, &[id], ple)
            .expect("token lookup");
        id = runner.step(id, ple, true).unwrap();
    }
    let tg = gen.elapsed().as_secs_f64();
    writeln!(output, "{}", String::from_utf8_lossy(&pending)).unwrap();
    if trace {
        eprintln!("ids={tokens:?}");
    }
    eprintln!(
        "prompt {} in {pp:.3}s ({:.2} tok/s); decode {} in {tg:.3}s ({:.2} tok/s)",
        ids.len(),
        ids.len() as f64 / pp,
        tokens.len() - 1,
        (tokens.len() - 1) as f64 / tg
    );
    tokens
}
#[test]
#[ignore = "requires Pascal GPU"]
fn pascal_parity() {
    use super::reference;
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    fn check(g: &Gpu, name: &str, p: u64, reference: &[f32]) {
        let mut got = vec![0.; reference.len()];
        g.read(p, &mut got);
        let mut worst = 0f32;
        for (a, b) in got.iter().zip(reference) {
            assert!(
                a.is_finite() && (a - b).abs() <= 3e-5 * (1. + b.abs()),
                "{name} {a} vs {b}"
            );
            worst = worst.max((a - b).abs());
        }
        println!("{name}: max absolute error {worst}");
    }
    let make = |n: usize, shift: f32| {
        (0..n)
            .map(|i| ((i as f32 + shift) * 0.113).sin())
            .collect::<Vec<_>>()
    };
    let upload = |g: &Gpu, x: &[f32]| {
        let p = g.alloc(x.len() * 4);
        g.floats(p, x);
        p
    };
    let mut x = make(8192, 0.);
    let gamma = make(8192, 6.);
    let gate = make(8192, 12.);
    let low = make(260, 3.);
    let (mix, scale) = reference::mix(
        &x,
        &gamma,
        false,
        |_, o| o.copy_from_slice(&low),
        |_, o| o.copy_from_slice(&gate),
    );
    let px = upload(&g, &x);
    let pgamma = upload(&g, &gamma);
    let pg = upload(&g, &gate);
    let pl = upload(&g, &low);
    let norm = g.alloc(8192 * 4);
    let mixed = g.alloc(2048 * 4);
    let act = g.alloc(256 * 4);
    let scale_p = g.alloc(16);
    g.launch("q4_stream_norm", 4, 1, 256, &mut [px, pgamma, norm]);
    g.launch("q4_hc_low", 1, 1, 256, &mut [pl, act, scale_p]);
    g.launch("q4_hc_mix", 8, 1, 256, &mut [norm, pg, mixed]);
    check(
        &g,
        "activation",
        act,
        &low[..256]
            .iter()
            .map(|v| 0.25 * v / (1. + (-0.25 * v).exp()))
            .collect::<Vec<_>>(),
    );
    check(&g, "injection", scale_p, &scale);
    check(&g, "mixed", mixed, &mix);
    reference::inject(&mut x, &mix, scale);
    g.launch("q4_hc_add", 8, 1, 256, &mut [px, mixed, scale_p]);
    check(&g, "residual", px, &x);
    let gated = g.alloc(8192 * 4);
    let padded = upload(&g, &vec![0.; 10 * 8192]);
    let ones = upload(&g, &vec![1.; 8192]);
    g.launch(
        "q4_ple_gate",
        4,
        1,
        256,
        &mut [ones, ones, ones, ones, gated, padded + 9 * 8192 * 4],
    );
    let v = 1. / (1. + (-(2048f32.sqrt().sqrt())).exp());
    check(&g, "ple_gate", gated, &vec![v; 8192]);
    let filter = g.alloc(8192 * 8);
    g.upload(filter, &[0u8, 60].repeat(8192 * 4));
    let dst = g.alloc(8192 * 4);
    g.clear(dst, 8192);
    g.launch("q4_ple_conv", 32, 1, 256, &mut [dst, gated, padded, filter]);
    let y = v / (v * v + 1e-6).sqrt();
    check(&g, "ple_conv", dst, &vec![v + y / (1. + (-y).exp()); 8192]);
    let state = g.alloc(4096 * 128 * 4);
    g.clear(state, 4096 * 128);
    let beta_alpha = upload(&g, &[0.; 64]);
    let full = upload(&g, &[f32::NAN; 4096]);
    // Zero state, all-one keys, queries and values, sigmoid(0) = 1/2.
    // Every row must be overwritten with a 128-element dot of 0.5.
    g.launch(
        "delta",
        512,
        1,
        DELTA_THREADS,
        &mut [
            state,
            ones,
            beta_alpha,
            beta_alpha,
            beta_alpha + 128,
            beta_alpha,
            full,
        ],
    );
    check(&g, "all recurrent rows", full, &[64.; 4096]);
    // At gate zero the output must retain half its normalized value.
    // SiLU would zero it. Also check the sign for negative gates.
    let z = make(4096, -1.);
    let pz = upload(&g, &z);
    g.launch("q4_gated_norm", 32, 1, 128, &mut [full, ones, pz]);
    check(
        &g,
        "recurrent sigmoid gate",
        full,
        &z.iter()
            .map(|&v| 1. / (1. + (-v).exp()))
            .collect::<Vec<_>>(),
    );
    let scores = g.alloc(4 * 10);
    g.launch(
        "q4_index_score",
        2,
        1,
        256,
        &mut [ones, ones, scores, 35, 0, 10],
    );
    let mut expected = vec![4. * 128f32.sqrt(); 10];
    expected[9] = -1e30;
    check(&g, "indexer", scores, &expected);
    let bf = g.alloc(4 * 2048 * 2);
    g.upload(bf, &[0x80u8, 0x3f].repeat(4 * 2048));
    g.launch("q4_bf16", 1, 1, 128, &mut [bf, ones, scores]);
    check(&g, "bf16", scores, &[2048.; 4]);

    // Exercise the full Q6_K vocabulary row layout. Two high bits are
    // 10 for each lane and the low nibble encodes the row number.
    let mut packed = vec![0u8; 4 * 8 * 210];
    for (i, block) in packed.chunks_exact_mut(210).enumerate() {
        block[..128].fill((i / 8) as u8 * 17);
        block[128..192].fill(0xaa);
        block[192..208].fill(1);
        block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let q6 = g.alloc(packed.len());
    g.upload(q6, &packed);
    g.launch("q4_head", 1, 1, 128, &mut [q6, ones, scores]);
    check(&g, "Q6 vocabulary", scores, &[0., 2048., 4096., 6144.]);
    let mut embedding = make(2052, 2.);
    embedding[2048] = 37.;
    let inp = upload(&g, &embedding);
    g.launch("q4_expand", 32, 1, 256, &mut [inp, dst, scores]);
    check(&g, "expanded embedding", dst, &embedding[..2048].repeat(4));
    check(&g, "position", scores, &[37.]);
}

/// Optional standalone A/B measurement. Only the output projection is read.
#[test]
#[ignore = "requires Pascal GPU and WARP_TEST_Q4_HEADER pointing at a full body"]
fn pascal_head_benchmark() {
    let Some(path) = std::env::var_os("WARP_TEST_Q4_HEADER") else {
        return;
    };
    let (directory, body) = mapped(Path::new(&path), 0).unwrap();
    let w = &directory.entries["output.weight"];
    assert_eq!((w.kind, w.bytes as usize), (14, HEAD_BLOCKS * 210));
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let raw = g.alloc(HEAD_BLOCKS * 210);
    let expanded = g.alloc(HEAD_BLOCKS * 274);
    let input = g.alloc(2048 * 4);
    let output = g.alloc(248320 * 4);
    for off in (0..HEAD_BLOCKS).step_by(65536) {
        let n = (HEAD_BLOCKS - off).min(65536);
        let src = w.offset as usize + off * 210;
        let p = raw + (off * 210) as u64;
        g.upload(p, &body.bytes()[src..src + n * 210]);
        g.launch(
            "q4_pack_head",
            n.div_ceil(8) as u32,
            1,
            256,
            &mut [p, expanded, HEAD_BLOCKS as u64, off as u64, n as u64],
        );
    }
    let mut timings = [Vec::new(), Vec::new()];
    let mut seed = 7283u32;
    for rep in 0..10 {
        let x: Vec<_> = (0..2048)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect();
        g.floats(input, &x);
        let mut results = [vec![0.; 248320], vec![0.; 248320]];
        for i in [rep % 2, 1 - rep % 2] {
            let start = Instant::now();
            for _ in 0..10 {
                if i == 0 {
                    g.launch("q4_head", 248320 / 4, 1, 128, &mut [raw, input, output]);
                } else {
                    g.launch(
                        "q4_fast_head",
                        248320 / 4,
                        1,
                        128,
                        &mut [expanded, input, output, HEAD_BLOCKS as u64],
                    );
                }
            }
            g.sync();
            let ms = start.elapsed().as_secs_f64() * 100.;
            if rep > 0 {
                timings[i].push(ms);
            }
            g.read(output, &mut results[i]);
        }
        for (row, (a, b)) in results[0].iter().zip(&results[1]).enumerate() {
            assert!(
                a.is_finite() && a.to_bits() == b.to_bits(),
                "row {row}: {a} != {b}"
            );
        }
    }
    for (kind, mut times) in ["compact", "expanded"].into_iter().zip(timings) {
        times.sort_by(f64::total_cmp);
        println!("{kind}: {:.3} ms per projection", times[4]);
    }
}

#[test]
#[ignore = "requires Pascal GPU"]
fn fused_decode_parity() {
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let mut seed = 3201u32;
    let mut upload = |n| {
        let v: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 1e9
            })
            .collect();
        let p = g.alloc(v.len() * 4);
        g.floats(p, &v);
        p
    };
    let x = upload(8192);
    let w = upload(8192);
    let inject = upload(4);
    let ex = upload(16384);
    let ids = upload(16);
    let out = g.alloc(8192 * 4);
    let plain = g.alloc(8192 * 4);
    let fused = g.alloc(8192 * 4);
    let scratch = g.alloc(8192 * 4);
    let eq = |g: &Gpu, a, b, n| {
        let mut p = vec![0.; n];
        let mut q = vec![0.; n];
        g.read(a, &mut p);
        g.read(b, &mut q);
        for (i, (a, b)) in p.iter().zip(&q).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "word {i} of {n}");
        }
    };
    // Quantized rows can contain any bit pattern, including NaNs.
    for n in [256usize, 2048, 4096] {
        match n {
            256 => {
                g.launch("q4_hc_low", 1, 1, 256, &mut [x, out, inject]);
                g.launch("q4_low_packed", 1, 1, 256, &mut [x, fused, scratch]);
            }
            2048 => {
                g.launch("q4_hc_mix", 8, 1, 256, &mut [x, w, out]);
                g.launch("q4_mix_packed", 8, 1, 256, &mut [x, w, scratch, fused]);
            }
            _ => {
                g.copy(out, x, n * 4);
                g.launch("q4_gated_norm", 32, 1, 128, &mut [out, w, ex]);
                g.launch("q4_gated_packed", 32, 1, 128, &mut [x, w, ex, fused]);
            }
        }
        g.launch(
            "qact",
            (n / 256) as u32,
            1,
            256,
            &mut [out, plain, n as u64],
        );
        eq(&g, plain, fused, n * 9 / 32);
    }
    for gpu in [true, false] {
        g.copy(plain, x, 8192 * 4);
        g.copy(fused, x, 8192 * 4);
        if gpu {
            g.clear(out, 2048);
            g.launch("add_experts", 8, 1, 256, &mut [out, ex, ids]);
        } else {
            g.copy(out, x, 2048 * 4);
        }
        g.launch("shared_add", 8, 1, 256, &mut [out, w, ids]);
        g.launch("q4_hc_add", 8, 1, 256, &mut [plain, out, inject]);
        g.launch(
            "q4_finish_ffn",
            8,
            1,
            256,
            &mut [fused, x, if gpu { ex } else { 0 }, ids, w, ids, inject],
        );
        eq(&g, plain, fused, 8192);
    }
}
