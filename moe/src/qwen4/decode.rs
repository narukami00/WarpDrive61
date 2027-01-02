//! Single-sequence Qwen4 with causal four-token sparse attention.
mod copy;
mod hot;
mod mtp;
mod prefill;
mod probe;
mod profile;
mod sparse;
mod study;
mod sweep;
mod vgraph;
use super::*;
use crate::{expert::Pool, gpu::Gpu};
use hot::HotCache;
use profile::{Profile, RouteTrace};
use sparse::Sparse;
use std::{io::Write, time::Instant};

// One warp for each of eight state rows per block.
const DELTA_THREADS: u32 = 8 * 32;
const HEAD_BLOCKS: usize = 248320 * 8;
const STATE: usize = 30 * (4096 * 128 + 3 * 8192);
struct Graphs {
    fused: bool,
    merged_shared: bool,
    hot_enabled: bool,
    rank_copy: Option<u64>,
    grouped: bool,
    hot_min: usize,
    segments: Vec<usize>,
    shared: Vec<usize>,
    ready: Vec<crate::gpu::Event>,
    head: usize,
}
struct Runner {
    g: Gpu,
    weights: Weights,
    device: BTreeMap<String, u64>,
    workspace: prefill::Workspace,
    ctx: usize,
    cpu_layers: usize,
    fast_experts: bool,
    sparse: Option<Sparse>,
    hot: Option<HotCache>,
    kv: u64,
    streams: u64,
    logits: u64,
    pos: u64,
    pos3_gpu: u64,
    tail_pos3_gpu: u64,
    pool: Pool,
    plan: Graphs,
    lab_graphs: Vec<Graphs>,
    worker_sweep: Option<bool>,
    alternate: Option<Graphs>,
    recurrent: u64,
    ple_state: u64,
    ple_input: u64,
    history: History,
    at: usize,
    mpos: usize,
    tail_pos3: [[i32; 3]; 3],
    profile: Option<Profile>,
    trace: Option<RouteTrace>,
    ple_prefetch: bool,
    tight_tiles: bool,
    pipeline: bool,
    ramp: bool,
    ple_tiles: bool,
    fast_pp_gpu: bool,
    stream_pp: bool,
    copier: Option<copy::Copier>,
    mtp: Option<mtp::MtpDrafter>,
    mtp_k: usize,
    skip_mtp_warm: bool,
    vgraphs: BTreeMap<(usize, usize, bool), vgraph::VerifyGraph>,
    study: Option<study::StudyContext>,
}

fn resident(name: &str, cpu: usize) -> bool {
    if name == "token_embd.weight" || name.starts_with("blk.40.") {
        return false;
    }
    !name.contains("_exps.") || name.split('.').nth(1).unwrap().parse::<usize>().unwrap() >= cpu
}
fn embedding_warm_bytes(len: usize, auto_worker: bool, spare: usize) -> usize {
    if auto_worker && spare < 3584 << 20 {
        len.min(32768 * 1152)
    } else {
        len
    }
}

#[cfg(test)]
#[test]
fn embedding_pretouch_respects_explicit_placements_and_free_memory() {
    let rows = 248320 * 1152;
    assert_eq!(embedding_warm_bytes(rows, true, 2800 << 20), 36 << 20);
    assert_eq!(embedding_warm_bytes(rows, true, 3584 << 20), rows);
    assert_eq!(embedding_warm_bytes(rows, false, 0), rows);
}

fn build(
    mut model: Weights,
    ctx: usize,
    threads: usize,
    layers: Option<usize>,
    warm: bool,
    max_batch: usize,
    compare: bool,
    enable_profile: bool,
    sweep: bool,
    worker: bool,
    mut study: Option<study::StudyContext>,
) -> Runner {
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    if let Some(st) = study.as_mut() {
        st.init_cuda_events(&g);
        let (free_b, total_b) = g.mem_info();
        st.emit_memory(
            "init",
            "after_context",
            "cuda_context",
            "init",
            free_b as u64,
            total_b as u64,
            None,
            None,
            None,
            None,
            None,
        );
    }
    let free = g.free();
    let device_bytes = |cpu| {
        model
            .tensors
            .iter()
            .filter(|(k, _)| resident(k, cpu))
            .map(|(_, v)| (v.bytes as usize).next_multiple_of(256))
            .sum::<usize>()
    };
    let stage_rows = max_batch.min(prefill::MAX_STAGE);
    let reserve = ((270 + prefill::scratch_mib(max_batch)) << 20)
        + ctx * 20480 + Sparse::bytes(ctx, stage_rows);
    let hot_cfg = std::env::var("WARP_Q4_HOT_MIB").ok();
    let hot_leftover = hot_cfg
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("leftover"));
    let hot_auto = hot_cfg
        .as_deref()
        .map_or(true, |s| s.eq_ignore_ascii_case("auto"));
    let hot_req_bytes = if hot_leftover || hot_auto {
        0usize
    } else {
        hot_cfg
            .as_deref()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            << 20
    };
    let want_spec = std::env::var("WARP_Q4_SPEC").as_deref() == Ok("1");
    let work_spec =
        worker && !enable_profile && std::env::var("WARP_Q4_WORK_SPEC").as_deref() != Ok("0");
    let probe_spec = std::env::var("WARP_Q4_PROBE_SPEC").as_deref() == Ok("1");
    let want_mtp = std::env::var("WARP_Q4_MTP")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(if want_spec || work_spec || probe_spec {
            4
        } else {
            0
        });
    let sweep_wants_mtp = sweep
        && std::env::var("WARP_Q4_SWEEP")
            .ok()
            .is_some_and(|s| s.contains(":mtp") || s.contains(":spec"));
    let load_mtp = want_mtp > 0 || sweep_wants_mtp;
    let mtp_cpu_bytes = if load_mtp {
        ["gate", "up", "down"]
            .iter()
            .filter_map(|r| model.tensors.get(&format!("blk.40.ffn_{r}_exps.weight")))
            .map(|t| t.bytes as usize)
            .sum::<usize>()
    } else {
        0
    };
    let cpu_expert_bytes = |cpu: usize| -> usize {
        model.experts[..cpu]
            .iter()
            .flatten()
            .map(|t| t.len)
            .sum::<usize>()
            + model.tensors["token_embd.weight"].bytes as usize
            + mtp_cpu_bytes
    };
    let cpu = match layers {
        Some(n) => {
            assert!(n <= 32);
            40 - n
        }
        None if hot_auto => {
            let base_cpu = (8..=40)
                .find(|&n| device_bytes(n) + reserve < free)
                .expect("insufficient VRAM");
            let ram_reserve = if worker { 3072 << 20 } else { 2048 << 20 };
            let ram_budget = crate::gguf::Map::available_ram_bytes().saturating_sub(ram_reserve);
            // Trade whole GPU layers for global hot-cache VRAM only while CPU weights stay RAM-resident.
            (base_cpu..=40)
                .rev()
                .find(|&n| cpu_expert_bytes(n) <= ram_budget)
                .unwrap_or(base_cpu)
        }
        None => (8..=40)
            .find(|&n| device_bytes(n) + reserve + hot_req_bytes < free)
            .or_else(|| (8..=40).find(|&n| device_bytes(n) + reserve < free))
            .expect("insufficient VRAM"),
    };
    // A tile-local lane-major six-bit layout costs exactly the same as raw Q6_K.
    let fast_head = std::env::var_os("WARP_Q4_COMPACT_HEAD").is_none();
    let fast_experts = std::env::var_os("WARP_Q4_OLD_EXPERTS").is_none();
    let split_shared = std::env::var_os("WARP_Q4_SPLIT_SHARED").is_some();
    let size = device_bytes(cpu);
    eprintln!(
        "Q6_K head layout: {}",
        if fast_head {
            "six-bit tiled"
        } else {
            "compact"
        }
    );
    assert!(size + reserve < free, "reduce --gpu-layers");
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
                    "q4_pack_six_tiled",
                    count.div_ceil(8) as u32,
                    1,
                    256,
                    &mut [stage, next, HEAD_BLOCKS as u64, off as u64, count as u64],
                );
                g.sync();
            }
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
    g.free_mem(stage);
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
        // Include the small input embedding and blk.40 MTP experts in the same
        // disk-order pass so a second GlobalMemoryStatusEx check never skips blk.40.
        // Auto placement can exhaust the GPU before reaching the host
        // headroom target. For long-context workers in that case touch
        // the low-ID 36 MiB of the input embedding and fault other rows
        // normally. The mmap, tensor sizes and actual decode are unchanged.
        let warm_bytes = embedding_warm_bytes(
            emb.bytes as usize,
            worker && layers.is_none() && hot_auto && ctx >= 32768
                && std::env::var("WARP_Q4_RESIDENT_MIB").as_deref() != Ok("0")
                && std::env::var("WARP_Q4_CACHE_MIB").as_deref() != Ok("0"),
            crate::gguf::Map::available_ram_bytes().saturating_sub(cpu_expert_bytes(cpu)),
        );
        if warm_bytes < emb.bytes as usize {
            eprintln!("Project cache headroom: warming {} MiB of input embeddings", warm_bytes >> 20);
        }
        let embedding = Weight {
            start: emb.offset as usize,
            len: warm_bytes,
            kind: emb.kind as usize,
            shape: [2048, 248320, 1],
            p: 0,
        };
        let mtp_weights: Vec<Weight> = if load_mtp {
            [
                ("gate", [2048, 512, 256]),
                ("up", [2048, 512, 256]),
                ("down", [512, 2048, 256]),
            ]
            .into_iter()
            .filter_map(|(r, shape)| {
                let t = model.tensors.get(&format!("blk.40.ffn_{r}_exps.weight"))?;
                Some(Weight {
                    start: t.offset as usize,
                    len: t.bytes as usize,
                    kind: t.kind as usize,
                    shape,
                    p: 0,
                })
            })
            .collect()
        } else {
            Vec::new()
        };
        let mut warm_list: Vec<_> = model.experts[..cpu].iter().flatten().collect();
        warm_list.push(&embedding);
        warm_list.extend(mtp_weights.iter());
        model.body.warm_experts(warm_list);
    }
    let log_mem = std::env::var_os("WARP_Q4_MEM_LOG").is_some();
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_dense free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            st.emit_memory(
                "init",
                "after_dense",
                "device_weights",
                "alloc",
                free_b as u64,
                total_b as u64,
                Some(size as u64),
                None,
                None,
                None,
                None,
            );
        }
    }
    let pool = Pool::new(model.body.clone(), threads);
    let recurrent = g.alloc(STATE * 4);
    let kv = g.alloc(ctx * 20480);
    let mut sparse = (ctx > 2048).then(|| Sparse::new(&g, ctx, stage_rows, wt));
    if sweep {
        if let Some(s) = sparse.as_mut() {
            s.grouped_prefill = std::env::var("WARP_Q4_GROUP_ATTN").as_deref() == Ok("1");
        }
    }
    let ple_state = g.alloc(10 * 8192 * 4);
    let arena = g.alloc(8 << 20);
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_kv_sparse_state free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            let kv_state_bytes = (STATE * 4)
                + (ctx * 20480)
                + Sparse::bytes(ctx, stage_rows)
                + (10 * 8192 * 4)
                + (8 << 20);
            st.emit_memory(
                "init",
                "after_kv_sparse_state",
                "kv_sparse_state",
                "alloc",
                free_b as u64,
                total_b as u64,
                Some(kv_state_bytes as u64),
                None,
                None,
                None,
                None,
            );
        }
    }
    let mut next = arena;
    let mut alloc = |n: u64| {
        let p = next;
        next += (n * 4).next_multiple_of(256);
        assert!(next <= arena + (8 << 20));
        p
    };
    let input = alloc(2052);
    let pos = alloc(2);
    let pos3_gpu = alloc((prefill::MAX_BATCH * 3) as u64);
    let tail_pos3_gpu = alloc(9);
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
    let partial = alloc(33 * 16 * 258);
    let ple_input = alloc(2048);
    let ple_key = alloc(8192);
    let ple_val = alloc(2048);
    let ple_q = alloc(8192);
    let ple_k = alloc(8192);
    let ple_gated = alloc(8192);
    let ple_shift = alloc(9 * 8192);
    let hot_q = alloc(1024);
    let hot_h = alloc(1280);
    let cpu_ex = alloc(16384);
    let workspace = prefill::Workspace::new(&g, max_batch);
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_workspace free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            st.emit_memory(
                "init",
                "after_workspace",
                "prefill_workspace",
                "alloc",
                free_b as u64,
                total_b as u64,
                Some(workspace.bytes as u64),
                None,
                None,
                None,
                None,
            );
        }
    }
    let mtp = if load_mtp {
        mtp::MtpDrafter::new(&g, &model, false)
    } else {
        None
    };
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_mtp free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            st.emit_memory(
                "init",
                "after_mtp",
                "mtp_drafter",
                if mtp.is_some() { "alloc" } else { "skip" },
                free_b as u64,
                total_b as u64,
                None,
                None,
                None,
                None,
                None,
            );
        }
    }
    let default_reserve_mib: usize = if mtp.is_some() { 256 } else { 112 };
    let reserve_bytes: usize = std::env::var("WARP_Q4_HOT_RESERVE_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_reserve_mib)
        << 20;
    let hot_budget = if hot_leftover || hot_auto {
        g.free().saturating_sub(reserve_bytes)
    } else if hot_req_bytes > 0 {
        hot_req_bytes.min(g.free().saturating_sub(reserve_bytes))
    } else {
        0
    };
    let mut hot = HotCache::new(&g, model.body.clone(), cpu, hot_budget, kv, ctx);
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_hotcache free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            let alloc_b = hot
                .as_ref()
                .map(|h| (h.fixed_cap() * hot::SLOT_BYTES + 40 * 256 * 8) as u64);
            st.emit_memory(
                "init",
                "after_hotcache",
                "hot_cache",
                if hot.is_some() { "alloc" } else { "skip" },
                free_b as u64,
                total_b as u64,
                alloc_b,
                Some(reserve_bytes as u64),
                None,
                None,
                None,
            );
        }
    }
    if let Some(h) = hot.as_mut() {
        let env_elastic = std::env::var("WARP_Q4_ELASTIC").ok();
        h.elastic = study::resolve_hot_elastic(hot_auto, hot_leftover, env_elastic.as_deref());
        if sweep {
            h.elastic = std::env::var("WARP_Q4_ELASTIC").as_deref() == Ok("1");
            h.adaptive = std::env::var("WARP_Q4_ADAPTIVE").as_deref() == Ok("1");
        }
    }
    let compare_copy = compare && std::env::var_os("WARP_Q4_COMPARE_RANK_COPY").is_some();
    let range_copy = hot.is_some() && std::env::var_os("WARP_Q4_FULL_RANK_COPY").is_none();
    if compare_copy {
        assert!(hot.is_some(), "rank-copy experiment needs the hot cache");
    }
    let compare_groups = compare && std::env::var_os("WARP_Q4_COMPARE_GROUPED").is_some();
    assert!(
        !(compare_groups && compare_copy),
        "compare one optimization at a time"
    );
    let groups = if sweep || compare {
        std::env::var_os("WARP_Q4_GROUPED").is_some()
    } else {
        std::env::var("WARP_Q4_GROUPED").as_deref() != Ok("0")
    };
    let tuned = if sweep || compare {
        !sweep && std::env::var_os("WARP_Q4_TUNED_MV").is_some()
    } else {
        std::env::var("WARP_Q4_TUNED_MV").as_deref() != Ok("0")
    };
    let mut capture = |fused: bool, selective: bool, groups: bool, tune_mv: bool| {
        let grouped = fused && groups;
        let merged_shared = fused && !split_shared;
        let ple_in_shared0 = fused && cpu > 0;
        let hot_enabled = fused && hot.is_some();
        let hot_min = hot.as_ref().map_or(40, HotCache::min_layer);
        let mut segments = Vec::new();
        let mut shared = Vec::new();
        let mut ready = Vec::new();
        macro_rules! launch {($name:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+)=>{g.launch($name,$blocks,$rows,$threads,&mut[$($arg),+])}}
        macro_rules! quant {
            ($ptr:expr,$n:expr) => {
                launch!("qact", $n / 256, 1, 256, $ptr, packed, $n)
            };
        }
        macro_rules! proj {
            ($name:expr,$dst:expr,$n:expr,$m:expr) => {{
                let (kernel, blocks, threads) = if tune_mv && $n == 8192 && matches!($m, 256 | 260) {
                    ("q4_hc_down8", ($m + 7) / 8, 256)
                } else if tune_mv && $n >= 2048 && $m >= 2048 {
                    ("q4_mv8_pair", ($m + 15) / 16, 128)
                } else {
                    ("mv8", ($m + 15) / 16, 128)
                };
                launch!(
                    kernel,
                    blocks,
                    1,
                    threads,
                    wt($name, 8, &[$n, $m]),
                    packed,
                    $dst,
                    $n,
                    $m
                )
            }};
        }
        macro_rules! hc {
            ($base:expr,$last:expr) => {{
                let prefix = $base;
                if fused {
                    launch!(
                        "q4_stream_norm_packed",
                        4,
                        1,
                        256,
                        streams,
                        wt(&format!("{prefix}_norm.weight"), 0, &[8192]),
                        xn,
                        packed
                    );
                } else {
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
                }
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
                if !ple_in_shared0 {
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
                }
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
                let conv = w!("ssm_conv1d.weight", 0, &[4, 8192]);
                if grouped {
                    launch!(
                        "q4_multi_mv8",
                        772,
                        1,
                        128,
                        packed,
                        w!("attn_qkv_gate.weight", 8, &[2048, 12288]),
                        qkv,
                        12288,
                        w!("ssm_beta_alpha.weight", 8, &[2048, 64]),
                        ba,
                        64,
                        0,
                        0,
                        0
                    );
                    launch!("q4_conv_l2", 64, 1, 128, qkv, conv, h);
                } else {
                    mv!("attn_qkv_gate", qkv, 2048, 12288);
                    mv!("ssm_beta_alpha", ba, 2048, 64);
                    launch!("conv", 32, 1, 256, qkv, conv, h);
                    launch!("l2", 32, 1, 128, qkv);
                }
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
                let cache = kv + (i / 4 * ctx * 2048) as u64;
                if grouped {
                    launch!(
                        "q4_multi_mv8",
                        576,
                        1,
                        128,
                        packed,
                        w!("attn_q.weight", 8, &[2048, 8192]),
                        qkv,
                        8192,
                        w!("attn_k.weight", 8, &[2048, 512]),
                        k,
                        512,
                        w!("attn_v.weight", 8, &[2048, 512]),
                        v,
                        512
                    );
                } else {
                    mv!("attn_q", qkv, 2048, 8192);
                    mv!("attn_k", k, 2048, 512);
                    mv!("attn_v", v, 2048, 512);
                }
                launch!(
                    "q4_heads_decode",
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
                sparse::attend(
                    &mut g,
                    sparse.as_ref(),
                    i / 4,
                    1,
                    ctx,
                    pos,
                    None,
                    norm,
                    temp,
                    cache,
                    partial,
                    qkv,
                    att,
                    None,
                );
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
                if merged_shared {
                    let ev = g.event();
                    g.record_external(&ev);
                    ready.push(ev);
                } else {
                    segments.push(g.end());
                    g.begin();
                }
            }
            let score = w!("ffn_gate_inp_shexp.weight", 0, &[2048]);
            if grouped {
                launch!(
                    "q4_multi_mv8",
                    64,
                    1,
                    128,
                    packed,
                    w!("ffn_gate_shexp.weight", 8, &[2048, 512]),
                    eg,
                    512,
                    w!("ffn_up_shexp.weight", 8, &[2048, 512]),
                    eu,
                    512,
                    0,
                    0,
                    0
                );
                launch!(
                    "q4_shared_pack",
                    3,
                    1,
                    256,
                    score,
                    norm,
                    share,
                    eg,
                    eu,
                    packed
                );
            } else {
                launch!("shared_gate", 1, 1, 256, score, norm, share);
                if !fused {
                    quant!(norm, 2048);
                }
                mv!("ffn_gate_shexp", eg, 2048, 512);
                mv!("ffn_up_shexp", eu, 2048, 512);
                launch!("gated", 2, 1, 256, eg, eu);
                quant!(eg, 512);
            }
            mv!("ffn_down_shexp", out, 512, 2048);
            if i == 0 && ple_in_shared0 {
                // Overlap layer-1 PLE key/value projections behind layer-0 CPU experts.
                launch!(
                    "q4_bf16",
                    2048,
                    1,
                    128,
                    wt("blk.1.ple_key.weight", 30, &[2048, 8192]),
                    ple_input,
                    ple_key
                );
                launch!(
                    "q4_bf16",
                    512,
                    1,
                    128,
                    wt("blk.1.ple_value.weight", 30, &[2048, 2048]),
                    ple_input,
                    ple_val
                );
                launch!(
                    "q4_stream_norm",
                    4,
                    1,
                    256,
                    ple_key,
                    wt("blk.1.ple_norm_key.weight", 0, &[8192]),
                    ple_k
                );
            }
            if i < cpu {
                if hot_enabled && i >= hot_min {
                    let tbl = hot.as_ref().unwrap().table_for_layer(i);
                    let gu_kernel = if model.experts[i][0].kind == 23 {
                        "q4_hot_gu23"
                    } else {
                        "q4_hot_gu12"
                    };
                    launch!("hot_quant", 8, 1, 256, norm, hot_q);
                    launch!(gu_kernel, 256, 8, 128, tbl, ids, hot_q, eg, eu);
                    launch!("q4_hot_silu_quant", 2, 8, 256, tbl, ids, eg, eu, hot_h);
                    launch!("q4_hot_down13", 256, 8, 128, tbl, ids, hot_h, ex);
                }
                if merged_shared {
                    segments.push(g.end());
                } else {
                    shared.push(g.end());
                }
                g.begin();
                if hot_enabled && i >= hot_min {
                    if !selective {
                        g.capture_cpu_ex(cpu_ex);
                    }
                } else {
                    g.capture_input(input);
                }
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
                    if fast_experts {
                        launch!(
                            &format!("q4_ex{}_v2", t.kind),
                            (t.shape[1] / 16) as u32,
                            8,
                            128,
                            ptrs[format!("blk.{i}.ffn_{key}_exps.weight").as_str()],
                            x,
                            ids,
                            y,
                            t.shape[0] as u64
                        );
                    } else {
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
                }
                if !fused {
                    launch!("add_experts", 8, 1, 256, input, ex, ids);
                }
            }
            if fused {
                if hot_enabled && i < cpu && i >= hot_min {
                    let tbl = hot.as_ref().unwrap().table_for_layer(i);
                    launch!(
                        "q4_finish_ffn_hot",
                        8,
                        1,
                        256,
                        streams,
                        cpu_ex,
                        ex,
                        ids,
                        tbl,
                        out,
                        share,
                        inject
                    );
                } else {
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
                }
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
                "q4_six_head_v2",
                248320 / 8,
                1,
                256,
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
            ready,
            head,
            fused,
            merged_shared,
            hot_enabled,
            rank_copy: (hot_enabled && selective).then_some(cpu_ex),
            grouped,
            hot_min: if hot_enabled { hot_min } else { 40 },
        }
    };
    let plan = capture(
        compare_copy
            || compare_groups
            || (!compare && std::env::var_os("WARP_Q4_UNFUSED").is_none()),
        !compare_copy && range_copy,
        !compare_groups && groups,
        tuned,
    );
    let lab_graphs = if sweep {
        assert!(plan.fused && !plan.grouped && plan.rank_copy.is_some());
        vec![
            capture(true, false, false, false),
            capture(true, true, true, false),
            capture(true, true, false, true),
            capture(true, true, true, true),
        ]
    } else {
        Vec::new()
    };
    let alternate =
        compare.then(|| capture(true, compare_copy || range_copy, compare_groups || groups, tuned));
    let enable_profile = enable_profile || std::env::var_os("WARP_Q4_PROFILE").is_some();
    let profile = enable_profile.then(|| Profile::new(&g, cpu));
    let trace =
        std::env::var_os("WARP_Q4_ROUTE_TRACE").map(|p| RouteTrace::create(Path::new(&p), cpu));
    let ple_prefetch = std::env::var_os("WARP_Q4_NO_PLE_PREFETCH").is_none();
    if log_mem || study.is_some() {
        let (free_b, total_b) = g.mem_info();
        if log_mem {
            eprintln!("mem_log event=after_graphs free_mib={}", free_b >> 20);
        }
        if let Some(st) = study.as_mut() {
            st.emit_memory(
                "init",
                "after_graphs",
                "cuda_graph",
                "capture",
                free_b as u64,
                total_b as u64,
                None,
                None,
                Some(1),
                None,
                None,
            );
        }
    }
    Runner {
        workspace,
        device: ptrs,
        sparse,
        hot,
        ctx,
        cpu_layers: cpu,
        fast_experts,
        kv,
        streams,
        logits,
        pos,
        pos3_gpu,
        tail_pos3_gpu,
        g,
        weights: model,
        pool,
        plan,
        lab_graphs,
        worker_sweep: None,
        alternate,
        recurrent,
        ple_state,
        ple_input,
        history: History::default(),
        at: 0,
        mpos: 0,
        tail_pos3: [[0; 3]; 3],
        profile,
        trace,
        ple_prefetch,
        tight_tiles: if sweep {
            std::env::var_os("WARP_Q4_TIGHT_TILES").is_some()
        } else {
            std::env::var("WARP_Q4_TIGHT_TILES").as_deref() != Ok("0")
        },
        pipeline: if sweep || enable_profile {
            std::env::var("WARP_Q4_PIPE_PP").as_deref() == Ok("1")
        } else {
            std::env::var("WARP_Q4_PIPE_PP").as_deref() != Ok("0")
        },
        ramp: false,
        ple_tiles: std::env::var("WARP_Q4_PLE_TILES").as_deref() != Ok("0"),
        fast_pp_gpu: if sweep {
            std::env::var("WARP_Q4_FAST_PP_GPU").as_deref() == Ok("1")
        } else {
            std::env::var("WARP_Q4_FAST_PP_GPU").as_deref() != Ok("0")
        },
        stream_pp: if sweep || enable_profile {
            std::env::var("WARP_Q4_STREAM_PP").as_deref() == Ok("1")
        } else {
            std::env::var("WARP_Q4_STREAM_PP").as_deref() != Ok("0")
        },
        copier: None,
        mtp,
        mtp_k: want_mtp.min(8),
        skip_mtp_warm: false,
        vgraphs: BTreeMap::new(),
        study,
    }
}

impl Runner {
    pub(super) fn flush_stripe_events(&mut self) {
        let Some(hot) = self.hot.as_mut() else {
            return;
        };
        if hot.stripe_events.is_empty() {
            return;
        }
        let events: Vec<_> = hot.stripe_events.drain(..).collect();
        let Some(st) = self.study.as_mut() else {
            return;
        };
        use study::JsonField;
        for ev in events {
            st.emit(
                "stripe",
                ev.phase,
                &[],
                &[
                    ("L", JsonField::U64(ev.live_l)),
                    ("H", JsonField::U64(ev.high_water)),
                    ("H_prev", JsonField::U64(ev.high_water_prev)),
                    ("C", JsonField::U64(ev.ctx)),
                    ("old_cap", JsonField::U64(ev.old_cap)),
                    ("new_cap", JsonField::U64(ev.new_cap)),
                    ("fixed_slots", JsonField::U64(ev.fixed_slots)),
                    ("borrow_limit", JsonField::U64(ev.borrow_limit)),
                    ("occupied_before", JsonField::U64(ev.occupied_before)),
                    ("occupied_after", JsonField::U64(ev.occupied_after)),
                    ("retired_slots", JsonField::U64(ev.retired_slots)),
                    ("retire_ns", JsonField::U64(ev.retire_ns)),
                    ("compute_fence_ns", JsonField::U64(ev.compute_fence_ns)),
                    ("drain_ns", JsonField::U64(ev.drain_ns)),
                    ("republish_ns", JsonField::U64(ev.republish_ns)),
                    ("zeroed_keys", JsonField::U64(ev.zeroed_keys)),
                    ("occupied_shrink", JsonField::Bool(ev.occupied_shrink)),
                    ("pointer_safe", JsonField::Bool(ev.pointer_safe)),
                ],
            );
        }
    }

    pub(super) fn emit_pp_chunk_routing_delta(&mut self, prev: &hot::PhaseRoutingStats) {
        let (Some(hot), Some(st)) = (self.hot.as_ref(), self.study.as_mut()) else {
            return;
        };
        let cur = &hot.phase_stats[study::RoutePhase::Prefill as usize];
        let (fixed_occ, borrowed_occ) = hot.fixed_and_borrowed_occupied();
        let pending = hot.pending_count();
        let chunk_idx = st.req_pp_chunk_index;
        st.req_pp_chunk_index += 1;
        use study::JsonField;
        st.emit(
            "routing",
            "pp_chunk",
            &[("gpu_busy_ns", "no_per_layer_gpu_sync_in_timed_run")],
            &[
                ("chunk_index", JsonField::U64(chunk_idx)),
                ("layers", JsonField::U64(cur.layers.saturating_sub(prev.layers))),
                ("token_rows", JsonField::U64(cur.token_rows.saturating_sub(prev.token_rows))),
                ("routes", JsonField::U64(cur.routes.saturating_sub(prev.routes))),
                ("fixed_hits", JsonField::U64(cur.fixed_hits.saturating_sub(prev.fixed_hits))),
                ("borrowed_hits", JsonField::U64(cur.borrowed_hits.saturating_sub(prev.borrowed_hits))),
                ("misses", JsonField::U64(cur.misses.saturating_sub(prev.misses))),
                ("cpu_routes", JsonField::U64(cur.cpu_routes.saturating_sub(prev.cpu_routes))),
                ("streamed_routes", JsonField::U64(cur.streamed_routes.saturating_sub(prev.streamed_routes))),
                ("padded_routes", JsonField::U64(cur.padded_routes.saturating_sub(prev.padded_routes))),
                ("uploads_queued", JsonField::U64(cur.uploads_queued.saturating_sub(prev.uploads_queued))),
                ("uploads_completed", JsonField::U64(cur.uploads_completed.saturating_sub(prev.uploads_completed))),
                ("uploads_abandoned", JsonField::U64(cur.uploads_abandoned.saturating_sub(prev.uploads_abandoned))),
                ("evict_replacement", JsonField::U64(cur.evict_replacement.saturating_sub(prev.evict_replacement))),
                ("evict_retirement", JsonField::U64(cur.evict_retirement.saturating_sub(prev.evict_retirement))),
                ("upload_payload_bytes", JsonField::U64(cur.upload_payload_bytes.saturating_sub(prev.upload_payload_bytes))),
                ("h2d_bytes", JsonField::U64(cur.h2d_bytes.saturating_sub(prev.h2d_bytes))),
                ("d2h_bytes", JsonField::U64(cur.d2h_bytes.saturating_sub(prev.d2h_bytes))),
                ("d2d_bytes", JsonField::U64(cur.d2d_bytes.saturating_sub(prev.d2d_bytes))),
                ("weight_bytes_cpu_logical", JsonField::U64(cur.weight_bytes_cpu_logical.saturating_sub(prev.weight_bytes_cpu_logical))),
                ("fixed_occupied", JsonField::U64(fixed_occ)),
                ("borrowed_occupied", JsonField::U64(borrowed_occ)),
                ("pending", JsonField::U64(pending)),
                ("upload_wait_ns", JsonField::U64(cur.upload_wait_ns.saturating_sub(prev.upload_wait_ns))),
                ("gpu_busy_ns", JsonField::Null),
                ("cpu_miss_ns", JsonField::U64(cur.cpu_miss_ns.saturating_sub(prev.cpu_miss_ns))),
                ("gpu_target_pct", JsonField::U64(cur.gpu_target_pct)),
                ("gpu_deficit_rows", JsonField::U64(cur.gpu_deficit_rows.saturating_sub(prev.gpu_deficit_rows))),
            ],
        );
    }

    pub(super) fn emit_phase_routing_totals(&mut self) {
        let (Some(hot), Some(st)) = (self.hot.as_ref(), self.study.as_mut()) else {
            return;
        };
        let (fixed_occ, borrowed_occ) = hot.fixed_and_borrowed_occupied();
        let pending = hot.pending_count();
        use study::JsonField;
        for (idx, label) in [
            (study::RoutePhase::Prefill as usize, "pp_total"),
            (study::RoutePhase::Decode as usize, "decode_total"),
            (study::RoutePhase::Verify as usize, "verify_total"),
            (study::RoutePhase::Replay as usize, "replay_total"),
        ] {
            let cur = &hot.phase_stats[idx];
            st.emit(
                "routing",
                label,
                &[
                    ("chunk_index", "phase_total_summary"),
                    ("gpu_busy_ns", "no_per_layer_gpu_sync_in_timed_run"),
                ],
                &[
                    ("chunk_index", JsonField::Null),
                    ("layers", JsonField::U64(cur.layers)),
                    ("token_rows", JsonField::U64(cur.token_rows)),
                    ("routes", JsonField::U64(cur.routes)),
                    ("fixed_hits", JsonField::U64(cur.fixed_hits)),
                    ("borrowed_hits", JsonField::U64(cur.borrowed_hits)),
                    ("misses", JsonField::U64(cur.misses)),
                    ("cpu_routes", JsonField::U64(cur.cpu_routes)),
                    ("streamed_routes", JsonField::U64(cur.streamed_routes)),
                    ("padded_routes", JsonField::U64(cur.padded_routes)),
                    ("uploads_queued", JsonField::U64(cur.uploads_queued)),
                    ("uploads_completed", JsonField::U64(cur.uploads_completed)),
                    ("uploads_abandoned", JsonField::U64(cur.uploads_abandoned)),
                    ("evict_replacement", JsonField::U64(cur.evict_replacement)),
                    ("evict_retirement", JsonField::U64(cur.evict_retirement)),
                    ("upload_payload_bytes", JsonField::U64(cur.upload_payload_bytes)),
                    ("h2d_bytes", JsonField::U64(cur.h2d_bytes)),
                    ("d2h_bytes", JsonField::U64(cur.d2h_bytes)),
                    ("d2d_bytes", JsonField::U64(cur.d2d_bytes)),
                    ("weight_bytes_cpu_logical", JsonField::U64(cur.weight_bytes_cpu_logical)),
                    ("fixed_occupied", JsonField::U64(fixed_occ)),
                    ("borrowed_occupied", JsonField::U64(borrowed_occ)),
                    ("pending", JsonField::U64(pending)),
                    ("upload_wait_ns", JsonField::U64(cur.upload_wait_ns)),
                    ("gpu_busy_ns", JsonField::Null),
                    ("cpu_miss_ns", JsonField::U64(cur.cpu_miss_ns)),
                    ("gpu_target_pct", JsonField::U64(cur.gpu_target_pct)),
                    ("gpu_deficit_rows", JsonField::U64(cur.gpu_deficit_rows)),
                ],
            );
        }
    }

    /// Untimed diagnostic twin helper: hash committed recurrent, PLE, sparse tail,
    /// active streams, logits, and metadata state. Never invoked in timed trials.
    pub(super) fn compute_state_digest(&self) -> String {
        self.g.sync();
        let mut h = study::Sha256::new();
        h.update(&(self.at as u64).to_le_bytes());
        h.update(&(self.mpos as u64).to_le_bytes());
        for row in self.tail_pos3 {
            for v in row {
                h.update(&v.to_le_bytes());
            }
        }
        for v in self.history.0 {
            h.update(&v.unwrap_or(u32::MAX).to_le_bytes());
        }
        let mtp_kv = self.mtp.as_ref().map_or(u64::MAX, |m| m.kv_len() as u64);
        h.update(&mtp_kv.to_le_bytes());
        let mut hash_buf = |ptr: u64, floats: usize| {
            let mut buf = vec![0f32; floats];
            self.g.read(ptr, &mut buf);
            let bytes = unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len() * 4)
            };
            h.update(bytes);
        };
        hash_buf(self.recurrent, STATE);
        hash_buf(self.ple_state, 10 * 8192);
        if let Some(s) = &self.sparse {
            hash_buf(s.tail, 10 * 384);
        }
        hash_buf(self.streams, 8192);
        hash_buf(self.logits, 248320);
        h.finish_hex()
    }

    /// Controlled 1-token 40-layer replay for Experiment C (`used == 1`):
    /// identical 40-layer single-token forward + head, NO internal `pump_uploads`,
    /// read-only `HotCache` miss lookup, zero incidental MTP warming.
    pub(super) fn replay_single_token(&mut self, id: u32) -> u32 {
        assert!(self.at < self.ctx && id < 248320);
        let mut row = [0.; 2048];
        if self.ple_prefetch {
            self.weights
                .table
                .gather_prefetch(&mut self.history, &[id], &mut row)
                .expect("replay token lookup");
        } else {
            self.weights
                .table
                .gather(&mut self.history, &[id], &mut row)
                .expect("replay token lookup");
        }
        if let Some(hot) = &mut self.hot {
            hot.set_phase(study::RoutePhase::Replay);
            hot.reserve_kv(&self.g, self.at + 1);
        }
        self.flush_stripe_events();
        let mut input = [0f32; 2052];
        let mut routed = [0f32; 2064];
        self.g.floats(self.ple_input, &row);
        self.embedding(id, &mut input[..2048]);
        input[2048] = self.at as f32;
        input[2049] = self.mpos as f32;
        for (i, &graph) in self.plan.segments.iter().enumerate() {
            let prev_hot = i > 0 && i - 1 >= self.plan.hot_min;
            if i < self.cpu_layers {
                if self.plan.merged_shared {
                    if prev_hot {
                        self.g.run_until_ex(graph, &self.plan.ready[i], &mut routed);
                    } else {
                        self.g
                            .run_until(graph, &self.plan.ready[i], &input, &mut routed);
                    }
                } else {
                    if prev_hot {
                        self.g.run_ex(graph, &mut routed);
                    } else {
                        self.g.run(graph, &input, &mut routed);
                    }
                    self.g.replay(self.plan.shared[i]);
                }
                if i >= self.plan.hot_min {
                    let miss_mask = self
                        .hot
                        .as_mut()
                        .unwrap()
                        .observe_decode_layer_replay(i, &routed);
                    self.pool.eval_masked(
                        self.weights.experts[i],
                        &routed,
                        miss_mask,
                        self.g.staging_cpu_ex_mut(),
                    );
                    if let Some(ptr) = self.plan.rank_copy {
                        self.g.upload_ranks(ptr, miss_mask);
                    }
                } else {
                    self.pool.eval(self.weights.experts[i], &routed, &mut input);
                }
            } else if prev_hot {
                self.g.run_ex(graph, &mut routed);
            } else {
                self.g.run(graph, &input, &mut routed);
            }
        }
        self.tail_pos3 = [
            self.tail_pos3[1],
            self.tail_pos3[2],
            [self.mpos as i32; 3],
        ];
        self.at += 1;
        self.mpos += 1;
        let next = self.predict_inner(true);
        self.trim_table(1);
        next
    }

    /// Controlled multi-token 40-layer replay for Experiment C (`used > 1`):
    /// executes `ids` through all 40 layers with NO internal `pump_uploads`,
    /// read-only `HotCache` lookup, and zero incidental MTP warming.
    pub(super) fn replay_multi_token(&mut self, ids: &[u32]) -> u32 {
        assert!(!ids.is_empty());
        let mut rows = vec![0.; ids.len() * 2048];
        if self.ple_prefetch {
            self.weights
                .table
                .gather_prefetch(&mut self.history, ids, &mut rows)
                .expect("replay multi lookup");
        } else {
            self.weights
                .table
                .gather(&mut self.history, ids, &mut rows)
                .expect("replay multi lookup");
        }
        self.prompt_replay(ids, &rows);
        self.trim_table(ids.len());
        self.predict_inner(false)
    }

    /// Full per-request clean reset for Stage 2 study mode (KV, sparse pooled/tail,
    /// recurrent, PLE state, history, MTP KV & counters, HotCache owners/freqs/clocks/cap).
    pub(super) fn reset_full_study(&mut self) -> String {
        self.g.sync();
        if let Some(hot) = self.hot.as_mut() {
            let burst = hot.burst_uploads;
            hot.reset_for_sweep(&self.g, burst);
            hot.reset_stats();
        }
        self.at = 0;
        self.mpos = 0;
        self.tail_pos3 = [[0; 3]; 3];
        self.history = History::default();
        self.g.clear(self.kv, self.ctx * 5120);
        if let Some(s) = &self.sparse {
            self.g.clear(s.pooled, 10 * s.groups * 128);
            self.g.clear(s.tail, 10 * 384);
        }
        self.g.clear(self.recurrent, STATE);
        self.g.clear(self.ple_state, 10 * 8192);
        if let Some(m) = self.mtp.as_mut() {
            m.hard_reset(&self.g);
        }
        self.g.sync();
        let mut h = study::Sha256::new();
        h.update(b"warp_study_reset_v1");
        h.update(&(self.at as u64).to_le_bytes());
        h.update(&(self.mpos as u64).to_le_bytes());
        let (hot_res, hot_cap, hot_fixed, owner_dig) = match self.hot.as_ref() {
            Some(hc) => {
                assert_eq!(hc.resident(), 0, "HotCache not empty after reset");
                assert_eq!(hc.cap, hc.fixed_cap(), "HotCache cap not reset to F");
                (hc.resident() as u64, hc.cap as u64, hc.fixed_cap() as u64, hc.owner_digest())
            }
            None => (0, 0, 0, String::new()),
        };
        let mtp_kv = self.mtp.as_ref().map_or(0u64, |m| {
            assert_eq!(m.kv_len(), 0, "MTP KV cursor not zero after reset");
            m.kv_len() as u64
        });
        h.update(&hot_res.to_le_bytes());
        h.update(&hot_cap.to_le_bytes());
        h.update(&hot_fixed.to_le_bytes());
        h.update(&mtp_kv.to_le_bytes());
        h.update(owner_dig.as_bytes());
        h.finish_hex()
    }

    fn reset(&mut self) {
        if let Some(hot) = self.hot.as_mut() {
            hot.parked = None;
            hot.drain(&self.g);
        }
        self.at = 0;
        self.mpos = 0;
        self.tail_pos3 = [[0; 3]; 3];
        if let Some(s) = &self.sparse {
            self.g.clear(s.tail, 10 * 384);
        }
        self.history = History::default();
        self.g.clear(self.recurrent, STATE);
        self.g.clear(self.ple_state, 10 * 8192);
        if let Some(m) = self.mtp.as_mut() {
            m.hard_reset(&self.g);
        }
        self.g.sync();
    }
    fn embedding(&self, id: u32, dst: &mut [f32]) {
        let offset = self.weights.tensors["token_embd.weight"].offset as usize + id as usize * 1152;
        decode_iq4_nl(&self.weights.body.bytes()[offset..offset + 1152], dst);
    }
    // Worker requests arrive one chunk per call. The inner prompt loop
    // cannot tell that more chunks are coming, so service the cache here.
    // Never project the vocabulary or touch the token history between chunks.
    fn finish_worker_chunk(&mut self, last: bool) -> u32 {
        if last {
            let id = self.predict();
            if let Some(hot) = self.hot.as_mut() {
                hot.pump_uploads(&self.g, &self.weights.experts, true);
            }
            id
        } else {
            if let Some(hot) = self.hot.as_mut() {
                hot.between_chunks(&self.g, &self.weights.experts);
            }
            0
        }
    }
    fn step(&mut self, id: u32, ple: &[f32], predict: bool) -> Option<u32> {
        assert!(self.at < self.ctx && id < 248320);
        if let Some(hot) = &mut self.hot {
            hot.set_phase(study::RoutePhase::Decode);
            hot.reserve_kv(&self.g, self.at + 1);
        }
        self.flush_stripe_events();
        if self.profile.is_none() && self.trace.is_none() {
            let mut input = [0f32; 2052];
            let mut routed = [0f32; 2064];
            assert_eq!(ple.len(), 2048);
            self.g.floats(self.ple_input, ple);
            self.embedding(id, &mut input[..2048]);
            input[2048] = self.at as f32;
            input[2049] = self.mpos as f32;
            for (i, &graph) in self.plan.segments.iter().enumerate() {
                let prev_hot = i > 0 && i - 1 >= self.plan.hot_min;
                if i < self.cpu_layers {
                    if self.plan.merged_shared {
                        if prev_hot {
                            self.g.run_until_ex(graph, &self.plan.ready[i], &mut routed);
                        } else {
                            self.g
                                .run_until(graph, &self.plan.ready[i], &input, &mut routed);
                        }
                    } else {
                        if prev_hot {
                            self.g.run_ex(graph, &mut routed);
                        } else {
                            self.g.run(graph, &input, &mut routed);
                        }
                        self.g.replay(self.plan.shared[i]);
                    }
                    if i >= self.plan.hot_min {
                        let miss_mask = self
                            .hot
                            .as_mut()
                            .unwrap()
                            .observe_decode_layer(i, &routed);
                        self.pool.eval_masked(
                            self.weights.experts[i],
                            &routed,
                            miss_mask,
                            self.g.staging_cpu_ex_mut(),
                        );
                        if let Some(ptr) = self.plan.rank_copy {
                            self.g.upload_ranks(ptr, miss_mask);
                        }
                    } else {
                        self.pool.eval(self.weights.experts[i], &routed, &mut input);
                    }
                } else if prev_hot {
                    self.g.run_ex(graph, &mut routed);
                } else {
                    self.g.run(graph, &input, &mut routed);
                }
            }
            self.tail_pos3 = [
                self.tail_pos3[1],
                self.tail_pos3[2],
                [self.mpos as i32; 3],
            ];
            self.at += 1;
            self.mpos += 1;
            if !predict {
                if self.plan.hot_enabled {
                    if let Some(hot) = self.hot.as_mut() {
                        hot.pump_uploads(&self.g, &self.weights.experts, false);
                    }
                }
                return None;
            }
            let next = self.predict();
            if self.plan.hot_enabled {
                if let Some(hot) = self.hot.as_mut() {
                    hot.pump_uploads(&self.g, &self.weights.experts, false);
                }
            }
            return Some(next);
        }
        self.step_instrumented(id, ple, predict)
    }
    fn step_instrumented(&mut self, id: u32, ple: &[f32], predict: bool) -> Option<u32> {
        let mut input = [0f32; 2052];
        let mut routed = [0f32; 2064];
        assert_eq!(ple.len(), 2048);
        let record_decode = predict && self.profile.is_some();
        let t_up = record_decode.then(Instant::now);
        self.g.floats(self.ple_input, ple);
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_up) {
            p.harvest_pp_gpu_layers(&self.g);
            p.dec_ple_upload_ns += t.elapsed().as_nanos() as u64;
        }
        let t_emb = record_decode.then(Instant::now);
        self.embedding(id, &mut input[..2048]);
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_emb) {
            p.dec_embed_ns += t.elapsed().as_nanos() as u64;
        }
        input[2048] = self.at as f32;
        input[2049] = self.mpos as f32;
        if predict {
            if let Some(tr) = self.trace.as_mut() {
                tr.begin_decode_step();
            }
        }
        let mut prev_eval_ms = 0f64;
        for (i, &graph) in self.plan.segments.iter().enumerate() {
            let prev_hot = i > 0 && i - 1 >= self.plan.hot_min;
            if record_decode {
                let p = self.profile.as_mut().unwrap();
                let t0 = Instant::now();
                let gpu_ms = if self.plan.merged_shared && i < self.cpu_layers {
                    if prev_hot {
                        self.g.run_until_ex_timed(
                            graph,
                            &self.plan.ready[i],
                            &mut routed,
                            &p.seg_start,
                            &p.seg_end,
                        );
                    } else {
                        self.g.run_until_timed(
                            graph,
                            &self.plan.ready[i],
                            &input,
                            &mut routed,
                            &p.seg_start,
                            &p.seg_end,
                        );
                    }
                    self.g.elapsed_ms(&p.seg_start, &self.plan.ready[i]) as f64
                } else {
                    if prev_hot {
                        self.g
                            .run_ex_timed(graph, &mut routed, &p.seg_start, &p.seg_end);
                    } else {
                        self.g
                            .run_timed(graph, &input, &mut routed, &p.seg_start, &p.seg_end);
                    }
                    self.g.elapsed_ms(&p.seg_start, &p.seg_end) as f64
                };
                let cpu_ns = t0.elapsed().as_nanos() as u64;
                if i > 0 {
                    let (sh_ms, gap_ms) = if self.plan.merged_shared {
                        (
                            self.g
                                .elapsed_ms(&self.plan.ready[i - 1], &p.seg_end_prev)
                                as f64,
                            self.g.elapsed_ms(&p.seg_end_prev, &p.seg_start) as f64,
                        )
                    } else {
                        (
                            self.g.elapsed_ms(&p.shared_start, &p.shared_end) as f64,
                            self.g.elapsed_ms(&p.shared_end, &p.seg_start) as f64,
                        )
                    };
                    p.dec_shared_gpu_ms += sh_ms;
                    p.dec_gpu_gap_ms += gap_ms;
                    if sh_ms > prev_eval_ms {
                        p.dec_shared_overrun += 1;
                    }
                }
                if self.plan.merged_shared && i < self.cpu_layers {
                    std::mem::swap(&mut p.seg_end, &mut p.seg_end_prev);
                }
                if i == self.cpu_layers {
                    p.dec_gpu_layers_cpu_ns += cpu_ns;
                    p.dec_gpu_layers_gpu_ms += gpu_ms;
                } else if i == 0 {
                    p.dec_seg0_cpu_ns += cpu_ns;
                    p.dec_seg0_gpu_ms += gpu_ms;
                } else if i == 1 {
                    p.dec_seg1_cpu_ns += cpu_ns;
                    p.dec_seg1_gpu_ms += gpu_ms;
                } else if i % 4 == 3 {
                    p.dec_attn_cpu_ns += cpu_ns;
                    p.dec_attn_gpu_ms += gpu_ms;
                    p.dec_attn_cnt += 1;
                } else {
                    p.dec_delta_cpu_ns += cpu_ns;
                    p.dec_delta_gpu_ms += gpu_ms;
                    p.dec_delta_cnt += 1;
                }
            } else if self.plan.merged_shared && i < self.cpu_layers {
                if prev_hot {
                    self.g.run_until_ex(graph, &self.plan.ready[i], &mut routed);
                } else {
                    self.g
                        .run_until(graph, &self.plan.ready[i], &input, &mut routed);
                }
            } else if prev_hot {
                self.g.run_ex(graph, &mut routed);
            } else {
                self.g.run(graph, &input, &mut routed);
            }
            if i < self.cpu_layers {
                if predict {
                    if let Some(tr) = self.trace.as_mut() {
                        tr.push_decode_layer(&routed);
                    }
                }
                if record_decode {
                    let p = self.profile.as_mut().unwrap();
                    if !self.plan.merged_shared {
                        let t_rep = Instant::now();
                        self.g.record(&p.shared_start);
                        self.g.replay(self.plan.shared[i]);
                        self.g.record(&p.shared_end);
                        p.dec_replay_shared_cpu_ns += t_rep.elapsed().as_nanos() as u64;
                    }
                    let sample = if i >= self.plan.hot_min {
                        let miss_mask = self
                            .hot
                            .as_mut()
                            .unwrap()
                            .observe_decode_layer(i, &routed);
                        let sample = self.pool.eval_masked_profiled(
                            self.weights.experts[i],
                            &routed,
                            miss_mask,
                            self.g.staging_cpu_ex_mut(),
                        );
                        if let Some(ptr) = self.plan.rank_copy {
                            self.g.upload_ranks(ptr, miss_mask);
                        }
                        sample
                    } else {
                        self.pool
                            .eval_profiled(self.weights.experts[i], &routed, &mut input)
                    };
                    prev_eval_ms = sample.total_ns as f64 / 1e6;
                    p.add_eval(i, sample);
                } else {
                    if !self.plan.merged_shared {
                        self.g.replay(self.plan.shared[i]);
                    }
                    if i >= self.plan.hot_min {
                        let miss_mask = self
                            .hot
                            .as_mut()
                            .unwrap()
                            .observe_decode_layer(i, &routed);
                        self.pool.eval_masked(
                            self.weights.experts[i],
                            &routed,
                            miss_mask,
                            self.g.staging_cpu_ex_mut(),
                        );
                        if let Some(ptr) = self.plan.rank_copy {
                            self.g.upload_ranks(ptr, miss_mask);
                        }
                    } else {
                        self.pool.eval(self.weights.experts[i], &routed, &mut input);
                    }
                }
            }
        }
        if predict {
            if let Some(tr) = self.trace.as_mut() {
                tr.finish_decode_step();
            }
        }
        self.tail_pos3 = [
            self.tail_pos3[1],
            self.tail_pos3[2],
            [self.mpos as i32; 3],
        ];
        self.at += 1;
        self.mpos += 1;
        if !predict {
            if self.plan.hot_enabled {
                if let Some(hot) = self.hot.as_mut() {
                    hot.pump_uploads(&self.g, &self.weights.experts, false);
                }
            }
            return None;
        }
        let next = self.predict_inner(true);
        if self.plan.hot_enabled {
            let t_pump = record_decode.then(Instant::now);
            if let Some(hot) = self.hot.as_mut() {
                hot.pump_uploads(&self.g, &self.weights.experts, false);
            }
            if let (Some(p), Some(t)) = (self.profile.as_mut(), t_pump) {
                p.dec_hot_pump_ns += t.elapsed().as_nanos() as u64;
            }
        }
        Some(next)
    }
    fn ingest_prompt_rewind(&mut self, ids: &[u32], trace: &prefill::RewindTrace) -> usize {
        assert_eq!(ids.len(), trace.n);
        let mut rows = vec![0.; ids.len() * 2048];
        if self.ple_prefetch {
            self.weights
                .table
                .gather_prefetch(&mut self.history, ids, &mut rows)
                .expect("prompt lookup");
        } else {
            self.weights
                .table
                .gather(&mut self.history, ids, &mut rows)
                .expect("prompt lookup");
        }
        let bytes = self.prompt_rewind(ids, &rows, trace);
        self.trim_table(ids.len());
        bytes
    }
    fn ingest_prompt(&mut self, ids: &[u32], batch: usize) -> usize {
        assert!(!ids.is_empty());
        let mut bytes = 0;
        let warm_n = self.mtp.as_ref().map_or(0, |m| m.warm_n);
        let prev_skip = self.skip_mtp_warm;
        for (start, chunk) in (0..ids.len()).step_by(2048).zip(ids.chunks(2048)) {
            let rem_after = ids.len() - (start + chunk.len());
            self.skip_mtp_warm = prev_skip || (warm_n > 0 && rem_after >= warm_n);
            let mut rows = vec![0.; chunk.len() * 2048];
            let t_g = self.profile.as_ref().map(|_| Instant::now());
            if self.ple_prefetch {
                self.weights
                    .table
                    .gather_prefetch(&mut self.history, chunk, &mut rows)
                    .expect("prompt lookup");
            } else {
                self.weights
                    .table
                    .gather(&mut self.history, chunk, &mut rows)
                    .expect("prompt lookup");
            }
            if let (Some(p), Some(t)) = (self.profile.as_mut(), t_g) {
                p.pp_gather_ns += t.elapsed().as_nanos() as u64;
            }
            bytes += self.prompt(chunk, &rows, batch);
            let t_tr = self.profile.as_ref().map(|_| Instant::now());
            self.trim_table(chunk.len());
            if let (Some(p), Some(t)) = (self.profile.as_mut(), t_tr) {
                p.pp_trim_ns += t.elapsed().as_nanos() as u64;
            }
        }
        self.skip_mtp_warm = prev_skip;
        bytes
    }
    fn ingest_prompt_mm(
        &mut self,
        ids: &[u32],
        pos3: &[[i32; 3]],
        embds: &[Option<&[f32]>],
        mpos_after: usize,
        batch: usize,
    ) -> usize {
        assert!(!ids.is_empty());
        let mut bytes = 0;
        for start in (0..ids.len()).step_by(2048) {
            let end = (start + 2048).min(ids.len());
            let chunk = &ids[start..end];
            let mut rows = vec![0.; chunk.len() * 2048];
            let t_g = self.profile.as_ref().map(|_| Instant::now());
            if self.ple_prefetch {
                self.weights
                    .table
                    .gather_prefetch(&mut self.history, chunk, &mut rows)
                    .expect("prompt lookup");
            } else {
                self.weights
                    .table
                    .gather(&mut self.history, chunk, &mut rows)
                    .expect("prompt lookup");
            }
            if let (Some(p), Some(t)) = (self.profile.as_mut(), t_g) {
                p.pp_gather_ns += t.elapsed().as_nanos() as u64;
            }
            let chunk_mpos = if end == ids.len() {
                mpos_after
            } else {
                pos3[end][0] as usize
            };
            bytes += self.prompt_mm(
                chunk,
                &rows,
                &pos3[start..end],
                &embds[start..end],
                chunk_mpos,
                batch,
            );
            let t_tr = self.profile.as_ref().map(|_| Instant::now());
            self.trim_table(chunk.len());
            if let (Some(p), Some(t)) = (self.profile.as_mut(), t_tr) {
                p.pp_trim_ns += t.elapsed().as_nanos() as u64;
            }
        }
        bytes
    }
    fn extend(&mut self, ids: &[u32], batch: usize) -> (u32, usize) {
        let t0 = self.profile.as_ref().map(|_| Instant::now());
        let bytes = self.ingest_prompt(ids, batch);
        let next = self.predict_inner(false);
        if let Some(hot) = self.hot.as_mut() {
            hot.pump_uploads(&self.g, &self.weights.experts, true);
        }
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t0) {
            p.pp_total_ns += t.elapsed().as_nanos() as u64;
        }
        (next, bytes)
    }
    fn trim_table(&mut self, n: usize) {
        // Release random-access SSD pages periodically without unmapping
        // any of the CPU expert weights on the slower drive.
        if self.at / 2048 != (self.at - n) / 2048 {
            let table = &mut self.weights.table.stream;
            *table = io::Cursor::new(table.get_ref().fresh_view().expect("remap lookup"));
        }
    }
    fn advance(&mut self, id: u32) -> u32 {
        let t_all = self.profile.as_ref().map(|_| Instant::now());
        let mut row = [0.; 2048];
        let t_g = self.profile.as_ref().map(|_| Instant::now());
        if self.ple_prefetch {
            self.weights
                .table
                .gather_prefetch(&mut self.history, &[id], &mut row)
                .expect("token lookup");
        } else {
            self.weights
                .table
                .gather(&mut self.history, &[id], &mut row)
                .expect("token lookup");
        }
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_g) {
            p.dec_ple_gather_ns += t.elapsed().as_nanos() as u64;
        }
        let next = self.step(id, &row, true).unwrap();
        let t_tr = self.profile.as_ref().map(|_| Instant::now());
        self.trim_table(1);
        if let (Some(p), Some(t)) = (self.profile.as_mut(), t_tr) {
            p.dec_trim_ns += t.elapsed().as_nanos() as u64;
            p.dec_advance_ns += t_all.unwrap().elapsed().as_nanos() as u64;
            p.dec_steps += 1;
        }
        next
    }
    fn predict(&mut self) -> u32 {
        self.predict_inner(false)
    }
    fn predict_inner(&mut self, decode: bool) -> u32 {
        let mut routed = [0.; 2064];
        if let Some(p) = self.profile.as_mut() {
            let t0 = Instant::now();
            self.g
                .run_timed(self.plan.head, &[0.; 2052], &mut routed, &p.head_start, &p.head_end);
            let cpu_ns = t0.elapsed().as_nanos() as u64;
            p.harvest_pp_gpu_layers(&self.g);
            let gpu_ms = self.g.elapsed_ms(&p.head_start, &p.head_end) as f64;
            if decode {
                p.dec_head_calls += 1;
                p.dec_head_cpu_ns += cpu_ns;
                p.dec_head_gpu_ms += gpu_ms;
            } else {
                p.pp_head_calls += 1;
                p.pp_head_cpu_ns += cpu_ns;
                p.pp_head_gpu_ms += gpu_ms;
            }
        } else {
            self.g.run(self.plan.head, &[0.; 2052], &mut routed);
        }
        assert!(
            routed[1].is_finite() && routed[0] >= 0. && routed[0] < 248320.,
            "bad logits"
        );
        routed[0] as u32
    }
}
impl crate::worker::Backend for Runner {
    type Snapshot = probe::Checkpoint;
    fn snapshot(&self) -> Self::Snapshot {
        probe::Checkpoint::save(self)
    }
    fn restore(&mut self, state: &Self::Snapshot) {
        state.restore(self)
    }
    fn keep_exchange(&mut self, rows: usize, words: usize) -> bool {
        let cut = words / probe::WORDS_PER_ROW;
        let valid = rows <= cut || self.hot.as_ref().is_some_and(|h| h.parked == Some((cut, rows)));
        if rows > 0 && valid && crate::gguf::Map::available_ram_bytes() >= 1280 << 20 {
            return true;
        }
        if let Some(hot) = self.hot.as_mut() {
            hot.parked = None;
        }
        false
    }
    fn exchange_kv(
        &mut self,
        host: &mut Vec<f32>,
        old: usize,
        next: usize,
        ready: bool,
        check: &dyn Fn() -> std::io::Result<()>,
    ) -> std::io::Result<(bool, bool)> {
        probe::exchange(self, host, old, next, ready, check)
    }
    fn reserve_restore(&mut self, at: usize) {
        if let Some(hot) = &mut self.hot {
            hot.reserve_kv(&self.g, at);
        }
    }

    fn read_state(
        &self,
        s: &mut crate::worker::cache::Stream,
        at: usize,
    ) -> std::io::Result<Self::Snapshot> {
        probe::Checkpoint::read(self, s, at)
    }
    fn write_state(
        &self,
        s: &mut crate::worker::cache::Stream,
        state: &Self::Snapshot,
    ) -> std::io::Result<()> {
        state.write(s)
    }
    fn transfer(
        &self,
        s: &mut crate::worker::cache::Stream,
        from: usize,
        to: usize,
        load: bool,
    ) -> std::io::Result<()> {
        probe::transfer(self, s, from, to, load)
    }
    fn load_kv(&self, s: &mut crate::worker::cache::Stream, pos: usize) -> std::io::Result<()> {
        probe::load_kv(self, s, pos)
    }

    fn ctx(&self) -> usize {
        self.ctx
    }
    fn batch(&self) -> usize {
        self.worker_batch(self.workspace.capacity)
    }
    fn vocab(&self) -> &crate::token::Tokenizer {
        &self.weights.vocab.0
    }
    fn reset_state(&mut self) {
        self.reset()
    }
    fn mpos(&self) -> usize {
        self.mpos
    }
    fn ingest(&mut self, ids: &[u32], pos: usize, last: bool) -> u32 {
        assert_eq!(pos, self.at);
        self.ingest_prompt(ids, self.workspace.capacity);
        self.finish_worker_chunk(last)
    }
    fn ingest_mm(
        &mut self,
        ids: &[u32],
        pos3: &[[i32; 3]],
        embds: &[Option<&[f32]>],
        mpos_after: usize,
        pos: usize,
        last: bool,
    ) -> u32 {
        assert_eq!(pos, self.at);
        self.ingest_prompt_mm(ids, pos3, embds, mpos_after, self.workspace.capacity);
        self.finish_worker_chunk(last)
    }
    fn next_token(&mut self, id: u32, pos: usize) -> u32 {
        assert_eq!(pos, self.at);
        self.advance(id)
    }
    fn prepare_copy(&mut self, prompt: &str, limit: usize) {
        self.copier = copy::worker(self, prompt, limit);
        if let Some(m) = self.mtp.as_mut() {
            m.reset();
        }
    }
    fn copy_block(&mut self, ids: &[u32], pos: usize, left: usize) -> Option<Vec<u32>> {
        assert_eq!(self.at, pos);
        if self.mpos != self.at || left < 2 {
            return None;
        }
        if let Some(mut copier) = self.copier.take() {
            let block = copier.worker_block(self, ids, left);
            self.copier = Some(copier);
            if block.is_some() {
                return block;
            }
        }
        if self.mtp.is_some() && self.mtp_k > 0 {
            let current = *ids.last()?;
            return Some(self.mtp_next(current, left));
        }
        None
    }
    fn can_seal(&self, pos: usize) -> bool {
        self.at == pos
    }
    fn end_reply(&mut self) {
        if let Some(c) = self.copier.take() {
            c.report();
        }
        if let Some(m) = self.mtp.as_ref() {
            if m.attempts > 0 {
                m.report();
            }
        }
        if let Some(p) = self.profile.as_mut() {
            p.report();
            if let Some(hot) = self.hot.as_mut() {
                let tot = (hot.hits + hot.misses).max(1);
                eprintln!(
                    "  hot_cache: resident={}/{} | hits={}/{} ({:.1}%) | zero_miss_layers={} | uploads={} | evictions={}",
                    hot.resident(),
                    hot.cap,
                    hot.hits,
                    hot.hits + hot.misses,
                    100. * hot.hits as f64 / tot as f64,
                    hot.zero_miss_layers,
                    hot.uploads,
                    hot.evictions
                );
                hot.reset_stats();
            }
            p.reset();
        }
        if let Some(tr) = self.trace.as_mut() {
            tr.flush();
        }
    }
}

pub fn run(
    body: &Path,
    table: &Path,
    ctx: usize,
    probes: &[usize],
    worker: bool,
    prompts: &[String],
    batches: &[usize],
    compare: bool,
    profile: bool,
    n: usize,
    threads: usize,
    layers: Option<usize>,
    repeat: usize,
    warm: bool,
) {
    assert!((1..=8).contains(&threads), "choose 1 to 8 CPU threads");
    let sweep = std::env::var("WARP_Q4_SWEEP").ok();
    assert!(
        (1..=131072).contains(&ctx) && (1..=ctx).contains(&n),
        "choose --ctx 1..131072 and output within context"
    );
    assert!(
        probes.is_empty()
            || ((prompts.is_empty() || sweep.is_some())
                && probes.windows(2).all(|p| p[0] < p[1])
                && probes[0] >= 256
                && probes.last().unwrap() <= &(ctx - n)),
        "probes must be increasing and fit with reply in --ctx"
    );
    assert!(
        !prompts.is_empty() || repeat == 1,
        "--repeat requires a prompt"
    );
    // The HTTP/Pi worker can overlap two 256-row stages. Explicit sizes
    // remain upper bounds and the offline CLI keeps its old default.
    let fast_worker =
        worker && !profile && std::env::var("WARP_Q4_FAST_PP").as_deref() != Ok("0");
    let default_batch = [if fast_worker { prefill::MAX_BATCH } else { 128 }];
    let batches = if batches.is_empty() {
        &default_batch[..]
    } else {
        batches
    };
    assert!(
        batches.iter().all(|b| (1..=prefill::MAX_BATCH).contains(b)),
        "choose --batch 1 through 512"
    );
    assert!(
        batches.len() == 1 || !prompts.is_empty(),
        "batch sweeps require a prompt"
    );
    assert!(
        !compare || !prompts.is_empty(),
        "--compare-decode requires a prompt"
    );
    assert!(
        !worker || (probes.is_empty() && prompts.is_empty()),
        "--worker cannot be combined with prompts or probes"
    );
    let start = Instant::now();
    let study_ctx = study::StudyContext::from_env().unwrap_or_else(|e| {
        eprintln!("STUDY_ABORT: {e}");
        std::process::exit(2);
    });
    let in_study = study_ctx.is_some();
    if in_study {
        assert!(
            !worker && !compare && !profile && probes.is_empty() && sweep.is_none(),
            "WARP_STUDY_PLAN requires offline CLI mode (no worker/compare/profile/probe/sweep)"
        );
    }
    let model = Weights::open(body, table).expect("Qwen4 weights");
    let sequences: Vec<_> = if in_study {
        Vec::new()
    } else {
        prompts
            .iter()
            .map(|prompt| {
                let ids = model.vocab.single_turn(prompt, Effort::Off);
                assert!(
                    n <= ctx && ids.len() <= ctx + 1 - n,
                    "prompt + generation exceeds --ctx"
                );
                eprintln!("Qwen4 greedy · {} prompt tokens", ids.len());
                ids
            })
            .collect()
    };
    let checking = std::env::var_os("WARP_Q4_VERIFY").is_some();
    let verify = checking && (batches.len() > 1 || compare);
    let probe_mv = std::env::var_os("WARP_Q4_PROBE_MV").is_some();
    if probe_mv {
        assert!(checking && !worker && !compare && !probes.is_empty(),
                "WARP_Q4_PROBE_MV requires --probe and WARP_Q4_VERIFY");
    }
    if sweep.is_some() {
        assert!(checking && !worker && !compare && !sequences.is_empty());
    }
    let mut runner = build(
        model,
        ctx,
        threads,
        layers,
        warm,
        *batches.iter().max().unwrap(),
        compare,
        profile,
        sweep.is_some() || probe_mv,
        worker,
        study_ctx,
    );
    if in_study {
        run_study(&mut runner, start, batches[0], ctx, threads);
        return;
    }
    if fast_worker {
        let enabled = |key: &str| std::env::var(key).as_deref() != Ok("0");
        runner.pipeline = runner.workspace.capacity >= 256 && enabled("WARP_Q4_PIPE_PP");
        runner.stream_pp = runner.pipeline && enabled("WARP_Q4_STREAM_PP");
        runner.fast_pp_gpu = enabled("WARP_Q4_FAST_PP_GPU");
        runner.ramp = runner.pipeline && !runner.stream_pp && enabled("WARP_Q4_RAMP");
        if runner.pipeline && runner.workspace.capacity == prefill::MAX_BATCH {
            runner.pool.set_group_width(enabled("WARP_Q4_WIDE"));
        }
        runner.tight_tiles = enabled("WARP_Q4_TIGHT_TILES");
        if let Some(s) = &mut runner.sparse {
            s.grouped_prefill = enabled("WARP_Q4_GROUP_ATTN");
        }
        if let Some(h) = &mut runner.hot {
            // An explicit MiB cap is an upper bound, even when KV is empty.
            let auto = std::env::var("WARP_Q4_HOT_MIB")
                .map_or(true, |s| s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("leftover"));
            h.elastic = auto && enabled("WARP_Q4_ELASTIC");
            h.adaptive = enabled("WARP_Q4_ADAPTIVE");
        }
        eprintln!(
            "Worker prefill: batch {}, pipeline={}, stream_pp={}, grouped attention={}, elastic={}, adaptive={}, spec_mtp={}",
            runner.workspace.capacity,
            runner.pipeline,
            runner.stream_pp,
            runner.sparse.as_ref().is_some_and(|s| s.grouped_prefill),
            runner.hot.as_ref().is_some_and(|h| h.elastic),
            runner.hot.as_ref().is_some_and(|h| h.adaptive),
            runner.mtp.is_some() && runner.mtp_k > 0,
        );
    }
    if batches.len() > 1 {
        assert!(
            batches.iter().all(|&b| b <= runner.workspace.capacity),
            "insufficient VRAM for requested sweep"
        );
    }
    eprintln!("Loaded in {:.2}s", start.elapsed().as_secs_f64());
    if let Some(spec) = sweep {
        sweep::run(&mut runner, &sequences, &spec);
        if probes.is_empty() {
            return;
        }
        eprintln!("end sweep");
    }
    if worker {
        let disk = crate::worker::cache::Store::open(body, table, runner.sparse.is_some());
        return crate::worker::serve_cached(runner, disk);
    }
    if !probes.is_empty() {
        probe::run(&mut runner, probes, batches[0], n);
        return;
    }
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
            if n > ctx || ids.len() > ctx + 1 - n {
                eprintln!(
                    "{} prompt tokens plus reply exceed the {ctx}-position window",
                    ids.len()
                );
                continue;
            }
            generate(&mut runner, &ids, n, false, batches[0], None, None);
        }
    } else {
        for round in 0..repeat {
            for ids in &sequences {
                let mut check = Vec::new();
                let mut expected = None;
                let mut final_state = Vec::new();
                for &batch in batches {
                    let copy_rows = copy::options(batch, &runner).or_else(|| {
                        (std::env::var("WARP_Q4_SPEC").as_deref() == Ok("1") && !compare)
                            .then(|| 24.min(batch))
                    });
                    let paired = copy_rows.is_some() && checking;
                    assert!(
                        copy_rows.is_none() || (!compare && batches.len() == 1),
                        "run prompt-copy separately from batch/fusion sweeps"
                    );
                    let mut history = None;
                    for pass in 0..if compare || paired { 2 } else { 1 } {
                        let draft = copy_rows.filter(|_| !paired || (round + pass) % 2 == 1);
                        if copy_rows.is_some() {
                            eprintln!(
                                "schedule={} round={round}",
                                if draft.is_some() { "copy" } else { "ordinary" }
                            );
                        }
                        let compare_dma =
                            compare && std::env::var_os("WARP_Q4_COMPARE_RANK_COPY").is_some();
                        let compare_groups =
                            compare && std::env::var_os("WARP_Q4_COMPARE_GROUPED").is_some();
                        let candidate = if compare_groups {
                            runner.plan.grouped
                        } else if compare_dma {
                            runner.plan.rank_copy.is_some()
                        } else {
                            runner.plan.fused
                        };
                        if compare && candidate != ((round + pass) % 2 == 1) {
                            std::mem::swap(&mut runner.plan, runner.alternate.as_mut().unwrap());
                        }
                        if compare_groups {
                            eprintln!("grouped={} round={round}", runner.plan.grouped);
                        }
                        if compare_dma {
                            eprintln!(
                                "range upload={} round={round}",
                                runner.plan.rank_copy.is_some()
                            );
                        }
                        eprintln!("decode fusion={}", runner.plan.fused);
                        let tokens = generate(
                            &mut runner,
                            ids,
                            n,
                            true,
                            batch,
                            (verify || paired).then_some(&mut check),
                            draft,
                        );
                        if (verify && compare) || paired {
                            runner.verify_prompt(&mut final_state);
                            let state = (runner.at, runner.history.0);
                            assert_eq!(
                                *history.get_or_insert(state),
                                state,
                                "lookup history changed"
                            );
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
    copy_rows: Option<usize>,
) -> Vec<u32> {
    runner.reset();
    if std::env::var_os("WARP_Q4_COLD_RESET").is_some() {
        if let Some(hot) = runner.hot.as_mut() {
            let burst = hot.burst_uploads;
            hot.reset_for_sweep(&runner.g, burst);
        }
    }
    if let Some(p) = runner.profile.as_mut() {
        p.reset();
    }
    if let Some(hot) = runner.hot.as_mut() {
        hot.reset_stats();
    }
    let begin = Instant::now();
    let (mut id, bytes) = match runner.worker_sweep {
        Some(pump) => sweep::worker_prompt(runner, ids, batch, pump),
        None => runner.extend(ids, batch),
    };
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
    let unified = runner.mtp.is_some() && runner.mtp_k > 0;
    let mut copier = copy_rows.map(|rows| {
        if unified {
            copy::Copier::with_min(ids, rows, 8)
        } else {
            copy::Copier::new(ids, rows)
        }
    });
    let mut verified = Vec::new().into_iter();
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
        id = if verified.len() > 0 {
            verified.next().unwrap()
        } else if let Some(pred) = copier
            .as_mut()
            .and_then(|c| c.try_next(runner, &tokens, n - tokens.len()))
        {
            verified = pred.into_iter();
            verified.next().unwrap()
        } else if runner.mtp.is_some() && runner.mtp_k > 0 {
            verified = runner.mtp_next(id, n - tokens.len()).into_iter();
            verified.next().unwrap()
        } else {
            runner.advance(id)
        };
    }
    let tg = gen.elapsed().as_secs_f64();
    if let Some(c) = copier {
        c.report();
    }
    if let Some(m) = runner.mtp.as_ref() {
        if runner.mtp_k > 0 {
            m.report();
        }
    }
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
    if std::env::var_os("WARP_Q4_HOT_STATS").is_some() {
        if let Some(hot) = runner.hot.as_ref() {
            let tot = (hot.hits + hot.misses).max(1);
            eprintln!(
                "hot_stats resident={}/{} fixed_cap={} hits={}/{} ({:.2}%) fixed_hits={} borrowed_hits={} pp_hits={}/{} uploads={} evictions={} retire_calls={} retire_slots={} retire_ms={:.3}",
                hot.resident(),
                hot.cap,
                hot.fixed_cap(),
                hot.hits,
                hot.hits + hot.misses,
                100. * hot.hits as f64 / tot as f64,
                hot.fixed_hits,
                hot.borrowed_hits,
                hot.prefill_hits,
                hot.prefill_routes,
                hot.uploads,
                hot.evictions,
                hot.retire_calls,
                hot.retire_slots,
                hot.retire_us as f64 / 1e3
            );
        }
    }
    if let Some(p) = runner.profile.as_mut() {
        p.report();
        if let Some(hot) = runner.hot.as_ref() {
            let tot = (hot.hits + hot.misses).max(1);
            eprintln!(
                "  hot_cache: resident={}/{} | hits={}/{} ({:.1}%) | zero_miss_layers={} | uploads={} | evictions={}",
                hot.resident(),
                hot.cap,
                hot.hits,
                hot.hits + hot.misses,
                100. * hot.hits as f64 / tot as f64,
                hot.zero_miss_layers,
                hot.uploads,
                hot.evictions
            );
        }
    }
    if let Some(tr) = runner.trace.as_mut() {
        tr.flush();
    }
    tokens
}

fn run_study(
    runner: &mut Runner,
    load_start: Instant,
    batch: usize,
    ctx_requested: usize,
    threads: usize,
) {
    use study::JsonField;
    let load_ns = load_start.elapsed().as_nanos() as u64;
    let freq = study::qpc_freq();
    let start_utc = study::utc_now_iso();
    let pid = study::current_pid();

    let plan = runner.study.as_ref().unwrap().plan.clone();
    let recovery_mode = runner.study.as_ref().unwrap().recovery;
    let empty_ev_ns = runner.study.as_ref().unwrap().empty_event_cal_ns;

    let fixed_actual = runner.hot.as_ref().map_or(0, HotCache::fixed_cap);
    let elastic_actual = runner.hot.as_ref().is_some_and(|h| h.elastic);
    let adaptive_actual = runner.hot.as_ref().is_some_and(|h| h.adaptive);
    let spec_env = std::env::var("WARP_Q4_SPEC").as_deref() == Ok("1");
    let mtp_loaded = runner.mtp.is_some();
    let mtp_k_actual = if mtp_loaded { runner.mtp_k } else { 0 };
    let warm_actual = runner.mtp.as_ref().map_or(0, |m| m.warm_n);
    let no_vgraph = std::env::var_os("WARP_Q4_NO_VGRAPH").is_some()
        || matches!(recovery_mode, study::RecoveryMode::Trace | study::RecoveryMode::Replay);
    let vgraph_enabled = spec_env && !no_vgraph;
    let copy_enabled = spec_env;
    let gpu_layers_actual = 40usize.saturating_sub(runner.cpu_layers);
    let reserve_mib_actual = std::env::var("WARP_Q4_HOT_RESERVE_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(if mtp_loaded { 256 } else { 112 });
    let hot_ceiling_actual = std::env::var("WARP_Q4_HOT_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);

    // Fail-closed configuration verification against signed plan.
    let mut mismatch: Option<(&str, String)> = None;
    if runner.ctx != plan.ctx_requested {
        mismatch = Some((
            "ctx_mismatch",
            format!("ctx_actual={} != ctx_requested={}", runner.ctx, plan.ctx_requested),
        ));
    } else if runner.cpu_layers != 40 {
        mismatch = Some((
            "cpu_layers_mismatch",
            format!("cpu_layers={} != 40", runner.cpu_layers),
        ));
    } else if plan.fixed_target > 0 && fixed_actual != plan.fixed_target {
        mismatch = Some((
            "fixed_f_mismatch",
            format!("fixed_actual={fixed_actual} != fixed_target={}", plan.fixed_target),
        ));
    } else if elastic_actual != plan.elastic_expected {
        mismatch = Some((
            "elastic_mismatch",
            format!("elastic_actual={elastic_actual} != elastic_expected={}", plan.elastic_expected),
        ));
    } else if spec_env != plan.spec_expected {
        mismatch = Some((
            "spec_mismatch",
            format!("spec_actual={spec_env} != spec_expected={}", plan.spec_expected),
        ));
    } else if mtp_k_actual != plan.mtp_expected {
        mismatch = Some((
            "mtp_mismatch",
            format!("mtp_k_actual={mtp_k_actual} != mtp_expected={}", plan.mtp_expected),
        ));
    } else if warm_actual != plan.warm_expected {
        mismatch = Some((
            "warm_mismatch",
            format!("warm_actual={warm_actual} != warm_expected={}", plan.warm_expected),
        ));
    } else if vgraph_enabled != plan.vgraph_expected {
        mismatch = Some((
            "vgraph_mismatch",
            format!("vgraph_enabled={vgraph_enabled} != vgraph_expected={}", plan.vgraph_expected),
        ));
    } else if plan.reserve_mib > 0 && reserve_mib_actual != plan.reserve_mib {
        mismatch = Some((
            "reserve_mib_mismatch",
            format!("reserve_mib_actual={reserve_mib_actual} != reserve_mib={}", plan.reserve_mib),
        ));
    } else if plan.hot_ceiling_mib > 0 && hot_ceiling_actual != plan.hot_ceiling_mib {
        mismatch = Some((
            "hot_ceiling_mismatch",
            format!("hot_ceiling_actual={hot_ceiling_actual} != hot_ceiling_mib={}", plan.hot_ceiling_mib),
        ));
    }

    let resolved_cfg = format!(
        "{{\"study_build\":true,\"schema_version\":{},\"plan_sha256\":{},\"recovery_mode\":{},\"ctx_actual\":{},\"cpu_layers\":{},\"gpu_layers\":{},\"batch\":{},\"fixed_actual\":{},\"elastic\":{},\"adaptive\":{},\"spec\":{},\"mtp_loaded\":{},\"mtp_k\":{},\"warm_n\":{},\"vgraph_enabled\":{},\"copy_enabled\":{},\"stdout_during_tg\":false,\"empty_event_cal_ns\":{},\"audit_state_digest\":{}}}",
        study::json_escape(&plan.schema_version),
        study::json_escape(&plan.plan_sha256),
        study::json_escape(recovery_mode.as_str()),
        runner.ctx,
        runner.cpu_layers,
        gpu_layers_actual,
        batch.min(runner.workspace.capacity),
        fixed_actual,
        elastic_actual,
        adaptive_actual,
        spec_env,
        mtp_loaded,
        mtp_k_actual,
        warm_actual,
        vgraph_enabled,
        copy_enabled,
        empty_ev_ns.map_or_else(|| "null".to_string(), |v| v.to_string()),
        plan.audit_state_digest,
    );

    if let Some(st) = runner.study.as_mut() {
        let mut ack_reasons: Vec<(&str, &str)> = vec![
            ("host_boot_id", "populated_by_parent_harness"),
            ("argv_json", "populated_by_parent_harness"),
            ("env_json", "populated_by_parent_harness"),
            ("gpu_uuid", "populated_by_parent_harness"),
            ("paths_json", "populated_by_parent_harness"),
            ("parent_pid", "populated_by_parent_harness"),
            ("n_ubatch", "not_applicable_to_warp"),
            ("health_ready_ns", "offline_cli_no_http_server"),
            ("process_wall_ns", "populated_by_parent_harness"),
            ("process_exit_qpc", "populated_by_parent_harness"),
            ("flash_requested", "not_applicable_to_warp"),
            ("flash_effective", "not_applicable_to_warp"),
            ("idle_ok", "populated_by_parent_harness"),
            ("exit_code", "process_running"),
            ("stderr_sha256", "populated_by_parent_harness"),
            ("stdout_sha256", "populated_by_parent_harness"),
        ];
        if mismatch.is_none() {
            ack_reasons.push(("failure_code", "startup_ok_no_failure"));
        }
        st.emit(
            "process",
            "startup_ack",
            &ack_reasons,
            &[
                ("experiment", JsonField::Str(plan.experiment.clone())),
                ("block_id", JsonField::Str(plan.block_id.clone())),
                ("arm", JsonField::Str(plan.arm.clone())),
                ("cohort", JsonField::Str(plan.cohort.clone())),
                ("host_boot_id", JsonField::Null),
                ("argv_json", JsonField::Null),
                ("env_json", JsonField::Null),
                ("resolved_config_json", JsonField::Str(resolved_cfg)),
                ("gpu_uuid", JsonField::Null),
                ("backend_version", JsonField::Str("warp-qwen4-jsa-s2-v1".to_string())),
                ("start_utc", JsonField::Str(start_utc)),
                ("paths_json", JsonField::Null),
                ("init_warnings_json", JsonField::Str("[]".to_string())),
                ("pid", JsonField::U64(pid)),
                ("parent_pid", JsonField::Null),
                ("period", JsonField::U64(plan.period)),
                ("ctx_requested", JsonField::U64(ctx_requested as u64)),
                ("ctx_actual", JsonField::U64(runner.ctx as u64)),
                ("slots", JsonField::U64(1)),
                ("n_batch", JsonField::U64(batch.min(runner.workspace.capacity) as u64)),
                ("n_ubatch", JsonField::Null),
                ("cpu_threads", JsonField::U64(threads as u64)),
                ("reserve_mib", JsonField::U64(reserve_mib_actual as u64)),
                ("hot_ceiling_mib", JsonField::U64(hot_ceiling_actual as u64)),
                ("fixed_target", JsonField::U64(plan.fixed_target as u64)),
                ("fixed_actual", JsonField::U64(fixed_actual as u64)),
                ("gpu_layers", JsonField::U64(gpu_layers_actual as u64)),
                ("expert_cpu_layers", JsonField::U64(runner.cpu_layers as u64)),
                ("load_ns", JsonField::U64(load_ns)),
                ("health_ready_ns", JsonField::Null),
                ("process_wall_ns", JsonField::Null),
                ("process_exit_qpc", JsonField::Null),
                ("flash_requested", JsonField::Null),
                ("flash_effective", JsonField::Null),
                ("elastic_enabled", JsonField::Bool(elastic_actual)),
                ("adaptive_enabled", JsonField::Bool(adaptive_actual)),
                ("spec_enabled", JsonField::Bool(spec_env)),
                ("mtp_loaded", JsonField::Bool(mtp_loaded)),
                ("copy_enabled", JsonField::Bool(copy_enabled)),
                ("vgraph_enabled", JsonField::Bool(vgraph_enabled)),
                ("idle_ok", JsonField::Null),
                (
                    "status",
                    JsonField::Str(if mismatch.is_some() { "aborted_config" } else { "ready" }.to_string()),
                ),
                (
                    "failure_code",
                    mismatch.as_ref().map_or(JsonField::Null, |(c, _)| JsonField::Str((*c).to_string())),
                ),
                ("exit_code", JsonField::Null),
                ("stderr_sha256", JsonField::Null),
                ("stdout_sha256", JsonField::Null),
            ],
        );
        let _ = st.flush();
    }

    eprintln!(
        "STUDY_ACK plan_sha256={} fixed_actual={} elastic={} spec={} mtp_k={} warm={} vgraph={} recovery={} load_ms={:.2}",
        plan.plan_sha256,
        fixed_actual,
        elastic_actual,
        spec_env,
        mtp_k_actual,
        warm_actual,
        vgraph_enabled,
        recovery_mode.as_str(),
        load_ns as f64 / 1e6
    );

    if let Some((code, msg)) = mismatch {
        if let Some(st) = runner.study.as_mut() {
            st.emit_exception(code, &msg, "abort_process");
        }
        eprintln!("STUDY_ABORT: {code}: {msg}");
        std::process::exit(3);
    }

    let copy_rows = if spec_env {
        Some(24.min(batch))
    } else {
        None
    };

    for req in &plan.requests {
        if let Some(st) = runner.study.as_mut() {
            st.begin_request(&req.request_id);
        }
        let start_qpc = study::qpc_now();
        let body_bytes = std::fs::read(&req.body_path).unwrap_or_else(|e| {
            let msg = format!("failed reading input '{}': {e}", req.body_path.display());
            if let Some(st) = runner.study.as_mut() {
                st.emit_exception("input_read_error", &msg, "abort_process");
            }
            eprintln!("STUDY_ABORT: {msg}");
            std::process::exit(4);
        });
        let actual_body_sha = study::sha256_bytes(&body_bytes);
        if actual_body_sha != req.body_sha256 {
            let msg = format!(
                "input '{}' sha256 mismatch: got {actual_body_sha} expected {}",
                req.input_name, req.body_sha256
            );
            if let Some(st) = runner.study.as_mut() {
                st.emit_exception("input_sha256_mismatch", &msg, "abort_process");
            }
            eprintln!("STUDY_ABORT: {msg}");
            std::process::exit(4);
        }
        let body_text = String::from_utf8(body_bytes).unwrap_or_else(|_| {
            let msg = format!("input '{}' is not valid UTF-8", req.input_name);
            if let Some(st) = runner.study.as_mut() {
                st.emit_exception("input_utf8_error", &msg, "abort_process");
            }
            eprintln!("STUDY_ABORT: {msg}");
            std::process::exit(4);
        });
        let framed_str = study::format_qwen4_off_str(&body_text);
        let frame_sha256 = study::sha256_bytes(framed_str.as_bytes());
        let ids = runner.weights.vocab.single_turn(&body_text, Effort::Off);
        let tokenized_qpc = study::qpc_now();

        if req.budget == 0 || req.budget > runner.ctx || ids.len() > runner.ctx + 1 - req.budget {
            let msg = format!(
                "prompt {} + budget {} exceeds ctx {}",
                ids.len(),
                req.budget,
                runner.ctx
            );
            if let Some(st) = runner.study.as_mut() {
                st.emit_exception("ctx_overflow", &msg, "abort_process");
            }
            eprintln!("STUDY_ABORT: {msg}");
            std::process::exit(5);
        }

        let input_ids_sha256 = study::sha256_u32_le(&ids);
        let input_ids_path = plan
            .output_dir
            .join(format!("req{:02}_{}_input_ids.bin", req.ordinal, req.input_name));
        let output_ids_path = plan
            .output_dir
            .join(format!("req{:02}_{}_output_ids.bin", req.ordinal, req.input_name));
        let output_text_path = plan
            .output_dir
            .join(format!("req{:02}_{}_output.txt", req.ordinal, req.input_name));
        study::write_u32_le_file(&input_ids_path, &ids).expect("write input_ids.bin");

        // Full clean per-request reset BEFORE timed PP.
        let cache_reset_digest = runner.reset_full_study();
        let (free_pp0, total_pp0) = runner.g.mem_info();
        if let Some(st) = runner.study.as_mut() {
            st.current_phase = "pp".to_string();
            st.emit_memory(
                "pp",
                "pp_start",
                "snapshot",
                "query",
                free_pp0 as u64,
                total_pp0 as u64,
                None,
                None,
                None,
                None,
                None,
            );
        }

        // Timed Prompt Processing (PP): includes first predicted ID and end-of-PP upload pump.
        let pp_start_qpc = study::qpc_now();
        let (mut id, _bytes) = runner.extend(&ids, batch);
        let first_ready_qpc = study::qpc_now();
        let pp_ns = study::qpc_delta_ns(pp_start_qpc, first_ready_qpc, freq);

        let (free_pp1, total_pp1) = runner.g.mem_info();
        if let Some(st) = runner.study.as_mut() {
            st.emit_memory(
                "pp",
                "pp_end",
                "snapshot",
                "query",
                free_pp1 as u64,
                total_pp1 as u64,
                None,
                None,
                None,
                None,
                None,
            );
            st.current_phase = "tg".to_string();
        }

        // Timed Token Generation (TG): starts with first ID available, zero console I/O inside TG.
        let tg_start_qpc = study::qpc_now();
        let unified = runner.mtp.is_some() && runner.mtp_k > 0;
        let mut copier = copy_rows.map(|rows| {
            if unified {
                copy::Copier::with_min(&ids, rows, 8)
            } else {
                copy::Copier::new(&ids, rows)
            }
        });
        let mut verified = Vec::new().into_iter();
        let mut tokens: Vec<u32> = Vec::with_capacity(req.budget);
        let mut out_bytes: Vec<u8> = Vec::with_capacity(req.budget * 8);
        let mut hit_eos = false;
        loop {
            tokens.push(id);
            if matches!(id, 248044 | 248046) {
                hit_eos = true;
                break;
            }
            out_bytes.extend_from_slice(runner.weights.vocab.0.bytes(id));
            if tokens.len() == req.budget {
                break;
            }
            id = if verified.len() > 0 {
                verified.next().unwrap()
            } else if let Some(pred) = copier
                .as_mut()
                .and_then(|c| c.try_next(runner, &tokens, req.budget - tokens.len()))
            {
                verified = pred.into_iter();
                verified.next().unwrap()
            } else if runner.mtp.is_some() && runner.mtp_k > 0 {
                verified = runner.mtp_next(id, req.budget - tokens.len()).into_iter();
                verified.next().unwrap()
            } else {
                runner.advance(id)
            };
        }
        let last_ready_qpc = study::qpc_now();
        let tg_end_qpc = last_ready_qpc;
        let tg_ns = study::qpc_delta_ns(tg_start_qpc, tg_end_qpc, freq);

        // Post-TG untimed persistence & telemetry flush.
        let (free_tg1, total_tg1) = runner.g.mem_info();
        if let Some(st) = runner.study.as_mut() {
            st.emit_memory(
                "tg",
                "tg_end",
                "snapshot",
                "query",
                free_tg1 as u64,
                total_tg1 as u64,
                None,
                None,
                None,
                None,
                None,
            );
        }
        runner.flush_stripe_events();
        runner.emit_phase_routing_totals();

        let output_ids_sha256 = study::sha256_u32_le(&tokens);
        study::write_u32_le_file(&output_ids_path, &tokens).expect("write output_ids.bin");
        let output_text = String::from_utf8_lossy(&out_bytes).into_owned();
        std::fs::write(&output_text_path, output_text.as_bytes()).expect("write output.txt");

        let first_line = output_text.lines().next().unwrap_or("").trim().to_string();
        let retrieval_score = if req.input_name == "needle50k" || req.input_name == "juniper1917" {
            Some(if first_line.to_ascii_lowercase() == "amber falcon" {
                "exact".to_string()
            } else {
                "miss".to_string()
            })
        } else {
            None
        };
        let emitted_n = tokens.len() as u64;
        let transitions_n = tokens.len().saturating_sub(1) as u64;
        let internal_ns = pp_ns + tg_ns;
        let pp_tok_s = if pp_ns > 0 {
            Some(ids.len() as f64 / (pp_ns as f64 / 1e9))
        } else {
            None
        };
        let tg_transition_s = if transitions_n > 0 && tg_ns > 0 {
            Some(transitions_n as f64 / (tg_ns as f64 / 1e9))
        } else {
            None
        };
        let stop_reason = if hit_eos { "eos" } else { "limit" };
        let high_water_rows = runner.hot.as_ref().map_or(runner.at as u64, |h| h.high_water as u64);
        let response_complete_qpc = study::qpc_now();

        let raw_timings = format!(
            "{{\"pp_ns\":{pp_ns},\"tg_ns\":{tg_ns},\"internal_ns\":{internal_ns},\"prompt_n\":{},\"emitted_n\":{emitted_n},\"transitions_n\":{transitions_n}}}",
            ids.len()
        );

        let mut req_reasons: Vec<(&str, &str)> = vec![
            ("client_send_qpc", "offline_cli_no_http_client"),
            ("client_first_byte_qpc", "offline_cli_no_http_client"),
            ("client_end_qpc", "offline_cli_no_http_client"),
            ("client_first_token_qpc", "offline_cli_no_http_client"),
            ("ready_to_send_ns", "offline_cli_no_http_client"),
            ("client_wall_ns", "offline_cli_no_http_client"),
            ("launch_to_response_ns", "computed_by_parent_harness"),
        ];
        if retrieval_score.is_none() {
            req_reasons.push(("retrieval_score", "not_a_retrieval_workload"));
        }
        if pp_tok_s.is_none() {
            req_reasons.push(("pp_tok_s", "pp_duration_zero"));
        }
        if tg_transition_s.is_none() {
            req_reasons.push(("tg_transition_s", "transitions_zero_or_tg_duration_zero"));
        }

        if let Some(st) = runner.study.as_mut() {
            let graph_captures = st.req_graph_captures;
            let graph_capture_ns = st.req_graph_capture_ns;
            let actual_warm_rows = st.req_warm_rows;
            let warm_ns = st.req_warm_ns;
            let warm_calls = st.req_warm_calls;
            let mtp_proposed = st.req_mtp_proposed;
            let mtp_accepted = st.req_mtp_accepted;
            let mtp_attempts = st.req_mtp_attempts;
            let copy_proposed = st.req_copy_proposed;
            let copy_accepted = st.req_copy_accepted;
            let copy_attempts = st.req_copy_attempts;
            let rejections = st.req_rejections;
            let draft_ns = st.req_draft_ns;
            let verify_ns = st.req_verify_ns;
            let rewind_ns = st.req_rewind_ns;
            st.emit(
                "request",
                "request_complete",
                &req_reasons,
                &[
                    ("input_name", JsonField::Str(req.input_name.clone())),
                    ("body_sha256", JsonField::Str(actual_body_sha)),
                    ("frame_sha256", JsonField::Str(frame_sha256)),
                    ("input_ids_path", JsonField::Str(input_ids_path.to_string_lossy().into_owned())),
                    ("input_ids_sha256", JsonField::Str(input_ids_sha256)),
                    ("output_ids_path", JsonField::Str(output_ids_path.to_string_lossy().into_owned())),
                    ("output_ids_sha256", JsonField::Str(output_ids_sha256)),
                    ("output_text_path", JsonField::Str(output_text_path.to_string_lossy().into_owned())),
                    ("stop_reason", JsonField::Str(stop_reason.to_string())),
                    ("raw_timings_json", JsonField::Str(raw_timings)),
                    ("cache_reset_digest", JsonField::Str(cache_reset_digest)),
                    ("first_line", JsonField::Str(first_line)),
                    (
                        "retrieval_score",
                        retrieval_score.map_or(JsonField::Null, JsonField::Str),
                    ),
                    ("ordinal", JsonField::U64(req.ordinal)),
                    ("budget", JsonField::U64(req.budget as u64)),
                    ("prompt_ids_n", JsonField::U64(ids.len() as u64)),
                    ("prompt_evaluated_n", JsonField::U64(ids.len() as u64)),
                    ("cached_n", JsonField::U64(0)),
                    ("emitted_n", JsonField::U64(emitted_n)),
                    ("transitions_n", JsonField::U64(transitions_n)),
                    ("slot_id", JsonField::U64(0)),
                    ("start_qpc", JsonField::U64(start_qpc)),
                    ("tokenized_qpc", JsonField::U64(tokenized_qpc)),
                    ("pp_start_qpc", JsonField::U64(pp_start_qpc)),
                    ("first_ready_qpc", JsonField::U64(first_ready_qpc)),
                    ("tg_start_qpc", JsonField::U64(tg_start_qpc)),
                    ("last_ready_qpc", JsonField::U64(last_ready_qpc)),
                    ("tg_end_qpc", JsonField::U64(tg_end_qpc)),
                    ("response_complete_qpc", JsonField::U64(response_complete_qpc)),
                    ("client_send_qpc", JsonField::Null),
                    ("client_first_byte_qpc", JsonField::Null),
                    ("client_end_qpc", JsonField::Null),
                    ("client_first_token_qpc", JsonField::Null),
                    ("ready_to_send_ns", JsonField::Null),
                    ("pp_ns", JsonField::U64(pp_ns)),
                    ("tg_ns", JsonField::U64(tg_ns)),
                    ("internal_ns", JsonField::U64(internal_ns)),
                    ("ttft_ns", JsonField::U64(pp_ns)),
                    ("client_wall_ns", JsonField::Null),
                    ("launch_to_response_ns", JsonField::Null),
                    ("graph_captures", JsonField::U64(graph_captures)),
                    ("graph_capture_ns", JsonField::U64(graph_capture_ns)),
                    ("high_water_rows", JsonField::U64(high_water_rows)),
                    ("effective_f", JsonField::U64(fixed_actual as u64)),
                    ("actual_warm_rows", JsonField::U64(actual_warm_rows)),
                    ("warm_ns", JsonField::U64(warm_ns)),
                    ("warm_requested", JsonField::U64(warm_actual as u64)),
                    ("warm_calls", JsonField::U64(warm_calls)),
                    ("mtp_proposed", JsonField::U64(mtp_proposed)),
                    ("mtp_accepted", JsonField::U64(mtp_accepted)),
                    ("copy_proposed", JsonField::U64(copy_proposed)),
                    ("copy_accepted", JsonField::U64(copy_accepted)),
                    ("copy_attempts", JsonField::U64(copy_attempts)),
                    ("mtp_attempts", JsonField::U64(mtp_attempts)),
                    ("rejections", JsonField::U64(rejections)),
                    ("draft_ns", JsonField::U64(draft_ns)),
                    ("verify_ns", JsonField::U64(verify_ns)),
                    ("rewind_ns", JsonField::U64(rewind_ns)),
                    ("truncated", JsonField::Bool(false)),
                    ("eos", JsonField::Bool(hit_eos)),
                    ("empty_cache", JsonField::Bool(true)),
                    ("prefix_reuse", JsonField::Bool(false)),
                    ("output_valid", JsonField::Bool(emitted_n > 0)),
                    ("telemetry_valid", JsonField::Bool(true)),
                    ("pp_tok_s", pp_tok_s.map_or(JsonField::Null, JsonField::F64)),
                    (
                        "tg_transition_s",
                        tg_transition_s.map_or(JsonField::Null, JsonField::F64),
                    ),
                ],
            );
            st.flush().expect("flush WARP_STUDY_LOG");
        }
        eprintln!(
            "STUDY_REQ ordinal={} name={} prompt={} emitted={} transitions={} pp_ms={:.3} tg_ms={:.3} stop={}",
            req.ordinal,
            req.input_name,
            ids.len(),
            emitted_n,
            transitions_n,
            pp_ns as f64 / 1e6,
            tg_ns as f64 / 1e6,
            stop_reason
        );
    }
    if let Some(st) = runner.study.as_mut() {
        st.flush().expect("final flush WARP_STUDY_LOG");
    }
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
    let six = g.alloc(HEAD_BLOCKS * 210);
    let six_v2 = g.alloc(HEAD_BLOCKS * 210);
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
        g.launch(
            "q4_pack_six",
            n.div_ceil(8) as u32,
            1,
            256,
            &mut [p, six, HEAD_BLOCKS as u64, off as u64, n as u64],
        );
        g.launch(
            "q4_pack_six_tiled",
            n.div_ceil(8) as u32,
            1,
            256,
            &mut [p, six_v2, HEAD_BLOCKS as u64, off as u64, n as u64],
        );
    }
    let mut timings = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut seed = 7283u32;
    for rep in 0..10 {
        let x: Vec<_> = (0..2048)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect();
        g.floats(input, &x);
        let mut results = [
            vec![0.; 248320],
            vec![0.; 248320],
            vec![0.; 248320],
            vec![0.; 248320],
        ];
        for i in [rep % 4, (rep + 1) % 4, (rep + 2) % 4, (rep + 3) % 4] {
            let start = Instant::now();
            for _ in 0..10 {
                if i == 0 {
                    g.launch("q4_head", 248320 / 4, 1, 128, &mut [raw, input, output]);
                } else if i == 3 {
                    g.launch(
                        "q4_six_head_v2",
                        248320 / 8,
                        1,
                        256,
                        &mut [six_v2, input, output, HEAD_BLOCKS as u64],
                    );
                } else {
                    g.launch(
                        if i == 1 {
                            "q4_fast_head"
                        } else {
                            "q4_six_head"
                        },
                        248320 / 4,
                        1,
                        128,
                        &mut [
                            if i == 1 { expanded } else { six },
                            input,
                            output,
                            HEAD_BLOCKS as u64,
                        ],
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
        for candidate in &results[1..] {
            for (row, (a, b)) in results[0].iter().zip(candidate).enumerate() {
                assert!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "row {row}: {a} != {b}"
                );
            }
        }
    }
    for (kind, mut times) in ["compact", "expanded", "six", "six_v2"]
        .into_iter()
        .zip(timings)
    {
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

#[test]
#[ignore = "requires Pascal GPU"]
fn grouped_decode_parity() {
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let mut seed = 12832u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut alloc = |n: usize| {
        let dst = g.alloc(n * 4);
        let data = (0..n)
            .map(|_| next() as i32 as f32 / 4e9)
            .collect::<Vec<_>>();
        g.floats(dst, &data);
        dst
    };
    let x = alloc(2048);
    let weight = alloc(4 * 8192);
    let original = alloc(3 * 8192);
    let history = g.alloc(3 * 8192 * 4);
    let input = g.alloc(2048 + 256);
    let pack = g.alloc(512 + 64);
    let scalar = g.alloc(4);
    let golden = g.alloc(12288 * 4);
    let restored = g.alloc(12288 * 4);
    let snapshot = |g: &Gpu, p: u64, n: usize| {
        let mut f = vec![0.; n];
        g.read(p, &mut f);
        f.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    g.launch("qact", 8, 1, 256, &mut [x, input, 2048]);
    for shape in [[12288usize, 64, 0], [8192, 512, 512], [512, 512, 0]] {
        let mut wt = [0; 3];
        let mut out = [0; 3];
        let rows = shape.iter().sum::<usize>();
        for (i, m) in shape.into_iter().enumerate() {
            if m == 0 {
                continue;
            }
            let mut data = (0..2048 * m)
                .map(|_| (next() >> 24) as u8)
                .collect::<Vec<_>>();
            for _ in 0..m * 64 {
                data.extend_from_slice(&(0x2000 + (next() % 1024) as u16).to_le_bytes());
            }
            wt[i] = g.alloc(data.len());
            g.upload(wt[i], &data);
            out[i] = g.alloc(m * 4);
        }
        let mut reference = None;
        for grouped in [false, true] {
            let [a, b, c] = shape.map(|v| v as u64);
            if grouped {
                g.launch(
                    "q4_multi_mv8",
                    (rows / 16) as u32,
                    1,
                    128,
                    &mut [input, wt[0], out[0], a, wt[1], out[1], b, wt[2], out[2], c],
                );
            } else {
                for i in 0..3 {
                    if shape[i] > 0 {
                        g.launch(
                            "mv8",
                            (shape[i] / 16) as u32,
                            1,
                            128,
                            &mut [wt[i], input, out[i], 2048, shape[i] as u64],
                        );
                    }
                }
            }
            let mut result = vec![];
            for i in 0..3 {
                if shape[i] > 0 {
                    result.extend(snapshot(&g, out[i], shape[i]));
                }
            }
            if a == 12288 {
                g.copy(history, original, 3 * 8192 * 4);
                let dst = if grouped { restored } else { golden };
                g.copy(dst, out[0], 12288 * 4);
                if grouped {
                    g.launch("q4_conv_l2", 64, 1, 128, &mut [dst, weight, history]);
                } else {
                    g.launch("conv", 32, 1, 256, &mut [dst, weight, history]);
                    g.launch("l2", 32, 1, 128, &mut [dst]);
                }
                result.extend(snapshot(&g, dst, 12288));
                result.extend(snapshot(&g, history, 3 * 8192));
            } else if a == 512 {
                if grouped {
                    g.launch(
                        "q4_shared_pack",
                        3,
                        1,
                        256,
                        &mut [weight, x, scalar, out[0], out[1], pack],
                    );
                } else {
                    g.launch("shared_gate", 1, 1, 256, &mut [weight, x, scalar]);
                    g.launch("gated", 2, 1, 256, &mut [out[0], out[1]]);
                    g.launch("qact", 2, 1, 256, &mut [out[0], pack, 512]);
                }
                result.extend(snapshot(&g, scalar, 1));
                result.extend(snapshot(&g, pack, 144));
            }
            if let Some(expected) = &reference {
                assert!(result == *expected, "grouped mismatch for {shape:?}");
            } else {
                reference = Some(result);
                // Avoid false positives if the candidate skips an output.
                for i in 0..3 {
                    if shape[i] > 0 {
                        g.clear(out[i], shape[i]);
                    }
                }
                g.clear(pack, 144);
                g.clear(scalar, 1);
            }
        }
    }
}

/// Isolated P4000 microbenchmark of every Qwen4 decode kernel (no model load).
#[test]
#[ignore = "requires Pascal GPU"]
fn pascal_kernel_breakdown() {
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let ev0 = g.event();
    let ev1 = g.event();
    let w_big = g.alloc(48 << 20);
    let state = g.alloc((4096 * 128 + 3 * 8192) * 4);
    let kv = g.alloc(2048 * 2048);
    let buf = g.alloc(48 << 20);
    let ex_w = g.alloc(192 << 20);
    g.clear(buf, 12 << 20);
    g.clear(state, 4096 * 128 + 3 * 8192);
    g.clear(kv, 2048 * 512);
    // Put valid expert IDs 0..7 in ids
    let ids_ptr = buf + (8 << 20);
    g.floats(
        ids_ptr,
        &[
            0., 1., 2., 3., 4., 5., 6., 7., 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125,
        ],
    );
    let pos_ptr = buf + (9 << 20);
    g.floats(pos_ptr, &[1023.]);

    fn measure(
        g: &mut Gpu,
        ev0: &crate::gpu::Event,
        ev1: &crate::gpu::Event,
        label: &str,
        bytes: usize,
        iters: usize,
        mut f: impl FnMut(&mut Gpu),
    ) {
        for _ in 0..5 {
            f(g);
        }
        g.sync();
        g.record(ev0);
        for _ in 0..iters {
            f(g);
        }
        g.record(ev1);
        g.sync();
        let us = g.elapsed_ms(ev0, ev1) as f64 * 1000. / iters as f64;
        let gbps = if bytes > 0 {
            bytes as f64 / (us * 1e3)
        } else {
            0.
        };
        println!("{label:<28} {us:7.2} us  ({gbps:6.1} GB/s)");
    }
    macro_rules! bench {
        ($label:expr, $bytes:expr, $iters:expr, $body:expr) => {
            measure(&mut g, &ev0, &ev1, $label, $bytes, $iters, $body)
        };
    }

    let x = buf;
    let y = buf + (1 << 20);
    let z = buf + (2 << 20);
    let p = buf + (3 << 20);
    // mv8 shapes (Q8_0: 34 bytes per 32 weights)
    for (label, n, m) in [
        ("mv8 hc_down 8192x260", 8192u64, 260u64),
        ("mv8 hc_up 256x8192", 256, 8192),
        ("mv8 qkv_gate 2048x12288", 2048, 12288),
        ("mv8 beta_alpha 2048x64", 2048, 64),
        ("mv8 ssm_out 4096x2048", 4096, 2048),
        ("mv8 attn_q 2048x8192", 2048, 8192),
        ("mv8 attn_kv 2048x512", 2048, 512),
        ("mv8 attn_out 4096x2048", 4096, 2048),
        ("mv8 shexp_gu 2048x512", 2048, 512),
        ("mv8 shexp_dn 512x2048", 512, 2048),
    ] {
        let bytes = (n * m / 32 * 34) as usize;
        bench!(label, bytes, 50, |g| {
            g.launch(
                "mv8",
                m.div_ceil(16) as u32,
                1,
                128,
                &mut [w_big, p, y, n, m],
            );
        });
    }
    bench!("mvf router 2048x256 FP32", 2048 * 256 * 4, 100, |g| {
        g.launch("mvf", 64, 1, 128, &mut [w_big, x, y])
    });
    bench!("route top8", 0, 200, |g| {
        g.launch("route", 1, 1, 256, &mut [y, ids_ptr])
    });
    bench!("delta (read+write 4.2MB)", 4096 * 128 * 4 * 2, 100, |g| {
        g.launch(
            "delta",
            512,
            1,
            DELTA_THREADS,
            &mut [state + 3 * 8192 * 4, x, z, z, z, z, y],
        )
    });
    bench!("conv 8192", 8192 * 4 * 8, 200, |g| {
        g.launch("conv", 32, 1, 256, &mut [x, z, state])
    });
    bench!("q4_stream_norm 4x2048", 8192 * 4 * 3, 200, |g| {
        g.launch("q4_stream_norm", 4, 1, 256, &mut [x, z, y])
    });
    bench!("q4_bf16 ple_key 2048x8192", 2048 * 8192 * 2, 50, |g| {
        g.launch("q4_bf16", 2048, 1, 128, &mut [w_big, x, y])
    });
    bench!("q4_bf16 ple_val 2048x2048", 2048 * 2048 * 2, 100, |g| {
        g.launch("q4_bf16", 512, 1, 128, &mut [w_big, x, y])
    });
    bench!("attention pos=1024", 1024 * 2048, 100, |g| {
        g.launch("attention", 16, 16, 128, &mut [pos_ptr, x, kv, y])
    });
    bench!("ex12 gate/up 8x(2048x512)", 8 * 512 * 8 * 144, 50, |g| {
        g.launch("ex12", 128, 8, 128, &mut [ex_w, x, ids_ptr, y, 2048])
    });
    bench!("ex13 down 8x(512x2048)", 8 * 2048 * 2 * 176, 50, |g| {
        g.launch("ex13", 512, 8, 128, &mut [ex_w, x, ids_ptr, y, 512])
    });
    bench!("q4_ex12 gate/up 8x(2048x512)", 8 * 512 * 8 * 144, 50, |g| {
        g.launch("q4_ex12", 128, 8, 128, &mut [ex_w, x, ids_ptr, y, 2048])
    });
    bench!("q4_ex13 down 8x(512x2048)", 8 * 2048 * 2 * 176, 50, |g| {
        g.launch("q4_ex13", 512, 8, 128, &mut [ex_w, x, ids_ptr, y, 512])
    });
    bench!("q4_ex12_v2 8-lane int4", 8 * 512 * 8 * 144, 50, |g| {
        g.launch("q4_ex12_v2", 32, 8, 128, &mut [ex_w, x, ids_ptr, y, 2048])
    });
    bench!("q4_ex13_v2 8-lane int4", 8 * 2048 * 2 * 176, 50, |g| {
        g.launch("q4_ex13_v2", 128, 8, 128, &mut [ex_w, x, ids_ptr, y, 512])
    });
    bench!("q4_stream_norm_packed 8192", 8192 * 4 * 3, 200, |g| {
        g.launch("q4_stream_norm_packed", 4, 1, 256, &mut [x, z, y, p])
    });
    bench!("q4_attn_grouped pos=1024", 1024 * 2048, 100, |g| {
        g.launch("q4_attn_grouped", 16, 2, 64, &mut [pos_ptr, x, kv, y])
    });
    g.floats(pos_ptr, &[2047.]);
    bench!("attention pos=2048", 2048 * 2048, 100, |g| {
        g.launch("attention", 32, 16, 128, &mut [pos_ptr, x, kv, y])
    });
    bench!("q4_attn_grouped pos=2048", 2048 * 2048, 100, |g| {
        g.launch("q4_attn_grouped", 32, 2, 64, &mut [pos_ptr, x, kv, y])
    });
    // Strict parity checks for q4_ex12/13 (vs ex12/13 and vs q4_ex12_grp/q4_ex13_grp)
    let mut seed = 918273u32;
    let mut next_b = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    for (kind, bytes, cols, rows) in [(12usize, 144usize, 2048usize, 512usize), (13, 176, 512, 2048)] {
        let mut raw_w = vec![0u8; 8 * rows * (cols / 256) * bytes];
        for blk in raw_w.chunks_exact_mut(bytes) {
            for b in blk.iter_mut() {
                *b = next_b();
            }
            blk[1] = 0x1e + (next_b() & 3);
            blk[3] = 0x1e + (next_b() & 3);
        }
        g.upload(ex_w, &raw_w);
        let x_host: Vec<f32> = (0..8 * cols)
            .map(|_| (next_b() as f32 - 128.) * 0.013)
            .collect();
        g.floats(x, &x_host);
        let mut ref_out = vec![0f32; 8 * rows];
        let mut new_out = vec![0f32; 8 * rows];
        g.launch(&format!("ex{kind}"), (rows / 4) as u32, 8, 128, &mut [ex_w, x, ids_ptr, y, cols as u64]);
        g.read(y, &mut ref_out);
        g.launch(&format!("q4_ex{kind}"), (rows / 4) as u32, 8, 128, &mut [ex_w, x, ids_ptr, y, cols as u64]);
        g.read(y, &mut new_out);
        let mut max_rel = 0f32;
        for (a, b) in ref_out.iter().zip(&new_out) {
            assert!(a.is_finite() && b.is_finite());
            max_rel = max_rel.max((a - b).abs() / (1. + a.abs()));
        }
        println!("q4_ex{kind} vs ex{kind}: max rel err = {max_rel:.3e}");
        assert!(max_rel < 2e-4, "q4_ex{kind} rel err {max_rel}");
        g.launch(&format!("q4_ex{kind}_v2"), (rows / 16) as u32, 8, 128, &mut [ex_w, x, ids_ptr, y, cols as u64]);
        let mut v2_out = vec![0f32; 8 * rows];
        g.read(y, &mut v2_out);
        let max_rel2 = ref_out.iter().zip(&v2_out).map(|(a, b)| (a - b).abs() / (1. + a.abs())).fold(0f32, f32::max);
        println!("q4_ex{kind}_v2 vs ex{kind}: max rel err = {max_rel2:.3e}");
        assert!(max_rel2 < 2e-4, "q4_ex{kind}_v2 rel err {max_rel2}");
        // Now verify grouped matches q4_ex{kind} BIT-FOR-BIT across 16 tokens with duplicate experts!
        let n_tok = 16usize;
        let x_b: Vec<f32> = (0..n_tok * 8 * cols).map(|_| (next_b() as f32 - 128.) * 0.011).collect();
        g.floats(x, &x_b);
        let mut id_b = vec![0f32; n_tok * 16];
        for t in 0..n_tok {
            for r in 0..8 {
                id_b[t * 16 + r] = ((t * 3 + r) % 8) as f32;
                id_b[t * 16 + 8 + r] = 0.125;
            }
        }
        g.floats(ids_ptr, &id_b);
        let out_a = buf + (4 << 20);
        let out_b = buf + (6 << 20);
        let queues = buf + (10 << 20);
        let counts = buf + (11 << 20);
        let tiles = buf + (12 << 20);
        g.launch(&format!("q4_ex{kind}_v2"), (rows / 16) as u32, (8 * n_tok) as u32, 128, &mut [ex_w, x, ids_ptr, out_a, cols as u64]);
        g.clear(counts, 256);
        g.clear(tiles, 1);
        g.launch("enqueue", ((8 * n_tok).div_ceil(256)) as u32, 1, 256, &mut [ids_ptr, queues, counts, n_tok as u64]);
        g.launch("q4_make_tiles8", 1, 1, 256, &mut [counts, tiles]);
        let max_tiles = (8 * n_tok + 256) as u32;
        g.launch(&format!("q4_ex{kind}_v2_grp"), (rows / 16) as u32, max_tiles, 128, &mut [ex_w, x, out_b, cols as u64, n_tok as u64, queues, counts, tiles]);
        let mut va = vec![0f32; n_tok * 8 * rows];
        let mut vb = vec![0f32; n_tok * 8 * rows];
        g.read(out_a, &mut va);
        g.read(out_b, &mut vb);
        let diff = va.iter().zip(&vb).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("q4_ex{kind}_v2_grp vs q4_ex{kind}_v2 (16 tok): differing bits = {diff}");
        assert_eq!(diff, 0);
    }
    // Check q4_stream_norm_packed bit-exact parity
    let sn_x: Vec<f32> = (0..8192).map(|_| (next_b() as f32 - 128.) * 0.02).collect();
    let sn_g: Vec<f32> = (0..8192).map(|_| (next_b() as f32 - 128.) * 0.01).collect();
    g.floats(x, &sn_x);
    g.floats(z, &sn_g);
    let out_p1 = buf + (4 << 20);
    let out_p2 = buf + (5 << 20);
    g.launch("q4_stream_norm", 4, 1, 256, &mut [x, z, y]);
    g.launch("qact", 32, 1, 256, &mut [y, out_p1, 8192]);
    g.launch("q4_stream_norm_packed", 4, 1, 256, &mut [x, z, p, out_p2]);
    let mut a1 = vec![0f32; 8192 * 9 / 32];
    let mut a2 = vec![0f32; 8192 * 9 / 32];
    g.read(out_p1, &mut a1);
    g.read(out_p2, &mut a2);
    assert_eq!(a1.iter().zip(&a2).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0);
    let mut y1 = vec![0f32; 8192];
    let mut y2 = vec![0f32; 8192];
    g.read(y, &mut y1);
    g.read(p, &mut y2);
    assert_eq!(y1.iter().zip(&y2).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), 0);
    println!("q4_stream_norm_packed parity: 0 differing bits");
    // Measure 128-token prefill ex12+ex13 vs grouped q4_ex12_grp+q4_ex13_grp!
    let b128 = 128usize;
    let mut id128 = vec![0f32; b128 * 16];
    for t in 0..b128 {
        for r in 0..8 {
            id128[t * 16 + r] = ((t * 7 + r * 31) % 64) as f32;
            id128[t * 16 + 8 + r] = 0.125;
        }
    }
    g.floats(ids_ptr, &id128);
    let q128 = buf + (10 << 20);
    let c128 = buf + (11 << 20);
    let t128 = buf + (12 << 20);
    let y_p = buf + (20 << 20);
    bench!("prefill128 old ex12", 0, 5, |g| {
        g.launch("ex12", 128, (8 * b128) as u32, 128, &mut [ex_w, x, ids_ptr, y_p, 2048])
    });
    bench!("prefill128 q4_ex12_v2_grp", 0, 5, |g| {
        g.clear(c128, 256);
        g.clear(t128, 1);
        g.launch("enqueue", ((8 * b128).div_ceil(256)) as u32, 1, 256, &mut [ids_ptr, q128, c128, b128 as u64]);
        g.launch("q4_make_tiles8", 1, 1, 256, &mut [c128, t128]);
        g.launch("q4_ex12_v2_grp", 32, (8 * b128 + 256) as u32, 128, &mut [ex_w, x, y_p, 2048, b128 as u64, q128, c128, t128]);
    });
    bench!("prefill128 old ex13", 0, 5, |g| {
        g.launch("ex13", 512, (8 * b128) as u32, 128, &mut [ex_w, x, ids_ptr, y_p, 512])
    });
    bench!("prefill128 q4_ex13_v2_grp", 0, 5, |g| {
        g.clear(c128, 256);
        g.clear(t128, 1);
        g.launch("enqueue", ((8 * b128).div_ceil(256)) as u32, 1, 256, &mut [ids_ptr, q128, c128, b128 as u64]);
        g.launch("q4_make_tiles8", 1, 1, 256, &mut [c128, t128]);
        g.launch("q4_ex13_v2_grp", 128, (8 * b128 + 256) as u32, 128, &mut [ex_w, x, y_p, 512, b128 as u64, q128, c128, t128]);
    });
}

/// Verify bit-exact parity and speed of GPU hot-expert DP4A kernels (Q4_K, IQ4_XS, Q5_K)
/// against real Qwen4 CPU weights, plus measure async UploadStream PCIe bandwidth.
#[test]
#[ignore = "requires Pascal GPU and WARP_TEST_Q4_HEADER + WARP_TEST_Q4_TABLE"]
fn pascal_hot_expert_parity() {
    let body = Path::new(std::env::var_os("WARP_TEST_Q4_HEADER").unwrap().leak());
    let table = Path::new(std::env::var_os("WARP_TEST_Q4_TABLE").unwrap().leak());
    let weights = Weights::open(body, table).unwrap();
    let mut g = Gpu::from_cubin(include_bytes!("../../target/qwen4.cubin"));
    let ev0 = g.event();
    let ev1 = g.event();
    const SLOT_BYTES: usize = 1_900_544;
    const UP_OFF: usize = 589_824;
    const DOWN_OFF: usize = 1_179_648;
    let slots_gpu = g.alloc(16 * SLOT_BYTES);
    let tbl_gpu = g.alloc(256 * 8);
    let x_gpu = g.alloc(2048 * 4);
    let q_gpu = g.alloc(4096);
    let eg_gpu = g.alloc(8 * 512 * 4);
    let eu_gpu = g.alloc(8 * 512 * 4);
    let h_gpu = g.alloc(8 * 640);
    let ex_gpu = g.alloc(8 * 2048 * 4);
    let ids_gpu = g.alloc(64);
    let pool = Pool::new(weights.body.clone(), 8);

    // Measure UploadStream PCIe HtoD bandwidth for 16 full experts (~29 MiB)
    let up_stream = crate::gpu::UploadStream::new(g.context());
    let mut best_up_ms = f64::MAX;
    let exp_l8 = weights.experts[8];
    for _ in 0..4 {
        let t0 = Instant::now();
        for s in 0..16 {
            let dst = slots_gpu + (s * SLOT_BYTES) as u64;
            let [tg, tu, td] = exp_l8;
            let gs = tg.len / 256;
            let ds = td.len / 256;
            up_stream.copy(dst, &tg.bytes(&weights.body)[s * gs..(s + 1) * gs]);
            up_stream.copy(dst + UP_OFF as u64, &tu.bytes(&weights.body)[s * gs..(s + 1) * gs]);
            up_stream.copy(dst + DOWN_OFF as u64, &td.bytes(&weights.body)[s * ds..(s + 1) * ds]);
        }
        best_up_ms = best_up_ms.min(t0.elapsed().as_secs_f64() * 1000.);
    }
    println!(
        "UploadStream 16 full experts ({:.2} MiB): {:.2} ms ({:.2} GB/s = {:.2} ms/expert)",
        16. * SLOT_BYTES as f64 / 1048576.,
        best_up_ms,
        16. * SLOT_BYTES as f64 / (best_up_ms * 1e6),
        best_up_ms / 16.
    );

    // Test both layer 0 (IQ4_XS + Q5_K) and layer 8 (Q4_K + Q5_K) against real CPU pool.eval!
    let mut input = [0f32; 2064];
    for i in 0..2048 {
        input[i] = ((i as f32 * 0.0173).sin() * 1.4) + ((i as f32 * 0.0051).cos() * 0.7);
    }
    for h in 0..8 {
        input[2048 + h] = (h * 11 + 3) as f32;
        input[2056 + h] = (8 - h) as f32 / 36.;
    }
    g.floats(x_gpu, &input[..2048]);
    g.floats(ids_gpu, &input[2048..]);

    for (layer, gu_kernel) in [(0usize, "q4_hot_gu23"), (8usize, "q4_hot_gu12")] {
        let [tg, tu, td] = weights.experts[layer];
        let mut ptrs = [0u64; 256];
        for h in 0..8 {
            let id = input[2048 + h] as usize;
            let dst = slots_gpu + (h * SLOT_BYTES) as u64;
            let gs = tg.len / 256;
            let ds = td.len / 256;
            g.upload(dst, &tg.bytes(&weights.body)[id * gs..(id + 1) * gs]);
            g.upload(dst + UP_OFF as u64, &tu.bytes(&weights.body)[id * gs..(id + 1) * gs]);
            g.upload(dst + DOWN_OFF as u64, &td.bytes(&weights.body)[id * ds..(id + 1) * ds]);
            ptrs[id] = dst;
        }
        let tbl_bytes: Vec<u8> = ptrs.iter().flat_map(|v| v.to_le_bytes()).collect();
        g.upload(tbl_gpu, &tbl_bytes);

        // Run GPU full hot pipeline
        let run_gpu = |g: &mut Gpu| {
            g.launch("hot_quant", 8, 1, 256, &mut [x_gpu, q_gpu]);
            g.launch(gu_kernel, 256, 8, 128, &mut [tbl_gpu, ids_gpu, q_gpu, eg_gpu, eu_gpu]);
            g.launch("q4_hot_silu_quant", 2, 8, 256, &mut [tbl_gpu, ids_gpu, eg_gpu, eu_gpu, h_gpu]);
            g.launch("q4_hot_down13", 256, 8, 128, &mut [tbl_gpu, ids_gpu, h_gpu, ex_gpu]);
        };
        for _ in 0..5 {
            run_gpu(&mut g);
        }
        g.sync();
        g.record(&ev0);
        for _ in 0..50 {
            run_gpu(&mut g);
        }
        g.record(&ev1);
        g.sync();
        let us = g.elapsed_ms(&ev0, &ev1) as f64 * 1000. / 50.;

        // Compare GPU weighted sum vs CPU pool.eval!
        let mut ex_host = vec![0f32; 8 * 2048];
        g.read(ex_gpu, &mut ex_host);
        let mut gpu_sum = [0f32; 2048];
        for h in 0..8 {
            let scale = input[2056 + h];
            for i in 0..2048 {
                gpu_sum[i] += ex_host[h * 2048 + i] * scale;
            }
        }
        let mut cpu_sum = [0f32; 2052];
        pool.eval(weights.experts[layer], &input, &mut cpu_sum);
        let diff_bits = gpu_sum.iter().zip(&cpu_sum[..2048]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let max_err = gpu_sum.iter().zip(&cpu_sum[..2048]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "layer {layer} ({gu_kernel} + silu_q + down13, 8 full experts): {us:.1} us | diff_bits={diff_bits}/2048 | max_abs_err={max_err:.3e}"
        );
        assert!(max_err < 1e-4, "layer {layer} hot parity error {max_err}");
    }

    // End-to-end mixed hit/miss test using real HotCache + UploadStream + eval_masked + q4_finish_ffn_hot
    let mut hc = HotCache::new(&g, weights.body.clone(), 40, 32 * hot::SLOT_BYTES, 0, 0).unwrap();
    let streams_ref = g.alloc(8192 * 4);
    let streams_hot = g.alloc(8192 * 4);
    let cpu_in = g.alloc(2052 * 4);
    let cpu_ex_gpu = g.alloc(8 * 2048 * 4);
    let shared_out = g.alloc(2048 * 4);
    let score_gpu = g.alloc(4);
    let inject_gpu = g.alloc(16);
    let init_streams: Vec<f32> = (0..8192).map(|i| (i as f32 * 0.013).sin()).collect();
    let init_shared: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.029).cos()).collect();
    g.floats(shared_out, &init_shared);
    g.floats(score_gpu, &[0.37]);
    g.floats(inject_gpu, &[0.25, 0.35, -0.15, 0.45]);

    for &layer in &[0usize, 8, 32, 39] {
        // Admit experts for ranks 0, 2, 5, 7 (4 hits, 4 misses)
        let mut partial_sel = [0f32; 16];
        for (k, &h) in [0usize, 2, 5, 7].iter().enumerate() {
            partial_sel[k] = input[2048 + h];
            partial_sel[k + 4] = input[2048 + h];
        }
        hc.observe_prefill_layer(layer, &partial_sel);
        hc.pump_uploads(&g, &weights.experts, true);
        hc.drain(&g);

        let miss_mask = hc.observe_decode_layer(layer, &input);
        assert_eq!(miss_mask, 0b0101_1010, "layer {layer} expected 4 hits / 4 misses, got {miss_mask:#010b}");
        let mut ref_cpu = [0f32; 2052];
        pool.eval(weights.experts[layer], &input, &mut ref_cpu);
        let mut masked_cpu = [[0f32; 2048]; 8];
        pool.eval_masked(weights.experts[layer], &input, miss_mask, &mut masked_cpu);

        // Reference path: full CPU -> q4_finish_ffn
        g.floats(streams_ref, &init_streams);
        g.floats(cpu_in, &ref_cpu);
        g.launch("q4_finish_ffn", 8, 1, 256, &mut [streams_ref, cpu_in, 0, ids_gpu, shared_out, score_gpu, inject_gpu]);

        // Hot hybrid path: GPU hot hits + CPU masked ranks -> q4_finish_ffn_hot
        g.floats(streams_hot, &init_streams);
        let flat_cpu: &[f32] = unsafe { std::slice::from_raw_parts(masked_cpu.as_ptr().cast::<f32>(), 8 * 2048) };
        g.floats(cpu_ex_gpu, flat_cpu);
        let tbl = hc.table_for_layer(layer);
        let gu_kernel = if weights.experts[layer][0].kind == 23 { "q4_hot_gu23" } else { "q4_hot_gu12" };
        g.launch("hot_quant", 8, 1, 256, &mut [x_gpu, q_gpu]);
        g.launch(gu_kernel, 256, 8, 128, &mut [tbl, ids_gpu, q_gpu, eg_gpu, eu_gpu]);
        g.launch("q4_hot_silu_quant", 2, 8, 256, &mut [tbl, ids_gpu, eg_gpu, eu_gpu, h_gpu]);
        g.launch("q4_hot_down13", 256, 8, 128, &mut [tbl, ids_gpu, h_gpu, ex_gpu]);
        g.launch("q4_finish_ffn_hot", 8, 1, 256, &mut [streams_hot, cpu_ex_gpu, ex_gpu, ids_gpu, tbl, shared_out, score_gpu, inject_gpu]);

        let mut sr = vec![0f32; 8192];
        let mut sh = vec![0f32; 8192];
        g.read(streams_ref, &mut sr);
        g.read(streams_hot, &mut sh);
        let diff_bits = sr.iter().zip(&sh).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let max_err = sr.iter().zip(&sh).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("mixed 4-hit/4-miss layer {layer}: diff_bits={diff_bits}/8192 | max_abs_err={max_err:.3e}");
        assert_eq!(diff_bits, 0, "mixed layer {layer} diff_bits={diff_bits} max_err={max_err}");
    }
}
