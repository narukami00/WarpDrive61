//! Offline paired schedule checks sharing one model load. No worker protocol changes.
use super::*;

// Match a first worker request including the separate eight-token retry
// anchor. Omit HTTP, checkpoint copies and tokenization from both timings.
pub(super) fn worker_prompt(r: &mut Runner, ids: &[u32], batch: usize, pump: bool) -> (u32, usize) {
    let mut done = 0;
    let mut bytes = 0;
    let split = if ids.len() >= 256 {
        ids.len() - 8
    } else {
        ids.len()
    };
    let warm_n = r.mtp.as_ref().map_or(0, |m| m.warm_n);
    while done < ids.len() {
        let span = if done < split { split } else { ids.len() } - done;
        let n = span.div_ceil(span.div_ceil(r.worker_batch(batch)));
        let rem_after = ids.len() - (done + n);
        r.skip_mtp_warm = warm_n > 0 && rem_after >= warm_n;
        bytes += r.ingest_prompt(&ids[done..done + n], batch);
        r.skip_mtp_warm = false;
        done += n;
        if done == ids.len() {
            return (r.finish_worker_chunk(true), bytes);
        }
        if pump {
            r.finish_worker_chunk(false);
        }
    }
    unreachable!()
}

pub(super) fn run(r: &mut Runner, prompts: &[Vec<u32>], plan: &str) {
    // Each job is prompt-index:variant:rounds:tokens:batch. The first pair
    // warms the cache. Reverse order each round to expose thermal bias.
    let mut graphs = std::mem::take(&mut r.lab_graphs);
    let defaults = (r.tight_tiles, r.ple_tiles, r.pool.direct_misses);
    let pipeline = r.pipeline;
    let rank_pairs = r.pool.pairs;
    let steal_decode = r.pool.steal_decode;
    let single_pass = r.pool.single_pass;
    let fast_pp_gpu = r.fast_pp_gpu;
    let stream_pp = r.stream_pp;
    let mtp_k_default = r.mtp_k;
    let hot_defaults = r.hot.as_ref().map(|h| (h.burst_uploads, h.publish_early));
    let modes = r.hot.as_ref().map(|h| (h.elastic, h.adaptive));
    let grouped = r.sparse.as_ref().is_some_and(|s| s.grouped_prefill);
    assert_eq!(graphs.len(), 4);
    let mut active = 0;
    let mut previous_fill = false;
    for job in plan.split(',') {
        let args: [&str; 5] = job
            .split(':')
            .collect::<Vec<_>>()
            .try_into()
            .expect("invalid job");
        let ids = &prompts[args[0].parse::<usize>().unwrap()];
        let rounds = args[2].parse::<usize>().unwrap();
        let n = args[3].parse::<usize>().unwrap();
        let batch = args[4].parse::<usize>().unwrap();
        assert!(
            rounds > 0
                && n > 0
                && n + ids.len() <= r.ctx
                && (2..=r.workspace.capacity).contains(&batch)
        );
        let variant = args[1];
        let is_spec = variant == "spec";
        let rows = if is_spec {
            Some(24.min(batch))
        } else {
            variant
                .strip_prefix("copy")
                .or_else(|| variant.strip_prefix("fcopy"))
                .map(|s| s.parse::<usize>().unwrap())
        };
        let fast_copy = variant.starts_with("fcopy") || is_spec;
        let mtp_draft = if is_spec {
            let k = std::env::var("WARP_Q4_MTP_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| (1..=8).contains(&v))
                .unwrap_or(4);
            Some(k)
        } else {
            variant
                .strip_prefix("mtp")
                .map(|s| s.parse::<usize>().unwrap())
        };
        if let Some(k) = rows {
            assert!((2..=batch.min(32)).contains(&k));
        }
        if let Some(k) = mtp_draft {
            assert!((1..=8).contains(&k) && r.mtp.is_some(), "mtp/spec variant requires blk.40");
        }
        let paired = fast_copy || mtp_draft.is_some() || matches!(variant, "span" | "span8" | "pack" | "ramp" | "rise" | "rise8" | "ranks" | "steal" | "dec" | "single" | "p2" | "stream");
        let policy = paired || matches!(
            variant,
            "elastic"
                | "adaptive"
                | "reuse"
                | "bulk"
                | "lean"
                | "stack"
                | "gqa"
                | "pipe"
                | "overlap"
                | "joint"
        );
        let worker = policy || matches!(variant, "worker" | "rapid" | "early");
        let fill = variant
            .strip_prefix("fill")
            .map(|v| v.parse::<usize>().unwrap());
        if let Some(burst) = fill {
            assert!((1..=512).contains(&burst));
        }
        eprintln!("job={job}");
        let mut expected = None;
        for round in 0..rounds {
            let (mut before, mut after) = (Vec::new(), Vec::new());
            let mut history = None;
            for pass in 0..2 {
                let candidate = (round + pass) % 2 == 1;
                r.worker_sweep = worker.then_some(policy || variant == "early" || candidate);
                if worker || fill.is_some() || previous_fill {
                    let burst = if variant == "early" {
                        512
                    } else if candidate {
                        fill.unwrap_or(128)
                    } else {
                        128
                    };
                    let hot = r.hot.as_mut().expect("requires hot cache");
                    hot.reset_for_sweep(&r.g, burst);
                    let (elastic, adaptive) = modes.unwrap();
                    hot.elastic = if policy {
                        paired || candidate && !matches!(variant, "adaptive" | "gqa" | "pipe")
                    } else {
                        elastic
                    };
                    hot.adaptive = if policy {
                        paired || candidate && !matches!(variant, "elastic" | "gqa" | "pipe")
                    } else {
                        adaptive
                    };
                    hot.publish_early = if policy {
                        true
                    } else if worker || fill.is_some() {
                        candidate && matches!(variant, "early" | "rapid")
                    } else {
                        hot_defaults.unwrap().1
                    };
                }
                previous_fill = worker || fill.is_some();
                let graph = match variant {
                    "dma" if !candidate => 1, // full rank copies
                    "grouped" if candidate => 2,
                    "mv" if candidate => 3,
                    "dec" if candidate => 4,
                    _ if fast_copy || mtp_draft.is_some() => 4,
                    "mv" | "ple" => 0,
                    "direct" | "dma" | "grouped" | "tiles" | "wide" | "batch" => 0,
                    _ if worker || rows.is_some() || fill.is_some() => 0,
                    _ => panic!("unknown schedule {variant}"),
                };
                if graph != active {
                    if active != 0 {
                        std::mem::swap(&mut r.plan, &mut graphs[active - 1]);
                    }
                    if graph != 0 {
                        std::mem::swap(&mut r.plan, &mut graphs[graph - 1]);
                    }
                    active = graph;
                }
                // Keep other toggles at production defaults for attribution.
                if let Some(s) = r.sparse.as_mut() {
                    s.grouped_prefill = if policy {
                        paired || candidate && matches!(variant, "stack" | "gqa" | "joint")
                    } else {
                        grouped
                    };
                }
                r.pipeline = if policy {
                    paired || candidate && matches!(variant, "pipe" | "overlap" | "joint")
                } else {
                    pipeline
                };
                r.tight_tiles = paired || matches!(variant, "tiles" | "lean" | "joint") && candidate;
                r.ple_tiles = if variant == "ple" {
                    candidate
                } else {
                    defaults.1
                };
                let full_stack = fast_copy || mtp_draft.is_some();
                r.pool.direct_misses = matches!(variant, "direct" | "pack") && candidate;
                r.pool.pairs = variant == "ranks" && candidate;
                r.pool.steal_decode = full_stack || matches!(variant, "steal" | "dec") && candidate;
                r.pool.single_pass = full_stack || (variant == "single" && candidate) || matches!(variant, "p2" | "stream" | "steal" | "dec");
                r.fast_pp_gpu = full_stack || (variant == "p2" && candidate) || matches!(variant, "stream" | "steal" | "dec");
                r.stream_pp = full_stack || (variant == "stream" && candidate) || matches!(variant, "steal" | "dec");
                r.mtp_k = if candidate { mtp_draft.unwrap_or(0) } else { 0 };
                r.pool.set_group_width(full_stack || matches!(variant, "wide" | "span8" | "rise8") && candidate || matches!(variant, "single" | "p2" | "stream" | "steal" | "dec"));
                r.ramp = matches!(variant, "ramp" | "rise" | "rise8") && candidate || matches!(variant, "single" | "p2") || (variant == "stream" && !candidate);
                let chunk = if matches!(variant, "span" | "rise" | "rise8") && !candidate {
                    256
                } else if matches!(
                    variant,
                    "batch" | "bulk" | "lean" | "stack" | "pipe" | "overlap" | "joint"
                ) && !candidate
                {
                    128
                } else {
                    batch
                };
                eprintln!("trial={round} candidate={candidate} chunk={chunk}");
                let out = generate(
                    r,
                    ids,
                    n,
                    true,
                    chunk,
                    Some(&mut before),
                    rows.filter(|_| candidate),
                );
                r.verify_prompt(&mut after);
                if let Some(hot) = &r.hot {
                    eprintln!(
                        "prefill hits={}/{} capacity={} evictions={}",
                        hot.prefill_hits, hot.prefill_routes, hot.cap, hot.evictions
                    );
                    eprintln!(
                        "resident={} uploads={} hits={} misses={}",
                        hot.resident(),
                        hot.uploads,
                        hot.hits,
                        hot.misses
                    );
                }
                let state = (r.at, r.mpos, r.history.0, r.tail_pos3);
                assert_eq!(
                    *history.get_or_insert(state),
                    state,
                    "lookup history mismatch"
                );
                assert_eq!(
                    expected.get_or_insert_with(|| out.clone()),
                    &out,
                    "greedy mismatch"
                );
            }
        }
    }
    if active != 0 {
        std::mem::swap(&mut r.plan, &mut graphs[active - 1]);
    }
    r.lab_graphs = graphs;
    r.worker_sweep = None;
    r.ramp = false;
    r.pool.pairs = rank_pairs;
    r.pool.steal_decode = steal_decode;
    r.pool.single_pass = single_pass;
    r.fast_pp_gpu = fast_pp_gpu;
    r.stream_pp = stream_pp;
    r.mtp_k = mtp_k_default;
    r.pipeline = pipeline;
    if let Some(s) = r.sparse.as_mut() {
        s.grouped_prefill = grouped;
    }
    (r.tight_tiles, r.ple_tiles, r.pool.direct_misses) = defaults;
    r.pool.set_group_width(false);
    if let (Some(h), Some((burst, early))) = (&mut r.hot, hot_defaults) {
        h.reset_for_sweep(&r.g, burst);
        h.publish_early = early;
        (h.elastic, h.adaptive) = modes.unwrap();
    }
}
