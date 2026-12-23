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
    while done < ids.len() {
        let span = if done < split { split } else { ids.len() } - done;
        let n = span.div_ceil(span.div_ceil(r.worker_batch(batch)));
        bytes += r.ingest_prompt(&ids[done..done + n], batch);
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
    let hot_defaults = r.hot.as_ref().map(|h| (h.burst_uploads, h.publish_early));
    let modes = r.hot.as_ref().map(|h| (h.elastic, h.adaptive));
    let grouped = r.sparse.as_ref().is_some_and(|s| s.grouped_prefill);
    assert_eq!(graphs.len(), 3);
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
        let paired = matches!(variant, "span" | "span8" | "pack" | "ramp" | "rise" | "rise8" | "ranks");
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
        let rows = variant
            .strip_prefix("copy")
            .map(|s| s.parse::<usize>().unwrap());
        if let Some(k) = rows {
            assert!((2..=batch.min(32)).contains(&k));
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
                r.pool.direct_misses = matches!(variant, "direct" | "pack") && candidate;
                r.pool.pairs = variant == "ranks" && candidate;
                r.pool.set_group_width(matches!(variant, "wide" | "span8" | "rise8") && candidate);
                r.ramp = matches!(variant, "ramp" | "rise" | "rise8") && candidate;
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
