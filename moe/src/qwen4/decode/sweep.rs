//! Offline paired schedule checks sharing one model load. No worker protocol changes.
use super::*;

pub(super) fn run(r: &mut Runner, prompts: &[Vec<u32>], plan: &str) {
    // Each job is prompt-index:variant:rounds:tokens:batch. The first pair
    // warms the cache. Reverse order each round to expose thermal bias.
    let mut graphs = std::mem::take(&mut r.lab_graphs);
    assert_eq!(graphs.len(), 2);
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
                if fill.is_some() || previous_fill {
                    let burst = if candidate { fill.unwrap_or(128) } else { 128 };
                    r.hot
                        .as_mut()
                        .expect("fill requires hot cache")
                        .reset_for_sweep(&r.g, burst);
                }
                previous_fill = fill.is_some();
                let graph = match variant {
                    "dma" if !candidate => 1, // full rank copies
                    "grouped" if candidate => 2,
                    "direct" | "dma" | "grouped" | "tiles" | "wide" | "batch" => 0,
                    _ if rows.is_some() || fill.is_some() => 0,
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
                r.tight_tiles = variant == "tiles" && candidate;
                r.pool.direct_misses = variant == "direct" && candidate;
                r.pool.set_bench_width(variant == "wide" && candidate);
                let chunk = if variant == "batch" && !candidate {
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
                        "resident={} uploads={} hits={} misses={}",
                        hot.resident(),
                        hot.uploads,
                        hot.hits,
                        hot.misses
                    );
                }
                let state = (r.at, r.history.0);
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
}
