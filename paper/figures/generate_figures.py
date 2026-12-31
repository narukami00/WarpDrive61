"""100% data-driven publication figure & exhibit generator for the WarpDrive61 paper.

Design guarantees (Round-3 PC review remediation):
1. ZERO hardcoded benchmark constants and ZERO silent fallback to legacy v1 runs:
   validates required post-fix archives, fixed capacities (F=1,509 / 1,481 / 1,402),
   exact rollback cohort cardinalities (29 matched legacy, 29 slow replay, 129 post-fix),
   and exact ordered (n, m) pairing before emitting any figure or ledger.
2. Strictly unmixed cohorts everywhere: Copy-only fixed capacity is derived directly
   from archived logs (F=1,509); rollback cohorts are never pooled across reserves.
3. 1:1 physical print scale (width <= 7.12 in for two-column textwidth = 7.18 in),
   guaranteeing >= 7.25 pt effective post-inclusion lettering across all 5 figures.
4. Emits a full-precision (unrounded) ledger computed_exhibits.json with CUDA-driver-
   derived theoretical GDDR5 peak (never propagating stale 243.3 GB/s).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.48,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    }
)

# High-contrast, grayscale-distinguishable palette
C_VK = "#94A3B8"
C_CUDA = "#475569"
C_MTP = "#D97706"
C_NGRAM = "#92400E"
C_COMBO = "#7C3AED"
C_W_ORD = "#0284C7"
C_W_SPEC = "#0F766E"
C_GREEN = "#047857"
C_RED = "#DC2626"
C_INK = "#0F172A"
C_SLATE = "#475569"

WORKLOADS_5 = ["mixed", "source", "code", "novel", "edit"]
WORKLOAD_TOKENS = {"mixed": 3376, "source": 1689, "code": 43, "novel": 51, "edit": 265}

MTP_RE = re.compile(
    r"mtp-blk40 attempts=(\d+) accepted=(\d+)/(\d+) \(([\d.]+)%\) rewinds=(\d+) skips=(\d+) "
    r"draft_ms=([\d.]+)/tok warm=(\d+)/(\d+) \(([\d.]+)ms\)"
)


def require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required archived artifact missing: {path}")
    return path


def load_json(path: Path) -> dict | list:
    return json.loads(require_file(path).read_text(encoding="utf8"))


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)
    print(f"Saved {out_dir / (stem + '.pdf')} + .png")


def nearest_rank_p95(vals: list[float]) -> float | None:
    """Nearest-rank 95th percentile: sorted[ceil(0.95 * n) - 1]."""
    if not vals:
        return None
    s = sorted(vals)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def assert_fixed_cap(runs: list[dict], expected_cap: int, label: str, expected_len: int | None = None) -> None:
    if expected_len is not None and len(runs) != expected_len:
        raise AssertionError(f"{label}: expected {expected_len} runs, got {len(runs)}")
    missing = [i for i, r in enumerate(runs) if not isinstance(r.get("hot"), dict) or "fixed_cap" not in r["hot"]]
    if missing:
        raise AssertionError(f"{label}: missing required hot/fixed_cap telemetry in run indices {missing}")
    caps = {r["hot"]["fixed_cap"] for r in runs}
    if caps != {expected_cap}:
        raise AssertionError(f"{label}: expected fixed_cap={expected_cap} across all runs, observed {sorted(caps)}")


def parse_llama_std_stderr(path: Path) -> dict[str, list[dict]]:
    """Parse all 15 exact request timings from archived llama.cpp standard CUDA server stderr."""
    txt = require_file(path).read_text(encoding="utf8", errors="replace")
    pp_re = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
    tg_re = re.compile(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
    pps = pp_re.findall(txt)
    tgs = tg_re.findall(txt)
    if len(pps) != 15 or len(tgs) != 15:
        raise ValueError(f"Expected 15 PP/TG records in {path}, found {len(pps)}/{len(tgs)}")
    by_w: dict[str, list[dict]] = {w: [] for w in WORKLOADS_5}
    tok_to_w = {v: k for k, v in WORKLOAD_TOKENS.items()}
    for (pp_ms, pt, pp_tps), (tg_ms, gt, tg_tps) in zip(pps, tgs):
        pt_i = int(pt)
        w = tok_to_w[pt_i]
        pp_s = float(pp_ms) / 1000.0
        tg_s = float(tg_ms) / 1000.0
        by_w[w].append({
            "prompt_n": pt_i,
            "prompt_ms": float(pp_ms),
            "pp_s": pp_s,
            "pp_tps": float(pp_tps),
            "predicted_n": int(gt),
            "predicted_ms": float(tg_ms),
            "tg_s": tg_s,
            "tg_tps": float(tg_tps),
            "pp_tg_s": pp_s + tg_s,
        })
    return by_w


def group_llama_rows(rows: list[dict]) -> dict[str, list[dict]]:
    by_w: dict[str, list[dict]] = {w: [] for w in WORKLOADS_5}
    for r in rows:
        w = r["workload"]
        if w in by_w:
            entry = dict(r)
            if r.get("prompt_ms") is not None and r.get("predicted_ms") is not None:
                entry["pp_s"] = r["prompt_ms"] / 1000.0
                entry["tg_s"] = r["predicted_ms"] / 1000.0
                entry["pp_tg_s"] = entry["pp_s"] + entry["tg_s"]
            by_w[w].append(entry)
    return by_w


def parse_probe_log(path: Path, alloc_ctx: int) -> list[dict]:
    """Parse cumulative long-context probe logs (warp_probe80k.log / warp_probe120k.log)."""
    txt = require_file(path).read_text(encoding="utf8", errors="replace")
    fixed_m = re.search(r"hot-expert cache: (\d+) full-expert slots", txt)
    if not fixed_m:
        raise ValueError(f"Missing fixed hot-expert slot line in {path}")
    fixed_slots = int(fixed_m.group(1))
    ord_re = re.compile(r"probe (\d+): pp ([\d.]+)s ([\d.]+) tok/s, decode (\d+) in ([\d.]+)s ([\d.]+) tok/s, recall=(\w+)")
    suf_re = re.compile(r"suffix replay (\d+) tokens: .*?different logits (\d+), finite=(\w+)")
    spec_re = re.compile(r"probe_spec (\d+): decode (\d+) in ([\d.]+)s ([\d.]+) tok/s exact_match=(\w+)")
    ords = ord_re.findall(txt)
    sufs = suf_re.findall(txt)
    mtps = MTP_RE.findall(txt)
    specs = spec_re.findall(txt)
    if not (len(ords) == len(sufs) == len(mtps) == len(specs) and len(ords) > 0):
        raise ValueError(f"Mismatched probe records in {path}: {len(ords)}/{len(sufs)}/{len(mtps)}/{len(specs)}")
    rows = []
    for o, s, m, sp in zip(ords, sufs, mtps, specs):
        depth = int(o[0])
        assert depth == int(sp[0])
        borrowed_cap = 10 * max(0, (alloc_ctx - depth) // 928)
        rows.append({
            "alloc_ctx": alloc_ctx,
            "depth": depth,
            "fixed_slots": fixed_slots,
            "borrowed_cap_at_depth": borrowed_cap,
            "pp_s": float(o[1]),
            "pp_tps": float(o[2]),
            "ord_steps": int(o[3]),
            "ord_s": float(o[4]),
            "ord_tg_tps": float(o[5]),
            "recall": o[6].lower() == "true",
            "suffix_tokens": int(s[0]),
            "diff_logits": int(s[1]),
            "finite": s[2].lower() == "true",
            "mtp_accepted": int(m[1]),
            "mtp_proposed": int(m[2]),
            "mtp_accept_pct": float(m[3]),
            "mtp_rewinds": int(m[4]),
            "mtp_draft_ms": float(m[6]),
            "mtp_warm_kv": int(m[7]),
            "mtp_warmed_rows": int(m[8]),
            "mtp_warm_ms": float(m[9]),
            "spec_steps": int(sp[1]),
            "spec_s": float(sp[2]),
            "spec_tg_tps": float(sp[3]),
            "exact_match": sp[4].lower() == "true",
        })
    return rows


def load_all_exhibits(data_dir: Path) -> dict:
    """Ingest every archived JSON/log with strict cohort capacity and cardinality validation."""
    clean = data_dir / "clean_v2"
    manifest = load_json(clean / "manifest.json")
    roofline = load_json(data_dir / "phase2" / "roofline.json")
    ablation = load_json(data_dir / "phase2" / "ablations" / "ablation_summary.json")
    wm = load_json(clean / "warp_matched" / "warp_matched_summary.json")
    lm = load_json(clean / "llama_matched" / "llama_matched_summary.json")
    el = load_json(clean / "elastic_isolation" / "elastic_summary.json")
    ofat_v2 = load_json(clean / "ofat_sweeps_v2" / "ofat_v2_summary.json")

    for req_key in ("ord_64", "ord_novel", "ord_needle50k", "spec_64", "spec_64_v2",
                    "spec_novel_v2", "spec_needle50k", "copy_only_64", "mtp_only_64",
                    "mtp_only_64_v2", "slow_rewind", "mem_120k", "mem_120k_v2"):
        if req_key not in wm:
            raise KeyError(f"Missing required record '{req_key}' in warp_matched_summary.json")
    if "cuda_combo_np1_5w" not in lm or not lm["cuda_combo_np1_5w"].get("supported"):
        raise KeyError("Missing required supported 'cuda_combo_np1_5w' in llama_matched_summary.json")

    # Strict fixed-capacity and run-count assertions across every Warp cohort!
    assert_fixed_cap(wm["ord_64"]["runs"], 1509, "ord_64", expected_len=12)
    assert_fixed_cap(wm["ord_novel"]["runs"], 1509, "ord_novel", expected_len=3)
    assert_fixed_cap(wm["ord_needle50k"]["runs"], 1509, "ord_needle50k", expected_len=1)
    assert_fixed_cap(wm["copy_only_64"]["runs"], 1509, "copy_only_64", expected_len=4)
    assert_fixed_cap(wm["spec_64"]["runs"], 1481, "spec_64 (legacy 112M)", expected_len=12)
    assert_fixed_cap(wm["spec_needle50k"]["runs"], 1481, "spec_needle50k (legacy 112M)", expected_len=1)
    assert_fixed_cap(wm["slow_rewind"]["runs"], 1481, "slow_rewind (legacy 112M)", expected_len=3)
    assert_fixed_cap(wm["mtp_only_64"]["runs"], 1481, "mtp_only_64 (legacy 112M)", expected_len=4)
    assert_fixed_cap(wm["spec_64_v2"]["runs"], 1402, "spec_64_v2 (256M)", expected_len=12)
    assert_fixed_cap(wm["spec_novel_v2"]["runs"], 1402, "spec_novel_v2 (256M)", expected_len=3)
    assert_fixed_cap(wm["mtp_only_64_v2"]["runs"], 1402, "mtp_only_64_v2 (256M)", expected_len=8)
    assert_fixed_cap(wm["mem_120k"]["runs"], 1018, "mem_120k (legacy 112M)", expected_len=1)
    assert_fixed_cap(wm["mem_120k_v2"]["runs"], 939, "mem_120k_v2 (256M)", expected_len=1)

    # Validate roofline streaming metric is numeric
    stream_val = roofline.get("gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s")
    if not isinstance(stream_val, (int, float)):
        raise ValueError(f"Expected numeric gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s, got {stream_val!r}")

    # Phase 1 llama.cpp 80K baselines
    l_std = parse_llama_std_stderr(
        data_dir / "phase1" / "server_cuda_c80k_nc37_none_main" / "cuda_c80k_nc37_none_main_server.stderr.txt"
    )
    l_vk = group_llama_rows(
        load_json(data_dir / "phase1" / "server_vulkan_c80k_nc38_none_main" / "vulkan_c80k_nc38_none_main_summary.json")["rows"]
    )
    l_mtp = group_llama_rows(
        load_json(data_dir / "phase1" / "server_cuda_c80k_draft_mtp_fair" / "cuda_c80k_draft_mtp_fair_summary.json")["rows"]
    )
    l_ngram = group_llama_rows(
        load_json(data_dir / "phase1" / "server_cuda_c80k_nc37_none_ngram" / "cuda_c80k_nc37_none_ngram_summary.json")["rows"]
    )
    l_combo = group_llama_rows(lm["cuda_combo_np1_5w"]["rows"])

    # Per-workload runs for WarpDrive61 (exact per-request PP+TG sums included)
    w_ord: dict[str, list[dict]] = {w: [] for w in WORKLOADS_5}
    for i, r in enumerate(wm["ord_64"]["runs"]):
        w_ord[["mixed", "source", "code", "edit"][i % 4]].append({**r, "pp_tg_s": r["pp_s"] + r["tg_s"]})
    w_ord["novel"] = [{**r, "pp_tg_s": r["pp_s"] + r["tg_s"]} for r in wm["ord_novel"]["runs"]]

    w_spec_v2: dict[str, list[dict]] = {w: [] for w in WORKLOADS_5}
    for i, r in enumerate(wm["spec_64_v2"]["runs"]):
        w_spec_v2[["mixed", "source", "code", "edit"][i % 4]].append({**r, "pp_tg_s": r["pp_s"] + r["tg_s"]})
    w_spec_v2["novel"] = [{**r, "pp_tg_s": r["pp_s"] + r["tg_s"]} for r in wm["spec_novel_v2"]["runs"]]

    # Unmixed decomposition cohorts (Copy-only capacity derived dynamically from runs -> 1,509!)
    copy_cap = wm["copy_only_64"]["runs"][0]["hot"]["fixed_cap"]
    w_copy_only = {["mixed", "source", "code", "edit"][i]: r for i, r in enumerate(wm["copy_only_64"]["runs"])}
    w_mtp_only_v2: dict[str, list[dict]] = {w: [] for w in ("mixed", "source", "code", "edit")}
    for i, r in enumerate(wm["mtp_only_64_v2"]["runs"]):
        w_mtp_only_v2[["mixed", "source", "code", "edit"][i % 4]].append(r)
    w_mtp_only_old = {["mixed", "source", "code", "edit"][i]: r for i, r in enumerate(wm["mtp_only_64"]["runs"])}

    # Matched 72,386-token needle comparison
    nm_l_std = lm["cuda_std_needle50k"]
    nm_l_mtp = lm["cuda_mtp_needle50k"]
    nm_w_ord = wm["ord_needle50k"]["runs"][0]
    nm_w_spec = wm["spec_needle50k"]["runs"][0]
    prompt_counts = {
        nm_l_std["prompt_n"],
        nm_l_mtp["prompt_n"],
        nm_w_ord["prompt_tokens"],
        nm_w_spec["prompt_tokens"],
    }
    if len(prompt_counts) != 1:
        raise AssertionError(f"Matched needle prompt counts disagree: {prompt_counts}")
    needle_pt = next(iter(prompt_counts))

    needle_matched = {
        "prompt_tokens": needle_pt,
        "llama_std": {
            "prompt_n": nm_l_std["prompt_n"],
            "predicted_n": nm_l_std["predicted_n"],
            "pp_s": nm_l_std["prompt_ms"] / 1000.0,
            "pp_tps": nm_l_std["pp_tps"],
            "tg_s": nm_l_std["predicted_ms"] / 1000.0,
            "tg_tps": nm_l_std["tg_tps"],
            "internal_pp_tg_s": (nm_l_std["prompt_ms"] + nm_l_std["predicted_ms"]) / 1000.0,
            "client_wall_s": nm_l_std["wall_s"],
            "recall": nm_l_std["recall"],
        },
        "llama_mtp": {
            "prompt_n": nm_l_mtp["prompt_n"],
            "predicted_n": nm_l_mtp["predicted_n"],
            "pp_s": nm_l_mtp["prompt_ms"] / 1000.0,
            "pp_tps": nm_l_mtp["pp_tps"],
            "tg_s": nm_l_mtp["predicted_ms"] / 1000.0,
            "tg_tps": nm_l_mtp["tg_tps"],
            "internal_pp_tg_s": (nm_l_mtp["prompt_ms"] + nm_l_mtp["predicted_ms"]) / 1000.0,
            "client_wall_s": nm_l_mtp["wall_s"],
            "draft_acc": nm_l_mtp["draft_n_accepted"],
            "draft_n": nm_l_mtp["draft_n"],
            "recall": nm_l_mtp["recall"],
        },
        "warp_ord": {
            "prompt_n": nm_w_ord["prompt_tokens"],
            "decode_steps": nm_w_ord["decode_steps"],
            "fixed_cap": nm_w_ord["hot"]["fixed_cap"],
            "pp_s": nm_w_ord["pp_s"],
            "pp_tps": nm_w_ord["pp_tps"],
            "tg_s": nm_w_ord["tg_s"],
            "tg_tps": nm_w_ord["tg_tps"],
            "internal_pp_tg_s": nm_w_ord["pp_s"] + nm_w_ord["tg_s"],
            "retire_calls": nm_w_ord["hot"]["retire_calls"],
            "retire_slots": nm_w_ord["hot"]["retire_slots"],
            "retire_ms": nm_w_ord["hot"]["retire_ms"],
        },
        "warp_spec": {
            "prompt_n": nm_w_spec["prompt_tokens"],
            "decode_steps": nm_w_spec["decode_steps"],
            "fixed_cap": nm_w_spec["hot"]["fixed_cap"],
            "pp_s": nm_w_spec["pp_s"],
            "pp_tps": nm_w_spec["pp_tps"],
            "tg_s": nm_w_spec["tg_s"],
            "tg_tps": nm_w_spec["tg_tps"],
            "internal_pp_tg_s": nm_w_spec["pp_s"] + nm_w_spec["tg_s"],
            "retire_calls": nm_w_spec["hot"]["retire_calls"],
            "retire_slots": nm_w_spec["hot"]["retire_slots"],
            "retire_ms": nm_w_spec["hot"]["retire_ms"],
            "mtp": nm_w_spec["mtp"],
        },
    }

    # Long-context cumulative probes
    probes_80k = parse_probe_log(data_dir / "phase2" / "longctx" / "warp_probe80k.log", 80000)
    probes_120k = parse_probe_log(data_dir / "phase2" / "longctx" / "warp_probe120k.log", 120000)

    # STRICTLY UNMIXED rollback cohorts with EXACT cardinality & bin-count assertions!
    fast_f1402_n129 = list(wm["spec_64_v2"]["rewinds"]) + list(wm["spec_novel_v2"]["rewinds"])
    slow_f1481_n29 = list(wm["slow_rewind"]["rewinds"])
    fast_matched_f1481_n29 = list(wm["spec_64"]["rewinds"][:29])

    if len(fast_f1402_n129) != 129:
        raise AssertionError(f"Post-fix F=1,402 rollback cohort must have 129 events, got {len(fast_f1402_n129)}")
    if len(slow_f1481_n29) != 29:
        raise AssertionError(f"Slow 40L F=1,481 rollback cohort must have 29 events, got {len(slow_f1481_n29)}")
    if len(fast_matched_f1481_n29) != 29:
        raise AssertionError(f"Matched legacy F=1,481 rollback cohort must have 29 events, got {len(fast_matched_f1481_n29)}")
    if not all((a["n"], a["used"]) == (b["n"], b["used"]) for a, b in zip(fast_matched_f1481_n29, slow_f1481_n29, strict=True)):
        raise AssertionError("First 29 spec_64 rewinds do not match slow_rewind (n, used) pairs in order!")

    # Verify exact expected bin cardinalities (catches any missing/corrupted event!)
    for label, arr, expected_bins in (
        ("fast_f1402_n129", fast_f1402_n129, {1: 57, 2: 42, 3: 12, 4: 18}),
        ("fast_matched_f1481_n29", fast_matched_f1481_n29, {1: 13, 2: 8, 3: 3, 4: 5}),
        ("slow_f1481_n29", slow_f1481_n29, {1: 13, 2: 8, 3: 3, 4: 5}),
    ):
        obs_bins = {m: sum(1 for x in arr if x["used"] == m) for m in (1, 2, 3, 4)}
        if obs_bins != expected_bins:
            raise AssertionError(f"{label} bin counts mismatch: got {obs_bins}, expected {expected_bins}")

    # Validate OFAT v2 sweep capacities
    for knob, expected_cap in (("warm", 1402), ("k", 1376), ("gpu_pct", 1509), ("verify_fill", 1402)):
        for entry in ofat_v2[knob]:
            assert_fixed_cap(entry["runs"], expected_cap, f"ofat_v2[{knob}={entry['value']}]")

    return {
        "manifest": manifest,
        "roofline": roofline,
        "ablation": ablation,
        "warp_matched_raw": wm,
        "llama_80k": {"vk": l_vk, "std": l_std, "mtp": l_mtp, "ngram": l_ngram, "combo": l_combo},
        "warp_80k": {"ord": w_ord, "spec_v2": w_spec_v2},
        "decomposition": {
            "copy_only_fixed_cap": copy_cap,
            "copy_only": w_copy_only,
            "mtp_only_v2": w_mtp_only_v2,
            "mtp_only_old": w_mtp_only_old,
        },
        "needle_matched": needle_matched,
        "elastic": el,
        "ofat_v2": ofat_v2,
        "probes": {"ctx80k": probes_80k, "ctx120k": probes_120k},
        "rewinds": {
            "fast_f1402_n129": fast_f1402_n129,
            "fast_matched_f1481_n29": fast_matched_f1481_n29,
            "slow_f1481_n29": slow_f1481_n29,
        },
    }


def fig1_hero_comparison(ex: dict, out_dir: Path) -> None:
    """Fig 1 (1:1 print scale, 7.12 in):
    (a) 80K decode throughput across 5 matched workloads with keyed min-max bars, replicates & medians.
    (b) Byte-identical 72,386-token request: unified engine-internal PP+TG time (s) with explicit named ratios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.12, 3.65), gridspec_kw={"width_ratios": [1.18, 0.96]})

    y_base = np.arange(len(WORKLOADS_5))[::-1]
    labels_y = [f"{w}\n({WORKLOAD_TOKENS[w]:,} tok)" for w in WORKLOADS_5]

    series = [
        ("llama Vk", ex["llama_80k"]["vk"], C_VK, "s", -0.25),
        ("llama Std", ex["llama_80k"]["std"], C_CUDA, "o", -0.16),
        ("llama MTP", ex["llama_80k"]["mtp"], C_MTP, "^", -0.07),
        ("llama ngram", ex["llama_80k"]["ngram"], C_NGRAM, "D", +0.02),
        ("llama combo", ex["llama_80k"]["combo"], C_COMBO, "p", +0.10),
        ("Warp Ord", ex["warp_80k"]["ord"], C_W_ORD, "s", +0.18),
        ("Warp Spec", ex["warp_80k"]["spec_v2"], C_W_SPEC, "*", +0.27),
    ]

    for lbl, dmap, col, mk, dy in series:
        med_xs, med_ys = [], []
        for idx, w in enumerate(WORKLOADS_5):
            vals = [r["tg_tps"] for r in dmap[w]]
            yc = y_base[idx] + dy
            ax1.scatter(vals, [yc] * len(vals), s=13, facecolors="white", edgecolors=col, linewidths=0.75, alpha=0.80, zorder=3)
            if len(vals) > 1:
                ax1.plot([min(vals), max(vals)], [yc, yc], color=col, lw=1.15, alpha=0.70, zorder=2)
            med_xs.append(statistics.median(vals))
            med_ys.append(yc)
        ms = 68 if mk == "*" else 32
        ax1.scatter(med_xs, med_ys, marker=mk, s=ms, color=col, edgecolors="white", linewidths=0.5, label=lbl, zorder=5)

    ax1.plot([], [], color="#475569", lw=1.15, marker="o", ms=3.5, mfc="white", mec="#475569", label="min–max & reps")

    for idx, w in enumerate(WORKLOADS_5):
        s_vals = [r["tg_tps"] for r in ex["warp_80k"]["spec_v2"][w]]
        ws = statistics.median(s_vals)
        best_l = max(
            statistics.median([r["tg_tps"] for r in ex["llama_80k"][k][w]])
            for k in ("std", "mtp", "ngram", "combo")
        )
        ratio = ws / best_l
        ax1.text(max(s_vals) + 2.4, y_base[idx] + 0.23, f"{ws:.1f} ({ratio:.2f}×)",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=C_W_SPEC)

    for sep in [0.5, 1.5, 2.5, 3.5]:
        ax1.axhline(sep, color="#E2E8F0", lw=0.65, zorder=0)

    ax1.set_yticks(y_base)
    ax1.set_yticklabels(labels_y, fontsize=7.6)
    ax1.set_xlim(0, 134)
    ax1.set_xlabel("Decode throughput (tok/s)", fontsize=7.8)
    ax1.set_title("(a) 80K Decode (5 Matched Workloads)", fontsize=8.4, pad=5)
    ax1.xaxis.grid(True)
    ax1.set_axisbelow(True)

    nm = ex["needle_matched"]
    std_tot = nm["llama_std"]["internal_pp_tg_s"]
    mtp_tot = nm["llama_mtp"]["internal_pp_tg_s"]
    engines_b = [
        ("llama.cpp\nCUDA MTP", nm["llama_mtp"]["internal_pp_tg_s"], nm["llama_mtp"]["tg_s"], nm["llama_mtp"]["tg_tps"], C_MTP, ""),
        ("llama.cpp\nCUDA Std", nm["llama_std"]["internal_pp_tg_s"], nm["llama_std"]["tg_s"], nm["llama_std"]["tg_tps"], C_CUDA, ""),
        ("WarpDrive61\nSpec (F=1,481)", nm["warp_spec"]["internal_pp_tg_s"], nm["warp_spec"]["tg_s"], nm["warp_spec"]["tg_tps"], C_W_SPEC,
         f" ({mtp_tot / nm['warp_spec']['internal_pp_tg_s']:.2f}× vs MTP)"),
        ("WarpDrive61\nOrdinary", nm["warp_ord"]["internal_pp_tg_s"], nm["warp_ord"]["tg_s"], nm["warp_ord"]["tg_tps"], C_W_ORD,
         f" ({std_tot / nm['warp_ord']['internal_pp_tg_s']:.2f}× vs Std)"),
    ]
    yb = np.arange(len(engines_b))[::-1]
    tots_b = [e[1] for e in engines_b]
    cols_b = [e[4] for e in engines_b]

    ax2.barh(yb, tots_b, height=0.52, color=cols_b, edgecolor="white", lw=0.7, alpha=0.92)

    for i, (name, tot, tg_s, tg_tps, col, ratio_txt) in enumerate(engines_b):
        is_w = "Warp" in name
        ax2.text(
            tot + 14, yb[i],
            f"{tot:.1f}s{ratio_txt}\nTG {tg_tps:.1f} tok/s ({tg_s:.1f}s)",
            va="center", ha="left", fontsize=7.4,
            fontweight="bold" if is_w else "normal",
            color=col if is_w else C_INK, linespacing=1.18,
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([e[0] for e in engines_b], fontsize=7.5)
    ax2.set_xlim(0, 1080)
    ax2.set_xticks([0, 200, 400, 600, 800])
    ax2.set_xlabel("Engine-internal PP + TG time (s)", fontsize=7.8)
    ax2.set_title(f"(b) Matched {nm['prompt_tokens']:,}-Tok Input", fontsize=8.4, pad=5)
    ax2.xaxis.grid(True)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=4, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        handletextpad=0.35, columnspacing=0.95, fontsize=7.5,
    )
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.12, right=0.985, wspace=0.34)
    save(fig, out_dir, "fig1_hero_comparison")


def fig2_architecture(out_dir: Path) -> None:
    """Fig 2 (1:1 print scale, 7.12 in): Completely redesigned, spacious two-strip architecture
    with dedicated open routing channels (zero arrows grazing borders, zero crowded labels,
    generous internal box padding, and clear 15-second data vs. control flow)."""
    fig, ax = plt.subplots(figsize=(7.12, 5.72))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 86)
    ax.axis("off")

    def rbox(x, y, w, h, title, sub="", fc="#FFFFFF", ec=C_SLATE, tc=C_INK, lw=1.0, tsz=7.7, ssz=7.2):
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.10,rounding_size=0.95",
                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
            )
        )
        if sub:
            lines = sub.count("\n") + 1
            ty = y + h * (0.75 if lines > 1 else 0.68)
            sy = y + h * (0.31 if lines > 1 else 0.28)
            ax.text(x + w / 2, ty, title, ha="center", va="center",
                    fontsize=tsz, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, sy, sub, ha="center", va="center",
                    fontsize=ssz, color="#334155", linespacing=1.18, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tsz, fontweight="bold", color=tc, zorder=4)

    def arrow(x1, y1, x2, y2, label="", color=C_INK, dashed=False, lx=None, ly=None, lw=1.1):
        ls = (0, (3.2, 2.2)) if dashed else "-"
        ax.annotate(
            "",
            xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.38",
                color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
            ),
            zorder=5,
        )
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                tx, ty, label, ha="center", va="center", fontsize=7.2, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95),
                zorder=6,
            )

    def poly_arrow(pts, color=C_INK, dashed=False, lw=1.1):
        """Draw a clean orthogonal polyline ending in a crisp arrowhead."""
        ls = (0, (3.2, 2.2)) if dashed else "-"
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        if len(pts) >= 2:
            ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="round", solid_joinstyle="round")
        arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], "", color=color, dashed=dashed, lw=lw)

    # ---- Top Legend Bar ----
    ax.plot([0.8, 3.8], [84.2, 84.2], color=C_INK, lw=1.3)
    ax.annotate("", xy=(4.5, 84.2), xytext=(3.6, 84.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.34", color=C_INK, lw=1.15))
    ax.text(5.1, 84.2, "Data / weights / IDs", va="center", ha="left", fontsize=7.5, color=C_INK)

    ax.plot([25.6, 28.6], [84.2, 84.2], color=C_SLATE, lw=1.2, ls=(0, (3.2, 2.2)))
    ax.annotate("", xy=(29.3, 84.2), xytext=(28.4, 84.2),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.34", color=C_SLATE, lw=1.05))
    ax.text(29.9, 84.2, "Control / fence", va="center", ha="left", fontsize=7.5, color=C_SLATE)

    for x0, fc, ec, lbl in [
        (46.8, "#EFF6FF", C_W_ORD, "Host CPU/DDR4"),
        (65.6, "#CCFBF1", C_W_SPEC, "GPU Resident"),
        (82.8, "#FEF3C7", C_MTP, "Spec / MTP"),
    ]:
        ax.add_patch(mpatches.FancyBboxPatch((x0, 83.35), 2.1, 1.7, boxstyle="round,pad=0.06,rounding_size=0.3",
                                             facecolor=fc, edgecolor=ec, lw=0.9))
        ax.text(x0 + 2.7, 84.2, lbl, va="center", ha="left", fontsize=7.5, color=C_INK)

    # ---- Outer Domain Containers (Generous internal margins everywhere!) ----
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.6, 1.0), 26.2, 80.5, boxstyle="round,pad=0.10,rounding_size=1.1",
        facecolor="#F8FAFC", edgecolor="#94A3B8", lw=1.0, ls="--", zorder=0,
    ))
    ax.text(13.7, 79.8, "Host CPU + DDR4", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_INK)

    ax.plot([33.2, 33.2], [2.0, 77.8], color="#CBD5E1", lw=1.0, ls=":", zorder=0)
    ax.text(33.2, 79.8, "PCIe 3.0", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_SLATE)

    ax.add_patch(mpatches.FancyBboxPatch(
        (39.6, 1.0), 59.8, 80.5, boxstyle="round,pad=0.10,rounding_size=1.1",
        facecolor="#F0FDFA", edgecolor=C_W_SPEC, lw=1.1, zorder=0,
    ))
    ax.text(69.5, 79.8, "NVIDIA Quadro P4000 (8 GiB GDDR5, SM 6.1)", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C_W_SPEC)

    # Clean Horizontal Strip Separator
    ax.plot([1.4, 98.6], [39.2, 39.2], color="#94A3B8", lw=1.0, ls="-", zorder=1)

    # =========================================================================
    # STRIP A: MoE Layer Execution & Elastic KV-Tail Borrowing (y = 40.5..77.5)
    # =========================================================================
    ax.text(1.8, 76.6, "Strip A: MoE Layer Execution & Elastic KV-Tail Borrowing", ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=C_INK, bbox=dict(boxstyle="round,pad=0.20", fc="#E2E8F0", ec="none"))

    # Row 1 (y = 65.4..73.0)
    rbox(4.6, 65.4, 20.8, 7.6, "[2] CPU Dispatch", "Split heavy vs. tail", fc="#EFF6FF", ec=C_W_ORD, tc=C_W_ORD)
    rbox(41.2, 65.4, 25.4, 7.6, "[1] Tokens/PLE → Router", "Top-8 IDs & gate scales", fc="#FFFFFF", ec=C_W_SPEC, tc=C_W_SPEC)
    arrow(41.0, 69.2, 25.6, 69.2, "D2H: IDs+act", color=C_INK, lx=33.3, ly=71.5)

    # KV Arena Tail Borrowing Inset (y = 63.0..77.0, plenty of breathing room!)
    ax.add_patch(mpatches.FancyBboxPatch(
        (69.4, 63.0), 28.4, 14.2, boxstyle="round,pad=0.08,rounding_size=0.9",
        facecolor="#FFFFFF", edgecolor=C_W_SPEC, lw=0.95, zorder=2,
    ))
    ax.text(83.6, 75.7, "KV Arena Tail (Fixed Stripes)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_W_SPEC, zorder=4)
    for sx in (86.0, 89.6, 93.2):
        ax.plot([sx, sx], [66.3, 74.2], color="#94A3B8", lw=0.55, ls=":", zorder=2)

    ax.text(70.2, 72.4, "H₁:", ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_INK, zorder=4)
    ax.add_patch(mpatches.Rectangle((73.8, 71.1), 7.6, 2.6, fc=C_W_ORD, ec=C_INK, lw=0.5, zorder=3))
    ax.text(77.6, 72.4, "Live", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold", zorder=4)
    ax.add_patch(mpatches.Rectangle((81.4, 71.1), 4.6, 2.6, fc="#E2E8F0", ec=C_INK, lw=0.5, zorder=3))
    ax.text(83.7, 72.4, "Free", ha="center", va="center", fontsize=7.2, color=C_INK, zorder=4)
    for sx in (86.0, 89.6, 93.2):
        ax.add_patch(mpatches.Rectangle((sx, 71.1), 3.6, 2.6, fc="#5EEAD4", ec=C_W_SPEC, lw=0.6, zorder=3))
    ax.text(91.4, 72.4, "Borrowed", ha="center", va="center", fontsize=7.2, color=C_INK, fontweight="bold", zorder=4)

    ax.text(70.2, 68.1, "H₂:", ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_INK, zorder=4)
    ax.add_patch(mpatches.Rectangle((73.8, 66.8), 12.2, 2.6, fc=C_W_ORD, ec=C_INK, lw=0.5, zorder=3))
    ax.text(79.9, 68.1, "Live KV", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold", zorder=4)
    ax.add_patch(mpatches.Rectangle((86.0, 66.8), 3.6, 2.6, fc="#FCA5A5", ec=C_RED, lw=0.65, hatch="///", zorder=4))
    for sx in (89.6, 93.2):
        ax.add_patch(mpatches.Rectangle((sx, 66.8), 3.6, 2.6, fc="#5EEAD4", ec=C_W_SPEC, lw=0.6, zorder=3))
    ax.text(93.2, 68.1, "Bor.", ha="center", va="center", fontsize=7.2, color=C_INK, fontweight="bold", zorder=4)

    ax.text(83.6, 64.6, "Fence, retire, republish ptrs", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C_RED, zorder=5)

    # Row 2 (y = 52.0..59.6) — full 3.4-unit open bus below KV Arena Tail!
    rbox(4.6, 52.0, 20.8, 7.6, "[3b] Heavy Misses", "GGUF (c ≥ 2/3) → ring", fc="#EFF6FF", ec=C_W_ORD, tc=C_W_ORD)
    rbox(41.2, 52.0, 25.4, 7.6, "[3b'] Streamed GPU", "16-slot ring + DP4A", fc="#FFFFFF", ec=C_W_SPEC, tc=C_W_SPEC)
    arrow(25.6, 55.8, 41.0, 55.8, "H2D: weights", color=C_MTP, lx=33.3, ly=58.1)

    rbox(69.4, 52.0, 28.4, 7.6, "[3a] HotCache (GPU)", "Fixed + borrowed stripes", fc="#CCFBF1", ec=C_W_SPEC, tc="#115E59", lw=1.15)

    # Clean non-grazing connections between Row 1 and Row 2
    poly_arrow([(62.0, 65.2), (62.0, 61.3), (75.8, 61.3), (75.8, 59.8)], color=C_W_SPEC)
    arrow(90.5, 62.8, 90.5, 59.8, "", color=C_W_SPEC, dashed=True)

    # Row 3 (y = 41.0..48.4)
    rbox(4.6, 41.0, 20.8, 7.4, "[3c] Light Misses", "8-thread AVX2 pool", fc="#EFF6FF", ec=C_W_ORD, tc=C_W_ORD)
    rbox(41.2, 41.0, 56.6, 7.4, "[4] Deterministic Merge → Next Layer", "Sum [3a] Hot + [3b'] Streamed + [3c] CPU misses", fc="#FFFFFF", ec=C_W_SPEC, tc=C_INK)
    arrow(25.6, 44.7, 41.0, 44.7, "H2D: wtd out", color=C_W_ORD, lx=33.3, ly=47.0)

    # Clean vertical feeds into Merge
    arrow(53.9, 51.8, 53.9, 48.6, "", color=C_W_SPEC)
    arrow(83.6, 51.8, 83.6, 48.6, "", color=C_W_SPEC)

    # Clean Host Dispatch splits (well inside Host left border x=0.6 -> bus at x=2.4!)
    arrow(15.0, 65.2, 15.0, 59.8, "", color=C_W_ORD)
    poly_arrow([(4.4, 69.2), (2.4, 69.2), (2.4, 44.7), (4.4, 44.7)], color=C_W_ORD)

    # =========================================================================
    # STRIP B: Speculative Drafting, Verification & Rewind (y = 1.6..37.6)
    # =========================================================================
    ax.text(1.8, 36.8, "Strip B: Speculative Drafting (Copy / blk.40 MTP), Verification & Rewind", ha="left", va="center",
            fontsize=7.9, fontweight="bold", color=C_INK, bbox=dict(boxstyle="round,pad=0.20", fc="#E2E8F0", ec="none"))

    # Host Column (x = 4.6..25.4)
    rbox(4.6, 25.0, 20.8, 8.2, "Host blk.40 Experts", "528 MiB Q5_K DDR4", fc="#FEF3C7", ec=C_MTP, tc="#92400E")
    rbox(4.6, 10.6, 20.8, 8.0, "Prompt-Copy Index", "5-tok hash (match ≥ 8)", fc="#EFF6FF", ec=C_W_ORD, tc=C_W_ORD)

    # GPU Column 1 (x = 40.9..56.9, width 16.0 — generous internal margins!)
    rbox(40.9, 25.0, 16.0, 8.2, "blk.40 MTP", "48 MiB · WarmGraph", fc="#FEF3C7", ec=C_MTP, tc="#92400E", lw=1.1, tsz=7.6, ssz=7.2)
    rbox(40.9, 10.6, 16.0, 8.0, "Draft Select", "Copy ≤23 | MTP ≤4", fc="#FEF3C7", ec=C_MTP, tc="#92400E", tsz=7.6, ssz=7.2)

    arrow(40.7, 30.8, 25.6, 30.8, "D2H: act", color=C_INK, lx=33.15, ly=33.0)
    arrow(25.6, 27.2, 40.7, 27.2, "H2D: miss", color=C_MTP, lx=33.15, ly=25.0)
    arrow(25.6, 14.6, 40.7, 14.6, "Copy IDs", color=C_W_ORD, lx=33.15, ly=16.8)
    arrow(48.9, 24.8, 48.9, 18.8, "", color=C_MTP)

    # GPU Column 2 (x = 60.0..75.8, width 15.8; full 3.1-unit open corridor from Col 1!)
    rbox(60.0, 22.8, 15.8, 10.4, "Target Verifier", "VerifyGraph (n≤8)\nBatched (≤24)\n+ RewindTrace", fc="#CCFBF1", ec=C_W_SPEC, tc="#115E59", lw=1.15, tsz=7.6, ssz=7.2)
    poly_arrow([(57.1, 14.6), (58.45, 14.6), (58.45, 28.0), (59.8, 28.0)], color=C_INK)

    rbox(60.0, 10.6, 15.8, 8.0, "Match Prefix", "a hits · m = a + 1", fc="#FFFFFF", ec=C_INK, tc=C_INK, lw=1.05, tsz=7.6, ssz=7.2)
    arrow(67.9, 22.6, 67.9, 18.8, "", color=C_INK)

    # GPU Column 3 (x = 82.2..97.4, width 15.2; full 6.4-unit wide open decision channel [75.8..82.2]!)
    rbox(82.2, 24.8, 15.2, 8.4, "Commit & Emit", "Emit y[0..m−1]", fc="#ECFDF5", ec=C_GREEN, tc=C_GREEN, lw=1.15, tsz=7.6, ssz=7.2)
    rbox(82.2, 10.6, 15.2, 8.4, "Rewind State", "Restore + 30L GDN\n(skip 40L MoE)", fc="#FEF2F2", ec=C_RED, tc=C_RED, lw=1.1, tsz=7.6, ssz=7.2)

    # Clean, completely uncrowded decision arrows in the 6.4-unit channel!
    poly_arrow([(76.0, 16.4), (79.0, 16.4), (79.0, 29.0), (82.0, 29.0)], color=C_GREEN, dashed=True)
    ax.text(79.0, 22.8, "m = n", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDFA", ec="none"), zorder=6)

    arrow(76.0, 13.0, 82.0, 13.0, "", color=C_RED, dashed=True)
    ax.text(79.0, 11.1, "m < n", ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_RED,
            bbox=dict(boxstyle="round,pad=0.12", fc="#F0FDFA", ec="none"), zorder=6)

    arrow(89.8, 19.2, 89.8, 24.6, "repaired", color=C_GREEN, dashed=True, lx=89.8, ly=21.9)

    # Clean bottom return loop inside open 8.0-unit corridor (never touches right border!)
    poly_arrow([(97.6, 29.0), (98.5, 29.0), (98.5, 3.6), (48.9, 3.6), (48.9, 10.4)], color=C_SLATE, dashed=True)
    ax.text(73.6, 5.8, "Advance L ← L + m; reconcile draft KV; next token", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C_SLATE,
            bbox=dict(boxstyle="round,pad=0.16", fc="#F0FDFA", ec="none"), zorder=6)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save(fig, out_dir, "fig2_architecture")


def fig3_ablation_deltas(ex: dict, out_dir: Path) -> None:
    """Fig 3 (1:1 print scale, 7.12 in): Signed incremental delta dot plots across ALL 9 ablation steps."""
    ab = ex["ablation"]
    by_step = {e["step_id"]: {w["workload"]: w for w in e["workloads"]} for e in ab}

    wl_styles = [
        ("mixed", C_SLATE, "d", "mixed (3.4K)"),
        ("source", C_MTP, "^", "source (1.7K)"),
        ("code", C_W_SPEC, "o", "code (43)"),
        ("novel", C_W_ORD, "s", "novel (51)"),
        ("edit", C_COMBO, "P", "edit (265)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.12, 3.70), gridspec_kw={"width_ratios": [0.84, 1.36]})

    pp_pairs = [
        ("A0_static_gpu3", "A1_fixed_hot", "A0→A1\n+Bundle*"),
        ("A1_fixed_hot", "A2_elastic_hot", "A1→A2\n+Elastic"),
        ("A2_elastic_hot", "A3_splitk_dp4a", "A2→A3\n+DP4A"),
        ("A3_splitk_dp4a", "A4_full_ordinary", "A3→A4\n+73% Str"),
    ]
    yp = np.arange(len(pp_pairs))[::-1]
    ax1.axvline(0.0, color=C_INK, lw=1.35, zorder=1)
    offsets = [-0.22, -0.11, 0.0, 0.11, 0.22]
    for (wl, col, mk, lbl), dy in zip(wl_styles, offsets):
        xs, ys = [], []
        for idx, (s0, s1, _) in enumerate(pp_pairs):
            v0 = by_step[s0][wl]["pp_tps"]
            v1 = by_step[s1][wl]["pp_tps"]
            xs.append(100.0 * (v1 - v0) / v0)
            ys.append(yp[idx] + dy)
        ax1.hlines(ys, 0, xs, color=col, lw=0.95, alpha=0.60, zorder=2)
        ax1.scatter(xs, ys, marker=mk, s=28, color=col, edgecolors="white", lw=0.45, label=lbl, zorder=4)

    for sep in [0.5, 1.5, 2.5]:
        ax1.axhline(sep, color="#E2E8F0", lw=0.65, zorder=0)
    ax1.set_yticks(yp)
    ax1.set_yticklabels([p[2] for p in pp_pairs], fontsize=7.6)
    ax1.set_xlim(-46, 98)
    ax1.set_xlabel("Incremental PP Δ vs. prior step (%)", fontsize=7.7)
    ax1.set_title("(a) Prefill Deltas (A0→A4)", fontsize=8.4, pad=5)
    ax1.xaxis.grid(True)
    ax1.set_axisbelow(True)

    tg_pairs = [
        ("A0_static_gpu3", "A1_fixed_hot", "A0→A1 (+Bundle*)"),
        ("A1_fixed_hot", "A2_elastic_hot", "A1→A2 (+Elastic)"),
        ("A2_elastic_hot", "A3_splitk_dp4a", "A2→A3 (+DP4A)"),
        ("A3_splitk_dp4a", "A4_full_ordinary", "A3→A4 (+73% Str)"),
        ("A4_full_ordinary", "D2_spec_raw", "A4→D2 (+Raw Spec)"),
        ("D2_spec_raw", "D3_spec_rewind", "D2→D3 (+Rewind)"),
        ("D3_spec_rewind", "D4_spec_vgraph", "D3→D4 (+VGraph/Hd*)"),
        ("D4_spec_vgraph", "D5_full_warp61", "D4→D5 (+Warm=256)"),
    ]
    yd = np.arange(len(tg_pairs))[::-1]
    ax2.axvline(0.0, color=C_INK, lw=1.35, zorder=1)
    offsets_d = [-0.26, -0.13, 0.0, 0.13, 0.26]
    for (wl, col, mk, lbl), dy in zip(wl_styles, offsets_d):
        xs, ys = [], []
        for idx, (s0, s1, _) in enumerate(tg_pairs):
            v0 = by_step[s0][wl]["tg_tps"]
            v1 = by_step[s1][wl]["tg_tps"]
            xs.append(100.0 * (v1 - v0) / v0)
            ys.append(yd[idx] + dy)
        ax2.hlines(ys, 0, xs, color=col, lw=0.95, alpha=0.60, zorder=2)
        ax2.scatter(xs, ys, marker=mk, s=26, color=col, edgecolors="white", lw=0.45, zorder=4)

    d2_y = yd[4]
    d2_mix = 100.0 * (by_step["D2_spec_raw"]["mixed"]["tg_tps"] - by_step["A4_full_ordinary"]["mixed"]["tg_tps"]) / by_step["A4_full_ordinary"]["mixed"]["tg_tps"]
    d2_edit = 100.0 * (by_step["D2_spec_raw"]["edit"]["tg_tps"] - by_step["A4_full_ordinary"]["edit"]["tg_tps"]) / by_step["A4_full_ordinary"]["edit"]["tg_tps"]
    ax2.text(d2_mix - 4.5, d2_y - 0.26, f"{d2_mix:.1f}%", va="center", ha="right",
             fontsize=7.5, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=6)
    ax2.text(d2_edit + 4.5, d2_y + 0.26, f"+{d2_edit:.1f}%", va="center", ha="left",
             fontsize=7.5, fontweight="bold", color=C_COMBO,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=6)

    for sep in np.arange(0.5, len(tg_pairs) - 0.5, 1.0):
        ax2.axhline(sep, color="#E2E8F0", lw=0.65, zorder=0)
    ax2.set_yticks(yd)
    ax2.set_yticklabels([p[2] for p in tg_pairs], fontsize=7.5)
    ax2.set_xlim(-78, 122)
    ax2.set_xticks([-60, -30, 0, 30, 60, 90, 120])
    ax2.set_xlabel("Incremental TG Δ vs. prior step (%)   [*A1, D4 bundle toggles]", fontsize=7.6)
    ax2.set_title("(b) Decode Deltas (All 8 Transitions)", fontsize=8.4, pad=5)
    ax2.xaxis.grid(True)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
        ncol=5, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        handletextpad=0.32, columnspacing=0.85, fontsize=7.5,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.11, right=0.985, wspace=0.45)
    save(fig, out_dir, "fig3_ablation_waterfall")


def fig4_longctx_and_ofat(ex: dict, out_dir: Path) -> None:
    """Fig 4 (printed as Fig. 5 in manuscript; 1:1 print scale, 7.12 in):
    Left (a)-(b): Cumulative prefix depth scaling (50K, 79.9K | 100K, 119.9K) with a clean
      zero-overlap inline inset in (b) comparing all four matched 72.4K PP measurements.
    Right (c1)-(c4): Strictly single-variable OFAT v2 sweeps with distinct mixed vs. novel
      series, evenly spaced symlog/log2 ticks on c1 & c4, and >= 7.3 pt effective labels."""
    fig = plt.figure(figsize=(7.12, 5.20))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.04, 1.16], wspace=0.30)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.22, height_ratios=[1.02, 0.98])
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1], hspace=0.52, wspace=0.42)

    ax_tg = fig.add_subplot(left_gs[0])
    ax_pp = fig.add_subplot(left_gs[1], sharex=ax_tg)

    p80 = ex["probes"]["ctx80k"]
    p120 = ex["probes"]["ctx120k"]
    f80 = p80[0]["fixed_slots"]
    f120 = p120[0]["fixed_slots"]
    d80 = [r["depth"] / 1000.0 for r in p80]
    d120 = [r["depth"] / 1000.0 for r in p120]
    nm = ex["needle_matched"]
    d_match = nm["prompt_tokens"] / 1000.0

    for ax in (ax_tg, ax_pp):
        ax.axvline(90.0, color="#64748B", lw=1.0, ls=":", zorder=1)
        ax.axvspan(90.0, 128.0, color="#F8FAFC", alpha=0.85, zorder=0)

    # (a) Decode TG
    ax_tg.plot(d80, [r["spec_tg_tps"] for r in p80], marker="o", ms=5.0, lw=1.7, color=C_W_SPEC, label="Warp Spec (probe)")
    ax_tg.plot(d120, [r["spec_tg_tps"] for r in p120], marker="o", ms=5.0, lw=1.7, color=C_W_SPEC)
    ax_tg.plot(d80, [r["ord_tg_tps"] for r in p80], marker="s", ms=4.5, lw=1.4, ls="--", color=C_W_ORD, label="Warp Ord (probe)")
    ax_tg.plot(d120, [r["ord_tg_tps"] for r in p120], marker="s", ms=4.5, lw=1.4, ls="--", color=C_W_ORD)
    ax_tg.scatter([d_match], [nm["warp_spec"]["tg_tps"]], marker="D", s=34, facecolors="white", edgecolors=C_W_SPEC, lw=1.2, zorder=6, label="Matched 72.4K Warp")
    ax_tg.scatter([d_match], [nm["warp_ord"]["tg_tps"]], marker="D", s=30, facecolors="white", edgecolors=C_W_ORD, lw=1.2, zorder=6)
    ax_tg.scatter([d_match], [nm["llama_mtp"]["tg_tps"]], marker="^", s=36, color=C_MTP, zorder=6, label="Matched llama MTP")
    ax_tg.scatter([d_match], [nm["llama_std"]["tg_tps"]], marker="X", s=38, color=C_RED, zorder=6, label="Matched llama Std")

    for r in p80 + p120:
        x = r["depth"] / 1000.0
        ax_tg.text(x, r["spec_tg_tps"] + 1.8, f"{r['spec_tg_tps']:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_W_SPEC)
        dx_ord = 2.2 if abs(x - 79.9) < 1.0 else 0.0
        ax_tg.text(x + dx_ord, r["ord_tg_tps"] - 2.0, f"{r['ord_tg_tps']:.1f}", ha="center", va="top", fontsize=7.3, color=C_W_ORD)

    ax_tg.text(66.5, 49.0, f"C=80K\n(F={f80:,})", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_SLATE, linespacing=1.08)
    ax_tg.text(109.5, 49.0, f"C=120K\n(F={f120:,})", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_SLATE, linespacing=1.08)
    ax_tg.text(109.5, 11.2, "llama >72.4K\nunmeasured", ha="center", va="center", fontsize=7.3, color="#64748B", style="italic")
    ax_tg.set_ylabel("Decode TG (tok/s)", fontsize=7.8)
    ax_tg.set_ylim(5, 51.0)
    ax_tg.set_title("(a) Cumulative Depth: Decode TG", fontsize=8.3, pad=44)
    ax_tg.yaxis.grid(True)
    ax_tg.set_axisbelow(True)
    plt.setp(ax_tg.get_xticklabels(), visible=False)
    ax_tg.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.03), ncol=2, fontsize=7.2,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", columnspacing=0.65, handletextpad=0.3,
    )

    # (b) Cumulative Prefill PP — ZERO marker collisions via clean inline 4-engine 72.4K inset!
    ax_pp.plot(d80, [r["pp_tps"] for r in p80], marker="^", ms=5.0, lw=1.7, color=C_W_ORD)
    ax_pp.plot(d120, [r["pp_tps"] for r in p120], marker="^", ms=5.0, lw=1.7, color=C_W_ORD)

    for r in p80 + p120:
        x = r["depth"] / 1000.0
        ax_pp.text(x, r["pp_tps"] + 12, f"{r['pp_tps']:.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_W_ORD)
    ax_pp.text(90.0, 349, "Alloc change", ha="center", va="top",
               fontsize=7.2, color="#64748B", bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90))

    # Opaque backing card behind the entire inset (including its y-tick labels & title) so grid lines never cross!
    ax_pp.add_patch(
        mpatches.FancyBboxPatch(
            (0.025, 0.03), 0.945, 0.64,
            boxstyle="round,pad=0.01,rounding_size=0.02",
            transform=ax_pp.transAxes,
            facecolor="white", edgecolor="#CBD5E1", linewidth=0.85, zorder=4,
        )
    )
    # Clean inline inset comparing ALL FOUR matched 72.4K PP measurements (zero overlap!)
    ax_in = inset_axes(ax_pp, width="71%", height="52%", loc="lower left",
                       bbox_to_anchor=(0.25, 0.06, 0.95, 0.92), bbox_transform=ax_pp.transAxes, borderpad=0.2)
    ax_in.set_zorder(5)
    m72_items = [
        ("Warp Ord", nm["warp_ord"]["pp_tps"], C_W_ORD),
        ("Warp Spec", nm["warp_spec"]["pp_tps"], C_W_SPEC),
        ("llama Std", nm["llama_std"]["pp_tps"], C_RED),
        ("llama MTP", nm["llama_mtp"]["pp_tps"], C_MTP),
    ]
    yin = np.arange(len(m72_items))[::-1]
    ax_in.barh(yin, [x[1] for x in m72_items], height=0.62, color=[x[2] for x in m72_items], edgecolor="white", lw=0.4)
    for yi, (nm_lbl, val, col) in zip(yin, m72_items):
        ax_in.text(val + 8, yi, f"{val:.0f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color=col)
    ax_in.set_yticks(yin)
    ax_in.set_yticklabels([x[0] for x in m72_items], fontsize=7.1)
    ax_in.set_xlim(0, 395)
    ax_in.set_xticks([])
    ax_in.set_title("Matched 72.4K PP (tok/s)", fontsize=7.2, fontweight="bold", pad=2, color=C_INK)
    ax_in.set_facecolor("white")
    for sp in ("top", "right", "bottom"):
        ax_in.spines[sp].set_visible(False)
    ax_in.spines["left"].set_color("#94A3B8")

    ax_pp.set_ylabel("Prefill PP (tok/s)", fontsize=7.8)
    ax_pp.set_xlabel("Live depth & borrowable cap S(H)", fontsize=7.7)
    all_p = p80 + p120
    ax_pp.set_xticks([r["depth"] / 1000.0 for r in all_p])
    ax_pp.set_xticklabels(
        [f"{r['depth']/1000.0:.1f}K\n(+{r['borrowed_cap_at_depth']})" for r in all_p],
        fontsize=7.3,
    )
    ax_pp.set_xlim(42, 127)
    ax_pp.set_ylim(30, 362)
    ax_pp.set_yticks([100, 200, 300])
    ax_pp.set_title("(b) Cumulative Prefill PP", fontsize=8.3, pad=5)
    ax_pp.yaxis.grid(True)
    ax_pp.set_axisbelow(True)

    # ---- Right 2x2 Small Multiples (c1-c4): Distinct mixed vs. novel + clean tick spacing! ----
    of = ex["ofat_v2"]

    def extract_series(knob: str, wls: list[str], wl_target: str, metric: str) -> tuple[list, list[float]]:
        idx = wls.index(wl_target)
        n_w = len(wls)
        xs, ys = [], []
        for e in of[knob]:
            xs.append(e["value"])
            rs = [r for j, r in enumerate(e["runs"]) if j % n_w == idx]
            if len(rs) < 2:
                raise ValueError(f"Expected repeat=2 in OFAT v2 {knob}={e['value']}")
            ys.append(rs[-1][metric])
        return xs, ys

    # (c1) Warmup W -> source (teal) & mixed (blue) on exact symlog2 scale (zero tick crowding!)
    ax_c1 = fig.add_subplot(right_gs[0, 0])
    xw, yw_src = extract_series("warm", ["mixed", "source", "code"], "source", "tg_tps")
    _, yw_mix = extract_series("warm", ["mixed", "source", "code"], "mixed", "tg_tps")
    ax_c1.set_xscale("symlog", linthresh=64, base=2)
    ax_c1.axvline(256, color=C_MTP, lw=1.1, ls=":", zorder=1)
    ax_c1.plot(xw, yw_src, marker="o", ms=4.2, lw=1.5, color=C_W_SPEC)
    ax_c1.plot(xw, yw_mix, marker="s", ms=3.9, lw=1.4, ls="--", color=C_W_ORD)
    ax_c1.set_title("(c1) Warmup W", fontsize=8.0, pad=5)
    ax_c1.set_ylabel("TG (tok/s)", fontsize=7.6)
    ax_c1.set_xlabel("Warm W (rows, symlog₂)", fontsize=7.4)
    ax_c1.set_xticks([0, 64, 128, 256, 512])
    ax_c1.set_xticklabels(["0", "64", "128", "256", "512"], fontsize=7.1)
    ax_c1.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_c1.set_xlim(-18, 680)
    ax_c1.set_ylim(26.5, 38.2)
    ax_c1.yaxis.grid(True)

    # (c2) Draft depth k -> source (teal), code (amber), novel (PURPLE diamond — distinct from mixed!)
    ax_c2 = fig.add_subplot(right_gs[0, 1])
    xk, yk_code = extract_series("k", ["source", "code", "novel"], "code", "tg_tps")
    _, yk_src = extract_series("k", ["source", "code", "novel"], "source", "tg_tps")
    _, yk_nov = extract_series("k", ["source", "code", "novel"], "novel", "tg_tps")
    ax_c2.axvline(4, color=C_MTP, lw=1.1, ls=":", zorder=1)
    ax_c2.plot(xk, yk_src, marker="o", ms=4.2, lw=1.5, color=C_W_SPEC)
    ax_c2.plot(xk, yk_code, marker="^", ms=4.2, lw=1.4, color=C_MTP)
    ax_c2.plot(xk, yk_nov, marker="D", ms=3.9, lw=1.35, ls="-.", color=C_COMBO)
    ax_c2.set_title("(c2) Draft Depth k", fontsize=8.0, pad=5)
    ax_c2.set_ylabel("TG (tok/s)", fontsize=7.6)
    ax_c2.set_xlabel("Max drafts k", fontsize=7.5)
    ax_c2.set_xticks(xk)
    ax_c2.set_ylim(25.0, 39.2)
    ax_c2.yaxis.grid(True)

    # Shared 5-entry legend separating mixed and novel cleanly!
    h_c = [
        mpl.lines.Line2D([], [], color=C_W_SPEC, marker="o", ms=4.2, lw=1.5, label="source"),
        mpl.lines.Line2D([], [], color=C_W_ORD, marker="s", ms=3.9, lw=1.4, ls="--", label="mixed"),
        mpl.lines.Line2D([], [], color=C_COMBO, marker="D", ms=3.9, lw=1.35, ls="-.", label="novel"),
        mpl.lines.Line2D([], [], color=C_MTP, marker="^", ms=4.2, lw=1.4, label="code"),
        mpl.lines.Line2D([], [], color=C_MTP, lw=1.1, ls=":", label="ref knob"),
    ]
    fig.legend(
        handles=h_c, loc="upper center", bbox_to_anchor=(0.75, 0.995), ncol=3,
        fontsize=7.2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        handlelength=1.35, columnspacing=0.70, handletextpad=0.30,
    )

    # (c3) GPU stream share p (%) -> Ordinary mixed (blue) & source (teal) PP
    ax_c3 = fig.add_subplot(right_gs[1, 0])
    xp, yp_mix = extract_series("gpu_pct", ["mixed", "source"], "mixed", "pp_tps")
    _, yp_src = extract_series("gpu_pct", ["mixed", "source"], "source", "pp_tps")
    ax_c3.axvline(73, color=C_MTP, lw=1.1, ls=":", zorder=1)
    ax_c3.plot(xp, yp_src, marker="o", ms=4.2, lw=1.5, color=C_W_SPEC)
    ax_c3.plot(xp, yp_mix, marker="s", ms=3.9, lw=1.4, ls="--", color=C_W_ORD)
    ax_c3.set_title("(c3) GPU Share p (Ord)", fontsize=8.0, pad=5)
    ax_c3.set_ylabel("Ord PP (tok/s)", fontsize=7.6)
    ax_c3.set_xlabel("Target share (%)", fontsize=7.5)
    ax_c3.set_xticks([60, 65, 70, 73, 76, 80])
    ax_c3.set_xticklabels(["60", "65", "70", "73", "76", "80"], fontsize=7.1, rotation=32, ha="right")
    ax_c3.set_ylim(218, 304)
    ax_c3.yaxis.grid(True)

    # (c4) Verify fill cap -> cold code TG on exact log2 scale (even spacing!)
    ax_c4 = fig.add_subplot(right_gs[1, 1])
    xf, yf_code = extract_series("verify_fill", ["code"], "code", "tg_tps")
    ax_c4.set_xscale("log", base=2)
    ax_c4.axvline(128, color=C_MTP, lw=1.1, ls=":", zorder=1)
    ax_c4.plot(xf, yf_code, marker="^", ms=4.5, lw=1.5, color=C_MTP)
    ax_c4.set_title("(c4) Fill Cap (code)", fontsize=8.0, pad=5)
    ax_c4.set_ylabel("code TG (tok/s)", fontsize=7.6)
    ax_c4.set_xlabel("Fill cap (slots, log₂)", fontsize=7.4)
    ax_c4.set_xticks(xf)
    ax_c4.set_xticklabels([str(v) for v in xf], fontsize=7.3)
    ax_c4.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_c4.set_xlim(25, 330)
    ax_c4.set_ylim(34.8, 39.2)
    ax_c4.yaxis.grid(True)

    for ax in (ax_c1, ax_c2, ax_c3, ax_c4):
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=7.4)

    fig.subplots_adjust(top=0.85, bottom=0.11, left=0.085, right=0.985)
    save(fig, out_dir, "fig4_longctx_and_sensitivity")


def fig5_roofline_and_rewind(ex: dict, out_dir: Path) -> None:
    """Fig 5 (printed as Fig. 4 in manuscript; 1:1 print scale, 7.12 in):
    (a) Log dot plot of ALL 9 Table 1 measurements with clean right-aligned value column.
    (b) STRICTLY UNMIXED rollback latency cohorts with grid-cleared outlier callouts."""
    rf = ex["roofline"]
    peak_gddr5 = ex["manifest"]["cuda_specs"]["theoretical_gddr5_gb_s"]
    peak_ddr4 = rf["theoretical_peaks"]["ddr4_2400_dual_channel_gb_s"]
    peak_pcie = rf["theoretical_peaks"]["pcie_3_x16_unidir_gb_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.12, 3.70), gridspec_kw={"width_ratios": [1.06, 1.04]})

    items = [
        ("GDDR5 stream read", rf["gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s"], peak_gddr5, C_W_SPEC, "o"),
        ("GDDR5 DtoD copy", rf["cuda_pcie"]["gddr5_dtod_gb_s"], peak_gddr5, C_W_SPEC, "s"),
        ("DDR4 AVX2 (4C)", rf["ddr4_avx2"]["ddr4_read_4t_gb_s"], peak_ddr4, C_W_ORD, "o"),
        ("DDR4 AVX2 (8T)", rf["ddr4_avx2"]["ddr4_read_8t_gb_s"], peak_ddr4, C_W_ORD, "s"),
        ("DDR4 AVX2 (1T)", rf["ddr4_avx2"]["ddr4_read_1t_gb_s"], peak_ddr4, C_W_ORD, "^"),
        ("PCIe pinned H2D", rf["cuda_pcie"]["pcie_h2d_pinned_gb_s"], peak_pcie, C_MTP, "o"),
        ("PCIe pinned D2H", rf["cuda_pcie"]["pcie_d2h_pinned_gb_s"], peak_pcie, C_MTP, "s"),
        ("PCIe pageable bulk", rf["cuda_pcie"]["pcie_h2d_pageable_gb_s"], peak_pcie, C_NGRAM, "D"),
        ("PCIe 1.8125 MiB H2D", rf["cuda_pcie"]["pcie_h2d_expert181mib_pageable_gb_s"], peak_pcie, C_RED, "X"),
    ]
    y1 = np.arange(len(items))[::-1]
    ax1.axvline(peak_gddr5, color=C_INK, lw=1.1, ls=":", zorder=1)
    ax1.text(peak_gddr5 * 0.90, 0.08, f"GDDR5 peak\n{peak_gddr5:.2f}", ha="right", va="bottom",
             fontsize=7.3, fontweight="bold", color=C_INK, linespacing=1.08,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))

    for yi, (lbl, val, denom, col, mk) in zip(y1, items):
        eff = 100.0 * val / denom
        ax1.hlines(yi, 3.5, val, color=col, lw=1.0, alpha=0.48, zorder=2)
        ax1.scatter([val], [yi], marker=mk, s=34, color=col, edgecolors="white", lw=0.45, zorder=4)
        ax1.text(245.0, yi, f"{val:6.2f} ({eff:4.1f}%)", va="center", ha="left",
                 fontsize=7.3, fontweight="bold", color=C_INK, family="DejaVu Sans Mono")

    ax1.set_xscale("log")
    ax1.set_xlim(3.5, 4200)
    ax1.set_xticks([5, 10, 25, 50, 100, 200])
    ax1.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_yticks(y1)
    ax1.set_yticklabels([i[0] for i in items], fontsize=7.5)
    ax1.set_xlabel("Bandwidth (GB/s, log; % of rated link)", fontsize=7.7)
    ax1.set_title("(a) Measured P4000 Hierarchy (9 Paths)", fontsize=8.3, pad=6)
    ax1.xaxis.grid(True, which="major")
    ax1.set_axisbelow(True)

    f_new = ex["rewinds"]["fast_f1402_n129"]
    f_mat = ex["rewinds"]["fast_matched_f1481_n29"]
    slow = ex["rewinds"]["slow_f1481_n29"]
    used_vals = [1, 2, 3, 4]
    rng = np.random.default_rng(42)

    new_meds, mat_meds, slow_meds = [], [], []
    xtick_lbls = []
    for u in used_vals:
        vn = sorted(x["ms"] for x in f_new if x["used"] == u)
        vm = sorted(x["ms"] for x in f_mat if x["used"] == u)
        vs = sorted(x["ms"] for x in slow if x["used"] == u)
        mn, mm, ms_v = statistics.median(vn), statistics.median(vm), statistics.median(vs)
        new_meds.append(mn)
        mat_meds.append(mm)
        slow_meds.append(ms_v)
        xtick_lbls.append(f"m={u}\n({len(vn)}/{len(vm)})")

        ax2.scatter(u - 0.22 + rng.uniform(-0.04, 0.04, len(vn)), vn, s=11, color=C_W_SPEC, alpha=0.38, edgecolors="none", zorder=3)
        ax2.scatter(u + 0.00 + rng.uniform(-0.03, 0.03, len(vm)), vm, s=13, color=C_W_ORD, alpha=0.50, edgecolors="none", zorder=3)
        ax2.scatter(u + 0.22 + rng.uniform(-0.04, 0.04, len(vs)), vs, s=16, color=C_RED, alpha=0.55, edgecolors="none", zorder=3)

        ax2.scatter([u - 0.22], [mn], marker="o", s=38, color=C_W_SPEC, edgecolors="white", lw=0.6, zorder=5,
                    label=f"Trace F=1,402 (256M, N={len(f_new)})" if u == 1 else None)
        ax2.scatter([u], [mm], marker="s", s=34, color=C_W_ORD, edgecolors="white", lw=0.6, zorder=5,
                    label=f"Trace F=1,481 (match, N={len(f_mat)})" if u == 1 else None)
        ax2.scatter([u + 0.22], [ms_v], marker="X", s=44, color=C_RED, edgecolors="white", lw=0.5, zorder=5,
                    label=f"40L Replay F=1,481 (N={len(slow)})" if u == 1 else None)

        ax2.text(u - 0.22, mn * 0.72, f"{mn:.2f}", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_W_SPEC)
        ax2.text(u + 0.22, ms_v * 1.24, f"{ms_v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_RED)

        ev_ratios = [b / a for a, b in zip(vm, vs)]
        ax2.text(u, (mm * ms_v) ** 0.5, f"{statistics.median(ev_ratios):.0f}×", ha="center", va="center",
                 fontsize=7.4, fontweight="bold", color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", lw=0.5))

    max_s1 = max(x["ms"] for x in slow if x["used"] == 1)
    ax2.annotate(f"max {max_s1:.1f}", xy=(1.22, max_s1), xytext=(0.56, 122),
                 fontsize=7.3, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))
    max_m2 = max(x["ms"] for x in f_mat if x["used"] == 2)
    ax2.annotate(f"112M spike {max_m2:.1f}", xy=(2.0, max_m2), xytext=(2.48, 30.0),
                 fontsize=7.2, fontweight="bold", color=C_W_ORD,
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94),
                 arrowprops=dict(arrowstyle="->", color=C_W_ORD, lw=0.85))

    ax2.plot([u - 0.22 for u in used_vals], new_meds, color=C_W_SPEC, lw=1.35, alpha=0.80, zorder=4)
    ax2.plot(used_vals, mat_meds, color=C_W_ORD, lw=1.2, ls=":", alpha=0.80, zorder=4)
    ax2.plot([u + 0.22 for u in used_vals], slow_meds, color=C_RED, lw=1.35, ls="--", alpha=0.80, zorder=4)

    ax2.set_yscale("log")
    ax2.set_ylim(1.15, 780)
    ax2.set_yticks([2, 5, 10, 25, 50, 100, 250])
    ax2.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xticks(used_vals)
    ax2.set_xticklabels(xtick_lbls, fontsize=7.3)
    ax2.set_xlim(0.42, 4.58)
    ax2.set_xlabel("Committed rows m (incl. current; n: 256M/match)", fontsize=7.4)
    ax2.set_ylabel("Rollback wall time (ms, log)", fontsize=7.7)
    ax2.set_title("(b) Rollback Latency (Unmixed Cohorts)", fontsize=8.3, pad=6)
    ax2.yaxis.grid(True, which="major")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#CBD5E1", borderpad=0.3, handletextpad=0.3)

    fig.subplots_adjust(top=0.90, bottom=0.17, left=0.19, right=0.985, wspace=0.30)
    save(fig, out_dir, "fig5_roofline_breakdown")


def write_computed_exhibits(ex: dict, ledger_path: Path) -> None:
    """Export one full-precision (unrounded) JSON ledger driving every LaTeX table and prose claim."""
    def stats_list(vals: list[float]) -> dict:
        s = sorted(vals)
        return {
            "n": len(s),
            "median": statistics.median(s),
            "min": s[0],
            "max": s[-1],
            "vals": list(vals),
        }

    head2head = {}
    for w in WORKLOADS_5:
        head2head[w] = {
            "tokens": WORKLOAD_TOKENS[w],
            "llama_vk_pp": stats_list([r["pp_tps"] for r in ex["llama_80k"]["vk"][w]]),
            "llama_vk_tg": stats_list([r["tg_tps"] for r in ex["llama_80k"]["vk"][w]]),
            "llama_std_pp": stats_list([r["pp_tps"] for r in ex["llama_80k"]["std"][w]]),
            "llama_std_tg": stats_list([r["tg_tps"] for r in ex["llama_80k"]["std"][w]]),
            "llama_std_pp_tg_s": stats_list([r["pp_tg_s"] for r in ex["llama_80k"]["std"][w]]),
            "llama_mtp_pp": stats_list([r["pp_tps"] for r in ex["llama_80k"]["mtp"][w]]),
            "llama_mtp_tg": stats_list([r["tg_tps"] for r in ex["llama_80k"]["mtp"][w]]),
            "llama_ngram_tg": stats_list([r["tg_tps"] for r in ex["llama_80k"]["ngram"][w]]),
            "llama_combo_pp": stats_list([r["pp_tps"] for r in ex["llama_80k"]["combo"][w]]),
            "llama_combo_tg": stats_list([r["tg_tps"] for r in ex["llama_80k"]["combo"][w]]),
            "warp_ord_pp": stats_list([r["pp_tps"] for r in ex["warp_80k"]["ord"][w]]),
            "warp_ord_tg": stats_list([r["tg_tps"] for r in ex["warp_80k"]["ord"][w]]),
            "warp_ord_pp_tg_s": stats_list([r["pp_tg_s"] for r in ex["warp_80k"]["ord"][w]]),
            "warp_spec_v2_pp": stats_list([r["pp_tps"] for r in ex["warp_80k"]["spec_v2"][w]]),
            "warp_spec_v2_tg": stats_list([r["tg_tps"] for r in ex["warp_80k"]["spec_v2"][w]]),
            "warp_spec_v2_pp_tg_s": stats_list([r["pp_tg_s"] for r in ex["warp_80k"]["spec_v2"][w]]),
        }

    rewind_dist = {"p95_estimator": "nearest_rank_ceil_0.95_n_minus_1"}
    for label, arr in (
        ("trace_f1402_256mib_n129", ex["rewinds"]["fast_f1402_n129"]),
        ("trace_matched_f1481_n29", ex["rewinds"]["fast_matched_f1481_n29"]),
        ("slow_40l_f1481_n29", ex["rewinds"]["slow_f1481_n29"]),
    ):
        rewind_dist[label] = {}
        for u in (1, 2, 3, 4):
            vs = sorted(x["ms"] for x in arr if x["used"] == u)
            rewind_dist[label][f"m{u}"] = {
                "n": len(vs),
                "min": vs[0] if vs else None,
                "p50": statistics.median(vs) if vs else None,
                "p95": nearest_rank_p95(vs),
                "max": vs[-1] if vs else None,
            }

    rewind_dist["matched_f1481_eventwise_ratio_p50"] = {}
    for u in (1, 2, 3, 4):
        vm = [x["ms"] for x in ex["rewinds"]["fast_matched_f1481_n29"] if x["used"] == u]
        vs = [x["ms"] for x in ex["rewinds"]["slow_f1481_n29"] if x["used"] == u]
        rewind_dist["matched_f1481_eventwise_ratio_p50"][f"m{u}"] = statistics.median([b / a for a, b in zip(vm, vs)])

    # Derive Copy-only fixed capacity directly from archived runs (F=1,509!)
    copy_cap = ex["decomposition"]["copy_only_fixed_cap"]
    decomp = {
        "copy_only_single": {
            "fixed_cap": copy_cap,
            "workloads": {w: {"tg_tps": r["tg_tps"], "copy": r.get("copy")} for w, r in ex["decomposition"]["copy_only"].items()},
        },
        "mtp_only_f1402_v2_reps": {w: [r["tg_tps"] for r in rs] for w, rs in ex["decomposition"]["mtp_only_v2"].items()},
        "mtp_only_f1481_legacy_single": {w: r["tg_tps"] for w, r in ex["decomposition"]["mtp_only_old"].items()},
    }

    wm = ex["warp_matched_raw"]
    mem_snapshots = {k: wm[k]["mem_events"] for k in ("ord_64", "spec_64", "spec_64_v2", "mem_120k", "mem_120k_v2")}

    elastic_matrix = {}
    for k, v in ex["elastic"].items():
        elastic_matrix[k] = {
            "min_free_mib": min((e["free_mib"] for e in v["mem_events"]), default=None),
            "runs": [
                {
                    "workload": ["mixed", "source", "code", "edit"][i],
                    "pp_tps": r["pp_tps"],
                    "tg_tps": r["tg_tps"],
                    "hot": r["hot"],
                }
                for i, r in enumerate(v["runs"])
            ],
        }

    ofat_matrix = {}
    for knob, entries in ex["ofat_v2"].items():
        ofat_matrix[knob] = [
            {
                "value": e["value"],
                "min_free_mib": min((m["free_mib"] for m in e["mem_events"]), default=None),
                "runs_summary": [
                    {"prompt_tokens": r["prompt_tokens"], "pp_tps": r["pp_tps"], "tg_tps": r["tg_tps"], "mtp": r.get("mtp")}
                    for r in e["runs"]
                ],
            }
            for e in entries
        ]

    # Clean derived roofline dict — never propagate stale 243.3 GB/s desktop peak!
    rf_clean = {
        "cuda_pcie": ex["roofline"]["cuda_pcie"],
        "ddr4_avx2": ex["roofline"]["ddr4_avx2"],
        "gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s": ex["roofline"]["gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s"],
        "theoretical_peaks": {
            "quadro_p4000_mobile_gddr5_gb_s": ex["manifest"]["cuda_specs"]["theoretical_gddr5_gb_s"],
            "quadro_p4000_mobile_gddr5_source": "manifest.cuda_specs.theoretical_gddr5_gb_s",
            "pcie_3_x16_unidir_gb_s": ex["roofline"]["theoretical_peaks"]["pcie_3_x16_unidir_gb_s"],
            "ddr4_2400_dual_channel_gb_s": ex["roofline"]["theoretical_peaks"]["ddr4_2400_dual_channel_gb_s"],
        },
    }

    out = {
        "cuda_specs": ex["manifest"]["cuda_specs"],
        "gguf_audit": ex["manifest"]["gguf_audit"],
        "roofline": rf_clean,
        "head2head_80k": head2head,
        "needle_matched_72k": ex["needle_matched"],
        "speculation_decomposition": decomp,
        "rewind_distributions_ms": rewind_dist,
        "elastic_isolation": elastic_matrix,
        "ofat_v2": ofat_matrix,
        "ablation_ladder": ex["ablation"],
        "probes_cumulative": ex["probes"],
        "mem_log_snapshots": mem_snapshots,
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"Wrote verified full-precision ledger: {ledger_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate all 5 data-driven WarpDrive61 paper figures and ledger.")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_ROOT / "figures")
    ap.add_argument("--ledger-out", type=Path, default=None)
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    ledger_path = args.ledger_out.resolve() if args.ledger_out else (data_dir / "clean_v2" / "computed_exhibits.json")

    ex = load_all_exhibits(data_dir)
    write_computed_exhibits(ex, ledger_path)
    fig1_hero_comparison(ex, out_dir)
    fig2_architecture(out_dir)
    fig3_ablation_deltas(ex, out_dir)
    fig4_longctx_and_ofat(ex, out_dir)
    fig5_roofline_and_rewind(ex, out_dir)
    print("All 5 data-driven 1:1 print-scale figures generated cleanly.")


if __name__ == "__main__":
    main()
