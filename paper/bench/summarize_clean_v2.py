"""Summarize all archived clean_v2 benchmark JSONs + raw stderr MTP stats for audit and verification."""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data" / "clean_v2"
MTP_RE = re.compile(
    r"mtp-blk40 attempts=(\d+) accepted=(\d+)/(\d+) \(([\d.]+)%\) rewinds=(\d+) skips=(\d+) "
    r"draft_ms=([\d.]+)/tok warm=(\d+)/(\d+) \(([\d.]+)ms\)"
)


def parse_mtp_from_stderr(stderr_path: Path) -> list[dict]:
    if not stderr_path.exists():
        return []
    txt = stderr_path.read_text(encoding="utf8", errors="replace")
    return [
        {
            "attempts": int(m.group(1)),
            "accepted": int(m.group(2)),
            "proposed": int(m.group(3)),
            "accept_pct": float(m.group(4)),
            "rewinds": int(m.group(5)),
            "skips": int(m.group(6)),
            "draft_ms": float(m.group(7)),
            "kv_len": int(m.group(8)),
            "warmed_rows": int(m.group(9)),
            "warm_ms": float(m.group(10)),
        }
        for m in MTP_RE.finditer(txt)
    ]


def show_warp() -> None:
    p = ROOT / "warp_matched" / "warp_matched_summary.json"
    if not p.exists():
        return
    wm = json.loads(p.read_text(encoding="utf8"))
    print("=== WARP MATCHED SUMMARY ===")
    print("Parity:", wm["exact_greedy_id_parity"])
    wls = ["mixed", "source", "code", "edit"]
    for key in ("ord_64", "spec_64", "copy_only_64", "mtp_only_64"):
        d = wm[key]
        print(f"\n[{key}] load={d['load_s']}s mem={d['mem_events']}")
        by_w = {w: [] for w in wls}
        for i, r in enumerate(d["runs"]):
            by_w[wls[i % 4]].append(r)
        for w in wls:
            rs = by_w[w]
            pps = [r["pp_tps"] for r in rs]
            tgs = [r["tg_tps"] for r in rs]
            h = rs[-1]["hot"] or {}
            mtp = rs[-1]["mtp"]
            cp = rs[-1]["copy"]
            print(
                f"  {w:7s} (n={len(rs)}): PP med={statistics.median(pps):.2f} {pps} | "
                f"TG med={statistics.median(tgs):.2f} {tgs} | "
                f"hot={h.get('hit_pct')}% (fix={h.get('fixed_hits')} bor={h.get('borrowed_hits')} "
                f"ret={h.get('retire_calls')}/{h.get('retire_slots')}/{h.get('retire_ms')}ms) | "
                f"mtp={mtp and (mtp['accepted'], mtp['proposed'], mtp['accept_pct'], mtp['warm_ms'])} | "
                f"copy={cp and (cp['accepted'], cp['proposed'])}"
            )
    for key in ("ord_novel", "spec_novel", "ord_needle50k", "spec_needle50k", "mem_120k"):
        d = wm[key]
        pps = [r["pp_tps"] for r in d["runs"]]
        tgs = [r["tg_tps"] for r in d["runs"]]
        r0 = d["runs"][-1]
        print(
            f"\n[{key}] pt={r0['prompt_tokens']} pp_s={r0['pp_s']} tg_s={r0['tg_s']} "
            f"wall={r0['request_wall_s']} PP={pps} TG={tgs}\n  mem={d['mem_events']}\n  hot={r0['hot']}\n  mtp={r0['mtp']}"
        )

    print("\n=== REWIND LATENCY DISTRIBUTIONS (SYNCHRONIZED WALL MS) ===")
    for key in ("spec_64", "spec_novel", "spec_needle50k", "slow_rewind"):
        rws = wm[key]["rewinds"]
        by_u: dict[tuple[str, int], list[float]] = {}
        for x in rws:
            by_u.setdefault((x["path"], x["used"]), []).append(x["ms"])
        print(f"  {key} (total={len(rws)}):")
        for (path, used), vals in sorted(by_u.items()):
            s = sorted(vals)
            p95 = s[min(len(s) - 1, int(0.95 * len(s)))]
            print(f"    path={path:6s} used={used}: n={len(s):3d} min={s[0]:.2f} p50={statistics.median(s):.2f} p95={p95:.2f} max={s[-1]:.2f} ms")


def show_elastic() -> None:
    p = ROOT / "elastic_isolation" / "elastic_summary.json"
    if not p.exists():
        return
    el = json.loads(p.read_text(encoding="utf8"))
    print("\n=== ELASTIC ISOLATION (WARP_Q4_ELASTIC=0 vs 1, IDENTICAL FIXED CAP) ===")
    wls = ["mixed", "source", "code", "edit"]
    for k, d in el.items():
        print(f"  [{k}] mem={d['mem_events']}")
        for i, r in enumerate(d["runs"]):
            h = r["hot"]
            print(
                f"    {wls[i]:7s}: PP={r['pp_tps']:6.2f} TG={r['tg_tps']:5.2f} | "
                f"res={h['resident']}/{h['cap']} (fix_cap={h['fixed_cap']}) "
                f"hit={h['hit_pct']:5.2f}% (fix={h['fixed_hits']} bor={h['borrowed_hits']}) "
                f"up={h['uploads']} ev={h['evictions']} ret={h['retire_calls']}/{h['retire_slots']}/{h['retire_ms']}ms"
            )


def show_llama() -> None:
    p = ROOT / "llama_matched" / "llama_matched_summary.json"
    if not p.exists():
        return
    lm = json.loads(p.read_text(encoding="utf8"))
    print("\n=== LLAMA MATCHED SUMMARY ===")
    for k in ("cuda_std_needle50k", "cuda_mtp_needle50k"):
        if k in lm:
            r = lm[k]
            print(
                f"  [{k}] prompt_n={r['prompt_n']} pp={r['pp_tps']:.2f} ({r['prompt_ms']/1e3:.2f}s) "
                f"tg={r['tg_tps']:.2f} ({r['predicted_ms']/1e3:.2f}s) wall={r['wall_s']:.2f}s "
                f"draft={r['draft_n_accepted']}/{r['draft_n']} recall={r['recall']} vram={r['loaded_gpu']['vram_used_mib']}->{r['post_gpu']['vram_used_mib']}"
            )
    if "cuda_combo_5w" in lm:
        c = lm["cuda_combo_5w"]
        print("  [cuda_combo_5w] supported=", c.get("supported"))
        if c.get("supported"):
            by_w: dict[str, list[dict]] = {}
            for r in c["rows"]:
                by_w.setdefault(r["workload"], []).append(r)
            for w, rs in by_w.items():
                pps = [r["pp_tps"] for r in rs]
                tgs = [r["tg_tps"] for r in rs]
                da = [(r["draft_n_accepted"], r["draft_n"]) for r in rs]
                print(f"    {w:7s}: PP med={statistics.median(pps):.2f} {pps} | TG med={statistics.median(tgs):.2f} {tgs} | draft={da}")


def show_ofat() -> None:
    p = ROOT / "ofat_sweeps" / "ofat_summary.json"
    if not p.exists():
        return
    of = json.loads(p.read_text(encoding="utf8"))
    print("\n=== OFAT SENSITIVITY SWEEPS (SINGLE VARIABLE CHANGED) ===")
    wl_map = {"warm": ["mixed", "source", "code"], "k": ["source", "code", "novel"], "gpu_pct": ["mixed", "source"], "verify_fill": ["code"]}
    for knob, entries in of.items():
        print(f"  [{knob}]")
        wls = wl_map[knob]
        for e in entries:
            mtps = parse_mtp_from_stderr(ROOT / "ofat_sweeps" / f"{e['tag']}.stderr.txt")
            parts = []
            for i, w in enumerate(wls):
                rs = [r for j, r in enumerate(e["runs"]) if j % len(wls) == i]
                ms = [m for j, m in enumerate(mtps) if j % len(wls) == i]
                pp = statistics.median([r["pp_tps"] for r in rs])
                tg = statistics.median([r["tg_tps"] for r in rs])
                acc = f"{ms[-1]['accepted']}/{ms[-1]['proposed']}({ms[-1]['accept_pct']}%) rw={ms[-1]['rewinds']} w={ms[-1]['warmed_rows']}({ms[-1]['warm_ms']}ms)" if ms else ""
                parts.append(f"{w}: PP={pp:.1f} TG={tg:.2f} {acc}".strip())
            print(f"    val={str(e['value']):>4}: " + " | ".join(parts))


def show_warp_mtp() -> None:
    print("\n=== WARP MATCHED MTP PARSED FROM RAW STDERR ===")
    wm_dir = ROOT / "warp_matched"
    for fn in sorted(wm_dir.glob("*.stderr.txt")):
        ms = parse_mtp_from_stderr(fn)
        if ms:
            print(f"  {fn.name} (n={len(ms)}):")
            for idx, m in enumerate(ms):
                print(
                    f"    [{idx:2d}] acc={m['accepted']}/{m['proposed']} ({m['accept_pct']}%) "
                    f"rw={m['rewinds']} sk={m['skips']} d={m['draft_ms']}ms warm={m['kv_len']}/{m['warmed_rows']} ({m['warm_ms']}ms)"
                )


if __name__ == "__main__":
    show_warp()
    show_warp_mtp()
    show_elastic()
    show_llama()
    show_ofat()
