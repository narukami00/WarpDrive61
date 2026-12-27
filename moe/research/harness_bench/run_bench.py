"""Controlled Before (Legacy) vs. After (Guided Director) Benchmark Runner for WarpDrive61 Work Mode.

Runs identical short, non-handheld visual tasks against a running WarpDrive61 server
in both `legacy` (guidedMode='off', polishPasses=0) and `guided` (guidedMode='always',
polishPasses=1..N) modes, scores deterministic visual/geometric quality, saves side-by-side
renders, and writes a Markdown comparison report under moe/target/harness-bench/.

Use --dry-run to validate benchmark fixtures & deterministic rubric scoring offline (zero GPU).
"""

import argparse
import http.client
import json
import os
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOE = HERE.parents[1]
sys.path.insert(0, str(MOE))

import director
import webcheck


def find_local_bundle(filename):
    """Locate a vendored JS bundle (e.g. three.min.js) in existing local workspaces without mutating them."""
    candidates = [
        MOE / "target" / "orchard-eval" / filename,
        MOE / "target" / "workbench" / "playgrounds",
        MOE / "target" / "workbench" / "sessions",
    ]
    for c in candidates:
        if c.is_file():
            return c
        if c.is_dir():
            for match in c.rglob(filename):
                if match.is_file() and match.stat().st_size > 10000:
                    return match
    return None


def score_draft(draft_dir, domain, shot_dir):
    """Deterministic visual/geometric quality rubric (0-100) using webcheck + director."""
    draft_dir = Path(draft_dir).resolve()
    shot_dir = Path(shot_dir).resolve()
    shot_dir.mkdir(parents=True, exist_ok=True)
    entry, names = webcheck.resolve_entry(draft_dir)
    rep = webcheck.run(
        draft_dir,
        entry,
        viewport="desktop",
        shot_dir=shot_dir,
        label="bench-desktop",
        auto_views=(domain == "3d"),
    )
    audit = director.audit_visual_report(rep, domain)
    v = rep.get("visual") or {}
    px = v.get("pixels") or {}
    reg = px.get("regions") or {}
    score = 0
    breakdown = {}

    # 1. Runtime & layout cleanliness (25 pts)
    rt = 25
    if rep.get("errors"):
        rt = max(0, rt - 15 * len(rep["errors"]))
    if v.get("horizontalOverflow"):
        rt = max(0, rt - 10)
    breakdown["runtime_layout"] = rt
    score += rt

    if domain == "svg":
        svgs = v.get("svgs") or []
        s = svgs[0] if svgs else {}
        # 2. Framing & margins (25 pts)
        frame = 0
        if s and not s.get("clipped"):
            frame += 12
            cov = s.get("coveragePct") or 0
            if 45 <= cov <= 88:
                frame += 13
            elif 25 <= cov <= 94:
                frame += 7
        breakdown["framing"] = frame
        score += frame
        # 3. Structural & layer richness (25 pts)
        struct = 0
        shapes = s.get("shapes", 0)
        layers = s.get("layerCount", 0)
        if shapes >= 50:
            struct += 13
        elif shapes >= 25:
            struct += 8
        elif shapes >= 10:
            struct += 4
        if layers >= 5:
            struct += 12
        elif layers >= 3:
            struct += 7
        elif layers >= 1:
            struct += 3
        breakdown["structure_layers"] = struct
        score += struct
        # 4. Visual craft: gradients/filters, typography, detail (25 pts)
        craft = 0
        defs = s.get("defs") or {}
        if defs.get("gradients", 0) >= 3:
            craft += 10
        elif defs.get("gradients", 0) >= 1:
            craft += 5
        if defs.get("filters", 0) >= 1 or defs.get("clipPaths", 0) >= 1:
            craft += 5
        if s.get("textOverlaps", 0) == 0:
            craft += 5
        if s.get("unstyledBlack", 0) == 0:
            craft += 5
        breakdown["craft_styling"] = craft
        score += craft
    else:
        # 3D / WebGL / visual scene rubric
        # 2. Lighting & tonal readability (25 pts)
        light = 0
        if all(k in reg for k in ("top", "mid", "bot")):
            if reg["mid"]["luma"] >= 65 and reg["bot"]["luma"] >= 55:
                light += 15
            elif reg["mid"]["luma"] >= 48 and reg["bot"]["luma"] >= 45:
                light += 8
            if px.get("lumaSpan", 0) >= 100 and px.get("dominantPct", 100) < 92:
                light += 10
            elif px.get("lumaSpan", 0) >= 60:
                light += 5
        breakdown["lighting_contrast"] = light
        score += light
        # 3. Visual detail / edge richness (25 pts)
        detail = 0
        if all(k in reg for k in ("mid", "bot")):
            if reg["mid"]["edgePct"] >= 14 and reg["bot"]["edgePct"] >= 12:
                detail += 15
            elif reg["mid"]["edgePct"] >= 8:
                detail += 8
            if px.get("smoothTiles", 16) <= 3:
                detail += 10
            elif px.get("smoothTiles", 16) <= 6:
                detail += 5
        breakdown["detail_density"] = detail
        score += detail
        # 4. Multi-view & grounding / modularity (25 pts)
        arch = 0
        if len(rep.get("captures") or []) >= 2:
            arch += 10
        if v.get("sceneBounds"):
            if not any(
                isinstance(b, dict) and (b.get("clipped") or (b.get("floatingGap") or 0) > 0.08)
                for b in v["sceneBounds"].values()
            ):
                arch += 8
        non_vendor = [n for n in names if not n.lower().endswith(".min.js")]
        if len(non_vendor) >= 2:
            arch += 7
        breakdown["architecture_views"] = arch
        score += arch

    return {
        "entry": entry,
        "files": names,
        "score": min(100, score),
        "breakdown": breakdown,
        "issues": audit["issues"],
        "metrics": audit["metrics"],
        "screenshot": rep.get("screenshot", ""),
        "captures": [c.get("file", "") for c in (rep.get("captures") or []) if c.get("file")],
        "report": rep,
    }


def fetch_control_token(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/")
        resp = conn.getresponse()
        body = resp.read().decode("utf8", "replace")
        m = re.search(r"const token='([^']+)'", body)
        if not m:
            raise RuntimeError("Could not extract local control token from /")
        return m.group(1)
    finally:
        conn.close()


def control_post(port, token, action, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        headers = {
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{port}",
            "Host": f"127.0.0.1:{port}",
            "X-Warp-Session": token,
        }
        conn.request("POST", "/control/" + action, json.dumps(body).encode("utf8"), headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf8", "replace"))
        if resp.status != 200:
            raise RuntimeError(f"/control/{action} failed ({resp.status}): {data}")
        return data
    finally:
        conn.close()


def run_live_case(port, case_id, spec, mode_label, guided_mode, polish_passes, out_dir):
    token = fetch_control_token(port)
    # Create fresh sandbox session via server
    created = control_post(port, token, "playground", {})
    proj = created["project"]
    pid = proj["id"]
    root = Path(proj["root"])
    for seed in spec.get("seedFiles") or []:
        src = find_local_bundle(seed)
        if not src:
            raise FileNotFoundError(f"Could not find seed bundle {seed} locally")
        shutil.copy2(src, root / seed)
    if spec.get("seedFiles"):
        refreshed = control_post(port, token, "refresh", {"id": pid, "revision": proj["revision"]})
        proj = refreshed["project"]

    run_body = dict(
        spec["settings"],
        id=pid,
        revision=proj["revision"],
        prompt=spec["prompt"],
        guidedMode=guided_mode,
        polishPasses=polish_passes,
    )
    print(f"[{case_id} | {mode_label}] Starting on session {pid[:8]} (guided={guided_mode}, polish={polish_passes})...")
    started = time.monotonic()
    control_post(port, token, "run", run_body)
    while True:
        time.sleep(2.0)
        st = control_post(port, token, "state", {"id": pid})
        if st.get("active") != pid:
            proj = st["project"]
            break
    elapsed = round(time.monotonic() - started, 1)
    turn = (proj.get("turns") or [{}])[-1]
    sess_dir = MOE / "target" / "workbench" / "sessions" / pid
    draft_dir = sess_dir / "draft"
    mode_dir = out_dir / f"{case_id}_{mode_label}"
    mode_dir.mkdir(parents=True, exist_ok=True)
    # Preserve generated draft files (excluding huge vendor .min.js) and session screenshots for visual inspection
    saved_draft = mode_dir / "draft"
    saved_draft.mkdir(exist_ok=True)
    for src_f in draft_dir.rglob("*"):
        if src_f.is_file() and not src_f.name.lower().endswith(".min.js"):
            rel = src_f.relative_to(draft_dir)
            dest = saved_draft / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dest)
    shots_src = sess_dir / "shots"
    if shots_src.is_dir():
        saved_shots = mode_dir / "session_shots"
        saved_shots.mkdir(exist_ok=True)
        for png in shots_src.glob("*.png"):
            shutil.copy2(png, saved_shots / png.name)
    (mode_dir / "turn.json").write_text(json.dumps(turn, indent=2), encoding="utf8")
    scored = score_draft(draft_dir, spec["domain"], mode_dir)
    minjs_reads = sum(
        1 for ev in (turn.get("events") or []) if ".min.js" in ev and ("read" in ev.lower() or "grep" in ev.lower())
    )
    summary = {
        "case": case_id,
        "mode": mode_label,
        "sessionId": pid,
        "guidedMode": guided_mode,
        "polishPasses": polish_passes,
        "seconds": turn.get("seconds", elapsed),
        "tools": turn.get("tools", 0),
        "minJsReads": minjs_reads,
        "state": turn.get("state", ""),
        "verification": turn.get("verification", ""),
        "error": turn.get("error", ""),
        "hasBlueprint": bool((turn.get("blueprint") or {}).get("text")),
        "score": scored["score"],
        "breakdown": scored["breakdown"],
        "issues": scored["issues"],
        "metrics": scored["metrics"],
        "files": scored["files"],
        "screenshot": scored["screenshot"],
    }
    (mode_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    if (turn.get("blueprint") or {}).get("text"):
        (mode_dir / "blueprint.md").write_text(turn["blueprint"]["text"], encoding="utf8")
    print(
        f"[{case_id} | {mode_label}] Done in {summary['seconds']}s · {summary['tools']} calls · "
        f"score={summary['score']}/100 · issues={len(summary['issues'])} · {summary['verification']}"
    )
    return summary


def run_dry_check(specs):
    """Offline smoke validation of benchmark fixtures & deterministic rubric scorer (zero GPU)."""
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp).resolve()
        svg_dir = tdir / "svg_sample"
        svg_dir.mkdir()
        (svg_dir / "astrolabe.svg").write_text(
            '<svg id="astro" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="400" height="400">'
            '<defs><radialGradient id="g"><stop offset="0%" stop-color="#f2d68a"/><stop offset="100%" stop-color="#7c561d"/></radialGradient>'
            '<linearGradient id="g2"><stop offset="0%" stop-color="#e8c870"/><stop offset="100%" stop-color="#4e3410"/></linearGradient>'
            '<linearGradient id="g3"><stop offset="0%" stop-color="#354b66"/><stop offset="100%" stop-color="#141e2b"/></linearGradient>'
            '<filter id="f"><feDropShadow dx="0" dy="4" stdDeviation="3" flood-opacity="0.3"/></filter></defs>'
            '<g id="bezel"><circle cx="200" cy="200" r="155" fill="url(#g)" filter="url(#f)"/></g>'
            '<g id="dial"><circle cx="200" cy="200" r="125" fill="url(#g3)" stroke="url(#g2)" stroke-width="5"/></g>'
            '<g id="ticks">' + "".join(f'<line x1="200" y1="80" x2="200" y2="92" stroke="#e5c577" stroke-width="1.5" transform="rotate({a} 200 200)"/>' for a in range(0, 360, 10)) + '</g>'
            '<g id="rete"><circle cx="200" cy="180" r="65" fill="none" stroke="url(#g2)" stroke-width="4"/></g>'
            '<g id="pointer"><polygon points="200,95 208,200 200,305 192,200" fill="url(#g2)"/></g>'
            '<g id="labels"><text x="200" y="70" text-anchor="middle" fill="#fff5d6" font-size="14">N</text>'
            '<text x="200" y="340" text-anchor="middle" fill="#fff5d6" font-size="14">S</text></g></svg>',
            encoding="utf8",
        )
        res = score_draft(svg_dir, "svg", tdir / "shots")
        print("DRY-RUN SVG score:", res["score"], res["breakdown"], "issues:", res["issues"])
        assert res["score"] >= 90, res
        bundle = find_local_bundle("three.min.js")
        print("DRY-RUN local three.min.js:", bundle if bundle else "NOT FOUND")
        print("DRY-RUN benchmarks loaded:", list(specs.keys()))


def wait_server_ready(port, timeout_s=180):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            if resp.status == 200:
                info = json.loads(resp.read(16384).decode("utf8", "replace"))
                if info.get("status") == "ready":
                    print(f"Server ready: model={info.get('model')} ctx={info.get('context')}", flush=True)
                    return info
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            conn.close()
        time.sleep(2.0)
    raise TimeoutError(f"Server on 127.0.0.1:{port} did not become ready within {timeout_s}s")


def main():
    ap = argparse.ArgumentParser(description="WarpDrive61 Work-Mode Before/After Benchmark Runner")
    ap.add_argument("--case", choices=["svg_astrolabe", "3d_bonsai", "all"], default="svg_astrolabe")
    ap.add_argument("--modes", choices=["both", "legacy", "guided"], default="both")
    ap.add_argument("--polish", type=int, default=1, help="Polish passes for guided mode (0-3)")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--wait-ready", action="store_true", help="Wait for model server /health=ready first")
    ap.add_argument("--dry-run", action="store_true", help="Validate fixtures & deterministic scorer offline")
    args = ap.parse_args()

    specs = json.loads((HERE / "benchmarks.json").read_text(encoding="utf8"))["benchmarks"]
    if args.dry_run:
        run_dry_check(specs)
        return
    if args.wait_ready:
        wait_server_ready(args.port)

    cases = list(specs.keys()) if args.case == "all" else [args.case]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = MOE / "target" / "harness-bench" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for cid in cases:
        if args.modes in ("both", "legacy"):
            results.append(run_live_case(args.port, cid, specs[cid], "legacy", "off", 0, out_dir))
        if args.modes in ("both", "guided"):
            results.append(run_live_case(args.port, cid, specs[cid], "guided", "always", args.polish, out_dir))

    lines = [
        f"# Work-Mode Harness Benchmark ({stamp})",
        "",
        "| Case | Mode | Score | Time (s) | Calls | `.min.js` reads | Blueprint | Issues | Verification |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['case']}` | **{r['mode']}** | **{r['score']}/100** | {r['seconds']} | {r['tools']} | {r['minJsReads']} | {'yes' if r['hasBlueprint'] else 'no'} | {len(r['issues'])} | {r['verification'] or r['state']} |"
        )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\nReport written to:", out_dir / "REPORT.md")


if __name__ == "__main__":
    main()
