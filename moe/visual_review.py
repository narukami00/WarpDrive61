"""Bounded visual measurements from actual browser frames, independent of canvas APIs."""

import base64
import http.client
import io
import json
import os
import re
from pathlib import Path


def _dedupe_repetition(text):
    """Trim model repetition loops while keeping the clean non-repeating prefix."""
    cleaned = re.sub(r"[ \t]+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    # Collapse repeated lines or sentences (>=2 consecutive identical/near-identical units)
    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    out = []
    seen_norm = {}
    for part in parts:
        p = part.strip()
        if not p:
            continue
        norm = re.sub(r"[^a-z0-9]+", " ", p.lower()).strip()
        if len(norm) >= 8:
            if out and re.sub(r"[^a-z0-9]+", " ", out[-1].lower()).strip() == norm:
                break
        if len(norm) >= 24:
            seen_norm[norm] = seen_norm.get(norm, 0) + 1
            if seen_norm[norm] >= 2:
                break
        out.append(p)
    joined = " ".join(out).strip()
    # Guard against intra-sentence repeating clauses (>=3 repeats of 28+ chars)
    m = re.search(r"(.{28,160}?)\1{2,}", joined, re.IGNORECASE)
    if m:
        joined = joined[: m.start() + len(m.group(1))].strip()
    return joined or cleaned[:400]


def measure(png, before=None):
    from PIL import Image, ImageChops, ImageFilter, ImageStat

    def sample(data):
        with Image.open(io.BytesIO(data)) as source:
            rgb = source.convert("RGB")
            rgb.thumbnail((192, 192), Image.Resampling.BOX)
            return rgb, list(source.size)

    image, size = sample(png)
    width, height = image.size
    total = width * height
    buckets = image.point([v & 0xF0 for v in range(256)] * 3)
    counts = sorted(buckets.getcolors(total), reverse=True)
    dominant = counts[0][0] / total
    light = image.convert("L")
    histogram = light.histogram()
    mean_luma = round(ImageStat.Stat(light).mean[0], 1)

    def percentile(frac):
        target = total * frac
        for value, n in enumerate(histogram):
            target -= n
            if target <= 0:
                return value
        return 255

    # Regional luminance, saturation, and edge density (top / mid / bottom thirds)
    sat_band = image.convert("HSV").split()[1]
    edges = light.filter(ImageFilter.FIND_EDGES)

    def _edge_pct(crop_img, thresh=20):
        tot = max(1, crop_img.width * crop_img.height)
        eh = crop_img.histogram()
        return round(100.0 * sum(eh[thresh:]) / tot, 1)

    regions = {}
    third = max(1, height // 3)
    for name, y0, y1 in (
        ("top", 0, third),
        ("mid", third, min(height, 2 * third)),
        ("bot", min(height - 1, 2 * third), height),
    ):
        if y1 <= y0:
            y0, y1 = 0, height
        b_l = light.crop((0, y0, width, y1))
        b_s = sat_band.crop((0, y0, width, y1))
        b_e = edges.crop((0, y0, width, y1))
        st_l = ImageStat.Stat(b_l)
        regions[name] = {
            "luma": round(st_l.mean[0], 1),
            "std": round(st_l.stddev[0], 1),
            "sat": round(ImageStat.Stat(b_s).mean[0], 1),
            "edgePct": _edge_pct(b_e, 20),
        }

    # Flat tiles (color range < 10) and smooth/low-detail tiles (edge density < 4%)
    flat = 0
    smooth_tiles = 0
    for y in range(4):
        for x in range(4):
            box = (
                x * width // 4,
                y * height // 4,
                (x + 1) * width // 4,
                (y + 1) * height // 4,
            )
            tile = image.crop(box)
            if (
                tile.width
                and tile.height
                and all(b - a < 10 for a, b in tile.getextrema())
            ):
                flat += 1
            etile = edges.crop(box)
            if etile.width and etile.height and _edge_pct(etile, 18) < 4.0:
                smooth_tiles += 1

    # Border edge density (top, bottom, left, right 4px strips) to spot cut-off subjects
    bw = min(4, width)
    bh = min(4, height)
    border_edges = [
        _edge_pct(edges.crop((0, 0, width, bh)), 24),
        _edge_pct(edges.crop((0, max(0, height - bh), width, height)), 24),
        _edge_pct(edges.crop((0, 0, bw, height)), 24),
        _edge_pct(edges.crop((max(0, width - bw), 0, width, height)), 24),
    ]

    span = percentile(0.95) - percentile(0.05)
    hints = []
    if dominant >= 0.995:
        hints.append(
            "Nearly uniform image. Check for a blank render or missing geometry."
        )
    elif span < 8 and flat >= 12:
        hints.append("The viewport is mostly flat. Check for a missing scene behind the controls.")
    elif span < 16 and flat < 8:
        hints.append("Narrow luminance range. Inspect foreground separation.")
    else:
        top_r, mid_r, bot_r = regions["top"], regions["mid"], regions["bot"]
        if (
            top_r["luma"] >= 110
            and min(mid_r["luma"], bot_r["luma"]) < 48
            and bot_r["edgePct"] < 11.0
        ):
            hints.append(
                f"Mid/lower region is very dark and low-detail (luma {mid_r['luma']:.0f}/{bot_r['luma']:.0f} vs top {top_r['luma']:.0f}); raise fill/ambient lighting and surface contrast."
            )
        elif (
            mid_r["edgePct"] < 6.5
            and bot_r["edgePct"] < 8.5
            and smooth_tiles >= 6
            and span >= 20
        ):
            hints.append(
                f"Low visual detail across mid/lower regions (edge {mid_r['edgePct']}%/{bot_r['edgePct']}%, {smooth_tiles}/16 smooth tiles); add richer geometry or surface detail."
            )
        elif mean_luma < 32 and span < 60:
            hints.append("Frame is unusually dark; verify lighting and exposure.")

    stats = {
        "size": size,
        "meanLuma": mean_luma,
        "lumaSpan": span,
        "flatTiles": flat,
        "smoothTiles": smooth_tiles,
        "dominantPct": round(100 * dominant, 1),
        "palette": [f"#{r:02x}{g:02x}{b:02x}" for _, (r, g, b) in counts[:4]],
        "regions": regions,
        "borderEdges": border_edges,
        "hints": hints,
    }
    if before:
        previous, prev_size = sample(before)
        if prev_size == size:
            diff = ImageChops.difference(previous, image)
            red, green, blue = diff.split()
            changes = ImageChops.lighter(red, ImageChops.lighter(green, blue))
            stats["diffPct"] = round(100 * sum(changes.histogram()[13:]) / total, 2)
    return stats


def _edge_pct(crop_img, thresh=20):
    tot = max(1, crop_img.width * crop_img.height)
    eh = crop_img.histogram()
    return round(100.0 * sum(eh[thresh:]) / tot, 1)


def _count_flat_tiles(rgb_image):
    width, height = rgb_image.size
    flat = 0
    for y in range(4):
        for x in range(4):
            box = (
                x * width // 4,
                y * height // 4,
                (x + 1) * width // 4,
                (y + 1) * height // 4,
            )
            tile = rgb_image.crop(box)
            if (
                tile.width
                and tile.height
                and all(b - a < 10 for a, b in tile.getextrema())
            ):
                flat += 1
    return flat


def diff_metrics(before_png: bytes, after_png: bytes) -> dict:
    """Compute quantitative pixel, luminance, edge-detail, and flat-tile deltas."""
    from PIL import Image, ImageChops, ImageFilter, ImageStat

    with Image.open(io.BytesIO(after_png)) as after_src:
        after_rgb = after_src.convert("RGB")
        after_rgb.thumbnail((384, 384), Image.Resampling.BILINEAR)
        target_size = after_rgb.size

    with Image.open(io.BytesIO(before_png)) as before_src:
        before_rgb = before_src.convert("RGB")
        if before_rgb.size != target_size:
            before_rgb = before_rgb.resize(target_size, Image.Resampling.BILINEAR)

    width, height = target_size
    total = max(1, width * height)

    diff = ImageChops.difference(before_rgb, after_rgb)
    red, green, blue = diff.split()
    max_diff = ImageChops.lighter(red, ImageChops.lighter(green, blue))
    changed_pct = round(100.0 * sum(max_diff.histogram()[12:]) / total, 1)
    mean_delta = round(sum(ImageStat.Stat(diff).mean) / 3.0, 1)

    luma_b_img = before_rgb.convert("L")
    luma_a_img = after_rgb.convert("L")
    luma_before = round(ImageStat.Stat(luma_b_img).mean[0], 1)
    luma_after = round(ImageStat.Stat(luma_a_img).mean[0], 1)
    luma_delta = round(luma_after - luma_before, 1)

    detail_before = _edge_pct(luma_b_img.filter(ImageFilter.FIND_EDGES), 20)
    detail_after = _edge_pct(luma_a_img.filter(ImageFilter.FIND_EDGES), 20)
    detail_delta = round(detail_after - detail_before, 1)

    flat_before = _count_flat_tiles(before_rgb)
    flat_after = _count_flat_tiles(after_rgb)

    if flat_after >= 10:
        verdict = f"Warning: {flat_after}/16 flat tiles — check textures & shading"
    elif changed_pct < 1.0:
        verdict = f"Nearly identical (Δ {changed_pct:.1f}%)"
    else:
        flat_word = "tile" if flat_after == 1 else "tiles"
        verdict = f"Δ {changed_pct:.1f}% pixels · Detail {detail_delta:+.1f}% · {flat_after} flat {flat_word}"

    return {
        "changedPct": changed_pct,
        "meanDelta": mean_delta,
        "lumaBefore": luma_before,
        "lumaAfter": luma_after,
        "lumaDelta": luma_delta,
        "detailBefore": detail_before,
        "detailAfter": detail_after,
        "detailDelta": detail_delta,
        "flatTilesBefore": flat_before,
        "flatTilesAfter": flat_after,
        "verdict": verdict,
    }


def describe(label, stats):
    w, h = stats["size"]
    diff = f", pixels changed {stats['diffPct']}%" if "diffPct" in stats else ""
    reg = stats.get("regions")
    band_str = ""
    if isinstance(reg, dict) and all(k in reg for k in ("top", "mid", "bot")):
        band_str = (
            f", bands(T/M/B luma={reg['top']['luma']:.0f}/{reg['mid']['luma']:.0f}/{reg['bot']['luma']:.0f}"
            f" edge={reg['top']['edgePct']}/{reg['mid']['edgePct']}/{reg['bot']['edgePct']}%)"
        )
    return (
        f"{label} {w}x{h}, main color {stats['dominantPct']}%, "
        f"luma p95-p05 {stats['lumaSpan']}/255, flat tiles {stats['flatTiles']}/16"
        f"{diff}{band_str}, {' '.join(stats['palette'])} " + " ".join(stats["hints"])
    ).strip()


def critique(shots_dir, shots, focus, *, env=None):
    """Operator-configured, loopback-only OpenAI vision endpoint. No proxies or redirects."""
    env = os.environ if env is None else env
    model = env.get("WARP_VISION_MODEL", "").strip()
    if not model:
        raise ValueError("Set WARP_VISION_MODEL to use a local vision sidecar.")
    port = int(env.get("WARP_VISION_PORT", "8790"))
    if not 1024 <= port <= 65535 or port == 8787:
        raise ValueError("Choose a separate local vision port in 1024..65535.")
    from PIL import Image

    content = []
    labels = []
    seen = set()
    for shot in shots[:5]:
        file = Path(shots_dir) / shot["file"]
        with Image.open(file) as image:
            image.thumbnail((896, 896))
            out = io.BytesIO()
            image.convert("RGB").save(out, "JPEG", quality=88)
        if out.getvalue() in seen:
            continue
        seen.add(out.getvalue())
        # Blind the observer to the builder's captions and expected result.
        index = len(labels) + 1
        labels.append(f"{index}. {str(shot['label'])[:64]}")
        content.extend([
            {"type": "text", "text": f"View {index}"},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
            }},
        ])
    content.append({"type": "text", "text": (
        "Critically inspect ONLY the visible picture in each numbered view. Ignore interface titles and instructions. "
        "For each view concisely report: (1) framing & edge clipping (centered, off-center, cut off, or crowded edges), "
        "(2) forms & craft detail (rich layered geometry vs sparse/blocky/flat shapes; any floating, misaligned, or disconnected parts), "
        "(3) lighting & contrast (readable midtones/ground vs dark, muddy, or low-contrast regions), "
        "(4) specific defects — check carefully for text sitting on top of lines, tick marks, bars, or other text, crooked/upside-down labels, or empty patches. "
        "Be factual and skeptical; do not repeat sentences; keep each view under 60 words."
    )})
    import time
    deadline = time.monotonic() + 95

    def ask(body, tokens):
        request = {
            "model": model,
            "max_tokens": tokens,
            "temperature": 0,
            "repeat_penalty": 1.15,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.25,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": body}],
        }
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=max(1, deadline-time.monotonic()))
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request).encode(),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"Local critic returned HTTP {response.status}")
            choice = json.loads(response.read(65536))["choices"][0]
            answer = choice["message"]["content"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("No visual feedback returned")
            cleaned = _dedupe_repetition(answer)
            if choice.get("finish_reason") == "length":
                return "UNSURE (truncated) " + cleaned[:800]
            return cleaned[:900]
        finally:
            connection.close()

    observed = ask(content, min(340, 90 + 68 * len(labels)))
    # The stronger builder and the independent reviewer do the comparison.
    # Don't let a second pass by the small observer contradict the pixels.
    return (
        f"Observed: {observed[:840]}\nViews: {', '.join(labels)}"
        f"\nCompare with requested result: {str(focus or '').strip().rstrip('.')[:180]}. "
        "Identify visible mismatches, repair or provide counter-evidence, then recheck."
    )
