"""2D Illustration & Sprite Paintover Engine for WarpDrive61 (`rra-paintover` bridge).

Wraps the Node + Sharp `rra-paintover/scripts/paint.cjs` workflow with:
- Strict draft-directory sandboxing (no traversal, symlinks, or absolute paths).
- Automatic discovery of `paint.cjs` and isolated `sharp` (`moe/target/paint-tools/node_modules`).
- Full-canvas coordinate grid when `rect` is omitted on `inspect`.
- Auto-incrementing fresh output directories (`paintover/inspect-01`, `paintover/pass-01`, ...).
- Fast multi-point 3x3 opaque `medianRGB` palette sampling (`palette`).
- Automatic unique `shot-<ts>-<hex6>.png` export into `WARP_PI_SHOTS` so WarpDrive61's
  Native Vision and Work UI `Captures` + Before/After Lightbox work seamlessly.

Standalone CLI:
    python -P paintover_tools.py --run < input.json
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_DRIVE_ABS_RE = re.compile(r"^[A-Za-z]:")
_IMAGE_EXTS = {".png", ".webp", ".jpg", ".jpeg", ".svg"}


def _resolve_safe_path(draft_dir: str | Path, rel_path: str | Path) -> Path:
    """Strictly validate `rel_path` stays inside `draft_dir` with no traversal or symlinks."""
    if not isinstance(rel_path, (str, Path)):
        raise ValueError("Path must be a string.")
    raw = str(rel_path).replace("\x00", "").strip()
    if not raw or "\x00" in str(rel_path):
        raise ValueError("Invalid relative path.")
    if raw.startswith(("/", "\\")) or _DRIVE_ABS_RE.match(raw):
        raise ValueError(f"Absolute paths are not allowed: {rel_path}")
    parts = [p for p in re.split(r"[\\/]+", raw) if p]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Path traversal is not allowed: {rel_path}")
    root = Path(draft_dir).resolve(strict=True)
    cur = root
    for part in parts:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            if os.path.islink(cur):
                raise ValueError(f"Symlinks are not allowed: {rel_path}")
            try:
                if hasattr(cur, "is_junction") and cur.is_junction():
                    raise ValueError(f"Junctions are not allowed: {rel_path}")
            except OSError:
                pass
    resolved = cur.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes draft directory: {rel_path}")
    return resolved


def find_paint_script() -> Path:
    """Locate `rra-paintover/scripts/paint.cjs` across configured skill roots."""
    candidates: list[Path] = []
    env_script = os.environ.get("WARP_PAINTOVER_SCRIPT", "").strip()
    if env_script:
        candidates.append(Path(env_script))
    home = Path.home()
    candidates.extend(
        [
            HERE / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
            HERE / "target" / "workbench" / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
            home / ".codex" / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
            home / ".gemini" / "config" / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
            home / ".agents" / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
            home / ".claude" / "skills" / "rra-paintover" / "scripts" / "paint.cjs",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "rra-paintover/scripts/paint.cjs not found. Install the rra-paintover skill first."
    )


def find_sharp_node_path() -> str:
    """Return NODE_PATH containing `sharp` (preferring isolated `moe/target/paint-tools`)."""
    paths: list[str] = []
    local_nm = HERE / "target" / "paint-tools" / "node_modules"
    if (local_nm / "sharp").is_dir():
        paths.append(str(local_nm.resolve()))
    existing = os.environ.get("NODE_PATH", "").strip()
    if existing:
        paths.append(existing)
    return os.pathsep.join(paths)


def _png_size(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) >= 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            w, h = struct.unpack(">II", hdr[16:24])
            return int(w), int(h)
    except OSError:
        pass
    return 0, 0


def _image_dimensions(path: Path, node_env: dict[str, str]) -> tuple[int, int]:
    ext = path.suffix.lower()
    if ext == ".png":
        w, h = _png_size(path)
        if w > 0 and h > 0:
            return w, h
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        try:
            from PIL import Image

            with Image.open(path) as im:
                return int(im.width), int(im.height)
        except Exception:
            pass
    # Fallback to sharp metadata (handles SVG too)
    proc = subprocess.run(
        [
            "node",
            "-e",
            "const s=require('sharp');s(process.argv[1]).metadata().then(m=>console.log(JSON.stringify([m.width,m.height])))",
            str(path),
        ],
        env=node_env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        dims = json.loads(proc.stdout.strip().splitlines()[-1])
        return int(dims[0]), int(dims[1])
    raise ValueError(f"Could not determine image dimensions for {path.name}")


def _parse_rect(rect: Any) -> list[int] | None:
    if rect is None or rect == "":
        return None
    if isinstance(rect, str):
        cleaned = rect.strip().strip("[](){}")
        parts = [p.strip() for p in re.split(r"[\s,]+", cleaned) if p.strip()]
    elif isinstance(rect, (list, tuple)):
        parts = list(rect)
    else:
        raise ValueError("rect must be [x, y, width, height] or 'x,y,width,height'.")
    if len(parts) != 4:
        raise ValueError("rect must have exactly 4 integers: x, y, width, height.")
    vals = [int(round(float(str(v).strip().strip("[](){}")))) for v in parts]
    if vals[0] < 0 or vals[1] < 0 or vals[2] <= 0 or vals[3] <= 0:
        raise ValueError(f"Invalid rect values: {vals}")
    return vals


def _parse_samples(samples: Any) -> list[tuple[int, int]]:
    if not samples:
        return []
    out: list[tuple[int, int]] = []
    if isinstance(samples, str):
        raw = samples.strip()
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    samples = parsed
            except ValueError:
                pass
    items = samples if isinstance(samples, (list, tuple)) else [samples]
    for item in items:
        if isinstance(item, str):
            cleaned = item.strip().strip("[](){}")
            parts = [p.strip() for p in re.split(r"[\s,]+", cleaned) if p.strip()]
            if len(parts) == 2:
                out.append((int(round(float(parts[0]))), int(round(float(parts[1])))))
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((int(round(float(item[0]))), int(round(float(item[1])))))
        elif isinstance(item, dict) and "x" in item and "y" in item:
            out.append((int(round(float(item["x"]))), int(round(float(item["y"])))))
    return out[:20]


def _analyze_image_palette_and_alpha(src: Path) -> dict[str, Any]:
    """Fast scan of image transparency, corner background color, and dominant material swatches with representative (x,y)."""
    try:
        from PIL import Image
    except ImportError:
        return {}
    if src.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        return {}
    try:
        with Image.open(src) as im:
            rgba = im.convert("RGBA")
            w, h = rgba.size
            px = rgba.load()
            step = max(2, min(w, h) // 128)
            transparent_px = 0
            total_px = 0
            # Sample corners to detect flat opaque backdrop color
            corners = [px[2, 2], px[w - 3, 2], px[2, h - 3], px[w - 3, h - 3]]
            bg_rgb = None
            if all(c[3] >= 245 for c in corners):
                c0 = corners[0][:3]
                if all(sum(abs(c[k] - c0[k]) for k in range(3)) <= 24 for c in corners[1:]):
                    bg_rgb = c0

            # Quantize non-background opaque pixels into coarse 24-level RGB buckets to discover distinct materials
            buckets: dict[tuple[int, int, int], list[Any]] = {}
            for y in range(0, h, step):
                for x in range(0, w, step):
                    r, g, b, a = px[x, y]
                    total_px += 1
                    if a < 245:
                        transparent_px += 1
                        continue
                    if bg_rgb is not None and (abs(r - bg_rgb[0]) + abs(g - bg_rgb[1]) + abs(b - bg_rgb[2])) <= 28:
                        continue
                    key = (r // 24, g // 24, b // 24)
                    entry = buckets.get(key)
                    if entry is None:
                        buckets[key] = [1, r, g, b, x, y]
                    else:
                        entry[0] += 1
                        entry[1] += r
                        entry[2] += g
                        entry[3] += b
                        # Keep a representative pixel near the bucket's spatial median by reservoir-updating periodically
                        if entry[0] % 7 == 0:
                            entry[4] = x
                            entry[5] = y

            # Merge nearby RGB clusters and report top 10 distinct material swatches (with real pixel coords!)
            ranked = sorted(buckets.values(), key=lambda e: e[0], reverse=True)
            swatches = []
            for cnt, sr, sg, sb, rx, ry in ranked:
                if cnt < 4:
                    break
                mr, mg, mb = sr // cnt, sg // cnt, sb // cnt
                if any(abs(mr - s["_rgb"][0]) + abs(mg - s["_rgb"][1]) + abs(mb - s["_rgb"][2]) < 48 for s in swatches):
                    continue
                # Refine exact 3x3 medianRGB at (rx, ry)
                vals = ([], [], [])
                for jj in range(max(0, ry - 1), min(h, ry + 2)):
                    for ii in range(max(0, rx - 1), min(w, rx + 2)):
                        pr, pg, pb, pa = px[ii, jj]
                        if pa >= 245:
                            vals[0].append(pr)
                            vals[1].append(pg)
                            vals[2].append(pb)
                if vals[0]:
                    n = len(vals[0])
                    m3 = [sorted(v)[n // 2] for v in vals]
                    hx = f"#{m3[0]:02x}{m3[1]:02x}{m3[2]:02x}"
                else:
                    hx = f"#{mr:02x}{mg:02x}{mb:02x}"
                swatches.append({"hex": hx, "at": [rx, ry], "pixels": cnt, "_rgb": (mr, mg, mb)})
                if len(swatches) >= 10:
                    break
            for s in swatches:
                s.pop("_rgb", None)
            has_alpha = transparent_px > max(4, total_px // 200)
            return {
                "has_transparency": has_alpha,
                "opaque_background": f"#{bg_rgb[0]:02x}{bg_rgb[1]:02x}{bg_rgb[2]:02x}" if (not has_alpha and bg_rgb) else None,
                "dominant_swatches": swatches,
            }
    except Exception:
        return {}


def _enhance_full_grid(grid_png: Path, w: int, h: int) -> None:
    """Add crisp interior coordinate cross-labels on large grids so VLMs read mid-canvas x/y accurately."""
    if max(w, h) < 400 or not grid_png.is_file():
        return
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return
    try:
        with Image.open(grid_png) as im:
            img = im.convert("RGBA")
        gw, gh = img.size
        sx = gw / float(w)
        sy = gh / float(h)
        step = 100 if max(w, h) >= 700 else 50
        overlay = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        # Draw clear major 100px lines & repeated interior coordinate pills at 25%, 50%, 75%
        for xv in range(step, w, step):
            gx = int(round(xv * sx))
            draw.line([(gx, 0), (gx, gh)], fill=(255, 196, 40, 130), width=1)
            for frac in (0.33, 0.66):
                gy = int(gh * frac)
                lbl = f"x={xv}"
                draw.rectangle([gx + 2, gy - 1, gx + 36, gy + 11], fill=(20, 22, 28, 195))
                draw.text((gx + 4, gy), lbl, fill=(255, 240, 170, 255))
        for yv in range(step, h, step):
            gy = int(round(yv * sy))
            draw.line([(0, gy), (gw, gy)], fill=(255, 196, 40, 130), width=1)
            for frac in (0.25, 0.50, 0.75):
                gx = int(gw * frac)
                lbl = f"y={yv}"
                draw.rectangle([gx + 2, gy - 1, gx + 36, gy + 11], fill=(20, 22, 28, 195))
                draw.text((gx + 4, gy), lbl, fill=(140, 255, 235, 255))
        out = Image.alpha_composite(img, overlay).convert("RGB")
        out.save(grid_png)
    except Exception:
        pass


def _fresh_out_dir(draft_root: Path, rel_hint: str | None, prefix: str) -> tuple[Path, str]:
    if rel_hint and str(rel_hint).strip():
        cand = _resolve_safe_path(draft_root, str(rel_hint).strip())
        if not cand.exists():
            return cand, cand.relative_to(draft_root).as_posix()
        # If user/model reused an existing folder name, auto-suffix cleanly so paint.cjs succeeds.
        stem = cand.name
        parent = cand.parent
        for i in range(2, 200):
            nxt = parent / f"{stem}-{i:02d}"
            if not nxt.exists():
                return nxt, nxt.relative_to(draft_root).as_posix()
    base = draft_root / "paintover"
    for i in range(1, 500):
        cand = base / f"{prefix}-{i:02d}"
        if not cand.exists():
            return cand, cand.relative_to(draft_root).as_posix()
    raise RuntimeError("Could not allocate a fresh paintover output directory.")


def _copy_shot(src_png: Path, shot_dir: Path | None, label: str, kind: str) -> dict[str, Any] | None:
    if not shot_dir or not src_png.is_file():
        return None
    shot_dir.mkdir(parents=True, exist_ok=True)
    fname = f"shot-{int(time.time() * 1000)}-{secrets.token_hex(3)}.png"
    dst = shot_dir / fname
    shutil.copy2(src_png, dst)
    w, h = _png_size(dst)
    return {
        "file": fname,
        "path": str(dst),
        "label": label,
        "kind": kind,
        "width": w,
        "height": h,
    }


def _node_env() -> dict[str, str]:
    env = os.environ.copy()
    np = find_sharp_node_path()
    if np:
        env["NODE_PATH"] = np
    return env


def _run_paint_cjs(args: list[str], cwd: Path, env: dict[str, str], timeout_s: int = 45) -> dict[str, Any]:
    script = find_paint_script()
    proc = subprocess.run(
        ["node", str(script), *args],
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or f"paint.cjs exited with code {proc.returncode}").strip()
        raise RuntimeError(msg[:800])
    out = proc.stdout.strip()
    if not out:
        raise RuntimeError("paint.cjs produced empty output.")
    return json.loads(out)


def sample_palette(draft_dir: str | Path, rel_input: str, samples: Any) -> dict[str, Any]:
    """Sample exact RGBA + 3x3 opaque medianRGB hex swatches at native pixel coordinates."""
    draft_root = Path(draft_dir).resolve(strict=True)
    src = _resolve_safe_path(draft_root, rel_input)
    if not src.is_file():
        raise FileNotFoundError(f"Image not found: {rel_input}")
    pts = _parse_samples(samples)
    if not pts:
        raise ValueError("Provide at least one [x, y] sample coordinate.")

    from PIL import Image

    with Image.open(src) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        px = rgba.load()
        out = []
        for a, b in pts:
            if not (0 <= a < w and 0 <= b < h):
                raise ValueError(f"Sample point ({a},{b}) outside {w}x{h} canvas.")
            vals = ([], [], [])
            for j in range(max(0, b - 1), min(h, b + 2)):
                for i in range(max(0, a - 1), min(w, a + 2)):
                    r, g, bl, al = px[i, j]
                    if al >= 245:
                        vals[0].append(r)
                        vals[1].append(g)
                        vals[2].append(bl)
            n = len(vals[0])
            med_hex = None
            if n:
                med = [sorted(v)[n // 2] for v in vals]
                med_hex = f"#{med[0]:02x}{med[1]:02x}{med[2]:02x}"
            c_rgba = list(px[a, b])
            out.append({"at": [a, b], "rgba": c_rgba, "opaque": n, "medianRGB": med_hex})
    return {
        "ok": True,
        "action": "palette",
        "canvas": [w, h],
        "samples": out,
        "shots": [],
        "summary": f"Sampled {len(out)} swatch(es) on {w}x{h} ({rel_input})",
    }


def run_paintover(
    draft_dir: str | Path,
    payload: dict[str, Any],
    *,
    shot_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one `rra-paintover` operation (`inspect`, `palette`, `render`, or `compare`)."""
    draft_root = Path(draft_dir).resolve(strict=True)
    action = str(payload.get("action") or "").strip().lower()
    if action not in ("inspect", "palette", "render", "compare"):
        raise ValueError("action must be one of: inspect, palette, render, compare")

    shot_path = Path(shot_dir) if shot_dir else None
    if action == "palette":
        rel_in = str(payload.get("input") or payload.get("path") or "").strip()
        if not rel_in:
            raise ValueError("Provide `input` image path for palette sampling.")
        return sample_palette(draft_root, rel_in, payload.get("samples"))

    env = _node_env()

    if action == "inspect":
        rel_in = str(payload.get("input") or payload.get("path") or "").strip()
        if not rel_in:
            raise ValueError("Provide `input` image path for inspect.")
        src = _resolve_safe_path(draft_root, rel_in)
        if not src.is_file():
            raise FileNotFoundError(f"Image not found: {rel_in}")
        if src.suffix.lower() not in _IMAGE_EXTS:
            raise ValueError(f"Unsupported image format for paintover: {src.suffix}")

        rect = _parse_rect(payload.get("rect"))
        full_canvas = False
        if rect is None:
            w, h = _image_dimensions(src, env)
            rect = [0, 0, w, h]
            full_canvas = True
        samples = _parse_samples(payload.get("samples"))
        out_abs, out_rel = _fresh_out_dir(draft_root, payload.get("out_dir"), "inspect")
        out_abs.parent.mkdir(parents=True, exist_ok=True)

        cli_args = [
            "inspect",
            str(src),
            ",".join(str(v) for v in rect),
            str(out_abs),
            *[f"{a},{b}" for a, b in samples],
        ]
        report = _run_paint_cjs(cli_args, draft_root, env)
        if full_canvas:
            _enhance_full_grid(out_abs / "grid.png", rect[2], rect[3])
        analysis = _analyze_image_palette_and_alpha(src) if full_canvas else {}
        shots = []
        lbl = (
            f"Paintover · Full Grid ({rect[2]}x{rect[3]})"
            if full_canvas
            else f"Paintover · Grid ({rect[0]},{rect[1]} {rect[2]}x{rect[3]})"
        )
        grid_shot = _copy_shot(out_abs / "grid.png", shot_path, lbl, "grid")
        if grid_shot:
            shots.append(grid_shot)
        return {
            "ok": True,
            "action": "inspect",
            "out_dir": out_rel,
            "full_canvas": full_canvas,
            "report": report,
            "analysis": analysis,
            "shots": shots,
            "summary": (
                f"Inspected {rel_in} rect={rect} -> {out_rel}/grid.png"
                + (f" ({len(report.get('samples') or [])} swatches)" if samples else "")
            ),
        }

    if action == "render":
        rel_in = str(payload.get("input") or "").strip()
        rel_job = str(payload.get("job") or "").strip()
        if not rel_in or not rel_job:
            raise ValueError("Provide both `input` (clean original image) and `job` (job.json) for render.")
        src = _resolve_safe_path(draft_root, rel_in)
        job_file = _resolve_safe_path(draft_root, rel_job)
        if not src.is_file():
            raise FileNotFoundError(f"Original image not found: {rel_in}")
        if not job_file.is_file():
            raise FileNotFoundError(f"Job JSON not found: {rel_job}")
        # Pre-validate referenced SVG files stay strictly inside draft_root.
        job_data = json.loads(job_file.read_text(encoding="utf-8-sig"))
        job_dir = job_file.parent
        ref_files = []
        if job_data.get("protect"):
            ref_files.append(str(job_data["protect"]))
        for lay in job_data.get("layers") or []:
            if isinstance(lay, dict) and lay.get("file"):
                ref_files.append(str(lay["file"]))
        for rf in ref_files:
            rel_layer = (job_dir / rf).resolve(strict=False)
            if not rel_layer.is_relative_to(draft_root):
                raise ValueError(f"Layer SVG path escapes draft directory: {rf}")

        out_abs, out_rel = _fresh_out_dir(draft_root, payload.get("out_dir"), "pass")
        out_abs.parent.mkdir(parents=True, exist_ok=True)
        if any(path.endswith(".paint.txt") for path in ref_files):
            from paint_patch import brush_job
            report = brush_job(draft_root,src,job_file,job_data,out_abs,env)
        else:
            report = _run_paint_cjs(["render", str(src), str(job_file), str(out_abs)], draft_root, env)

        warnings: list[str] = []
        if int(report.get("border") or 0) > 0:
            warnings.append(
                f"{report['border']} changed pixel(s) touch the rect border — widen rect or pull strokes inward to avoid a visible cutoff."
            )
        modes = {str((l or {}).get("mode", "lock")).lower() for l in (job_data.get("layers") or [])}
        if int(report.get("alphaChanges") or 0) > 0 and "erase" not in modes and "over" not in modes:
            warnings.append(
                f"Unexpected alphaChanges={report['alphaChanges']} on lock-only layers."
            )

        pass_tag = Path(out_rel).name
        shots = []
        for fname, label, kind in (
            ("compare.png", f"Paintover · Compare ({pass_tag})", "compare"),
            ("result.png", f"Paintover · Result 1x ({pass_tag})", "result"),
            ("changes.png", f"Paintover · Changes ({pass_tag})", "changes"),
        ):
            sh = _copy_shot(out_abs / fname, shot_path, label, kind)
            if sh:
                shots.append(sh)

        return {
            "ok": True,
            "action": "render",
            "out_dir": out_rel,
            "result_path": f"{out_rel}/result.png",
            "compare_path": f"{out_rel}/compare.png",
            "changes_path": f"{out_rel}/changes.png",
            "report": report,
            "warnings": warnings,
            "shots": shots,
            "summary": (
                f"Rendered {out_rel}/result.png: {report.get('changes', 0)} px changed, "
                f"alphaChanges={report.get('alphaChanges', 0)}, border={report.get('border', 0)}, "
                f"bounds={report.get('changedBounds')}"
            ),
        }

    # action == "compare"
    rel_before = str(payload.get("before") or payload.get("input") or "").strip()
    rel_after = str(payload.get("after") or "").strip()
    if not rel_before or not rel_after:
        raise ValueError("Provide both `before` and `after` image paths for compare.")
    src_a = _resolve_safe_path(draft_root, rel_before)
    src_b = _resolve_safe_path(draft_root, rel_after)
    if not src_a.is_file():
        raise FileNotFoundError(f"Before image not found: {rel_before}")
    if not src_b.is_file():
        raise FileNotFoundError(f"After image not found: {rel_after}")
    rect = _parse_rect(payload.get("rect"))
    out_abs, out_rel = _fresh_out_dir(draft_root, payload.get("out_dir"), "compare")
    out_abs.parent.mkdir(parents=True, exist_ok=True)
    cli_args = ["compare", str(src_a), str(src_b), str(out_abs)]
    if rect is not None:
        cli_args.append(",".join(str(v) for v in rect))
    report = _run_paint_cjs(cli_args, draft_root, env)
    warnings = []
    if int(report.get("outsideRect") or 0) > 0:
        warnings.append(
            f"outsideRect={report['outsideRect']} pixels changed outside the target rect!"
        )
    if int(report.get("border") or 0) > 0:
        warnings.append(f"border={report['border']} changed pixels touch the rect border.")
    shots = []
    for fname, label, kind in (
        ("compare.png", f"Paintover · Diff ({Path(out_rel).name})", "compare"),
        ("changes.png", f"Paintover · Diff Map ({Path(out_rel).name})", "changes"),
    ):
        sh = _copy_shot(out_abs / fname, shot_path, label, kind)
        if sh:
            shots.append(sh)
    return {
        "ok": True,
        "action": "compare",
        "out_dir": out_rel,
        "report": report,
        "warnings": warnings,
        "shots": shots,
        "summary": (
            f"Compared {rel_before} vs {rel_after}: changes={report.get('changes', 0)}, "
            f"outsideRect={report.get('outsideRect', 0)}, alphaChanges={report.get('alphaChanges', 0)}, "
            f"border={report.get('border', 0)}"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = list(sys.argv[1:] if argv is None else argv)
    mode = args[0] if args else "--run"
    try:
        sys.path.insert(0,str(HERE))
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if mode != "--run":
            raise ValueError("Usage: python -P paintover_tools.py --run < input.json")
        draft_dir = payload.get("draft_dir") or str(Path.cwd())
        result = run_paintover(draft_dir, payload, shot_dir=payload.get("shot_dir"))
        sys.stdout.write(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
