"""Registered brush layers for the existing Pi paintover renderer."""

import json
import math
import tempfile
from pathlib import Path

GUIDE = """Brush paintover. Keep the same inspect, palette, job.json and render workflow as the paintover skill.
For the requested brush route replace SVG files with transparent NAME.paint.txt layers. The following brush layer format supersedes SVG instructions for these layers. Do not call the new image paint action.
Use {"canvas":[W,H],"rect":[x,y,w,h],"layers":[{"file":"detail.paint.txt","mode":"lock"}]} in job.json. Use the ORIGINAL canvas size here. A layer starts with canvas w h #00000000 at the RECT SIZE. Use local pixel coordinates, origin at the top left of rect. Optional protect is a transparent paint score with opaque protected areas. Render with paintover(action='render',input=original,job='job.json') from the clean original. Use a fresh pass for revisions. Never modify the original."""


FINISH = """SVG first. Render a usable SVG base before spending time on refinements. For soft fabric highlights, reflected light or texture only when needed, append {"file":"finish.paint.txt","mode":"lock"} after all SVGs in the SAME job and render again from the clean source. Preserve SVG protect masks. Finish defaults to 14% opacity and clips automatically to pixels changed by SVG. Its first line must be canvas w h #00000000 (rect width and height). Use LOCAL coordinates (subtract rect origin), one command per line, translucent #RRGGBBAA colors. Commands: soft COLOR cx cy rx ry (fading ellipse), brush COLOR width x y x y ... (tapered), dry COLOR width x y x y ... (texture). Keep hard ink and cel edges crisp. Compare with base and omit finishing if worse."""


def brush_job(root, src, job, spec, dest, env):
    import numpy as np
    from PIL import Image
    from paint_engine import render
    from paintover_tools import _resolve_safe_path, _run_paint_cjs

    layers = spec.get("layers")
    if (
        not isinstance(layers, list)
        or not 1 <= len(layers) <= 12
        or not all(isinstance(v, dict) for v in layers)
    ):
        raise ValueError("Use 1 to 12 brush layers")
    rect = spec.get("rect")
    if not isinstance(rect, list) or len(rect) != 4 or not all(type(n) is int for n in rect):
        raise ValueError("Use integer rect [x,y,w,h]")
    x, y, w, h = rect
    if (
        min(x, y) < 0
        or min(w, h) < 16
        or max(w, h) > 2048
        or w * h > 1500000
        or w * h * len(layers) > 8000000
    ):
        raise ValueError("Check brush rect dimensions and layer count")
    with Image.open(src) as image:
        if (
            image.format != "PNG"
            or image.mode not in ("RGB", "RGBA")
            or getattr(image, "n_frames", 1) != 1
        ):
            raise ValueError("Use a clean RGB or RGBA PNG for brush paintover")
        if (
            image.width * image.height > 16000000
            or spec.get("canvas") != list(image.size)
            or x + w > image.width
            or y + h > image.height
        ):
            raise ValueError("Check original canvas and rect")
        original = image.convert("RGBA")

    def layer(name):
        if not isinstance(name, str) or not name.endswith(".paint.txt"):
            raise ValueError("Use only .paint.txt layers for brush jobs")
        path = _resolve_safe_path(job.parent, name)
        if path.stat().st_size > 192000:
            raise ValueError("Layer too large")
        text = path.read_text("utf-8-sig")
        header = next(
            (
                s.split()
                for s in text.splitlines()
                if s.strip() and not s.strip().startswith(("//", "#"))
            ),
            [],
        )
        # Accept a bare transparent size declaration only for registered finishes.
        if split and header in ([str(w), str(h), "#00000000"], [str(w), str(h), "#0000"]):
            lines = text.splitlines()
            first = next(i for i, line in enumerate(lines) if line.split() == header)
            lines[first] = "canvas " + lines[first].strip()
            text = "\n".join(lines)
            header.insert(0, "canvas")
        if (
            len(header) != 4
            or header[0] != "canvas"
            or list(map(int, header[1:3])) != [w, h]
            or header[-1].lower() not in ("#00000000", "#0000")
        ):
            raise ValueError(f"Start {name} with canvas {w} {h} #00000000 and use local coordinates")
        return np.asarray(render(text)[0], dtype=np.float32) / 255

    box = (x, y, x + w, y + h)
    base = np.asarray(original.crop(box), dtype=np.float32) / 255
    pixels = base.copy()
    allowed = 1.0
    split = next((i for i, row in enumerate(layers)
                  if str(row.get("file")).endswith(".paint.txt")), len(layers))
    if any(not str(row.get("file")).endswith(".paint.txt") for row in layers[split:]):
        raise ValueError("Place all SVG layers before brush finishing layers")
    if split:
        if split == len(layers) or any(row.get("mode", "lock") != "lock" for row in layers[split:]):
            raise ValueError("Hybrid jobs require lock-mode brush finishes after SVGs")

        def svg(name):
            if not isinstance(name, str) or not name.lower().endswith(".svg"):
                raise ValueError("Use SVG base layers and SVG protection masks")
            return str(_resolve_safe_path(job.parent, name))

        vector = dict(spec, layers=[dict(row, file=svg(row.get("file"))) for row in layers[:split]])
        if spec.get("protect"):
            vector["protect"] = svg(spec["protect"])
        with tempfile.TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "base.json"
            recipe.write_text(json.dumps(vector), "utf8")
            stage = Path(tmp) / "svg"
            _run_paint_cjs(["render", str(src), str(recipe), str(stage)], root, env)
            with Image.open(stage / "result.png") as result:
                pixels = np.asarray(result.convert("RGBA").crop(box), dtype=np.float32) / 255
        allowed = np.any(pixels != base, axis=2)
        layers = layers[split:]
    protected = layer(spec["protect"])[:, :, 3] if not split and spec.get("protect") else None
    for row in layers:
        mode = row.get("mode", "lock")
        opacity = row.get("opacity", 0.14 if split else 1)
        edges = row.get("fadeEdges", [0] * 4)
        if (
            not isinstance(opacity, (float, int))
            or not 0 <= opacity <= 1
            or mode not in ("lock", "over", "erase")
        ):
            raise ValueError("Unknown mode or opacity")
        if len(edges) != 4 or not all(math.isfinite(n) and n >= 0 for n in edges):
            raise ValueError("Invalid edge fade")
        rgba = layer(row["file"])
        coverage = rgba[:, :, 3] * opacity * allowed
        for offset, distance in zip(
            edges,
            [
                np.arange(w)[None, :],
                np.arange(h)[:, None],
                np.arange(w)[None, ::-1],
                np.arange(h)[::-1, None],
            ],
        ):
            if offset:
                k = np.clip((distance + 0.5) / offset, 0, 1)
                coverage *= k * k * (3 - 2 * k)
        a = pixels[:, :, 3]
        if mode == "erase":
            a *= 1 - coverage
        else:
            if mode == "lock":
                coverage = np.where(a > 0, coverage, 0)
            else:
                a[:] = coverage + a * (1 - coverage)
                coverage = coverage / np.maximum(a, 1e-9)
            pixels[:, :, :3] += (rgba[:, :, :3] - pixels[:, :, :3]) * coverage[:, :, None]
    if protected is not None:
        pixels = base + (pixels - base) * (1 - protected[:, :, None])
    patch = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype("uint8"))
    if patch.tobytes() == original.crop(box).tobytes():
        raise ValueError("No visible change in edit rectangle")
    original.paste(patch, (x, y))
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "edit.png"
        original.save(result)
        report = _run_paint_cjs(
            ["compare", str(src), str(result), str(dest), ",".join(map(str, rect))], root, env
        )
        if report.get("outsideRect") != 0:
            raise ValueError("Registration failed, changes outside the edit area")
        (dest / "result.png").write_bytes(result.read_bytes())
    return report
