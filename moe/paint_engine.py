"""Deterministic, non-executable layered paint scores for Pi Work."""

import hashlib
import io
import json
import math
import random
import re
import sys
import uuid
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from projects import FILE_LIMIT, atomic, safe

GUIDE = """For a new raster painting use Pi's native paint engine. Write NAME.paint.txt then call paintover(action='paint',job='NAME.paint.txt') for NAME.png and visual feedback. Edit that source to revise. No scripts. One command per line, // comments. Coordinates are x y pairs in pixels from top left. A stroke is one continuous path; start a new line for each disconnected mark. Colors #RRGGBB or #RRGGBBAA. Grammar:
canvas WIDTH HEIGHT COLOR
layer NAME [opacity 0..1] [normal|multiply|screen|erase]
clip x y x y x y ... (optional polygon mask for this entire layer)
wash TOP_COLOR BOTTOM_COLOR
poly COLOR x y x y x y ...
oval COLOR centerX centerY radiusX radiusY
soft COLOR centerX centerY radiusX radiusY (soft radial pigment, fades to transparent)
blur pixels (soften this layer before compositing, 0..48)
grain strength (paper texture on this layer, 0..1)
brush COLOR width x y x y ...  (curving tapered pressure)
dry COLOR width x y x y ...  (broken bristles)
line COLOR width x y x y ...  (constant)
scatter COLOR count radius centerX centerY spreadX spreadY
dabs COLOR count length width angleDegrees centerX centerY spreadX spreadY (varied directional paint marks)
bristle COLOR width x y x y ... (tapered broken fibers with pigment variation)
wet COLOR width x y x y ... (loads underlying paint into a soft stroke)
form COLOR centerX centerY radiusX radiusY lightX lightY (rounded volume, light direction from center)
shadow COLOR x y radiusX radiusY softness (soft horizontal cast shadow, softness 0..48)
region x y width height feather (soft rectangular mask on this layer only, feather 0..48)
For a focal figure use person or hand as described in the construction notes. Set lighting before details. Keep transparent glazes light enough to preserve foreground shapes. Use layers back to front, translucent pigments, intentional edge variety. Render and inspect before finishing. A subsequent paint replaces its own PNG."""


def prepare(text):
    """Normalize common spelling variants and diagnose the whole score in a single pass."""
    errors, warnings, lines = [], [], []
    arity = {
        "canvas": 3,
        "wash": 2,
        "form": 7,
        "shadow": 6,
        "region": 5,
        "soft": 5,
        "oval": 5,
        "scatter": 7,
        "dabs": 9,
        "blur": 1,
        "grain": 1,
    }
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.partition("//")[0].strip()
        if not line or line.startswith("#"):
            lines.append("")
            continue
        pieces = line.replace(",", " ").split()
        if not pieces:
            errors.append(f"Line {n}: expected command")
            lines.append("")
            continue
        cmd, *args = pieces
        cmd = cmd.lower()
        if cmd in ("person", "hound", "hand"):
            import figure

            try:
                figure.parse(line)
            except ValueError as exc:
                errors.append(f"Line {n}: {exc}")
        elif cmd == "layer":
            args = [arg for i, arg in enumerate(args) if not i or arg not in ("opacity", "blend")]
            if len(args) == 2 and args[-1] in ("normal", "screen", "erase", "multiply"):
                args.insert(1, "1")
            if not 1 <= len(args) <= 3:
                errors.append(f"Line {n}: layer NAME [opacity] [blend]")
        elif cmd in ("clip", "poly", "line", "dry", "brush", "wet", "bristle"):
            offset = {"clip": 0, "poly": 1}.get(cmd, 2)
            minimum = 6 if cmd in ("clip", "poly") else 4
            coords = len(args) - offset
            if coords < minimum or (coords % 2 and cmd in ("clip", "poly")):
                errors.append(
                    f"Line {n}: {cmd} needs at least {minimum // 2} full x y pairs, got {coords} coordinate values: {line[:140]}"
                )
            elif coords % 2:
                try:
                    val = float(args[-1])
                except ValueError:
                    val = math.nan
                if abs(val) <= 4096:
                    warnings.append(
                        f"Line {n} {cmd}: rendered {coords // 2} complete points, omitted unpaired trailing x={args.pop()}."
                    )
                else:
                    errors.append(f"Line {n}: invalid final coordinate")
        elif cmd not in arity:
            errors.append(f"Line {n}: unknown command {cmd[:32]}")
        elif len(args) != arity[cmd]:
            errors.append(
                f"Line {n}: {cmd} takes {arity[cmd]} arguments, got {len(args)}: {line[:120]}"
            )
        lines.append(" ".join([cmd] + args))
    if errors:
        raise ValueError("\n".join(errors[:8]).replace("Line ", "line "))
    return "\n".join(lines), warnings


def render(text, warnings=None, *, hide_poses=False, preview=False):
    import numpy as np
    from PIL import Image, ImageChops, ImageDraw, ImageFilter

    text, notes = prepare(text)
    if warnings is not None:
        warnings.extend(notes)
    blur = texture = 0

    scale = 1 if preview else 2
    base = layer = clip = None
    alpha, blend = 1.0, "normal"
    count = layers = cost = 0

    def color(value):
        if re.fullmatch(r"#[a-fA-F0-9]{3,4}", value):
            value = "#" + "".join(ch * 2 for ch in value[1:])
        if not re.fullmatch(r"#[a-fA-F0-9]{6}(?:[a-fA-F0-9]{2})?", value):
            raise ValueError("expected #RRGGBB or #RRGGBBAA")
        return tuple(bytes.fromhex(value[1:] + ("ff" if len(value) == 7 else "")))

    def flush():
        if layer is None:
            return
        if blur:
            layer.paste(
                layer.convert("RGBa").filter(ImageFilter.GaussianBlur(blur * scale)).convert("RGBA")
            )
        if texture:
            noise = np.random.default_rng(layers)
            field = noise.standard_normal((h, w), dtype=np.float32)
            tint = Image.fromarray(np.clip(128 + field * texture * 20, 0, 255).astype("uint8")).resize(
                base.size
            )
            mask = layer.getchannel("A")
            layer.paste(ImageChops.add(layer.convert("RGB"), tint.convert("RGB"), offset=-128))
            layer.putalpha(mask)
        if clip is not None:
            layer.putalpha(ImageChops.multiply(layer.getchannel("A"), clip))
        if alpha != 1:
            layer.putalpha(layer.getchannel("A").point(lambda a: round(a * alpha)))
        if blend == "erase":
            base.putalpha(
                ImageChops.multiply(base.getchannel("A"), ImageChops.invert(layer.getchannel("A")))
            )
            return
        if blend != "normal":
            mixed = getattr(ImageChops, blend)(base.convert("RGB"), layer.convert("RGB"))
            mixed = Image.composite(mixed, layer.convert("RGB"), base.getchannel("A"))
            mask = layer.getchannel("A")
            layer.paste(mixed)
            layer.putalpha(mask)
        base.alpha_composite(layer)

    def spend(n):
        nonlocal cost
        cost += n
        if cost > 65_000_000:
            raise ValueError("painting too complex; simplify marks")

    for n, raw in enumerate(text.splitlines(), 1):
        raw = raw.partition("//")[0].strip()
        if not raw:
            continue
        try:
            cmd = ""
            cmd, *args = raw.replace(",", " ").split()
            cmd = cmd.lower()
            if cmd == "canvas":
                w, h = map(int, args[:2])
                if (
                    base is not None
                    or len(args) != 3
                    or not (16 <= w <= 2048 and 16 <= h <= 2048 and w * h <= 1500000)
                ):
                    raise ValueError("one canvas, 16..2048 per side and <=1.5 MP")
                base = Image.new("RGBA", (w * scale, h * scale), color(args[2]))
                continue
            if base is None:
                raise ValueError("start with canvas WIDTH HEIGHT COLOR")
            if cmd == "layer" or layer is None:
                if layer is not None:
                    flush()
                layers += 1
                if layers > 32:
                    raise ValueError("maximum 32 layers")
                layer = Image.new("RGBA", base.size)
                clip = None
                blur = texture = 0
                alpha, blend = 1.0, "normal"
                if cmd == "layer":
                    if len(args) > 1:
                        alpha = float(args[1])
                    if len(args) > 2:
                        blend = args[2]
                    if (
                        len(args) > 3
                        or not 0 <= alpha <= 1
                        or blend not in ("normal", "multiply", "screen", "erase")
                    ):
                        raise ValueError("layer NAME opacity blend")
                    continue
            if cmd in ("person", "hound", "hand"):
                import figure

                pose = figure.draw(raw)
                spend(max(600000, w * h))
                if not hide_poses:
                    pose.raster(layer, scale)
                if warnings is not None:
                    warnings.extend(f"Line {n} · {x}" for x in pose.warnings)
                count += 1
                continue
            if cmd in ("blur", "grain"):
                amount = float(args[0])
                if not 0 <= amount <= (48 if cmd == "blur" else 1):
                    raise ValueError("blur range 0..48; grain range 0..1")
                spend(w * h)
                if cmd == "blur":
                    blur = amount
                else:
                    texture = amount
                continue
            if cmd == "clip":
                coords = list(map(float, args))
                if (
                    len(coords) < 6
                    or len(coords) % 2
                    or len(coords) > 512
                    or any(not abs(x) <= 4096 for x in coords)
                ):
                    raise ValueError("clip requires a polygon")
                spend(w * h)
                clip = Image.new("L", base.size)
                ImageDraw.Draw(clip).polygon([x * scale for x in coords], fill=255)
                continue
            if cmd == "region":
                x, y, rw, rh, feather = map(float, args)
                if not (
                    all(abs(v) <= 4096 for v in (x, y, rw, rh))
                    and min(rw, rh) > 0
                    and 0 <= feather <= 48
                ):
                    raise ValueError("region needs x y positiveWidth positiveHeight feather 0..48")
                spend(w * h)
                mask = Image.new("L", base.size)
                ImageDraw.Draw(mask).rectangle(
                    (x * scale, y * scale, (x + rw) * scale - 1, (y + rh) * scale - 1), fill=255
                )
                clip = (
                    ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(feather * scale)))
                    if feather
                    else mask
                )
                continue
            c = color(args[0])
            count += 1
            if count > 3000:
                raise ValueError("maximum 3000 marks")
            if cmd == "wash":
                if len(args) != 2:
                    raise ValueError("wash TOP BOTTOM")
                spend(w * h)
                ramp = np.linspace(c, color(args[1]), base.height).round().astype("uint8")
                layer.alpha_composite(
                    Image.fromarray(ramp[:, None, :]).resize(base.size, Image.Resampling.NEAREST)
                )
                continue
            nums = list(map(float, args[1:]))
            if len(nums) > 512 or any(not abs(x) <= 4096 for x in nums):
                raise ValueError("check coordinates")
            rng = random.Random(raw)
            width = 0
            if cmd in ("brush", "dry", "line", "bristle", "wet"):
                width = nums.pop(0)
                if not 0 < width <= 512:
                    raise ValueError("width must be positive and <=512")
            if cmd in ("form", "shadow"):
                x, y, rx, ry = nums[:4]
                if min(rx, ry) <= 0:
                    raise ValueError("positive radii required")
                if cmd == "shadow":
                    if not 0 <= nums[-1] <= 48:
                        raise ValueError("softness 0..48")
                    width = nums[-1] * 6
                points = [(x - rx, y - ry), (x + rx, y + ry)]
            elif cmd in ("oval", "soft", "scatter", "dabs"):
                if cmd == "dabs":
                    k, length, thickness, angle, x, y, rx, ry = nums
                    if not 1 <= k <= 2000 or not 0 < length <= 512 or not 0 < thickness <= 256:
                        raise ValueError("check dabs count, length and width")
                    spend(int(k * (length + thickness) * max(1, thickness)))
                    width = length + thickness
                elif cmd == "scatter":
                    k, r, x, y, rx, ry = nums
                    if not 1 <= k <= 2000 or not 0 < r <= 256:
                        raise ValueError("check scatter count/radius")
                    spend(int(k * max(r, 1) ** 2))
                    width = 2 * r
                else:
                    x, y, rx, ry = nums
                if min(rx, ry) < 0:
                    raise ValueError("negative radius")
                points = [(x - rx, y - ry), (x + rx, y + ry)]
            else:
                if (
                    cmd not in ("brush", "line", "dry", "poly", "wet", "bristle")
                    or len(nums) % 2
                    or len(nums) < (6 if cmd == "poly" else 4)
                ):
                    raise ValueError(
                        "expected poly, brush, dry, line, oval, scatter or wash with complete coordinates"
                    )
                points = list(zip(nums[::2], nums[1::2]))
            xs, ys = zip(*points)
            pad = width / 2 + 2
            left = max(0, math.floor(min(xs) - pad))
            top = max(0, math.floor(min(ys) - pad))
            right = min(w, math.ceil(max(xs) + pad))
            bottom = min(h, math.ceil(max(ys) + pad))
            if left >= right or top >= bottom:
                continue
            spend((right - left) * (bottom - top))
            mark = Image.new("RGBA", ((right - left) * scale, (bottom - top) * scale))
            d = ImageDraw.Draw(mark)
            pts = [((a - left) * scale, (b - top) * scale) for a, b in points]
            if cmd == "form":
                a, b = (x - left) * scale, (y - top) * scale
                lx, ly = nums[4:]
                mag = math.hypot(lx, ly) or 1
                xx = (np.arange(mark.width, dtype=np.float32)[None, :] - a) / (rx * scale)
                yy = (np.arange(mark.height, dtype=np.float32)[:, None] - b) / (ry * scale)
                rr = xx * xx + yy * yy
                z = np.sqrt(np.maximum(0, 1 - rr))
                lit = np.clip((xx * lx / mag + yy * ly / mag) * 0.79 + z * 0.61, 0, 1)
                out = np.empty((*rr.shape, 4), dtype="uint8")
                for j in range(3):
                    out[:, :, j] = np.clip(
                        c[j] * (0.53 + 0.53 * lit)
                        + (255 - c[j]) * 0.24 * lit**4
                        + (1 - z) ** 3 * (7 + 5 * j),
                        0,
                        255,
                    )
                out[:, :, 3] = (rr <= 1) * c[3]
                mark = Image.fromarray(out)
            elif cmd == "shadow":
                d.ellipse(pts, fill=c)
                mark.putalpha(mark.getchannel("A").filter(ImageFilter.GaussianBlur(nums[-1] * scale)))
            elif cmd == "soft":
                a, b = (x - left) * scale, (y - top) * scale
                dx = (np.arange(mark.width, dtype=np.float32) - a) / max(1, rx * scale)
                dy = (np.arange(mark.height, dtype=np.float32) - b) / max(1, ry * scale)
                opacity = np.maximum(0, 1 - dx[None, :] ** 2 - dy[:, None] ** 2) ** 2
                mark.paste(c, (0, 0, *mark.size))
                mark.putalpha(Image.fromarray((opacity * c[3]).astype("uint8")))
            elif cmd == "oval":
                d.ellipse(pts, fill=c)
            elif cmd == "poly":
                d.polygon(pts, fill=c)
            elif cmd == "scatter":
                for _ in range(int(k)):
                    a = (x - left + rng.uniform(-rx, rx)) * scale
                    b = (y - top + rng.uniform(-ry, ry)) * scale
                    z = r * rng.uniform(0.25, 1) * scale
                    d.ellipse((a - z, b - z, a + z, b + z), fill=c)
            elif cmd == "dabs":
                for _ in range(int(k)):
                    a = (x - left + rng.uniform(-rx, rx)) * scale
                    b = (y - top + rng.uniform(-ry, ry)) * scale
                    theta = math.radians(angle + rng.uniform(-14, 14))
                    u, v = math.cos(theta), math.sin(theta)
                    half = length * scale * rng.uniform(0.12, 0.5)
                    thick = thickness * scale * rng.uniform(0.14, 0.5)
                    tint = rng.uniform(0.86, 1.12)
                    fill = tuple(min(255, round(ch * tint)) for ch in c[:3]) + (
                        int(c[3] * rng.uniform(0.48, 1)),
                    )
                    d.polygon(
                        [
                            (a + u * l * half - v * r * thick, b + v * l * half + u * r * thick)
                            for l, r in (
                                (-1, 0),
                                (-0.65, -0.76),
                                (0.76, -1),
                                (1, 0.13),
                                (0.65, 0.79),
                                (-0.55, 1),
                            )
                        ],
                        fill=fill,
                    )
            elif cmd == "line":
                d.line(pts, fill=c, width=max(1, round(width * scale)), joint="curve")
            else:
                for _ in range(2):
                    pts = (
                        [pts[0]]
                        + [
                            (a * (1 - t) + u * t, b * (1 - t) + v * t)
                            for (a, b), (u, v) in zip(pts, pts[1:])
                            for t in (0.25, 0.75)
                        ]
                        + [pts[-1]]
                    )
                lengths = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
                total = max(0.001, sum(lengths))
                spend(int(total * max(width, 1) + len(pts) * max(1, width**2)))
                dist = 0
                for (a, b), (u, v), length in zip(pts, pts[1:], lengths):
                    steps = max(1, math.ceil(length / max(1, width * 0.24)))
                    for i in range(steps):
                        t = i / steps
                        z = (
                            width
                            * scale
                            * 0.5
                            * (
                                0.08
                                + 0.92 * max(0, math.sin(math.pi * (dist + t * length) / total)) ** 0.55
                            )
                        )
                        x = a + (u - a) * t
                        y = b + (v - b) * t
                        d.ellipse((x - z, y - z, x + z, y + z), fill=c)
                    dist += length
                if cmd == "wet":
                    box = (left * scale, top * scale, right * scale, bottom * scale)
                    pigment = Image.alpha_composite(base.crop(box), layer.crop(box)).convert("RGB")
                    blur = max(1, width * scale * 0.19)
                    pigment = pigment.filter(ImageFilter.GaussianBlur(blur))
                    wet_alpha = mark.getchannel("A").filter(ImageFilter.GaussianBlur(blur * 0.48))
                    mark = Image.blend(Image.new("RGB", mark.size, c[:3]), pigment, 0.42)
                    mark.putalpha(wet_alpha)
                if cmd in ("dry", "bristle"):
                    if cmd == "bristle":
                        mark.putalpha(mark.getchannel("A").point(lambda a: round(0.32 * a)))
                    # Sweep individual fibers along the curvature of the pressure envelope.
                    for _ in range(min(64, round(width * scale))):
                        offset = rng.uniform(-1.1, 1.1)
                        fiber = []
                        dist = 0
                        for (a, b), (u, v), length in zip(pts, pts[1:], lengths):
                            if length:
                                z = (
                                    width
                                    * scale
                                    * 0.5
                                    * max(0, math.sin(math.pi * dist / total)) ** 0.55
                                )
                                fiber.append(
                                    (
                                        a - (v - b) * offset * z / length,
                                        b + (u - a) * offset * z / length,
                                    )
                                )
                            dist += length
                        if len(fiber) > 1:
                            factor = rng.uniform(0.75, 1.23) if cmd == "bristle" else 1
                            d.line(
                                fiber,
                                fill=(
                                    tuple(min(255, round(ch * factor)) for ch in c[:3])
                                    if cmd == "bristle"
                                    else c[:3]
                                )
                                + (int(c[3] * rng.uniform(0.03, 1)),),
                                width=rng.randint(1, 3),
                            )
                    noise = np.random.default_rng(rng.randrange(2**32))
                    m = np.asarray(mark.getchannel("A"))
                    shape = (m.shape[0], m.shape[1])
                    grain = noise.uniform(0.45, 1, shape).astype("float32")

                    mark.putalpha(Image.fromarray(np.minimum(255, m * grain).astype("uint8")))
            layer.alpha_composite(mark, (left * scale, top * scale))
        except (ValueError, IndexError, OverflowError) as exc:
            raise ValueError(f"line {n} ({cmd}): {exc}") from exc
    if not count:
        raise ValueError("empty painting")
    flush()
    return base.resize((w, h), Image.Resampling.LANCZOS), layers, count


def paint(root, job, shots=None, allowed=()):
    from PIL import Image, PngImagePlugin

    import art_study

    if not isinstance(job, str) or not job.endswith(".paint.txt"):
        raise ValueError("use NAME.paint.txt")
    source = safe(root, job)
    output = job[:-10] + ".png"
    dest = safe(root, output)
    if allowed and str(Path(output)) not in allowed:
        raise ValueError("PNG outside allowed files")
    if dest.exists():
        with Image.open(dest) as prev:
            if prev.format != "PNG" or prev.info.get("PiSource") != job:
                raise ValueError("choose a new name; existing PNG protected")
    raw = source.read_bytes()
    if len(raw) > 192000:
        raise ValueError("score exceeds 192 KB")
    warnings = []
    image, layers, count = render(raw.decode("utf-8-sig"), warnings)
    info = PngImagePlugin.PngInfo()
    info.add_text("PiSource", job)
    info.add_text("SourceSHA256", hashlib.sha256(raw).hexdigest())
    buf = io.BytesIO()
    image.save(buf, "PNG", pnginfo=info)
    data = buf.getvalue()
    if len(data) > FILE_LIMIT:
        raise ValueError("PNG exceeds project limit")
    captures = []
    if shots:
        name = f"shot-{uuid.uuid4().int % 10**12}-{uuid.uuid4().hex[:6]}.png"
        atomic(shots / name, data)
        captures.append(
            dict(
                file=name,
                label="Painting · " + output,
                width=image.width,
                height=image.height,
                kind="painting",
            )
        )
        sheet = art_study.try_proof(shots, dict(screenshot=name))
        if sheet:
            captures.append(
                dict(file=sheet.name, label="Composition study", width=672, height=248, kind="study")
            )
    atomic(dest, data)
    return dict(
        ok=True,
        warnings=warnings[:10],
        summary=f"{output} {image.width}×{image.height} · {layers} layers · {count} marks",
        shots=captures,
    )


if __name__ == "__main__":
    try:
        req = json.load(sys.stdin)
        result = paint(
            Path.cwd().resolve(),
            req["job"],
            Path(req["shots"]) if req.get("shots") else None,
            req.get("allowed"),
        )
    except Exception as exc:
        result = dict(ok=False, error=str(exc)[:1400])
    print(json.dumps(result))
