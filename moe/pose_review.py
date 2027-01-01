"""Inspect model-authored visible landmarks while keeping rendering independent of the optional ONNX audit."""

import hashlib
import io
import math
import re
from pathlib import Path

import figure
from projects import atomic

ONNX = Path(__file__).resolve().parent / "target/pose-eval/pose_estimation_mediapipe_2023mar.onnx"
DIGEST = "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f"


def estimate(image, expected):
    """Compare a human crop with the rig, without forcing anatomical left to be the near side."""
    if not ONNX.is_file() or ONNX.stat().st_size != 5557238:
        return None
    import numpy as np
    import onnxruntime as rt
    from PIL import ImageOps

    raw = ONNX.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        return None
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = rt.InferenceSession(raw, sess_options=opt, providers=["CPUExecutionProvider"])
    img = ImageOps.pad(image.convert("RGB"), (256, 256), color="#707070")
    result = session.run(
        None, {session.get_inputs()[0].name: np.asarray(img)[None].astype("float32") / 255}
    )
    conf = float(result[1].item())
    if not math.isfinite(conf) or conf < 0.65:
        return {"status": "no reliable detection"}
    landmarks = result[0].reshape(-1, 5)
    scale = max(image.size) / 256
    delta = (complex(*image.size) - complex(256, 256) * scale) / 2
    match = []
    for swap in (0, 1):
        errs = {}
        for off, side in enumerate(("far", "near")):
            for idx, part in [
                (11, "Shoulder"),
                (13, "Elbow"),
                (15, "Wrist"),
                (23, "Hip"),
                (25, "Knee"),
                (27, "Ankle"),
            ]:
                x, y, _, vis, pres = landmarks[idx + (off ^ swap)]
                if min(vis, pres) < 0.62 or not np.all(np.isfinite([x, y, vis, pres])):
                    continue
                point = complex(x, y) * scale + delta
                name = side + part
                errs[name] = round(abs(point - expected[name]) / max(image.size), 3)
        if len(errs) >= 6:
            match.append(errs)
    if not match:
        return {"status": "insufficient visible joints"}
    errors = min(match, key=lambda x: sum(x.values()))
    return {
        "status": "advisory",
        "matched": len(errors),
        "medianCropError": round(float(np.median(list(errors.values()))), 3),
        "review": [k for k, v in errors.items() if v > 0.15],
    }


def register(source, report, frame):
    """Map generated joints through Chrome's actual SVG transforms or direct canvas pixels."""
    if report:
        visual = report.get("visual") or {}
        vw, vh = visual.get("viewport") or frame.size
        if not vw or not vh:
            return
        matrices = iter((visual.get("svgs") or [{}])[0].get("poseMatrices") or [])
        for m in figure.SLOT.finditer(source):
            pos = next(matrices, None)
            if not pos or pos.get("id") != m[2]:
                continue
            a, b, c, d, e, f = map(float, pos["matrix"])
            if not all(math.isfinite(x) and abs(x) < 1e6 for x in [a, b, c, d, e, f]):
                continue

            def project(p):
                return complex(
                    (p.real * a + p.imag * c + e) * frame.width / vw,
                    (p.real * b + p.imag * d + f) * frame.height / vh,
                )

            rig = figure.draw(m[1])
            yield rig, {name: project(p) for name, p in rig.anchors.items()}
    else:
        for line in source.splitlines():
            if not re.match(r"^\s*(?:person|hound|hand)\s", line, re.I):
                continue
            rig = figure.draw(line.partition("//")[0])
            yield rig, rig.anchors


def pose_visibility(source, actual, hidden, report=None):
    """Measure image contribution around projected joints. Occlusion can be intentional.

    Hiding all poses is one extra render regardless of actor count. Overlapping
    actors can still light up one another's landmarks. Do not use as a hard gate.
    """
    from PIL import Image, ImageChops

    def rgb(data):
        if isinstance(data, bytes):
            with Image.open(io.BytesIO(data)) as im:
                return im.convert("RGB")
        if data.mode == "RGBA":
            backing = Image.new("RGB", data.size, "#808080")
            backing.paste(data, mask=data.getchannel("A"))
            return backing
        return data.convert("RGB")

    full, without = rgb(actual), rgb(hidden)
    if full.size != without.size:
        return []
    channels = ImageChops.difference(full, without).split()
    signal = ImageChops.lighter(channels[0], ImageChops.lighter(channels[1], channels[2]))
    mask = signal.point(lambda value: 255 if value >= 12 else 0)
    rows = []
    for rig, points in register(source, report, full):
        person = rig.mode == "person"
        length = (
            abs(points["shoulders"] - points["hips"])
            if person
            else abs(points["MiddleMCP"] - points["Wrist"])
            if rig.mode == "hand"
            else abs(points["chest"] - points["rump"])
        )
        r = max(2, min(42, round(length * 0.062)))
        low = []
        off = []
        levels = {}
        names = (["Wrist"] if rig.mode == "hand" else ["head"]) + list(
            dict.fromkeys(k for chain in rig.chains for k in chain[1:])
        )
        for k in names:
            p = points[k]
            x, y = round(p.real), round(p.imag)
            if not (0 <= x < full.width and 0 <= y < full.height):
                off.append(k)
                continue
            crop = mask.crop(
                (max(0, x - r), max(0, y - r), min(full.width, x + r + 1), min(full.height, y + r + 1))
            )
            fraction = crop.histogram()[255] / (crop.width * crop.height)
            levels[k] = round(fraction, 3)
            if fraction < 0.06:
                low.append(k)
        rows.append(dict(contribution=levels, low=low, outside=off))
        if len(rows) >= 3:
            break
    return rows


def sheet(source, shot, dest, report=None, detector=True):
    from PIL import Image, ImageDraw, ImageOps

    with Image.open(shot) as original:
        if original.width * original.height > 8_000_000:
            return []
        rgba = original.convert("RGBA")
        img = rgba.convert("RGB")
    if report:
        visibility = (report.get("visual") or {}).get("poseVisibility") or []
    elif re.search(r"^\s*(person|hound|hand)\s", source, re.M | re.I):
        import paint_engine

        try:
            hidden = paint_engine.render(source, hide_poses=True)[0]
            visibility = pose_visibility(source, rgba, hidden)
        except (ValueError, OSError, OverflowError):
            visibility = []
    else:
        return []
    panels = []
    stats = []
    for actor, (rig, points) in enumerate(register(source, report, img)):
        if len(panels) >= 3:
            break
        xs = [p.real for p in points.values()]
        ys = [p.imag for p in points.values()]
        pad = max(max(xs) - min(xs), max(ys) - min(ys)) * 0.135
        if pad < 3:
            continue
        x0 = max(0, math.floor(min(xs) - pad))
        y0 = max(0, math.floor(min(ys) - pad))
        x1 = min(img.width, math.ceil(max(xs) + pad))
        y1 = min(img.height, math.ceil(max(ys) + pad))
        if min(x1 - x0, y1 - y0) < 20:
            continue
        crop = img.crop((x0, y0, x1, y1))
        local = {k: p - complex(x0, y0) for k, p in points.items()}
        info = rig.report()
        info["bounds"] = [x0, y0, x1, y1]
        focus = ("farHand", "nearHand") if rig.mode == "person" else ("nose", "nearFrontPaw")
        if rig.mode == "hand":
            focus = ("Thumb", "Index")
        info["contacts"] = {k: figure.xy(points[k]) for k in focus}
        if actor < len(visibility):
            info["visibility"] = evidence = visibility[actor]
            for issue, label in (("low", "Low visible contribution"), ("outside", "Outside frame")):
                names = evidence.get(issue) or []
                if names:
                    info["warnings"].append(
                        f"{label} at {', '.join(names[:6])}. Check intentional cropping or occlusion before changing."
                    )

        if detector and rig.mode == "person":
            try:
                info["observation"] = estimate(crop, local)
            except Exception as exc:
                info["detectorError"] = type(exc).__name__
        stats.append(info)
        part = ImageOps.contain(crop, (328, 300), Image.Resampling.LANCZOS)
        study = Image.new("RGB", (696, 342), "#151922")
        left = (344 - part.width) // 2
        top = (310 - part.height) // 2
        study.paste(part, (left, top))
        study.paste(Image.blend(part, Image.new("RGB", part.size, "#050810"), 0.6), (left + 348, top))
        draw = ImageDraw.Draw(study)

        def coord(key):
            p = local[key]
            return (
                round(left + 348 + p.real * part.width / crop.width),
                round(top + p.imag * part.height / crop.height),
            )

        center = (
            ["head", "shoulders", "hips"]
            if rig.mode == "person"
            else ["nose", "head", "chest", "rump", "tail"]
        )
        if rig.mode == "hand":
            center = ["IndexMCP", "MiddleMCP", "RingMCP", "LittleMCP"]
        for chain in [center] + rig.chains:
            color = (
                "#77d6ff"
                if chain[0].startswith("far")
                else "#ffd06a"
                if chain[0].startswith("near")
                else "#f7f6f3"
            )
            path = [coord(k) for k in chain]
            draw.line(path, fill=color, width=2)
            for x, y in path:
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="#10131a")
        draw.text((10, 315), "Actual render", font_size=14, fill="white")
        draw.text(
            (358, 315), "Planned joints   /   near gold   /   far blue", font_size=14, fill="white"
        )
        panels.append(study)
    if panels:
        page = Image.new("RGB", (696, len(panels) * 342))
        for i, study in enumerate(panels):
            page.paste(study, (0, 342 * i))
        buf = io.BytesIO()
        page.save(buf, format="PNG")
        atomic(dest, buf.getvalue())
    return stats


def detail_pair(frames, actors):
    """Return matching unlabeled crops. Skip if either scene has different registration.

    The judge sees actual pixels only. Identical crop sizing in each pair prevents
    the crop design or presence of guides from giving away the version order.
    """
    from PIL import Image

    if len(actors) != 2 or not actors[0] or len(actors[0]) != len(actors[1]):
        return []
    images = [Image.open(io.BytesIO(data)).convert("RGB") for data in frames]
    if images[0].size != images[1].size:
        return []
    pairs = []
    for a, b in zip(*actors):
        if a["type"] != b["type"]:
            return []
        coords = [actor.get("contacts", {}) for actor in (a, b)]
        scale = max(max(x[2] - x[0], x[3] - x[1]) for x in [a["bounds"], b["bounds"]])
        radius = max(24, round(scale * 0.155))
        for key in coords[0]:
            if key not in coords[1]:
                continue
            pts = [tuple(round(n) for n in cs[key]) for cs in coords]
            if not all(0 <= x < images[0].width and 0 <= y < images[0].height for x, y in pts):
                continue
            pairs.append((pts, radius))
    pairs = pairs[:4]
    if not pairs:
        return []
    results = []
    for i, img in enumerate(images):
        sheet = Image.new("RGB", (436, 220 * ((len(pairs) + 1) // 2)), "#181921")
        for index, (pts, r) in enumerate(pairs):
            x, y = pts[i]
            r = min(r, img.width // 2, img.height // 2)
            x = max(r, min(img.width - r, x))
            y = max(r, min(img.height - r, y))
            crop = img.crop((x - r, y - r, x + r, y + r)).resize((212, 212), Image.Resampling.LANCZOS)
            sheet.paste(crop, (4 + 218 * (index % 2), 4 + 220 * (index // 2)))
        buf = io.BytesIO()
        sheet.save(buf, "PNG")
        results.append(buf.getvalue())
    return results
