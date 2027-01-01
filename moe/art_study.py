"""Pi-only art direction and inexpensive proof views of real Chrome captures."""

import re
from pathlib import Path


def brief(prompt):
    """Choose useful checks for the medium without overriding the user's style."""
    text = str(prompt).lower()
    if re.search(
        r"\b(astrolabe|compass|dial|schematic|diagram|infographic|map|chart|blueprint)\b", text
    ):
        return (
            "Trace the information path. Construct repeated geometry from a shared origin, "
            "reserve space for lettering, and check connections and text collisions. "
            "Use gradients only where the material calls for them."
        )
    if re.search(r"\b(logo|icons?|glyph|pictogram|wordmark|monogram|stencil)\b", text):
        return (
            "Design a memorable outer contour and deliberate counterforms. "
            "Check optical balance, stroke consistency and gaps at small size. "
            "Respect monochrome and flat treatments."
        )
    if re.search(
        r"\b(painting|watercolou?r|gouache|oil paint|painterly|landscape|ink wash|portrait)\b", text
    ):
        return (
            "Choose a focal plane and group the scene into broad light, middle and shadow masses. "
            "Vary warm and cool mixtures within each mass. Follow the form with broken strokes "
            "and reserve the sharpest edges and strongest contrast for the focal point. "
            "Check that the subject still reads when blurred."
        )
    return (
        "Choose a specific gesture, viewpoint and focal relationship. Build organic contours "
        "with varied curvature and taper. Check contact points, occlusion, weight, negative spaces "
        "and expression in silhouette before adding texture. Keep detail concentrated."
    )


def proof(folder, report):
    """Read only the trusted screenshot. Never render draft markup or write into the project."""
    from PIL import Image, ImageDraw, ImageFilter, ImageOps

    name = report.get("screenshot") or ""
    if not re.fullmatch(r"shot-\d+-[a-f0-9]{6}\.png", name):
        return None
    root = Path(folder).resolve()
    src = root / name
    if src.resolve().parent != root or not src.is_file():
        return None
    with Image.open(src) as image:
        if image.width * image.height > 8_000_000:
            return None
        art = image.convert("RGB")
    visual = report.get("visual") or {}
    svgs = visual.get("svgs") or []
    if str(report.get("entry", "")).lower().endswith(".svg") and svgs:
        rect = svgs[0].get("rect")
        if rect and len(rect) == 4:
            x, y, w, h = rect
            vw, vh = visual.get("viewport") or art.size
            if vw > 0 and vh > 0:
                sx, sy = art.width / vw, art.height / vh
                box = (
                    max(0, round(x * sx)),
                    max(0, round(y * sy)),
                    min(art.width, round((x + w) * sx)),
                    min(art.height, round((y + h) * sy)),
                )
                if box[2] > box[0] and box[3] > box[1]:
                    art = art.crop(box)
    sheet = Image.new("RGB", (672, 248), "#19212b")
    draw = ImageDraw.Draw(sheet)
    gray = ImageOps.grayscale(art)
    for i, (label, source, size) in enumerate(
        [("Small / color", art, 96), ("Value groups", gray, 204), ("Soft focus", gray, 204)]
    ):
        tile = ImageOps.contain(source, (size, size), Image.Resampling.LANCZOS)
        if i == 2:
            tile = tile.filter(ImageFilter.GaussianBlur(5))
        sheet.paste(tile, (112 + 224 * i - tile.width // 2, 112 - tile.height // 2))
        draw.text((12 + i * 224, 223), label, fill="#e7eef7", font_size=14)
    dest = root / ("study-" + name)
    if dest.is_symlink():
        return None
    # Distinct capture names keep the proof out of baseline and camera selection.
    from io import BytesIO

    from projects import atomic

    buf = BytesIO()
    sheet.save(buf, format="PNG")
    atomic(dest, buf.getvalue())
    return dest


def try_proof(folder, report):
    try:
        return proof(folder, report)
    except (OSError, ImportError, TypeError, ValueError, OverflowError, KeyError):
        return None
