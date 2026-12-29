"""Bespoke cosmic brand identity marks for WarpDrive61.

Provides four custom viewBox="0 0 32 32" black-hole & supernova-inspired vector
emblems, UTF-8 SVG favicons, and 4x-supersampled PIL tray icons across all
runtime states.

Default mark: ``supernova`` (Supernova).
Switch ``DEFAULT_BRAND`` to ``"horizon"``, ``"quasar"``, or ``"eclipse"`` to
change the project-wide default in one line.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

from PIL import Image, ImageDraw

DEFAULT_BRAND = "supernova"
BRAND_NAMES: Tuple[str, ...] = ("supernova", "horizon", "quasar", "eclipse")
# Backwards-compatible alias
BRAND_ORDER: Tuple[str, ...] = BRAND_NAMES

# Legacy mark aliases mapped gracefully to the cosmic family
BRAND_ALIASES: Dict[str, str] = {
    "alcubierre": "horizon",
    "turbine": "quasar",
    "silicon": "eclipse",
    "prism": "supernova",
}

BRAND_META: Dict[str, Dict[str, str]] = {
    "horizon": {
        "label": "Horizon",
        "title": "Event Horizon",
        "summary": "Gravitationally lensed Kerr black hole with swept Doppler accretion ring",
    },
    "supernova": {
        "label": "Supernova",
        "title": "Supernova",
        "summary": "Broken shockwave halo pierced by diagonal twin gamma-ray polar jets",
    },
    "quasar": {
        "label": "Quasar-61",
        "title": "Quasar-61",
        "summary": "Dual swept plasma inflow spirals slashed by relativistic polar jets",
    },
    "eclipse": {
        "label": "Eclipse",
        "title": "Einstein Ring",
        "summary": "Offset gravitational-lens crescent ring with caustic diamond-ring flare",
    },
}

# Status palette: (emblem_hex, dot_hex)
STATUS_COLORS: Dict[str, Tuple[str, str]] = {
    "ready_all": ("#78f5d0", "#22c55e"),  # Qwen4 + Sunna ON
    "ready": ("#78f5d0", "#38bdf8"),      # Qwen4 Web Harness only
    "busy": ("#fbbf24", "#f59e0b"),       # Loading / Generating
    "idle": ("#94a3b8", "#64748b"),       # Stopped / GPU Free
    "error": ("#f87171", "#ef4444"),      # Error / Fault
}


def _svg_arc_path(cx: float, cy: float, r: float, a0_deg: float, a1_deg: float) -> str:
    """SVG open circular arc path from a0_deg to a1_deg (CW in screen coords)."""
    rad0 = math.radians(a0_deg)
    rad1 = math.radians(a1_deg)
    x0, y0 = cx + r * math.cos(rad0), cy + r * math.sin(rad0)
    x1, y1 = cx + r * math.cos(rad1), cy + r * math.sin(rad1)
    large = 1 if abs(a1_deg - a0_deg) > 180 else 0
    sweep = 1 if a1_deg >= a0_deg else 0
    return f"M{x0:.2f} {y0:.2f} A{r:.2f} {r:.2f} 0 {large} {sweep} {x1:.2f} {y1:.2f}"


# Inline SVG inner elements on viewBox="0 0 32 32".
# Cutouts reference {cut} so favicons and UI themes stay pixel-clean.
_SVG_BODIES: Dict[str, str] = {
    "horizon": (
        '<g transform="rotate(-18 16 16)">'
        # Upper gravitational-lensed halo arch (wide Gargantua shoulders, thicker on leading left)
        '<path d="M7.8 15.2 C8.0 8.9 11.4 6.1 15.5 6.1 C20.0 6.1 23.9 8.9 24.2 15.2 '
        'L21.6 15.2 C21.2 11.5 19.0 9.6 16.0 9.6 C12.8 9.6 10.6 11.6 10.3 15.2 Z" '
        'fill="{accent}"/>'
        # Secondary shadow-cut under-arc below the equator
        '<path d="M9.1 17.5 C9.6 22.5 12.4 24.9 16.3 24.9 C20.0 24.9 22.5 22.5 22.9 17.5 '
        'L21.0 17.5 C20.6 20.5 18.6 22.1 16.0 22.1 C13.4 22.1 11.4 20.5 11.0 17.5 Z" '
        'fill="{accent}" fill-opacity="0.76"/>'
        # Dark event-horizon shadow sphere
        '<circle cx="16" cy="16" r="5.6" fill="{cut}"/>'
        # Knockout channel separating the sweeping foreground accretion disk
        '<path d="M0.7 14.1 C6.0 15.9 11.2 16.4 16.0 16.4 C20.9 16.4 26.0 15.8 31.3 14.0 '
        'C26.4 18.9 20.9 20.5 14.7 20.5 C8.1 20.5 3.3 18.3 0.7 14.1 Z" '
        'fill="{cut}" stroke="{cut}" stroke-width="1.8" stroke-linejoin="round"/>'
        # Sweeping asymmetric foreground accretion disk (Doppler-thick on leading left)
        '<path d="M1.1 14.3 C6.2 16.1 11.2 16.6 16.0 16.6 C20.8 16.6 25.8 16.0 30.9 14.2 '
        'C26.2 18.5 20.8 19.8 14.8 19.8 C8.5 19.8 3.7 17.9 1.1 14.3 Z" '
        'fill="{accent}"/>'
        # Subtle anamorphic relativistic flare cutout on the approaching left limb
        '<ellipse cx="9.6" cy="17.3" rx="2.3" ry="0.62" fill="{cut}" fill-opacity="0.55"/>'
        '</g>'
    ),
    "supernova": (
        '<g transform="rotate(38 16 16)">'
        # Broken relativistic shockwave halo ring (open where polar jets erupt)
        f'<path d="{_svg_arc_path(16, 16, 8.8, 128, 232)}" fill="none" stroke="{{accent}}" '
        'stroke-width="2.15" stroke-opacity="0.72" stroke-linecap="round"/>'
        f'<path d="{_svg_arc_path(16, 16, 8.8, -52, 52)}" fill="none" stroke="{{accent}}" '
        'stroke-width="2.15" stroke-opacity="0.72" stroke-linecap="round"/>'
        # Floating razor-thin diagonal secondary nova spark shards
        '<path d="M23.8 8.2 L20.9 12.1 L19.9 11.1 Z" fill="{accent}" fill-opacity="0.88"/>'
        '<path d="M8.2 23.8 L11.1 19.9 L12.1 20.9 Z" fill="{accent}" fill-opacity="0.88"/>'
        # Subtle knockout around polar jets so they slice cleanly over the ring
        '<path d="M16 1.1 L18.15 13.75 L27.0 16 L18.15 18.25 L16 30.9 '
        'L13.85 18.25 L5.0 16 L13.85 13.75 Z" fill="{cut}" stroke="{cut}" stroke-width="1.9" stroke-linejoin="miter"/>'
        # Dramatic twin polar gamma-ray jets + sharp asymmetric cross nova rays
        '<path d="M16 1.1 L18.15 13.75 L27.0 16 L18.15 18.25 L16 30.9 '
        'L13.85 18.25 L5.0 16 L13.85 13.75 Z" fill="{accent}"/>'
        # Blazing stellar collapse core cutout
        '<circle cx="16" cy="16" r="2.2" fill="{cut}"/>'
        '</g>'
    ),
    "quasar": (
        # Dual bold swept S-spiral plasma inflow arms (2-fold cosmic vortex)
        '<g fill="{accent}">'
        '<path d="M4.2 14.4 C4.3 7.6 10.2 3.4 17.8 5.2 C21.8 6.2 24.4 8.7 25.0 11.7 '
        'C22.6 9.3 19.3 8.3 15.6 9.2 C11.6 10.2 9.4 12.8 9.2 15.8 '
        'C7.2 16.0 4.6 15.5 4.2 14.4 Z"/>'
        '<path d="M4.2 14.4 C4.3 7.6 10.2 3.4 17.8 5.2 C21.8 6.2 24.4 8.7 25.0 11.7 '
        'C22.6 9.3 19.3 8.3 15.6 9.2 C11.6 10.2 9.4 12.8 9.2 15.8 '
        'C7.2 16.0 4.6 15.5 4.2 14.4 Z" transform="rotate(180 16 16)"/>'
        '</g>'
        # Sharp diagonal twin polar jets slicing clean across the accretion plane
        '<g transform="rotate(36 16 16)">'
        '<path d="M16 1.5 L18.9 16 L16 30.5 L13.1 16 Z" fill="{cut}" '
        'stroke="{cut}" stroke-width="2.2" stroke-linejoin="round"/>'
        '<path d="M16 1.5 L18.55 16 L16 30.5 L13.45 16 Z" fill="{accent}"/>'
        '</g>'
        # Spinning central singularity hub
        '<circle cx="16" cy="16" r="4.85" fill="{cut}"/>'
        '<circle cx="16" cy="16" r="3.9" fill="{accent}"/>'
        '<circle cx="16" cy="16" r="1.8" fill="{cut}"/>'
    ),
    "eclipse": (
    # Two orbiting micro-lensed background light arcs
    f'<path d="{_svg_arc_path(15.4, 16.6, 13.4, 196, 250)}" fill="none" stroke="{{accent}}" '
    'stroke-width="2.0" stroke-opacity="0.78" stroke-linecap="round"/>'
    f'<path d="{_svg_arc_path(15.4, 16.6, 13.4, 18, 72)}" fill="none" stroke="{{accent}}" '
    'stroke-width="2.0" stroke-opacity="0.78" stroke-linecap="round"/>'
        # Offset gravitational-lens crescent Einstein ring (outer minus offset inner)
        '<path fill-rule="evenodd" fill="{accent}" '
        'd="M15.4 6.0 A10.6 10.6 0 1 0 15.4 27.2 A10.6 10.6 0 1 0 15.4 6.0 Z '
        'M16.95 7.55 A7.65 7.65 0 1 1 16.95 22.85 A7.65 7.65 0 1 1 16.95 7.55 Z"/>'
        # Caustic diamond-ring focal flare on top-right cusp
        '<path d="M23.1 3.7 L24.55 7.75 L28.6 9.2 L24.55 10.65 L23.1 14.7 '
        'L21.65 10.65 L17.6 9.2 L21.65 7.75 Z" fill="{cut}" stroke="{cut}" stroke-width="1.6" stroke-linejoin="round"/>'
        '<path d="M23.1 3.7 L24.45 7.85 L28.6 9.2 L24.45 10.55 L23.1 14.7 '
        'L21.75 10.55 L17.6 9.2 L21.75 7.85 Z" fill="{accent}"/>'
        '<circle cx="23.1" cy="9.2" r="1.05" fill="{cut}"/>'
    ),
}


def resolve_brand(name: str | None) -> str:
    """Return a valid cosmic brand mark identifier, mapping legacy aliases."""
    key = (name or DEFAULT_BRAND).strip().lower()
    if key in _SVG_BODIES:
        return key
    if key in BRAND_ALIASES:
        return BRAND_ALIASES[key]
    return DEFAULT_BRAND


def emblem_svg_body(
    name: str = DEFAULT_BRAND,
    accent: str = "currentColor",
    cut: str = "var(--wd-cut,#101318)",
) -> str:
    """Return inner SVG markup for a 32x32 viewBox emblem."""
    return _SVG_BODIES[resolve_brand(name)].format(accent=accent, cut=cut)


def get_brand_svg(
    name: str = DEFAULT_BRAND,
    accent: str = "currentColor",
    cut: str = "var(--wd-cut,#101318)",
    size: int = 32,
) -> str:
    """Return a complete standalone <svg> string for the given cosmic mark."""
    inner = emblem_svg_body(name=name, accent=accent, cut=cut)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" '
        f'width="{size}" height="{size}" fill="none">{inner}</svg>'
    )


def favicon_svg(
    name: str = DEFAULT_BRAND,
    accent: str = "#78f5d0",
    bg: str = "#101318",
) -> bytes:
    """Build a crisp rounded-tile UTF-8 SVG favicon for the given brand mark."""
    key = resolve_brand(name)
    inner = _SVG_BODIES[key].format(accent=accent, cut=bg)
    xml = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        f'<rect width="32" height="32" rx="7" fill="{bg}"/>'
        '<g transform="translate(16 16) scale(0.84) translate(-16 -16)">'
        f"{inner}"
        "</g>"
        "</svg>"
    )
    return xml.encode("utf-8")


# Drop-in replacement constant for server.py
FAVICON_SVG: bytes = favicon_svg(DEFAULT_BRAND)


# --- Supersampled PIL vector helpers ---------------------------------------

def _hex_rgba(value: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = value.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def _rot(x: float, y: float, deg: float, cx: float = 16.0, cy: float = 16.0) -> Tuple[float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    return (cx + dx * c - dy * s, cy + dx * s + dy * c)


def _pt(x: float, y: float, scale: float, ox: float, oy: float) -> Tuple[float, float]:
    return (ox + x * scale, oy + y * scale)


def _stroke_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[Tuple[float, float]],
    color: Tuple[int, int, int, int],
    width: float,
    round_caps: bool = True,
) -> None:
    w = max(1, round(width))
    draw.line(pts, fill=color, width=w, joint="curve")
    if round_caps and pts:
        r = width / 2.0
        for px, py in (pts[0], pts[-1]):
            draw.ellipse((px - r, py - r, px + r, py + r), fill=color)


def _cubic_pts(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int = 28,
) -> list[Tuple[float, float]]:
    out = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = (
            mt**3 * p0[0]
            + 3 * mt**2 * t * p1[0]
            + 3 * mt * t**2 * p2[0]
            + t**3 * p3[0]
        )
        y = (
            mt**3 * p0[1]
            + 3 * mt**2 * t * p1[1]
            + 3 * mt * t**2 * p2[1]
            + t**3 * p3[1]
        )
        out.append((x, y))
    return out


def _arc_pts(
    cx: float,
    cy: float,
    r: float,
    a0_deg: float,
    a1_deg: float,
    steps: int = 36,
) -> list[Tuple[float, float]]:
    pts = []
    for i in range(steps + 1):
        ang = math.radians(a0_deg + (a1_deg - a0_deg) * (i / steps))
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _xform_poly(
    pts: list[Tuple[float, float]],
    scale: float,
    ox: float,
    oy: float,
    rot_deg: float = 0.0,
) -> list[Tuple[float, float]]:
    out = []
    for x, y in pts:
        if rot_deg:
            x, y = _rot(x, y, rot_deg)
        out.append(_pt(x, y, scale, ox, oy))
    return out


def _blend_alpha(base_rgba: Tuple[int, int, int, int], factor: float) -> Tuple[int, int, int, int]:
    return (base_rgba[0], base_rgba[1], base_rgba[2], max(0, min(255, round(base_rgba[3] * factor))))


def _draw_horizon(
    draw: ImageDraw.ImageDraw,
    emblem: Tuple[int, int, int, int],
    emblem_dim: Tuple[int, int, int, int],
    cut: Tuple[int, int, int, int],
    scale: float,
    ox: float,
    oy: float,
) -> None:
    tilt = -18.0
    under_col = _blend_alpha(emblem, 0.76)

    # Upper lensed halo arch (wide Gargantua shoulders)
    upper_arch = (
        _cubic_pts((7.8, 15.2), (8.0, 8.9), (11.4, 6.1), (15.5, 6.1))
        + _cubic_pts((15.5, 6.1), (20.0, 6.1), (23.9, 8.9), (24.2, 15.2))[1:]
        + [(21.6, 15.2)]
        + _cubic_pts((21.6, 15.2), (21.2, 11.5), (19.0, 9.6), (16.0, 9.6))[1:]
        + _cubic_pts((16.0, 9.6), (12.8, 9.6), (10.6, 11.6), (10.3, 15.2))[1:]
    )
    draw.polygon(_xform_poly(upper_arch, scale, ox, oy, tilt), fill=emblem)

    # Secondary lower shadow-bent under-arc
    lower_arch = (
        _cubic_pts((9.1, 17.5), (9.6, 22.5), (12.4, 24.9), (16.3, 24.9))
        + _cubic_pts((16.3, 24.9), (20.0, 24.9), (22.5, 22.5), (22.9, 17.5))[1:]
        + [(21.0, 17.5)]
        + _cubic_pts((21.0, 17.5), (20.6, 20.5), (18.6, 22.1), (16.0, 22.1))[1:]
        + _cubic_pts((16.0, 22.1), (13.4, 22.1), (11.4, 20.5), (11.0, 17.5))[1:]
    )
    draw.polygon(_xform_poly(lower_arch, scale, ox, oy, tilt), fill=under_col)

    # Dark event-horizon shadow sphere
    cx, cy = _pt(16.0, 16.0, scale, ox, oy)
    r_bh = 5.6 * scale
    draw.ellipse((cx - r_bh, cy - r_bh, cx + r_bh, cy + r_bh), fill=cut)

    # Foreground disk knockout channel
    ko = (
        _cubic_pts((0.7, 14.1), (6.0, 15.9), (11.2, 16.4), (16.0, 16.4))
        + _cubic_pts((16.0, 16.4), (20.9, 16.4), (26.0, 15.8), (31.3, 14.0))[1:]
        + _cubic_pts((31.3, 14.0), (26.4, 18.9), (20.9, 20.5), (14.7, 20.5))[1:]
        + _cubic_pts((14.7, 20.5), (8.1, 20.5), (3.3, 18.3), (0.7, 14.1))[1:]
    )
    ko_pts = _xform_poly(ko, scale, ox, oy, tilt)
    draw.polygon(ko_pts, fill=cut)
    _stroke_polyline(draw, ko_pts + [ko_pts[0]], cut, 1.8 * scale, round_caps=True)

    # Sweeping asymmetric foreground accretion disk
    disk = (
        _cubic_pts((1.1, 14.3), (6.2, 16.1), (11.2, 16.6), (16.0, 16.6))
        + _cubic_pts((16.0, 16.6), (20.8, 16.6), (25.8, 16.0), (30.9, 14.2))[1:]
        + _cubic_pts((30.9, 14.2), (26.2, 18.5), (20.8, 19.8), (14.8, 19.8))[1:]
        + _cubic_pts((14.8, 19.8), (8.5, 19.8), (3.7, 17.9), (1.1, 14.3))[1:]
    )
    draw.polygon(_xform_poly(disk, scale, ox, oy, tilt), fill=emblem)

    # Subtle anamorphic relativistic flare cutout on approaching left limb
    flare_pts = []
    for i in range(28):
        ang = (i / 28) * math.tau
        flare_pts.append((9.6 + 2.3 * math.cos(ang), 17.3 + 0.62 * math.sin(ang)))
    draw.polygon(_xform_poly(flare_pts, scale, ox, oy, tilt), fill=_blend_alpha(cut, 0.55))


def _draw_supernova(
    draw: ImageDraw.ImageDraw,
    emblem: Tuple[int, int, int, int],
    emblem_dim: Tuple[int, int, int, int],
    cut: Tuple[int, int, int, int],
    scale: float,
    ox: float,
    oy: float,
) -> None:
    tilt = 38.0
    ring_col = _blend_alpha(emblem, 0.72)
    # Broken shockwave halo arcs
    arc_l = _xform_poly(_arc_pts(16.0, 16.0, 8.8, 128.0, 232.0), scale, ox, oy, tilt)
    arc_r = _xform_poly(_arc_pts(16.0, 16.0, 8.8, -52.0, 52.0), scale, ox, oy, tilt)
    _stroke_polyline(draw, arc_l, ring_col, 2.15 * scale)
    _stroke_polyline(draw, arc_r, ring_col, 2.15 * scale)

    # Floating razor-thin diagonal secondary nova spark shards
    shard_col = _blend_alpha(emblem, 0.88)
    s1 = [(23.8, 8.2), (20.9, 12.1), (19.9, 11.1)]
    s2 = [(8.2, 23.8), (11.1, 19.9), (12.1, 20.9)]
    draw.polygon(_xform_poly(s1, scale, ox, oy, tilt), fill=shard_col)
    draw.polygon(_xform_poly(s2, scale, ox, oy, tilt), fill=shard_col)

    # Knockout halo around twin polar gamma-ray jets & cross nova rays
    nova = [
        (16.0, 1.1), (18.15, 13.75), (27.0, 16.0), (18.15, 18.25),
        (16.0, 30.9), (13.85, 18.25), (5.0, 16.0), (13.85, 13.75),
    ]
    ko_pts = _xform_poly(nova, scale, ox, oy, tilt)
    draw.polygon(ko_pts, fill=cut)
    _stroke_polyline(draw, ko_pts + [ko_pts[0]], cut, 1.9 * scale, round_caps=False)

    # Twin polar gamma-ray jets + razor cross nova rays
    draw.polygon(ko_pts, fill=emblem)

    # Blazing stellar collapse core cutout
    cx, cy = _pt(16.0, 16.0, scale, ox, oy)
    r_core = 2.2 * scale
    draw.ellipse((cx - r_core, cy - r_core, cx + r_core, cy + r_core), fill=cut)


def _draw_quasar(
    draw: ImageDraw.ImageDraw,
    emblem: Tuple[int, int, int, int],
    emblem_dim: Tuple[int, int, int, int],
    cut: Tuple[int, int, int, int],
    scale: float,
    ox: float,
    oy: float,
) -> None:
    arm = (
        _cubic_pts((4.2, 14.4), (4.3, 7.6), (10.2, 3.4), (17.8, 5.2))
        + _cubic_pts((17.8, 5.2), (21.8, 6.2), (24.4, 8.7), (25.0, 11.7))[1:]
        + _cubic_pts((25.0, 11.7), (22.6, 9.3), (19.3, 8.3), (15.6, 9.2))[1:]
        + _cubic_pts((15.6, 9.2), (11.6, 10.2), (9.4, 12.8), (9.2, 15.8))[1:]
        + _cubic_pts((9.2, 15.8), (7.2, 16.0), (4.6, 15.5), (4.2, 14.4))[1:]
    )
    draw.polygon(_xform_poly(arm, scale, ox, oy, 0.0), fill=emblem)
    draw.polygon(_xform_poly(arm, scale, ox, oy, 180.0), fill=emblem)

    # Sharp diagonal twin polar jets with knockout channel
    tilt = 36.0
    ko = [(16.0, 1.5), (18.9, 16.0), (16.0, 30.5), (13.1, 16.0)]
    ko_pts = _xform_poly(ko, scale, ox, oy, tilt)
    draw.polygon(ko_pts, fill=cut)
    _stroke_polyline(draw, ko_pts + [ko_pts[0]], cut, 2.2 * scale, round_caps=True)

    jet = [(16.0, 1.5), (18.55, 16.0), (16.0, 30.5), (13.45, 16.0)]
    draw.polygon(_xform_poly(jet, scale, ox, oy, tilt), fill=emblem)

    # Spinning singularity core hub
    cx, cy = _pt(16.0, 16.0, scale, ox, oy)
    for r_u, col in ((4.85, cut), (3.9, emblem), (1.8, cut)):
        r = r_u * scale
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)


def _draw_eclipse(
    draw: ImageDraw.ImageDraw,
    emblem: Tuple[int, int, int, int],
    emblem_dim: Tuple[int, int, int, int],
    cut: Tuple[int, int, int, int],
    scale: float,
    ox: float,
    oy: float,
) -> None:
    # Micro-lensed background light arcs
    arc_col = _blend_alpha(emblem, 0.78)
    arc1 = _xform_poly(_arc_pts(15.4, 16.6, 13.4, 196.0, 250.0), scale, ox, oy, 0.0)
    arc2 = _xform_poly(_arc_pts(15.4, 16.6, 13.4, 18.0, 72.0), scale, ox, oy, 0.0)
    _stroke_polyline(draw, arc1, arc_col, 2.0 * scale)
    _stroke_polyline(draw, arc2, arc_col, 2.0 * scale)

    # Offset gravitational-lens crescent Einstein ring
    ox_c, oy_c = _pt(15.4, 16.6, scale, ox, oy)
    r_out = 10.6 * scale
    draw.ellipse((ox_c - r_out, oy_c - r_out, ox_c + r_out, oy_c + r_out), fill=emblem)

    ix_c, iy_c = _pt(16.95, 15.2, scale, ox, oy)
    r_in = 7.65 * scale
    draw.ellipse((ix_c - r_in, iy_c - r_in, ix_c + r_in, iy_c + r_in), fill=cut)

    # Caustic diamond-ring focal flare on top-right cusp
    ko = [
        (23.1, 3.7), (24.55, 7.75), (28.6, 9.2), (24.55, 10.65),
        (23.1, 14.7), (21.65, 10.65), (17.6, 9.2), (21.65, 7.75),
    ]
    ko_pts = _xform_poly(ko, scale, ox, oy, 0.0)
    draw.polygon(ko_pts, fill=cut)
    _stroke_polyline(draw, ko_pts + [ko_pts[0]], cut, 1.6 * scale, round_caps=True)

    flare = [
        (23.1, 3.7), (24.45, 7.85), (28.6, 9.2), (24.45, 10.55),
        (23.1, 14.7), (21.75, 10.55), (17.6, 9.2), (21.75, 7.85),
    ]
    draw.polygon(_xform_poly(flare, scale, ox, oy, 0.0), fill=emblem)
    fx, fy = _pt(23.1, 9.2, scale, ox, oy)
    r_f = 1.05 * scale
    draw.ellipse((fx - r_f, fy - r_f, fx + r_f, fy + r_f), fill=cut)


_PIL_RENDERERS = {
    "horizon": _draw_horizon,
    "supernova": _draw_supernova,
    "quasar": _draw_quasar,
    "eclipse": _draw_eclipse,
}


def render_tray_pil(
    status: str = "idle",
    name: str = DEFAULT_BRAND,
    size: int = 64,
) -> Image.Image:
    """Render a 4x-supersampled crisp RGBA tray icon for Windows taskbar."""
    if size < 8:
        raise ValueError("size must be >= 8")
    key = resolve_brand(name)
    emblem_hex, dot_hex = STATUS_COLORS.get(status, STATUS_COLORS["idle"])

    sup = 4
    s = size * sup
    tile_hex = "#12161d"
    border_hex = "#283240"

    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # Dark rounded-square silicon tile with subtle hairline bezel
    pad = round(0.03 * s)
    radius = round(0.24 * s)
    draw.rounded_rectangle(
        (pad, pad, s - pad - 1, s - pad - 1),
        radius=radius,
        fill=_hex_rgba(tile_hex, 255),
        outline=_hex_rgba(border_hex, 255),
        width=max(1, round(0.028 * s)),
    )

    # Fit 32x32 mark comfortably inside tile with room for status dot
    inner_margin = 0.125 * s
    usable = s - 2.0 * inner_margin
    scale = usable / 32.0
    ox = inner_margin - 0.02 * s
    oy = inner_margin - 0.02 * s

    emblem_col = _hex_rgba(emblem_hex, 255)
    emblem_dim = _hex_rgba(emblem_hex, 158)
    cut_col = _hex_rgba(tile_hex, 255)
    _PIL_RENDERERS[key](draw, emblem_col, emblem_dim, cut_col, scale, ox, oy)

    # Crisp bottom-right status dot with dark cutout ring
    dot_cx = 0.80 * s
    dot_cy = 0.80 * s
    ring_r = 0.205 * s
    dot_r = 0.145 * s
    draw.ellipse(
        (dot_cx - ring_r, dot_cy - ring_r, dot_cx + ring_r, dot_cy + ring_r),
        fill=_hex_rgba(tile_hex, 255),
    )
    draw.ellipse(
        (dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r),
        fill=_hex_rgba(dot_hex, 255),
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def save_tray_ico(
    path: str | Path,
    status: str = "idle",
    name: str = DEFAULT_BRAND,
) -> Path:
    """Write a crisp multi-resolution .ico (16, 24, 32, 48 px)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    sizes = (16, 24, 32, 48)
    frames = [render_tray_pil(status=status, name=name, size=sz) for sz in sizes]
    base = frames[-1]
    base.save(
        target,
        format="ICO",
        sizes=[(sz, sz) for sz in sizes],
        append_images=frames[:-1],
    )
    return target


if __name__ == "__main__":
    import io
    import tempfile
    import xml.etree.ElementTree as ET

    assert DEFAULT_BRAND == "supernova"
    assert BRAND_NAMES == ("supernova", "horizon", "quasar", "eclipse")
    assert BRAND_ORDER == BRAND_NAMES
    for legacy, expected in BRAND_ALIASES.items():
        assert resolve_brand(legacy) == expected

    for brand in BRAND_NAMES:
        data = favicon_svg(brand)
        assert data.startswith(b"<svg"), f"{brand}: missing <svg header"
        ET.fromstring(data)
        standalone = get_brand_svg(brand)
        ET.fromstring(standalone)
        for st in STATUS_COLORS:
            for sz in (16, 64):
                im = render_tray_pil(status=st, name=brand, size=sz)
                assert im.mode == "RGBA" and im.size == (sz, sz)
                alpha_min, alpha_max = im.getchannel("A").getextrema()
                assert alpha_max == 255 and alpha_min < 255, f"{brand}/{st}/{sz} blank alpha"
    with tempfile.TemporaryDirectory() as td:
        out = save_tray_ico(Path(td) / "warp.ico", status="ready_all", name=DEFAULT_BRAND)
        with Image.open(io.BytesIO(out.read_bytes())) as check:
            assert check.format == "ICO"
            assert (48, 48) in check.info.get("sizes", set())
    print(f"brand_icon self-test OK ({len(BRAND_NAMES)} cosmic marks x {len(STATUS_COLORS)} statuses)")
