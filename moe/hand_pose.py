"""Local, stylized 21-landmark hand. The artist chooses placement and gesture.

Palm length is the wrist-to-middle-MCP distance. Coordinates are (across
toward thumb, along palm, toward viewer on palm side). Bone length constraints
apply before projection. No learned priors, clinical accuracy or collision
guarantees are implied. See ANATOMY.md for rationale.
"""

import math

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
GESTURES = ("open", "spread", "point", "grip", "pinch", "peace")
ROOTS = ((0.222, 0.961, 0.016), (0, 1, 0), (-0.209, 0.956, 0.008), (-0.388, 0.84, 0.034))
LENGTHS = (0.876, 0.961, 0.893, 0.701)
RADIUS = (0.112, 0.107, 0.105, 0.094, 0.082)
ZERO = (0.0, 0.0, 0.0)


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def mul(a, b):
    return tuple(x * b for x in a)


def sub(a, b):
    return add(a, mul(b, -1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    size = math.sqrt(dot(a, a))
    if size < 1e-8:
        raise ValueError("Singular finger axis")
    return mul(a, 1 / size)


def reach(base, end, guide, lengths, curl):
    """Close a three-segment chain at a requested pad contact with a coupled distal joint."""
    a, b, c = lengths
    delta = sub(end, base)
    d = math.dist(base, end)
    axis = norm(delta)
    pole = norm(sub(guide, mul(axis, dot(axis, guide))))
    # First collapse the final two links into a rigid, bent segment.
    angle = math.radians(curl)
    bc = math.sqrt(b * b + c * c + 2 * b * c * math.cos(angle))
    if d > a + bc + 1e-6 or d < abs(a - bc) - 1e-6:
        raise ValueError("Unreachable hand contact")
    along = (a * a - bc * bc + d * d) / (2 * d)
    mid = add(base, add(mul(axis, along), mul(pole, math.sqrt(max(0, a * a - along * along)))))
    end_axis = norm(sub(end, mid))
    normal = norm(sub(pole, mul(end_axis, dot(pole, end_axis))))
    height = b * c * math.sin(angle) / bc
    joint = add(mid, add(mul(end_axis, (b * b + bc * bc - c * c) / (2 * bc)), mul(normal, height)))
    return base, mid, joint, end


def phalanges(i):
    # The proximal half and the two distal segments together are comparable.
    # The flexion-center to fingertip distance includes the pad.
    length = LENGTHS[i]
    ratio = 1.0 if i == 3 else 1.3
    return length * 0.5, length * 0.5 * ratio / (ratio + 1), length * 0.5 / (ratio + 1)


def chain(i, gesture):
    root = ROOTS[i]
    if gesture == "pinch" and i == 0:
        return reach(root, (0.408, 1.158, 0.571), (0.06, 1, 0.21), phalanges(i), 40)
    folded = gesture == "grip" or (gesture == "point" and i != 0) or (gesture == "peace" and i >= 2)
    if folded:
        angles = (68 + 3 * i, 88, 58)
        fan = (3, 0, -2, -4)[i]
    elif gesture == "pinch":
        angles = (14 + i * 4, 31 + i * 5, 18 + i * 3)
        fan = (4, 1, -6, -14)[i]
    elif gesture == "spread" or gesture == "peace":
        fan = ((15, 2, -11, -24) if gesture == "spread" else (13, -11, -12, -16))[i]
        angles = (3, 4, 2)
    else:
        fan = (5.5, 0.8, -3.6, -10.6)[i]
        angles = (5 + i * 2, 5 + i * 2, 4)
    yaw = math.radians(fan)
    pitch = 0
    points = [root]
    for flex, length in zip(angles, phalanges(i)):
        pitch += math.radians(flex)
        step = (math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch))
        points.append(add(points[-1], mul(step, length)))
    return tuple(points)


def skeleton(gesture):
    """Return 21 ordered landmarks, wrist followed by four joints per digit."""
    if gesture not in GESTURES:
        raise ValueError("Unsupported hand gesture")
    base = (0.275, 0.238, 0.072)
    if gesture == "pinch":
        thumb = reach(base, (0.408, 1.019, 0.571), (0.93, 0.13, 0.45), (0.434, 0.323, 0.252), 24)
    elif gesture in ("grip", "point", "peace"):
        y = 0.78 if gesture == "grip" else 0.67
        # Thumb crosses the folded digits on the palm side.
        thumb = reach(base, (-0.045, y, 0.579), (0.83, 0.44, 0.13), (0.434, 0.323, 0.252), 36)
    else:
        target = (1.032, 0.815, 0.17) if gesture == "spread" else (0.849, 1.002, 0.21)
        thumb = reach(base, target, (1, 0.04, 0.42), (0.434, 0.323, 0.252), 16)
    result = {"Wrist": ZERO}
    for digit, positions in zip(FINGERS, [thumb] + [chain(i, gesture) for i in range(4)]):
        names = ("CMC", "MCP", "IP", "") if digit == "Thumb" else ("MCP", "PIP", "DIP", "")
        for name, p in zip(names, positions):
            result[digit + name] = p
    return result


def projection(points, wrist, middle, thumb_side, view, tilt):
    """Orthographic projection with axial roll, preserving closer/farther order."""
    axis = middle - wrist
    angle = math.radians(tilt)
    c, s = math.cos(angle), math.sin(angle)
    normal = 1 if view == "palm" else -1

    def project(x, y, z=0.0):
        return wrist + axis * (y + 1j * thumb_side * (x * c + z * s))

    flat = {key: project(*p) for key, p in points.items()}
    depth = {key: normal * (p[2] * c - p[0] * s) for key, p in points.items()}
    return flat, depth, project


def digit_names(name):
    suffixes = ("CMC", "MCP", "IP", "") if name == "Thumb" else ("MCP", "PIP", "DIP", "")
    return [name + suffix for suffix in suffixes]


def paint(
    rig, wrist, middle, thumb_side, skin, gesture, view="palm", tilt=0, *, prefix="", detail=True
):
    """Render into a whole-body or standalone Rig. All shapes become ordinary vector paths."""
    from figure import tone, unit

    u = abs(middle - wrist)
    flat, z, p = projection(skeleton(gesture), wrist, middle, thumb_side, view, tilt)
    for k, point in flat.items():
        rig.anchors[prefix + k] = point
    if not prefix:
        rig.chains.extend([["Wrist", *digit_names(name)] for name in FINGERS])
    shade = tone(skin, -0.17)
    line = tone(skin, -0.32)
    light = tone(skin, 0.21)
    up = unit(middle - wrist)
    side = thumb_side * 1j * up
    back = view == "back"

    def stroke(color, points, widths):
        rig.ribbon(color, [p(*a) for a in points], [r * u for r in widths])

    def area(color, points):
        rig.path(color, [p(*a) for a in points], 2)

    def palm():
        if not prefix:
            rig.part = "palm"
        area(
            skin,
            [
                (-0.287, -0.08),
                (0.25, -0.08),
                (0.292, 0.115),
                (0.475, 0.38, 0.11),
                (0.469, 0.551, 0.131),
                (0.353, 0.737, 0.05),
                (0.339, 1.01),
                (0.175, 1.027),
                (0.044, 1.08),
                (-0.153, 1.036),
                (-0.297, 1.007),
                (-0.475, 0.883),
                (-0.507, 0.479),
                (-0.442, 0.226),
                (-0.307, 0.092),
            ],
        )
        area(
            shade,
            [
                (-0.289, -0.052),
                (-0.446, 0.204),
                (-0.53, 0.563),
                (-0.452, 0.901),
                (-0.35, 0.89),
                (-0.378, 0.607),
                (-0.339, 0.303),
                (-0.16, 0.108),
            ],
        )
        area(
            tone(skin, -0.068),
            [
                (-0.40, 0.361),
                (-0.26, 0.210),
                (-0.062, 0.129),
                (-0.213, 0.38),
                (-0.25, 0.754),
                (-0.44, 0.872),
            ],
        )
        if not detail:
            return
        if back:
            for i, pt in enumerate(ROOTS):
                x = pt[0]
                stroke(
                    light,
                    [(x * 0.56, 0.101), (x * 0.84, 0.47), (x, pt[1] - 0.08)],
                    [0.008, 0.017, 0.006],
                )
                stroke(
                    shade,
                    [(x * 0.48, 0.174), (x * 0.83 - 0.027, 0.524), (x - 0.02, pt[1] - 0.14)],
                    [0.005, 0.012, 0.003],
                )
        else:
            area(
                tone(skin, 0.094),
                [
                    (0.037, 0.154),
                    (-0.02, 0.285),
                    (0.002, 0.524),
                    (0.249, 0.676, 0.046),
                    (0.385, 0.528, 0.125),
                    (0.284, 0.28, 0.074),
                ],
            )
            stroke(
                shade,
                [
                    (0.351, 0.711, 0.023),
                    (0.158, 0.664),
                    (-0.016, 0.506),
                    (-0.031, 0.34),
                    (0.012, 0.175),
                ],
                [0.006, 0.011, 0.009, 0.006, 0.001],
            )
            stroke(
                shade,
                [(-0.464, 0.746), (-0.243, 0.791), (-0.03, 0.78), (0.09, 0.808)],
                [0.004, 0.011, 0.009, 0.001],
            )
            stroke(
                shade,
                [(0.259, 0.721), (0.073, 0.68), (-0.085, 0.594), (-0.231, 0.57)],
                [0.002, 0.009, 0.008, 0.001],
            )
            stroke(
                shade,
                [(-0.268, 0.04), (-0.105, 0.066), (0.033, 0.032), (0.22, 0.056)],
                [0.001, 0.009, 0.007, 0.001],
            )
        stroke(light, [(-0.281, 0.221), (-0.365, 0.344), (-0.389, 0.532)], [0.006, 0.024, 0.002])

    def digit(i):
        name = FINGERS[i]
        if not prefix:
            rig.part = name.lower()
        names = digit_names(name)
        pts = [flat[key] for key in names]
        thumb = i == 0
        curled = gesture in ("point", "grip", "peace") and (
            gesture == "grip" or i > (1 if gesture == "point" else 2)
        )
        widths = [1.14, 1.04, 0.895, 0.785] if thumb else [1, 0.877, 0.779, 0.673]
        radii = [u * RADIUS[i] * f for f in widths]
        # Segment projection can collapse almost to a point in a fist.
        # Separate overlapping capsules avoid the self-crossing of a single swept outline.
        index = range(3) if z[names[-1]] >= z[names[0]] else reversed(range(3))
        for j in index:
            a, b = pts[j : j + 2]
            r, s = radii[j : j + 2]
            along = unit(b - a, up)
            across = along * 1j * thumb_side
            key = z[names[j + 1]]
            base_color = tone(skin, max(-0.16, min(0.09, key * 0.14)) - 0.026 * (i == 4))
            if not detail:
                rig.ribbon(base_color, [a, a + (b - a) * 0.45, b], [r, r * 0.48 + s * 0.49, s])
                rig.oval(base_color, b, s, s)
                continue
            crease = tone(base_color, -0.224)
            if abs(b - a) > 0.15 * r:
                for color, extra in ((crease, 0.036), (base_color, 0)):
                    rig.ribbon(
                        color,
                        [a, a + (b - a) * 0.32, a + (b - a) * 0.68, b],
                        [
                            r * (1 + extra),
                            (0.64 * r + 0.34 * s) * (1 + extra),
                            (0.26 * r + 0.71 * s) * (1 + extra),
                            s * (1 + extra),
                        ],
                    )
            rig.oval(base_color, a, r, r)
            rig.oval(base_color, b, s, s)
            rig.ribbon(
                tone(base_color, -0.12),
                [a - across * r * 0.68, a * 0.65 + b * 0.35 - across * r * 0.87, b - across * s * 0.81],
                [0.08 * r, 0.126 * r, 0.053 * s],
            )
            rig.ribbon(
                tone(base_color, 0.185),
                [a + across * r * 0.49, (a + b) * 0.5 + across * (r + s) * 0.31, b + across * s * 0.45],
                [0.052 * r, 0.124 * r, 0.043 * s],
            )
            if j >= 1:
                rig.ribbon(
                    crease,
                    [a - across * r * 0.72, a + along * r * 0.134, a + across * r * 0.66],
                    [0.018 * r, 0.056 * r, 0.012 * r],
                )
        if detail:
            q = pts[-1]
            along = unit(q - pts[-2], up)
            r = radii[-1]
            across = 1j * along
            show_nail = (back and not curled) or (not back and curled and not thumb)
            if show_nail:
                c = q - along * r * 0.31
                rig.oval(tone(skin, -0.07), c, r * 1.018, r * 0.701, along)
                rig.oval(tone(skin, 0.277), c + along * r * 0.045, r * 0.903, r * 0.612, along)
                rig.ribbon(
                    tone(skin, 0.65),
                    [
                        c + along * r * 0.57 - across * r * 0.431,
                        c + along * r * 0.812,
                        c + along * r * 0.57 + across * r * 0.431,
                    ],
                    [0.012 * r, 0.147 * r, 0.012 * r],
                )
            elif not curled:
                rig.oval(tone(skin, 0.098), q - along * r * 0.27, r * 0.745, r * 0.604, along)

    def depth(i):
        names = digit_names(FINGERS[i])
        return sum(z[key] for key in names) / 4

    order = sorted(range(5), key=depth)
    for i in order:
        if depth(i) < 0:
            digit(i)
    palm()
    for i in order:
        if depth(i) >= 0:
            digit(i)
    if not prefix:
        for i in range(1, 5):
            if abs(flat[FINGERS[i]] - flat[FINGERS[i - 1]]) < 0.06 * u:
                rig.warnings.append("Projected fingertips overlap. Check intended grip or view.")
                break
    return rig
