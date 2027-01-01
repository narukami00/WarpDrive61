"""Small 2-D articulated underdrawing library for Pi. No network or learned weights.

Joints are complex numbers in screen space (+Y down). A pose specifies contacts,
not arbitrary independent shapes. Widths use a local unit derived from the trunk.
These are stylized illustration defaults, not clinical measurements.
"""

import math
import re
from dataclasses import dataclass, field

if __name__ == "__main__":
    # Pi uses -E -P in an untrusted draft. Resolve our own sibling modules.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import hand_pose

FORMATS = {
    "hand": "hand right wristX wristY middleKnuckleX middleKnuckleY #skin gesture palm tilt",
    "person": "person right shouldersX Y hipsX Y farHandX Y nearHandX Y farSoleX Y nearSoleX Y #skin #hair #shirt #pants",
    "hound": "hound right chestX Y rumpX Y noseX Y farFrontPawX Y nearFrontPawX Y farBackPawX Y nearBackPawX Y tailTipX Y #coat #cream #dark",
}


def kind(prompt):
    s = str(prompt).lower()
    if re.search(
        r"\b(?:hand anatomy|(?:human|one|two|left|right|outstretched|clasped|open|gloved|bare|disembodied|cupped|raised|delicate|adult|study of a|illustration of a|portrait of a) hands?\b|hands? (?:holding|grasping|pinching|cradling|reaching|poised|balancing|gesturing|cupping|offering|releasing|supporting|casting|turning|resting|protecting|clasping|forming))",
        s,
    ) and not re.search(r"\b(?:hands? of a clock|(?:clock|watch) hands?)\b", s):
        return "hand"
    if re.search(
        r"\b(fox|wolf|dog|hound|canine|coyote|shepherd dog|pup|puppy|collie|jackal|husky|greyhound|vixen|foxes|wolves|dogs)\b",
        s,
    ):
        return "hound"
    if re.search(
        r"\b(person|people|figure drawing|athlete|dancer|performer|runners?|ballerina|acrobat|gymnast|woman|man|men|women|farmer|human|climber|hiker|fighter|boxer|skater|seller|customer|vendor|musician|archer|player|violinist|pianist|knight|warrior|fencer|guard|tailor|chef|pedestrian|swordsman|swordswoman|artist|craftsman|courier|worker|blacksmith|samurai|fisherman|fisherwoman|pilot|rider|adventurer|skateboarder|sailor|librarian|mechanic|baker|cyclist|artisan|potter|florist|barista|surfer|juggler|conductor|gardener|singer|drummer|weaver|painter|nurse|carpenter|firefighter|wrestler|duelist|sprinter|detective|scientist|alchemist|passenger|shopkeeper|adult|street musician|acrobatics|martial arts)\b",
        s,
    ):
        return "person"
    return ""


def syntax(mode):
    if not mode:
        return ""
    if mode == "hand":
        return (
            FORMATS["hand"]
            + "\nTwo XY pairs only. Wrist to base of middle finger sets scale and direction. "
            "For fingers pointing up, right or left indicates which side the thumb is on in the picture. "
            "Use hex #RRGGBB. Gesture: open, spread, pinch, grip, point, peace. View: palm or back. "
            "Tilt is the roll in degrees (-55 to 55), use 0 for face-on. Open hand is about two palm lengths."
        )
    ratios = (
        "Shoulders to hips sets scale. For an upright adult this distance is about 30% of height. "
        "Head above shoulders, hand reach up to 1.35 trunks, legs about 1.65 trunks. "
        "An arm bends automatically. Far means behind the torso; near means in front. "
        "Optional two words after colors for far and near hand respectively: open, grip, pinch, point, spread or peace."
        if mode == "person"
        else "Use a side view. Chest to rump is the body length. Feet land about 0.9 body lengths below. "
        "Point the nose ahead of the chest. Separate all four paws in the direction of motion."
    )
    return (
        FORMATS[mode]
        + "\nUse right or left for facing. Each X Y is a point. Colors are literal hex. "
        + ratios
    )


def unit(p, fallback=1 + 0j):
    return p / abs(p) if abs(p) > 1e-7 else fallback


def xy(p):
    return [round(p.real, 2), round(p.imag, 2)]


def tone(paint, amount=0):
    rgb = bytes.fromhex(paint[1:])
    return (
        "#"
        + bytes(
            min(255, max(0, round(c * (1 + min(amount, 0)) + (255 - c) * max(amount, 0)))) for c in rgb
        ).hex()
    )


def bend(root, contact, a, b, pole):
    """Analytic projected two-link IK. Preserve exact contact, disclose stretched targets."""
    delta = contact - root
    d = abs(delta)
    direction = unit(delta)
    if d < 1e-7:
        return root + unit(pole - root, 1j) * min(a, b), 0.0
    stretch = max(1.0, d / (a + b))
    a *= stretch
    b *= stretch
    # Extreme foreshortening: allow eccentricity to disappear at the fold.
    if d < abs(a - b):
        a = b = min(a, b)
    proj = (a * a - b * b + d * d) / (2 * d)
    height = math.sqrt(max(0.0, a * a - proj * proj))
    sign = 1 if ((pole - root) / direction).imag >= 0 else -1
    return root + direction * (proj + sign * height * 1j), stretch - 1.0


def soften(points, times=2):
    pts = list(points)
    for _ in range(times):
        pts = [a + (b - a) * u for a, b in zip(pts, pts[1:] + pts[:1]) for u in (0.2, 0.8)]
    return pts


@dataclass
class Rig:
    mode: str
    facing: int
    unit: float
    anchors: dict = field(default_factory=dict)
    shapes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    chains: list = field(default_factory=list)
    part: str = "body"

    def path(self, paint, points, smooth=1):
        self.shapes.append((self.part, paint, soften(points, smooth)))

    def oval(self, paint, p, rx, ry, axis=1):
        vec = unit(axis)
        self.path(
            paint,
            [
                p + vec * complex(rx * math.cos(i * math.pi / 12), ry * math.sin(i * math.pi / 12))
                for i in range(24)
            ],
            0,
        )

    def ribbon(self, paint, points, radii):
        """Taper along a centerline; rounded caps overlap neighboring bones."""
        left = []
        right = []
        for i, (p, r) in enumerate(zip(points, radii)):
            tang = unit(points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)])
            left.append(p + tang * 1j * r)
            right.append(p - tang * 1j * r)
        a = unit(points[1] - points[0]) * radii[0]
        b = unit(points[-1] - points[-2]) * radii[-1]
        self.path(paint, [points[0] - a, *left, points[-1] + b, *reversed(right)], 1)

    def bone(self, paint, p, q, r, s, shade=True):
        v = q - p
        self.ribbon(paint, [p, p + v * 0.27, p + v * 0.7, q], [r, r * 1.04, s * 1.07, s])
        self.oval(paint, p, r, r)
        self.oval(paint, q, s, s)
        if shade and abs(v) > r:
            n = unit(v) * 1j
            if n.imag < 0:
                n = -n
            self.path(
                tone(paint, -0.19),
                [
                    p + n * r * 0.52,
                    p + v * 0.23 + n * r * 0.72,
                    q + n * s * 0.42,
                    q + n * s * 0.93,
                    p + v * 0.36 + n * r,
                    p + n * r * 0.92,
                ],
            )

    def chain(self, side, start, mid, end, a, b, pole):
        root = self.anchors[side + start]
        target = self.anchors[side + end]
        joint, extra = bend(root, target, a, b, pole)
        self.anchors[side + mid] = joint
        self.chains.append([side + start, side + mid, side + end])
        if extra > 0.145:
            self.warnings.append(
                f"{side} {end}: projected reach +{extra:.0%}, check scale or shorten reach"
            )
        if abs(target - root) < 0.19 * (a + b):
            self.warnings.append(f"{side} {end}: strong overlap; check foreshortening")
        return root, joint, target

    def report(self):
        return {
            "type": self.mode,
            "facing": "right" if self.facing == 1 else "left",
            "points": {k: xy(v) for k, v in self.anchors.items()},
            "chains": self.chains,
            "warnings": self.warnings,
            "unit": round(self.unit, 2),
        }

    def svg(self):
        parts = []
        last = None
        for name, paint, pts in self.shapes:
            if name != last:
                if last:
                    parts.append("</g>")
                parts.append(f'<g data-part="{name}">')
                last = name
            path = " ".join(f"{z.real:.1f},{z.imag:.1f}" for z in pts)
            parts.append(f'<polygon points="{path}" fill="{paint}"/>')
        return "".join(parts) + "</g>"

    def raster(self, layer, scale):
        from PIL import ImageDraw

        pen = ImageDraw.Draw(layer)
        for _, color, pts in self.shapes:
            pen.polygon([(round(p.real * scale), round(p.imag * scale)) for p in pts], fill=color)


def person(f, pts, palette, hands=("open", "open")):
    s, h, far_hand, near_hand, far_sole, near_sole = pts
    skin, hair, shirt, pants = palette
    u = abs(h - s) / 2.22
    down = unit(h - s, 1j)
    axis = -1j * down
    forward = f * axis
    rig = Rig("person", f, u)
    head = s - down * 0.79 * u + forward * 0.11 * u
    rig.anchors.update(head=head, shoulders=s, hips=h)
    dark = tone(hair, -0.48)
    for side, sign, hand, sole in [("far", 1, far_hand, far_sole), ("near", -1, near_hand, near_sole)]:
        rig.anchors[side + "Shoulder"] = s + sign * forward * 0.46 * u
        rig.anchors[side + "Hip"] = h + sign * forward * 0.265 * u
        rig.anchors[side + "Hand"] = hand
        rig.anchors[side + "Sole"] = sole
        rig.anchors[side + "Ankle"] = sole - (0.22j + f * 0.14) * u

    def leg(side, tint):
        rig.part = side + "-leg"
        a, b, c = rig.chain(
            side, "Hip", "Knee", "Ankle", 1.78 * u, 1.68 * u, h + forward * 3 * u + down * u
        )
        cloth = tone(pants, tint)
        rig.bone(cloth, a, b, u * 0.306, u * 0.204)
        rig.bone(cloth, b, c, u * 0.212, u * 0.123)
        rig.oval(tone(cloth, 0.09), b + forward * 0.06 * u, u * 0.12, u * 0.08, forward)
        foot = rig.anchors[side + "Sole"]
        rig.part = side + "-foot"

        def shoe(x, y):
            return foot + complex(f * x, y) * u

        rig.path(
            tone(hair, -0.22),
            [
                shoe(-0.37, 0),
                shoe(-0.28, -0.33),
                shoe(-0.05, -0.28),
                shoe(0.1, -0.17),
                shoe(0.56, -0.105),
                shoe(0.61, 0),
                shoe(0.17, 0),
                foot,
                shoe(-0.16, 0),
            ],
        )
        rig.path(
            tone(hair, 0.32),
            [shoe(-0.34, 0), shoe(-0.34, -0.05), shoe(0.57, -0.05), shoe(0.59, 0), foot],
            0,
        )

    def arm(side, tint):
        rig.part = side + "-arm"
        shoulder = rig.anchors[side + "Shoulder"]
        palm = rig.anchors[side + "Hand"]
        # Elbow behind the reaching hand, or lowered when the hand rises.
        a, b, _ = rig.chain(
            side,
            "Shoulder",
            "Elbow",
            "Hand",
            1.35 * u,
            1.52 * u,
            shoulder - forward * 1.6 * u + down * 1.4 * u,
        )
        along = unit(palm - b, forward)
        wrist = palm - along * min(0.29 * u, abs(palm - b) * 0.45)
        rig.anchors[side + "Wrist"] = wrist
        rig.chains[-1][-1:] = [side + "Wrist", side + "Hand"]
        sleeve = tone(shirt, tint)
        rig.bone(sleeve, a, b, 0.242 * u, 0.17 * u)
        rig.bone(sleeve, b, wrist, 0.18 * u, 0.112 * u)
        rig.bone(tone(sleeve, -0.26), wrist - 0.09 * u * along, wrist, 0.139 * u, 0.125 * u, False)
        rig.part = side + "-hand"
        pigment = tone(skin, tint)
        hand_pose.paint(
            rig,
            wrist,
            wrist + along * 0.346 * u,
            -f,
            pigment,
            hands[int(side == "near")],
            view="palm" if side == "far" else "back",
            tilt=29,
            prefix=side,
            detail=u >= 80,
        )

    leg("far", -0.24)
    arm("far", -0.23)
    leg("near", 0)
    rig.part = "trunk"

    def body(x, y):
        return s + (axis * x + down * y) * u

    rig.oval(pants, h, 0.54 * u, 0.37 * u, axis)
    rig.bone(tone(skin, -0.17), s, head, 0.204 * u, 0.18 * u)
    rig.path(
        shirt,
        [
            body(x, y)
            for x, y in [
                (-0.68, 0),
                (-0.28, -0.13),
                (0.23, -0.13),
                (0.61, -0.03),
                (0.667, 0.62),
                (0.49, 1.37),
                (0.585, 2.12),
                (0.17, 2.26),
                (-0.57, 2.15),
                (-0.48, 1.42),
                (-0.63, 0.7),
            ]
        ],
        2,
    )
    rig.path(
        tone(shirt, -0.2),
        [
            body(f * x, y)
            for x, y in [
                (-0.57, 0.2),
                (-0.36, 0.72),
                (-0.24, 1.6),
                (0.36, 2.1),
                (-0.56, 2.14),
                (-0.46, 1.42),
            ]
        ],
    )
    rig.path(
        tone(shirt, 0.19),
        [
            body(f * x, y)
            for x, y in [(0.19, 0.14), (0.54, 0.03), (0.598, 0.66), (0.41, 1.05), (0.42, 0.7)]
        ],
    )
    rig.ribbon(
        tone(shirt, -0.28),
        [body(-0.26, -0.06), body(0, 0.12), body(0.26, -0.06)],
        [0.043 * u, 0.05 * u, 0.043 * u],
    )
    rig.part = "head"

    def face(x, y):
        return head + (forward * x + down * y) * u

    rig.oval(hair, face(-0.08, -0.095), 0.43 * u, 0.505 * u, forward)
    rig.path(
        skin,
        [
            face(x, y)
            for x, y in [
                (-0.27, -0.29),
                (0.22, -0.39),
                (0.37, -0.22),
                (0.38, -0.01),
                (0.48, 0.12),
                (0.37, 0.145),
                (0.338, 0.4),
                (0.19, 0.486),
                (-0.196, 0.312),
                (-0.31, 0.03),
            ]
        ],
        1,
    )
    rig.oval(tone(skin, -0.1), face(-0.171, 0.075), 0.094 * u, 0.112 * u, forward)
    rig.path(
        hair,
        [
            face(x, y)
            for x, y in [
                (-0.32, 0.2),
                (-0.51, -0.14),
                (-0.37, -0.53),
                (0.06, -0.64),
                (0.44, -0.39),
                (0.38, -0.21),
                (0.19, -0.28),
                (-0.13, -0.12),
                (-0.12, 0.035),
                (-0.23, -0.078),
            ]
        ],
        1,
    )
    rig.ribbon(
        tone(hair, 0.2),
        [face(-0.43, -0.17), face(-0.27, -0.48), face(0.1, -0.49)],
        [0.012 * u, 0.04 * u, 0.009 * u],
    )
    rig.oval("#fff1d4", face(0.222, -0.02), 0.075 * u, 0.043 * u, forward)
    rig.oval(dark, face(0.255, -0.022), 0.032 * u, 0.043 * u, forward)
    rig.ribbon(
        dark,
        [face(0.128, -0.106), face(0.216, -0.137), face(0.304, -0.116)],
        [0.015 * u, 0.023 * u, 0.007 * u],
    )
    rig.ribbon(
        tone(skin, -0.42),
        [face(0.196, 0.227), face(0.274, 0.254), face(0.36, 0.232)],
        [0.01 * u, 0.016 * u, 0.01 * u],
    )
    arm("near", 0)
    if abs(near_hand - head) < 0.55 * u:
        rig.warnings.append("near hand crosses face; check intent")
    if abs(far_sole - near_sole) < 0.38 * u:
        rig.warnings.append("soles overlap; check depth")
    return rig


def hound(f, pts, palette):
    chest, rump, nose, front_far, front_near, back_far, back_near, tip = pts
    coat, cream, dark = palette
    spine = chest - rump
    u = abs(spine)
    x = unit(spine)
    y = x * 1j * f
    rig = Rig("hound", f, u)
    rig.anchors.update(chest=chest, rump=rump, nose=nose, tail=tip)
    jaw = unit(nose - chest, x)
    head = nose - jaw * 0.34 * u
    rig.anchors.update(head=head)
    if abs(nose - chest) < 0.38 * u or abs(nose - chest) > 1.2 * u:
        rig.warnings.append("check neck length")

    def leg(side, anchor, end, front):
        rig.part = side + "-leg"
        rig.anchors[side + "Base"] = anchor
        rig.anchors[side + "Paw"] = end
        # Digitigrade profile. Carpus and hock are above the ground.
        foot = end - complex(0.055 * f, 0.065) * u
        ankle = foot - (0.24j + f * (0.02 if front else 0.133)) * u
        rig.anchors[side + "Heel"] = ankle
        pole = anchor + (0.44 * y + (-1 if front else 1) * x) * u
        a, b, c = rig.chain(
            side,
            "Base",
            "Elbow" if front else "Stifle",
            "Heel",
            (0.345 if front else 0.412) * u,
            0.39 * u,
            pole,
        )
        rig.chains[-1].append(side + "Paw")
        far = side.startswith("far")
        skin = tone(coat, -0.28 if far else 0)
        rig.bone(skin, a, b, (0.134 if front else 0.178) * u, (0.074 if front else 0.103) * u)
        rig.bone(skin, b, c, (0.075 if front else 0.1) * u, 0.043 * u)
        rig.bone(tone(dark, -0.15 if far else 0), c, foot, 0.048 * u, 0.037 * u)
        rig.oval(dark, end - 0.042j * u, 0.105 * u, 0.042 * u)
        rig.ribbon(
            tone(dark, 0.32),
            [
                end + 0.01 * u * f - 0.065j * u,
                end + 0.064 * f * u - 0.062j * u,
                end + 0.079 * f * u - 0.015j * u,
            ],
            [0.002 * u, 0.006 * u, 0.002 * u],
        )

    leg("farRear", rump + x * 0.05 * u, back_far, False)
    leg("farFront", chest + x * 0.03 * u, front_far, True)
    rig.part = "tail"
    middle = (rump + tip) / 2 - y * 0.14 * u
    rig.ribbon(
        coat,
        [rump, rump - 0.2 * spine, middle, tip + 0.26 * (middle - tip), tip],
        [0.052 * u, 0.09 * u, 0.12 * u, 0.08 * u, 0.006 * u],
    )
    rig.ribbon(
        cream,
        [tip + 0.39 * (middle - tip), tip + 0.22 * (middle - tip), tip],
        [0.085 * u, 0.079 * u, 0.007 * u],
    )
    rig.part = "trunk"
    rig.ribbon(
        coat,
        [rump, rump + spine * 0.4, chest - spine * 0.23, chest],
        [0.205 * u, 0.174 * u, 0.237 * u, 0.205 * u],
    )
    rig.oval(coat, chest - 0.12 * spine, 0.308 * u, 0.247 * u, x)
    rig.oval(coat, rump, 0.198 * u, 0.216 * u, x)
    rig.bone(coat, chest, head, 0.197 * u, 0.14 * u)
    rig.ribbon(
        cream,
        [
            rump + 0.147 * u * y,
            rump + 0.35 * spine + 0.15 * u * y,
            chest + 0.19 * u * y,
            head + 0.123 * u * jaw * 1j * f,
        ],
        [0.013 * u, 0.031 * u, 0.079 * u, 0.056 * u],
    )
    leg("nearRear", rump - x * 0.034 * u, back_near, False)
    leg("nearFront", chest - x * 0.045 * u, front_near, True)
    rig.part = "head"

    def face(a, b):
        return head + u * jaw * complex(a, b * f)

    rig.oval(coat, head, 0.207 * u, 0.178 * u, jaw)
    for dx in (0.05, -0.113):
        rig.path(
            coat, [face(dx - 0.085, -0.093), face(dx - 0.079, -0.349), face(dx + 0.088, -0.114)], 1
        )
        rig.path(dark, [face(dx - 0.046, -0.14), face(dx - 0.052, -0.288), face(dx + 0.037, -0.148)], 1)
    rig.path(
        coat, [face(0.031, -0.106), face(0.169, -0.106), nose, face(0.239, 0.083), face(0.074, 0.15)], 1
    )
    rig.path(
        cream, [face(-0.112, 0.018), face(0.108, 0.066), nose, face(0.244, 0.098), face(0.04, 0.152)], 1
    )
    rig.oval(dark, nose, 0.042 * u, 0.027 * u, jaw)
    rig.oval(dark, face(0.097, -0.045), 0.036 * u, 0.031 * u, jaw)
    rig.oval("#fff7de", face(0.109, -0.052), 0.011 * u, 0.01 * u, jaw)
    rig.ribbon(
        dark,
        [face(0.107, 0.068), face(0.222, 0.061), face(0.32, 0.026)],
        [0.004 * u, 0.009 * u, 0.004 * u],
    )
    return rig


def gesture_words(line):
    words = line.strip().replace(",", " ").split()
    if words and words[0].lower() == "hand" and 7 <= len(words) <= 10:
        tail = [w.lower() for w in words[7:]]
        if tail and tail[0] not in hand_pose.GESTURES:
            raise ValueError("hand gesture must be " + ", ".join(hand_pose.GESTURES))
        if len(tail) > 1 and tail[1] not in ("palm", "back"):
            raise ValueError("hand view must be palm or back")
        if len(tail) > 2 and not -55 <= float(tail[2]) <= 55:
            raise ValueError("hand tilt must be -55..55 degrees")
        return tuple(tail)
    if len(words) == 20 and words[0].lower() == "person":
        gestures = tuple(word.lower() for word in words[-2:])
        if not all(g in hand_pose.GESTURES for g in gestures):
            raise ValueError("Choose two gestures from " + ", ".join(hand_pose.GESTURES))
        return gestures
    return ()


def parse(line):
    words = line.strip().replace(",", " ").split()
    if not words or words[0].lower() not in FORMATS:
        raise ValueError("expected person, hand or hound")
    mode = words[0].lower()
    extra = gesture_words(line)
    if extra:
        words = words[: -len(extra)]
    count, pigments = {"hand": (4, 1), "person": (12, 4), "hound": (16, 3)}[mode]
    if len(words) != 2 + count + pigments or words[1].lower() not in ("left", "right"):
        raise ValueError(FORMATS[mode])
    numbers = list(map(float, words[2 : 2 + count]))
    if any(not abs(n) <= 4096 for n in numbers):
        raise ValueError("pose coordinates out of range")
    colors = words[2 + count :]
    if any(not re.fullmatch(r"#[0-9a-fA-F]{6}", c) for c in colors):
        raise ValueError("pose colors use #RRGGBB")
    points = [complex(a, b) for a, b in zip(numbers[::2], numbers[1::2])]
    if not 4 <= abs(points[0] - points[1]) <= 2048:
        raise ValueError("check pose scale")
    return mode, 1 if words[1].lower() == "right" else -1, points, colors


def draw(line):
    mode, f, points, palette = parse(line)
    if mode == "hand":
        options = ["open", "palm", "0"]
        tail = gesture_words(line)
        options[: len(tail)] = tail
        return hand_pose.paint(
            Rig(mode, f, abs(points[1] - points[0])),
            points[0],
            points[1],
            f,
            palette[0],
            options[0],
            options[1],
            float(options[2]),
        )
    return (
        person(f, points, palette, gesture_words(line) or ("open", "open"))
        if mode == "person"
        else hound(f, points, palette)
    )


def fit(line, source, dest):
    mode, f, pts, colors = parse(line)
    scale = min(dest[0] / source[0], dest[1] / source[1])
    offset = (complex(*dest) - complex(*source) * scale) / 2
    return " ".join(
        [
            mode,
            "right" if f == 1 else "left",
            *(str(round(n)) for pt in pts for n in xy(offset + scale * pt)),
            *colors,
            *gesture_words(line),
        ]
    )


# A small declarative slot expands to ordinary SVG paths. Only explicit slots
# generated by Pi are eligible. The definition digest protects manual edits.
SLOT = re.compile(r'<!--\s*pose\s+([^\r\n<>]{1,640}?)\s*-->(?:<use href="#(piRig[0-9a-f]{16})"/>)?')
DEFS = re.compile(r'<defs data-pi-poses="([a-f0-9]{16})">([\s\S]*?)</defs>')


def digest(content):
    import hashlib

    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def check_slots(text):
    """Check declared slots without rewriting or second guessing manual path adjustments."""
    declared = re.findall(r"<!--\s*pose\s+(?:person|hound|hand)\b", text, re.I)
    if not declared:
        return
    slots = list(SLOT.finditer(text))
    if len(slots) != len(declared):
        raise ValueError("Put each <!--pose COMMAND--> on one line in the SVG and rewrite the file.")
    for m in slots:
        value = m[1].strip()
        parse(value)
        name = "piRig" + digest(value)
        if m[2] != name or f'<g id="{name}">' not in text:
            raise ValueError("Pose was not rendered. Fix the pose command, then write the SVG again.")


def expand_svg(text):
    """Keep the compact command by the use tag. Keep generated geometry at EOF."""
    import xml.etree.ElementTree as ET

    if not SLOT.search(text) and not DEFS.search(text):
        return text, []
    if re.search(r"<!DOCTYPE|<!ENTITY", text, re.I):
        raise ValueError("Use a plain SVG with no DTD for pose slots")
    warnings = []
    old = DEFS.findall(text)
    if any(digest(body) != key for key, body in old):
        raise ValueError(
            "Generated pose geometry has custom edits. Preserve it or restore before changing pose slots."
        )
    if len(old) > 1:
        raise ValueError("Expected one generated pose block")
    plain = DEFS.sub("", text)
    defs = {}
    if len(SLOT.findall(plain)) > 12:
        raise ValueError("Maximum 12 pose slots")

    def slot(m):
        value = m[1].strip()
        pose = draw(value)
        name = "piRig" + digest(value)
        defs[name] = f'<g id="{name}">{pose.svg()}</g>'
        warnings.extend(pose.warnings)
        return f'<!--pose {value}--><use href="#{name}"/>'

    plain = SLOT.sub(slot, plain)
    if defs:
        body = "".join(defs.values())
        end = plain.rfind("</svg>")
        if end < 0:
            raise ValueError("Missing closing svg tag")
        plain = plain[:end] + f'<defs data-pi-poses="{digest(body)}">{body}</defs>' + plain[end:]
    root = ET.fromstring(plain)
    if root.tag.split("}")[-1] != "svg":
        raise ValueError("Expected SVG root")
    return plain, warnings


def compile_svg(root, name, allowed):
    from pathlib import Path

    from projects import FILE_LIMIT, atomic, read, safe

    if not name.endswith(".svg") or (allowed and str(Path(name)) not in allowed):
        raise ValueError("Pose target out of scope")
    original = read(root, name)
    if not original:
        raise ValueError("Missing SVG")
    rendered, warnings = expand_svg(original.decode("utf8"))
    check_slots(rendered)
    data = rendered.encode("utf8")
    if len(data) > FILE_LIMIT:
        raise ValueError("Expanded SVG exceeds project limit")
    if data != original:
        if read(root, name) != original:
            raise ValueError("File changed during pose expansion")
        atomic(safe(root, name), data)
    return dict(changed=data != original, warnings=warnings, count=len(SLOT.findall(rendered)))


if __name__ == "__main__":
    import json
    try:
        req = json.load(sys.stdin)
        print(json.dumps(compile_svg(Path.cwd().resolve(), req["name"], req.get("allowed", []))))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc)[:350])))
