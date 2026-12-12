"""Turn a CharacterSpec into an SVG image.

Everything is a pure function of the spec + scene, so:

    render(spec, scene) == render(spec, scene)   # always

That is the whole consistency guarantee: no sampling, no seed drift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

from .spec import BACKGROUNDS, EXPRESSIONS, FRAMINGS, POSES, CharacterSpec
from .art import RenderError


@dataclass
class Scene:
    pose: str = "idle"
    expression: str = "smile"
    background: str = "studio"
    framing: str = "bust"
    palette_shift: float = 0.0
    props: List[str] = field(default_factory=list)
    # 0..1 animation phase: drives the idle bob, the blink and the wave.
    # All motion is a pure function of this number, so frame N is always
    # identical no matter when it is rendered.
    phase: float = 0.0

    @classmethod
    def parse(
        cls,
        text: str,
        *,
        pose: Optional[str] = None,
        expression: Optional[str] = None,
        background: Optional[str] = None,
        framing: Optional[str] = None,
        phase: float = 0.0,
    ) -> "Scene":
        lowered = (text or "").lower()

        def pick(options: List[str], chosen: Optional[str], default: str) -> str:
            if chosen:
                if chosen not in options:
                    raise RenderError(f"unknown option {chosen!r}; choose {', '.join(options)}")
                return chosen
            for option in options:
                if option.replace("_", " ") in lowered or option in lowered:
                    return option
            return default

        if "waving" in lowered or "waving hand" in lowered:
            lowered += " wave"
        if "thumbs up" in lowered or "thumbs-up" in lowered:
            lowered += " thumbs_up"

        return cls(
            pose=pick(POSES, pose, "wave" if "wav" in lowered else "idle"),
            expression=pick(EXPRESSIONS, expression, "smile"),
            background=pick(BACKGROUNDS, background, "studio"),
            framing=pick(FRAMINGS, framing, "bust"),
            phase=float(phase),
        )


# ── helpers ──────────────────────────────────────────────────────────────
def _mix(a: str, b: str, t: float) -> str:
    """Linear blend of two #rrggbb colours."""
    t = max(0.0, min(1.0, t))
    ar, ag, ab = int(a[1:3], 16), int(a[3:5], 16), int(a[5:7], 16)
    br, bg, bb = int(b[1:3], 16), int(b[3:5], 16), int(b[5:7], 16)
    return "#{:02x}{:02x}{:02x}".format(
        round(ar + (br - ar) * t),
        round(ag + (bg - ag) * t),
        round(ab + (bb - ab) * t),
    )


def _lighten(color: str, amount: float) -> str:
    return _mix(color, "#ffffff", amount)


def _darken(color: str, amount: float) -> str:
    return _mix(color, "#000000", amount)


def _hair_back(spec: CharacterSpec, cx: float, cy: float, rx: float, ry: float) -> str:
    style = spec.face.hair_style
    if style == "bald":
        return ""
    if style == "bun":
        return (
            f'<circle cx="{cx:.1f}" cy="{cy - ry - 18:.1f}" r="{rx * 0.42:.1f}" '
            f'fill="{spec.face.hair}"/>'
        )
    if style == "ponytail":
        return (
            f'<path d="M {cx + rx * 0.75:.1f} {cy - ry * 0.2:.1f} '
            f'q {rx * 0.9:.1f} {ry * 0.15:.1f} {rx * 0.75:.1f} {ry * 1.1:.1f} '
            f'q {rx * 0.05:.1f} {ry * 0.35:.1f} {-rx * 0.25:.1f} {-ry * 0.05:.1f} '
            f'q {-rx * 0.1:.1f} {-ry * 0.7:.1f} {-rx * 0.5:.1f} {-ry * 0.85:.1f} z" '
            f'fill="{spec.face.hair}"/>'
        )
    if style == "long":
        return (
            f'<path d="M {cx - rx:.1f} {cy - ry * 0.6:.1f} '
            f'q {-rx * 0.25:.1f} {ry * 1.0:.1f} {rx * 0.15:.1f} {ry * 1.85:.1f} '
            f'l {rx * 1.7:.1f} 0 '
            f'q {rx * 0.4:.1f} {-ry * 0.85:.1f} {rx * 0.15:.1f} {-ry * 1.85:.1f} z" '
            f'fill="{spec.face.hair}"/>'
        )
    return (
        f'<ellipse cx="{cx:.1f}" cy="{cy - ry * 0.12:.1f}" rx="{rx * 1.12:.1f}" '
        f'ry="{ry * 1.04:.1f}" fill="{spec.face.hair}"/>'
    )


def _hair_front(spec: CharacterSpec, cx: float, cy: float, rx: float, ry: float) -> str:
    style = spec.face.hair_style
    if style == "bald":
        return ""
    if style in ("bob", "curly"):
        path = (
            f'M {cx - rx:.1f} {cy - ry * 0.35:.1f} '
            f'q {rx * 0.1:.1f} {-ry * 0.85:.1f} {rx:.1f} {-ry * 0.8:.1f} '
            f'q {rx * 0.9:.1f} {-ry * 0.05:.1f} {rx:.1f} {ry * 0.8:.1f} '
            f'q {-rx * 0.45:.1f} {-ry * 0.45:.1f} {-rx * 1.05:.1f} {-ry * 0.15:.1f} '
            f'q {-rx * 0.35:.1f} {ry * 0.1:.1f} {-rx * 0.95:.1f} {ry * 0.15:.1f} z'
        )
    elif style == "short":
        path = (
            f'M {cx - rx * 0.98:.1f} {cy - ry * 0.38:.1f} '
            f'q {rx * 0.25:.1f} {-ry * 0.72:.1f} {rx * 1.0:.1f} {-ry * 0.6:.1f} '
            f'q {rx * 0.55:.1f} {ry * 0.05:.1f} {rx * 0.55:.1f} {ry * 0.55:.1f} '
            f'q {-rx * 0.5:.1f} {-ry * 0.42:.1f} {-rx * 1.2:.1f} {-ry * 0.1:.1f} z'
        )
    else:
        path = (
            f'M {cx - rx:.1f} {cy - ry * 0.4:.1f} '
            f'q {rx * 0.15:.1f} {-ry * 0.78:.1f} {rx:.1f} {-ry * 0.72:.1f} '
            f'q {rx * 0.85:.1f} {ry * 0.06:.1f} {rx * 0.8:.1f} {ry * 0.72:.1f} '
            f'q {-rx * 0.35:.1f} {-ry * 0.5:.1f} {-rx * 0.95:.1f} {-ry * 0.2:.1f} '
            f'q {-rx * 0.4:.1f} {ry * 0.12:.1f} {-rx * 0.85:.1f} {ry * 0.2:.1f} z'
        )
    return f'<path d="{path}" fill="{spec.face.hair}"/>'


def _eye(
    spec: CharacterSpec,
    cx: float,
    cy: float,
    *,
    blink: float = 0.0,
    wink: bool = False,
) -> str:
    size = spec.face.eye_size
    if wink or blink >= 0.95:
        return (
            f'<path d="M {cx - size:.1f} {cy:.1f} q {size:.1f} {size * 0.55:.1f} '
            f'{size * 2:.1f} 0" stroke="{_darken(spec.face.skin, 0.55)}" '
            f'stroke-width="2.6" fill="none" stroke-linecap="round"/>'
        )
    ry = size * (1.0 - 0.9 * blink)
    return (
        f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{size:.1f}" ry="{ry:.1f}" fill="#fffaf5"/>'
        f'<circle cx="{cx:.1f}" cy="{cy + size * 0.1:.1f}" r="{size * 0.62:.1f}" fill="{spec.face.eye}"/>'
        f'<circle cx="{cx:.1f}" cy="{cy + size * 0.1:.1f}" r="{size * 0.3:.1f}" fill="#141018"/>'
        f'<circle cx="{cx - size * 0.22:.1f}" cy="{cy - size * 0.15 * (1 - blink):.1f}" '
        f'r="{size * 0.16:.1f}" fill="#ffffff"/>'
    )


def _mouth(spec: CharacterSpec, cx: float, cy: float, expression: str) -> str:
    width = spec.face.mouth_width
    lip = spec.face.lip
    dark = _darken(lip, 0.35)
    if expression == "smile":
        return (
            f'<path d="M {cx - width:.1f} {cy:.1f} q {width:.1f} {width * 0.62:.1f} '
            f'{width * 2:.1f} 0" stroke="{dark}" stroke-width="3.2" '
            f'fill="none" stroke-linecap="round"/>'
        )
    if expression == "frown":
        return (
            f'<path d="M {cx - width:.1f} {cy + width * 0.35:.1f} '
            f'q {width:.1f} {-width * 0.55:.1f} {width * 2:.1f} 0" '
            f'stroke="{dark}" stroke-width="3.2" fill="none" stroke-linecap="round"/>'
        )
    if expression == "surprised":
        return (
            f'<ellipse cx="{cx:.1f}" cy="{cy + 2:.1f}" rx="{width * 0.42:.1f}" '
            f'ry="{width * 0.55:.1f}" fill="{dark}"/>'
            f'<ellipse cx="{cx:.1f}" cy="{cy + 2 + width * 0.28:.1f}" '
            f'rx="{width * 0.26:.1f}" ry="{width * 0.18:.1f}" fill="{lip}"/>'
        )
    if expression == "wink":
        return (
            f'<path d="M {cx - width:.1f} {cy:.1f} q {width:.1f} {width * 0.62:.1f} '
            f'{width * 2:.1f} 0" stroke="{dark}" stroke-width="3.2" '
            f'fill="none" stroke-linecap="round"/>'
        )
    return f'<line x1="{cx - width * 0.75:.1f}" y1="{cy:.1f}" x2="{cx + width * 0.75:.1f}" y2="{cy:.1f}" stroke="{dark}" stroke-width="3.2" stroke-linecap="round"/>'


def _arm(
    spec: CharacterSpec,
    shoulder: Tuple[float, float],
    hand: Tuple[float, float],
    width: float,
) -> str:
    sx, sy = shoulder
    hx, hy = hand
    mx = (sx + hx) / 2 + (hy - sy) * 0.18
    my = (sy + hy) / 2 - (hx - sx) * 0.12
    sleeve = _darken(spec.outfit.main, 0.12)
    return (
        f'<path d="M {sx:.1f} {sy:.1f} Q {mx:.1f} {my:.1f} {hx:.1f} {hy:.1f}" '
        f'stroke="{sleeve}" stroke-width="{width:.1f}" fill="none" stroke-linecap="round"/>'
        f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{width * 0.42:.1f}" fill="{spec.face.skin}"/>'
    )


# ── main renderer ────────────────────────────────────────────────────────
def _blink(phase: float) -> float:
    """A short, smooth blink once per cycle; deterministic from phase."""
    t = phase % 1.0
    start, end = 0.62, 0.70
    if t < start or t > end:
        return 0.0
    u = (t - start) / (end - start)
    return math.sin(u * math.pi)


def render_svg(spec: CharacterSpec, scene: Scene, *, size: int = 512) -> str:
    width, height = 512, 512
    cx = 256.0
    base_cy = 214.0 if scene.framing != "full" else 176.0
    bob = math.sin(scene.phase * math.tau) * 2.5
    head_cy = base_cy + bob
    rx = spec.face.head_width * (0.92 if scene.framing == "full" else 1.0)
    ry = spec.face.head_height * (0.9 if scene.framing == "full" else 1.0)

    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {width} {height}">')

    # background
    bg = scene.background
    if bg == "plain":
        parts.append('<rect width="512" height="512" fill="#f2efe9"/>')
    elif bg == "gradient":
        parts.append(
            '<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0" stop-color="{_lighten(spec.outfit.main, 0.72)}"/>'
            f'<stop offset="1" stop-color="{_lighten(spec.outfit.main, 0.28)}"/>'
            '</linearGradient></defs>'
            '<rect width="512" height="512" fill="url(#bg)"/>'
        )
    elif bg == "grid":
        parts.append('<rect width="512" height="512" fill="#eef0f4"/>')
        parts.append('<g stroke="#d3d8e2" stroke-width="1">')
        for i in range(0, 513, 32):
            parts.append(f'<line x1="{i}" y1="0" x2="{i}" y2="512"/>')
            parts.append(f'<line x1="0" y1="{i}" x2="512" y2="{i}"/>')
        parts.append("</g>")
    elif bg == "stars":
        parts.append('<rect width="512" height="512" fill="#0d1220"/>')
        n = 46
        for i in range(n):
            x = (i * 97 + 31) % 512
            y = (i * 151 + 47) % 512
            r = 0.9 + ((i * 37) % 5) * 0.35
            parts.append(f'<circle cx="{x}" cy="{y}" r="{r:.2f}" fill="#cfd8ff" opacity="0.75"/>')
    else:  # studio
        parts.append(
            '<defs><radialGradient id="bg" cx="0.5" cy="0.42" r="0.75">'
            '<stop offset="0" stop-color="#4a4f5c"/>'
            '<stop offset="1" stop-color="#20242c"/>'
            '</radialGradient></defs>'
            '<rect width="512" height="512" fill="url(#bg)"/>'
            f'<ellipse cx="256" cy="470" rx="190" ry="34" fill="{_darken(spec.outfit.main, 0.55)}" opacity="0.55"/>'
        )

    # framing scale (the torso stays still; only the head bobs)
    if scene.framing == "full":
        body_top = base_cy + ry * 0.72
        body_bottom = 512.0
    elif scene.framing == "portrait":
        body_top = base_cy + ry * 0.92
        body_bottom = 512.0
    else:
        body_top = base_cy + ry * 0.86
        body_bottom = 512.0

    # shoulders / torso
    shoulder_y = body_top + 18
    torso = (
        f'<path d="M {cx - 150:.1f} {body_bottom:.1f} '
        f'Q {cx - 146:.1f} {shoulder_y + 40:.1f} {cx - 74:.1f} {shoulder_y:.1f} '
        f'Q {cx - 30:.1f} {body_top + 4:.1f} {cx:.1f} {body_top + 4:.1f} '
        f'Q {cx + 30:.1f} {body_top + 4:.1f} {cx + 74:.1f} {shoulder_y:.1f} '
        f'Q {cx + 146:.1f} {shoulder_y + 40:.1f} {cx + 150:.1f} {body_bottom:.1f} z" '
        f'fill="{spec.outfit.main}"/>'
    )
    collar = (
        f'<path d="M {cx - 40:.1f} {body_top + 2:.1f} q 40 26 80 0" '
        f'stroke="{_lighten(spec.outfit.main, 0.3)}" stroke-width="7" fill="none" stroke-linecap="round"/>'
    )
    parts.append(torso)
    if spec.outfit.style in ("jacket", "coat", "armor"):
        parts.append(
            f'<path d="M {cx:.1f} {body_top + 8:.1f} L {cx:.1f} {body_bottom:.1f}" '
            f'stroke="{_darken(spec.outfit.main, 0.22)}" stroke-width="5"/>'
        )
        parts.append(collar)

    # neck
    parts.append(
        f'<rect x="{cx - 21:.1f}" y="{head_cy + ry * 0.62:.1f}" width="42" '
        f'height="{body_top - (head_cy + ry * 0.62) + 14:.1f}" rx="14" fill="{_darken(spec.face.skin, 0.08)}"/>'
    )

    # back hair
    parts.append(_hair_back(spec, cx, head_cy, rx, ry))

    # ears
    for sign in (-1, 1):
        parts.append(
            f'<ellipse cx="{cx + sign * rx * 0.98:.1f}" cy="{head_cy + 8:.1f}" '
            f'rx="{rx * 0.14:.1f}" ry="{ry * 0.18:.1f}" fill="{_darken(spec.face.skin, 0.07)}"/>'
        )

    # head
    parts.append(
        f'<ellipse cx="{cx:.1f}" cy="{head_cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
        f'fill="{spec.face.skin}"/>'
    )
    # jaw shading
    parts.append(
        f'<path d="M {cx - rx * 0.72:.1f} {head_cy + ry * 0.38:.1f} '
        f'q {rx * 0.72:.1f} {ry * 0.46:.1f} {rx * 1.44:.1f} 0" '
        f'stroke="{_darken(spec.face.skin, 0.1)}" stroke-width="2" fill="none" opacity="0.5"/>'
    )

    # blush
    blush_amount = spec.face.blush
    if blush_amount > 0.12:
        for sign in (-1, 1):
            parts.append(
                f'<ellipse cx="{cx + sign * (spec.face.eye_gap + 16):.1f}" '
                f'cy="{head_cy + 34:.1f}" rx="15" ry="8" '
                f'fill="{spec.face.lip}" opacity="{blush_amount * 0.55:.2f}"/>'
            )

    eye_y = head_cy + 6
    wink = scene.expression == "wink"
    blink = _blink(scene.phase)
    for index, sign in enumerate((-1, 1)):
        eye_x = cx + sign * spec.face.eye_gap
        parts.append(
            _eye(
                spec,
                eye_x,
                eye_y,
                blink=0.0 if (wink and index == 1) else blink,
                wink=(wink and index == 1),
            )
        )
        # brows
        brow_y = eye_y - spec.face.eye_size - 10
        parts.append(
            f'<path d="M {eye_x - 14:.1f} {brow_y:.1f} q 14 -7 28 0" '
            f'stroke="{spec.face.brow}" stroke-width="4" fill="none" stroke-linecap="round"/>'
        )

    # nose
    parts.append(
        f'<path d="M {cx:.1f} {eye_y + 14:.1f} q {spec.face.nose:.1f} {spec.face.nose * 1.1:.1f} '
        f'0 {spec.face.nose * 1.6:.1f}" stroke="{_darken(spec.face.skin, 0.28)}" '
        f'stroke-width="2.6" fill="none" stroke-linecap="round"/>'
    )

    # mouth
    parts.append(_mouth(spec, cx, eye_y + 54, scene.expression))

    # front hair
    parts.append(_hair_front(spec, cx, head_cy, rx, ry))

    # accessories
    if spec.accessory == "glasses":
        parts.append(
            f'<g fill="none" stroke="#2b2b33" stroke-width="3">'
            f'<rect x="{cx - spec.face.eye_gap - 22:.1f}" y="{eye_y - 18:.1f}" width="44" height="34" rx="10"/>'
            f'<rect x="{cx + spec.face.eye_gap - 22:.1f}" y="{eye_y - 18:.1f}" width="44" height="34" rx="10"/>'
            f'<line x1="{cx - spec.face.eye_gap + 22:.1f}" y1="{eye_y - 2:.1f}" '
            f'x2="{cx + spec.face.eye_gap - 22:.1f}" y2="{eye_y - 2:.1f}"/>'
            f'</g>'
        )
    elif spec.accessory == "earrings":
        for sign in (-1, 1):
            parts.append(
                f'<circle cx="{cx + sign * rx * 0.99:.1f}" cy="{head_cy + ry * 0.3:.1f}" '
                f'r="5" fill="#e8c15a"/>'
            )
    elif spec.accessory == "headset":
        parts.append(
            f'<path d="M {cx - rx - 6:.1f} {head_cy:.1f} q 0 {-ry - 24:.1f} {rx + 6:.1f} {-ry - 24:.1f} '
            f'q {rx + 6:.1f} 0 {rx + 6:.1f} {ry + 24:.1f}" stroke="#22252c" stroke-width="9" fill="none"/>'
            f'<rect x="{cx - rx - 16:.1f}" y="{head_cy + 2:.1f}" width="21" height="34" rx="8" fill="#22252c"/>'
            f'<rect x="{cx + rx - 5:.1f}" y="{head_cy + 2:.1f}" width="21" height="34" rx="8" fill="#22252c"/>'
        )
    elif spec.accessory == "hat":
        parts.append(
            f'<ellipse cx="{cx:.1f}" cy="{head_cy - ry * 0.78:.1f}" rx="{rx * 1.08:.1f}" ry="14" '
            f'fill="{_darken(spec.outfit.accent, 0.1)}"/>'
            f'<path d="M {cx - rx * 0.7:.1f} {head_cy - ry * 0.8:.1f} '
            f'q {rx * 0.7:.1f} {-ry * 0.7:.1f} {rx * 1.4:.1f} 0 z" '
            f'fill="{spec.outfit.accent}"/>'
        )

    # arms
    if scene.framing != "portrait":
        left_shoulder = (cx - 118, shoulder_y + 34)
        right_shoulder = (cx + 118, shoulder_y + 34)
        if scene.pose == "wave":
            sway = math.sin(scene.phase * math.tau * 2.0)
            hand = (cx + 166 + sway * 12, head_cy - 26 + math.cos(scene.phase * math.tau * 2.0) * 7)
            parts.append(_arm(spec, right_shoulder, hand, 30))
        elif scene.pose == "thumbs_up":
            parts.append(_arm(spec, right_shoulder, (cx + 156, head_cy + 58), 30))
        elif scene.pose == "point":
            parts.append(_arm(spec, right_shoulder, (cx + 190, head_cy + 34), 30))
        elif scene.pose == "arms_crossed":
            parts.append(_arm(spec, left_shoulder, (cx + 54, shoulder_y + 118), 32))
            parts.append(_arm(spec, right_shoulder, (cx - 54, shoulder_y + 118), 32))
        else:
            parts.append(_arm(spec, left_shoulder, (cx - 142, body_bottom - 24), 32))
            parts.append(_arm(spec, right_shoulder, (cx + 142, body_bottom - 24), 32))

    parts.append("</svg>")
    return "".join(parts)


def describe(spec: CharacterSpec, scene: Scene) -> str:
    return (
        f"{spec.name}: {spec.face.hair_style} {spec.face.hair} hair, "
        f"{spec.face.eye} eyes, {spec.outfit.style} in {spec.outfit.main}, "
        f"{scene.pose} pose, {scene.expression} expression, {scene.background} background"
    )
