"""Deterministic character specifications.

A character is a *parameter set*, not a sample. The same spec always draws the
same face, in every pose and every frame, because the renderer is pure geometry.

This is the mechanism behind "very, very consistent face": nothing is resampled,
so there is nothing to drift.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

SKIN_TONES = ["#f6d7c3", "#efc7a9", "#d9a178", "#b97a52", "#8d5524", "#5c3317"]
HAIR_COLORS = ["#1b1b1f", "#3b2314", "#6b3f1d", "#a9682f", "#d8b26a", "#c0392b", "#2f4f7f", "#7d5ba6"]
EYE_COLORS = ["#3a5f8a", "#4a7a4a", "#6b4226", "#5a5a6e", "#2e8b8b", "#8a5a2b"]
OUTFIT_COLORS = ["#2f4f7f", "#7f2f3f", "#2f6f4f", "#4a4a5a", "#8a6a2f", "#5f2f7f", "#c05a2a"]
HAIR_STYLES = ["bob", "short", "long", "bun", "ponytail", "curly", "bald"]
POSES = ["idle", "wave", "thumbs_up", "point", "arms_crossed"]
EXPRESSIONS = ["smile", "neutral", "surprised", "wink", "frown"]
BACKGROUNDS = ["plain", "gradient", "studio", "grid", "stars"]
FRAMINGS = ["portrait", "bust", "full"]


def _stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


@dataclass
class Face:
    skin: str
    hair: str
    hair_style: str
    eye: str
    brow: str
    lip: str
    head_width: float = 92.0
    head_height: float = 108.0
    jaw: float = 0.85
    eye_size: float = 12.0
    eye_gap: float = 34.0
    nose: float = 8.0
    mouth_width: float = 26.0
    blush: float = 0.25


@dataclass
class Outfit:
    main: str
    accent: str
    style: str = "jacket"


@dataclass
class CharacterSpec:
    name: str
    seed: int
    face: Face
    outfit: Outfit
    accessory: str = "none"
    height: float = 1.0
    description: str = ""
    tags: List[str] = field(default_factory=list)

    # ── construction ─────────────────────────────────────────────────
    @classmethod
    def from_seed(
        cls,
        name: str,
        seed: int = 0,
        *,
        description: str = "",
    ) -> "CharacterSpec":
        rng = random.Random(_stable_hash(name) ^ int(seed))
        face = Face(
            skin=rng.choice(SKIN_TONES),
            hair=rng.choice(HAIR_COLORS),
            hair_style=rng.choice(HAIR_STYLES),
            eye=rng.choice(EYE_COLORS),
            brow="#2b2118",
            lip="#b5636b",
            head_width=rng.uniform(86.0, 98.0),
            head_height=rng.uniform(102.0, 116.0),
            jaw=rng.uniform(0.78, 0.92),
            eye_size=rng.uniform(10.5, 13.5),
            eye_gap=rng.uniform(31.0, 37.0),
            nose=rng.uniform(6.0, 10.0),
            mouth_width=rng.uniform(22.0, 30.0),
            blush=rng.uniform(0.15, 0.35),
        )
        outfit = Outfit(
            main=rng.choice(OUTFIT_COLORS),
            accent=rng.choice(OUTFIT_COLORS),
            style=rng.choice(["jacket", "hoodie", "dress", "armor", "coat"]),
        )
        spec = cls(
            name=name,
            seed=int(seed),
            face=face,
            outfit=outfit,
            accessory=rng.choice(["none", "none", "glasses", "earrings", "headset"]),
            height=rng.uniform(0.94, 1.06),
            description=description.strip(),
        )
        spec.apply_description(description)
        return spec

    def apply_description(self, text: str) -> None:
        """Small, explicit keyword rules; no model needed, no surprises."""
        lowered = (text or "").lower()
        if not lowered:
            return

        pairs = [
            (("blonde", "golden hair"), "#d8b26a"),
            (("black hair", "dark hair"), "#1b1b1f"),
            (("red hair", "ginger"), "#c0392b"),
            (("blue hair",), "#2f4f7f"),
            (("purple hair",), "#7d5ba6"),
            (("white hair", "silver hair"), "#e6e1d8"),
            (("brown hair",), "#6b3f1d"),
        ]
        for words, color in pairs:
            if any(word in lowered for word in words):
                self.face.hair = color

        for words, color in [
            (("blue eyes",), "#3a5f8a"),
            (("green eyes",), "#4a7a4a"),
            (("brown eyes",), "#6b4226"),
            (("grey eyes", "gray eyes"), "#5a5a6e"),
        ]:
            if any(word in lowered for word in words):
                self.face.eye = color

        for style in HAIR_STYLES:
            if style in lowered:
                self.face.hair_style = style

        for word, color in [
            ("red", "#7f2f3f"),
            ("blue", "#2f4f7f"),
            ("green", "#2f6f4f"),
            ("black", "#2a2a33"),
            ("white", "#e8e6e1"),
            ("gold", "#8a6a2f"),
            ("purple", "#5f2f7f"),
        ]:
            if f"{word} " in lowered and any(
                noun in lowered for noun in ("shirt", "jacket", "coat", "dress", "hoodie")
            ):
                self.outfit.main = color
                break

        if "glasses" in lowered or "spectacles" in lowered:
            self.accessory = "glasses"
        elif "earring" in lowered:
            self.accessory = "earrings"
        elif "headset" in lowered or "headphones" in lowered:
            self.accessory = "headset"
        elif "hat" in lowered or "beanie" in lowered:
            self.accessory = "hat"

    # ── persistence ──────────────────────────────────────────────────
    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict) -> "CharacterSpec":
        return cls(
            name=payload["name"],
            seed=int(payload.get("seed", 0)),
            face=Face(**payload["face"]),
            outfit=Outfit(**payload["outfit"]),
            accessory=payload.get("accessory", "none"),
            height=float(payload.get("height", 1.0)),
            description=payload.get("description", ""),
            tags=list(payload.get("tags", [])),
        )

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CharacterSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]

    @property
    def slug_name(self) -> str:
        from .characters import slugify

        return slugify(self.name)


def load_or_create(root: Path, name: str, *, description: str = "", seed: int = 0) -> CharacterSpec:
    """Characters live at ``root/<slug>/spec.json``; create once, reuse forever."""
    from .characters import slugify

    folder = Path(root) / slugify(name)
    path = folder / "spec.json"
    if path.is_file():
        return CharacterSpec.load(path)
    spec = CharacterSpec.from_seed(name, seed=seed, description=description)
    spec.save(path)
    return spec
