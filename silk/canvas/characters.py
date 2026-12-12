"""Character registry: reference photos -> one identity embedding.

A character is a folder under ``characters/``:

    characters/alice/
        character.json      name, description, seed, refs, consistency
        face.npy            mean unit embedding of the reference faces
        refs/photo1.jpg     the original photos, copied in
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .identity import FaceEncoder, IdentityUnavailable, mean_embedding, similarity

DEFAULT_ROOT = Path("characters")


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    if not slug:
        raise ValueError("character name needs at least one letter or digit")
    return slug


@dataclass
class Character:
    name: str
    slug: str
    description: str = ""
    seed: int = 0
    refs: List[str] = field(default_factory=list)
    face: Optional[np.ndarray] = None
    consistency: Optional[float] = None
    meta: Dict = field(default_factory=dict)

    @property
    def prompt_prefix(self) -> str:
        return self.description.strip()


class CharacterRegistry:
    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    def folder(self, name: str) -> Path:
        return self.root / slugify(name)

    def exists(self, name: str) -> bool:
        return (self.folder(name) / "character.json").is_file()

    def add(
        self,
        name: str,
        photos: List[Path],
        *,
        description: str = "",
        seed: int = 0,
        encoder: Optional[FaceEncoder] = None,
    ) -> Character:
        if not photos:
            raise ValueError("add at least one reference photo")
        if encoder is None:
            try:
                encoder = FaceEncoder()
            except IdentityUnavailable:
                encoder = None

        folder = self.folder(name)
        refs_dir = folder / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)

        kept: List[str] = []
        vectors: List[np.ndarray] = []
        for photo in photos:
            photo = Path(photo)
            if not photo.is_file():
                raise FileNotFoundError(f"photo not found: {photo}")
            vector = encoder.embedding_from_file(photo) if encoder else None
            if encoder is not None and vector is None:
                print(f"[character] no face found in {photo.name}; skipped")
                continue
            target = refs_dir / photo.name
            shutil.copy2(photo, target)
            kept.append(target.as_posix())
            if vector is not None:
                vectors.append(vector)

        if encoder is not None and not vectors:
            raise ValueError("no usable face in any reference photo")

        face = mean_embedding(vectors)
        consistency = None
        if len(vectors) >= 2:
            pairs = [
                similarity(vectors[i], vectors[j])
                for i in range(len(vectors))
                for j in range(i + 1, len(vectors))
            ]
            consistency = float(min(pairs))

        character = Character(
            name=name,
            slug=folder.name,
            description=description,
            seed=int(seed),
            refs=kept,
            face=face,
            consistency=consistency,
            meta={"photos": len(kept), "faces": len(vectors)},
        )
        self._save(character)
        return character

    def _save(self, character: Character) -> None:
        folder = self.root / character.slug
        folder.mkdir(parents=True, exist_ok=True)
        if character.face is not None:
            np.save(folder / "face.npy", character.face)
        payload = {
            "name": character.name,
            "description": character.description,
            "seed": character.seed,
            "refs": [Path(p).name for p in character.refs],
            "consistency": character.consistency,
            "meta": character.meta,
        }
        (folder / "character.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    def load(self, name: str) -> Character:
        folder = self.folder(name)
        manifest = folder / "character.json"
        if not manifest.is_file():
            raise FileNotFoundError(
                f"no character {name!r} in {self.root}; add one with `character-add`"
            )
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        face_path = folder / "face.npy"
        face = np.load(face_path) if face_path.is_file() else None
        return Character(
            name=payload["name"],
            slug=folder.name,
            description=payload.get("description", ""),
            seed=int(payload.get("seed", 0)),
            refs=[str(folder / "refs" / n) for n in payload.get("refs", [])],
            face=face,
            consistency=payload.get("consistency"),
            meta=payload.get("meta", {}),
        )

    def list(self) -> List[Character]:
        if not self.root.is_dir():
            return []
        found = []
        for folder in sorted(self.root.iterdir()):
            if (folder / "character.json").is_file():
                try:
                    found.append(self.load(folder.name))
                except (OSError, ValueError):
                    continue
        return found
