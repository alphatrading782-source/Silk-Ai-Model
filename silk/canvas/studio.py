"""SILK Canvas studio: draw, verify, retry, save.

The default engine is ``code``: SILK writes the drawing itself (SVG geometry),
a local browser rasterises it, and the result is verified *before* it is
accepted. Nothing is sampled from a diffusion model, so a character is
pixel-identical across calls and frames.

A ``diffusion`` engine is also available for photoreal requests, with the same
verify/retry loop plus identity matching against reference photos.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .art import RenderError, render_pixels, render_svg as rasterise_svg
from .program import Scene, describe, render_svg
from .spec import CharacterSpec, load_or_create

DEFAULT_OUT = Path("art")


# ── verification ─────────────────────────────────────────────────────────
@dataclass
class Verdict:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)

    def add(self, reason: str) -> None:
        self.reasons.append(reason)
        self.ok = False

    @property
    def summary(self) -> str:
        if self.ok:
            return "ok"
        return "; ".join(self.reasons) or "failed"


def _rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _count_near(pixels: np.ndarray, colour: str, tolerance: float) -> int:
    target = _rgb(colour)
    diff = np.sqrt(((pixels - target) ** 2).sum(axis=-1))
    return int((diff <= tolerance).sum())


def verify_art(image: Image.Image, spec: Optional[CharacterSpec] = None) -> Verdict:
    """Objective checks: not blank, enough detail, and the character's colours."""
    verdict = Verdict(ok=True)
    width, height = image.size
    if width < 128 or height < 128:
        verdict.add(f"image too small: {width}x{height}")
        return verdict

    rgb = image.convert("RGB")
    pixels = np.asarray(rgb, dtype=np.float32)
    total = float(pixels.shape[0] * pixels.shape[1])

    std = float(pixels.std(axis=(0, 1)).mean())
    verdict.stats["std"] = round(std, 2)
    if std < 4.0:
        verdict.add("image looks blank (low variance)")

    small = rgb.resize((64, 64))
    colours = small.getcolors(maxcolors=64 * 64)
    unique = len(colours) if colours else 4096
    verdict.stats["colours"] = unique
    if unique < 24:
        verdict.add(f"too few colours ({unique}); the drawing probably failed")

    if spec is not None:
        skin = _count_near(pixels, spec.face.skin, 26) / total
        hair = _count_near(pixels, spec.face.hair, 26) / total
        eye = _count_near(pixels, spec.face.eye, 24)
        outfit = _count_near(pixels, spec.outfit.main, 26) / total
        verdict.stats.update(
            skin=round(skin, 4), hair=round(hair, 4), eye=float(eye),
            outfit=round(outfit, 4),
        )
        if skin < 0.01:
            verdict.add("no skin-toned face region found")
        if eye < 4:
            verdict.add("eyes are missing")
        if outfit < 0.01:
            verdict.add("outfit colour is missing")
    return verdict


# ── engines ──────────────────────────────────────────────────────────────
class CodeEngine:
    """SILK writes SVG; the local browser rasterises it."""

    name = "code"

    def __init__(self, renderer: Optional[Callable[[str, int], Image.Image]] = None) -> None:
        self._renderer = renderer

    def source(self, spec: CharacterSpec, scene: Scene) -> str:
        return render_svg(spec, scene)

    def render(self, spec: CharacterSpec, scene: Scene, size: int) -> Tuple[Image.Image, str]:
        svg = self.source(spec, scene)
        if self._renderer is not None:
            return self._renderer(svg, size), svg
        return rasterise_svg(svg, (size, size)), svg

    def similarity(self, spec: CharacterSpec, image: Image.Image) -> Optional[float]:
        # Geometry is exact; there is nothing to compare against.
        return None


class DiffusionEngine:
    """Local diffusion model, with identity verification against references."""

    name = "diffusion"

    def __init__(
        self,
        preset: str = "turbo",
        *,
        character_root: Path = Path("characters"),
        backend=None,
        encoder=None,
    ) -> None:
        self.preset = preset
        self.character_root = Path(character_root)
        self._backend = backend
        self._encoder = encoder

    @property
    def backend(self):
        if self._backend is None:
            from .backend import make_backend

            self._backend = make_backend(self.preset)
        return self._backend

    @property
    def encoder(self):
        if self._encoder is None:
            from .identity import FaceEncoder

            self._encoder = FaceEncoder()
        return self._encoder

    def prompt(self, spec: CharacterSpec, scene: Scene) -> str:
        # Deterministic prompt assembly: no model guesswork, no drift.
        eye = {"#3a5f8a": "blue", "#4a7a4a": "green", "#6b4226": "brown",
               "#5a5a6e": "grey", "#2e8b8b": "teal", "#8a5a2b": "amber"}.get(spec.face.eye, "")
        parts = [
            "portrait photograph" if scene.framing == "portrait" else "half-body photograph",
            f"of a person named {spec.name}",
            f"{spec.face.hair_style} {spec.face.hair} hair",
            f"{eye} eyes" if eye else "",
            f"{spec.outfit.style} in {spec.outfit.main}",
            f"{scene.expression} expression",
            f"{scene.pose.replace('_', ' ')} pose",
            "soft studio lighting, sharp focus, 50mm lens, detailed skin texture",
        ]
        return ", ".join(part for part in parts if part)

    def reference(self, spec: CharacterSpec) -> Optional[np.ndarray]:
        try:
            from .characters import CharacterRegistry

            character = CharacterRegistry(self.character_root).load(spec.name)
        except (FileNotFoundError, ValueError):
            return None
        return character.face

    def render(
        self,
        spec: CharacterSpec,
        scene: Scene,
        size: int,
        *,
        seed: int = 0,
        negative: str = "",
    ) -> Tuple[Image.Image, str]:
        prompt = self.prompt(spec, scene)
        image = self.backend.generate(
            prompt,
            negative=negative,
            seed=int(seed),
            size=size,
        )
        return image, prompt

    def similarity(self, spec: CharacterSpec, image: Image.Image) -> Optional[float]:
        reference = self.reference(spec)
        if reference is None:
            return None
        from .identity import similarity as cosine

        vector = self.encoder.embed(image)
        if vector is None:
            return -1.0
        return cosine(reference, vector)


# ── results ──────────────────────────────────────────────────────────────
@dataclass
class DrawResult:
    ok: bool
    path: Optional[Path]
    source: Optional[Path]
    verdict: Verdict
    spec: CharacterSpec
    scene: Scene
    engine: str
    attempts: int = 1
    similarity: Optional[float] = None
    note: str = ""
    elapsed: float = 0.0

    def report(self) -> str:
        lines = [
            f"[canvas] {'OK' if self.ok else 'FAILED'}  {self.engine}  "
            f"{self.spec.name}  {self.scene.pose}/{self.scene.expression}  "
            f"{self.elapsed:.1f}s  attempts={self.attempts}",
            f"[canvas] {describe(self.spec, self.scene)}",
        ]
        if self.path:
            lines.append(f"[canvas] image: {self.path}")
        if self.source:
            lines.append(f"[canvas] source: {self.source}")
        if self.similarity is not None:
            lines.append(f"[canvas] identity similarity: {self.similarity:.3f}")
        stats = ", ".join(f"{k}={v}" for k, v in self.verdict.stats.items())
        lines.append(f"[canvas] verify: {self.verdict.summary}" + (f"  ({stats})" if stats else ""))
        if self.note:
            lines.append(f"[canvas] note: {self.note}")
        return "\n".join(lines)


class CanvasStudio:
    def __init__(
        self,
        root: Path = Path("."),
        *,
        engine: str = "code",
        renderer: Optional[Callable[[str, int], Image.Image]] = None,
        character_root: Optional[Path] = None,
        out_dir: Optional[Path] = None,
        diffusion_preset: str = "turbo",
    ) -> None:
        self.root = Path(root)
        self.character_root = Path(character_root or self.root / "characters")
        self.out_dir = Path(out_dir or self.root / DEFAULT_OUT)
        self.engine_name = engine
        if engine == "code":
            self.engine = CodeEngine(renderer)
        elif engine == "diffusion":
            self.engine = DiffusionEngine(
                diffusion_preset, character_root=self.character_root
            )
        else:
            raise ValueError(f"unknown engine {engine!r}; use 'code' or 'diffusion'")

    # ── characters ───────────────────────────────────────────────────
    def character(self, name: str, *, description: str = "", seed: int = 0) -> CharacterSpec:
        return load_or_create(
            self.character_root, name, description=description, seed=seed
        )

    # ── draw ─────────────────────────────────────────────────────────
    def draw(
        self,
        request: str,
        *,
        character: Optional[str] = None,
        seed: int = 0,
        size: int = 512,
        attempts: int = 3,
        identity_threshold: float = 0.5,
        scene: Optional[Scene] = None,
        out: Optional[Path] = None,
        name: Optional[str] = None,
    ) -> DrawResult:
        started = time.time()
        spec = self.character(character or request, description=request, seed=seed)
        plan = scene or Scene.parse(request)
        attempts = max(1, int(attempts))

        best: Optional[DrawResult] = None
        for attempt in range(1, attempts + 1):
            try:
                if self.engine_name == "diffusion":
                    image, source_text = self.engine.render(
                        spec, plan, size, seed=seed + attempt - 1
                    )
                else:
                    image, source_text = self.engine.render(spec, plan, size)
            except (RenderError, RuntimeError) as exc:
                result = DrawResult(
                    ok=False, path=None, source=None,
                    verdict=Verdict(False, [str(exc)][:1]),
                    spec=spec, scene=plan, engine=self.engine_name,
                    attempts=attempt, note="render failed",
                )
                best = result
                continue

            verdict = verify_art(image, spec)
            similarity = self.engine.similarity(spec, image)
            if similarity is not None and similarity >= 0:
                verdict.stats["identity"] = round(similarity, 3)
                if similarity < identity_threshold:
                    verdict.add(
                        f"identity mismatch ({similarity:.2f} < {identity_threshold:.2f})"
                    )

            if verdict.ok:
                slug = name or character or spec.name
                path = Path(out) if out else self._default_path(slug, plan)
                path = self._save(image, path, spec, plan, source_text, verdict)
                source_path = path.with_suffix(".svg" if self.engine_name == "code" else ".txt")
                source_path.write_text(source_text, encoding="utf-8")
                best = DrawResult(
                    ok=True, path=path, source=source_path, verdict=verdict,
                    spec=spec, scene=plan, engine=self.engine_name,
                    attempts=attempt, similarity=similarity,
                    elapsed=time.time() - started,
                )
                break

            best = DrawResult(
                ok=False, path=None, source=None, verdict=verdict, spec=spec,
                scene=plan, engine=self.engine_name, attempts=attempt,
                similarity=similarity, elapsed=time.time() - started,
            )
            if self.engine_name == "code":
                # Deterministic renderer: another attempt cannot change anything.
                break

        assert best is not None
        best.elapsed = time.time() - started
        return best

    # ── files ────────────────────────────────────────────────────────
    def _default_path(self, slug: str, scene: Scene) -> Path:
        from .characters import slugify

        stem = f"{slugify(slug)}-{scene.pose}-{scene.expression}"
        path = self.out_dir / f"{stem}.png"
        index = 2
        while path.exists():
            path = self.out_dir / f"{stem}-{index}.png"
            index += 1
        return path

    def _save(
        self,
        image: Image.Image,
        path: Path,
        spec: CharacterSpec,
        scene: Scene,
        source: str,
        verdict: Verdict,
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = {
            "file": path.name,
            "sha256": digest,
            "engine": self.engine_name,
            "character": spec.name,
            "fingerprint": spec.fingerprint,
            "scene": {
                "pose": scene.pose,
                "expression": scene.expression,
                "background": scene.background,
                "framing": scene.framing,
            },
            "verify": {"ok": verdict.ok, "stats": verdict.stats},
            "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path.with_suffix(".json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return path


def draw(
    request: str,
    *,
    root: Path = Path("."),
    character: Optional[str] = None,
    engine: str = "code",
    size: int = 512,
    seed: int = 0,
    attempts: int = 3,
    out: Optional[Path] = None,
) -> DrawResult:
    """One-call helper used by the CLI and the agent tools."""
    studio = CanvasStudio(root, engine=engine)
    return studio.draw(
        request, character=character, size=size, seed=seed, attempts=attempts, out=out
    )
