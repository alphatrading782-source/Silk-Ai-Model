"""SILK Canvas — local image and short-video generation with fixed identities.

Default path: SILK writes SVG geometry itself, the local browser rasterises it,
and the studio verifies the result. A character is a deterministic spec, so its
face is identical in every image and every frame.

Optional path: a local diffusion model (SD-Turbo / SD 1.5 / SDXL) with face
matching against reference photos. No cloud calls, no API keys.
"""

from .program import Scene, describe, render_svg
from .spec import CharacterSpec, load_or_create
from .studio import CanvasStudio, DrawResult, Verdict, draw, verify_art

__all__ = [
    "CanvasStudio",
    "CharacterSpec",
    "DrawResult",
    "Scene",
    "Verdict",
    "describe",
    "draw",
    "load_or_create",
    "render_svg",
    "verify_art",
]
