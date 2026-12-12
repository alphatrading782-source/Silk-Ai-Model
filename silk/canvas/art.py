"""Code art: SILK generates the image *itself* by writing a program.

Three deterministic formats:

- **pixels** — a palette + character grid (pixel art, icons, sprites)
- **svg** — vector art, rendered by the local browser
- **html** — anything the browser can draw, including canvas/WebGL

No AI image model is involved. The output is a function of the code, so the
same code always produces the same image — which is exactly what makes a
procedural character 100% consistent.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageColor

BROWSERS = [
    os.environ.get("SILK_BROWSER", ""),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/usr/bin/microsoft-edge",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]


class RenderError(RuntimeError):
    """Raised when a program cannot be rasterised."""


def browser_binary() -> Optional[Path]:
    for candidate in BROWSERS:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    for name in ("msedge", "chrome", "chromium", "google-chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


# ── pixel art ────────────────────────────────────────────────────────────
def render_pixels(spec: dict, *, scale: int = 16) -> Image.Image:
    """Render ``{"palette": {...}, "rows": ["..##..", ...]}`` to an image.

    Palette keys are single characters; ``.`` and space are transparent.
    """
    rows: List[str] = spec.get("rows") or []
    if not rows:
        raise RenderError("pixel spec needs non-empty 'rows'")
    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise RenderError("every pixel row must have the same width")
    if width > 256 or len(rows) > 256:
        raise RenderError("pixel art is capped at 256x256 cells")
    palette: Dict[str, str] = spec.get("palette") or {}

    scale = max(1, min(int(scale), 64))
    image = Image.new("RGBA", (width, len(rows)), (0, 0, 0, 0))
    pixels = image.load()
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key in (".", " "):
                continue
            color = palette.get(key)
            if not color:
                raise RenderError(f"palette has no colour for {key!r}")
            try:
                pixels[x, y] = ImageColor.getcolor(color, "RGBA")
            except ValueError as exc:
                raise RenderError(f"bad colour {color!r}: {exc}") from exc
    return image.resize((width * scale, len(rows) * scale), Image.Resampling.NEAREST)


# ── browser rendering (svg / html / canvas) ──────────────────────────────
def _screenshot(html: str, size: Tuple[int, int], *, timeout: int = 45) -> Image.Image:
    browser = browser_binary()
    if browser is None:
        raise RenderError(
            "no local browser found; set SILK_BROWSER to msedge/chrome, or use pixel art"
        )
    width, height = int(size[0]), int(size[1])
    with tempfile.TemporaryDirectory(prefix="silk_render_") as tmp:
        tmp_path = Path(tmp)
        page = tmp_path / "page.html"
        page.write_text(html, encoding="utf-8")
        png = tmp_path / "shot.png"

        def attempt(flag: str) -> bool:
            profile = tmp_path / "profile"
            command = [
                str(browser),
                flag,
                "--disable-gpu",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                f"--window-size={width},{height}",
                f"--screenshot={png}",
                f"--user-data-dir={profile}",
                "--virtual-time-budget=2500",
                page.as_uri(),
            ]
            try:
                subprocess.run(command, capture_output=True, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired):
                return False
            return png.is_file() and png.stat().st_size > 0

        if not (attempt("--headless=new") or attempt("--headless")):
            raise RenderError(f"browser failed to render the page ({browser.name})")
        with Image.open(png) as shot:
            return shot.convert("RGBA")


def render_html(html: str, size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Rasterise an HTML page (canvas/WebGL included) at ``size``."""
    if "<html" not in html.lower() and "<body" not in html.lower():
        html = (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<style>html,body{margin:0;padding:0;overflow:hidden;background:transparent}</style>"
            "</head><body>" + html + "</body></html>"
        )
    return _screenshot(html, size)


def render_svg(svg: str, size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Rasterise inline SVG by wrapping it in a transparent page."""
    html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;background:transparent}"
        "svg{display:block;width:100vw;height:100vh}</style></head><body>"
        f"{svg}</body></html>"
    )
    return _screenshot(html, size)


# ── files ────────────────────────────────────────────────────────────────
def save(image: Image.Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def render_program(kind: str, code: str, *, size: Tuple[int, int] = (512, 512),
                   scale: int = 16) -> Image.Image:
    kind = (kind or "").lower()
    if kind == "svg":
        return render_svg(code, size)
    if kind == "html":
        return render_html(code, size)
    if kind == "pixels":
        try:
            spec = json.loads(code)
        except json.JSONDecodeError as exc:
            raise RenderError(f"pixel spec must be JSON: {exc}") from exc
        return render_pixels(spec, scale=scale)
    raise RenderError(f"unknown kind {kind!r}; use svg, html or pixels")
