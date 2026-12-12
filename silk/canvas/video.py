"""Local video: animate a character spec, frame by frame, with ffmpeg.

No cloud API, no model. Every frame is rendered from the same deterministic
geometry with a phase value, so the character cannot drift between frames and
the loop is seamless (phase wraps exactly at the end).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Optional

from PIL import Image

from .program import Scene
from .spec import CharacterSpec


class VideoError(RuntimeError):
    """Raised when ffmpeg is missing or encoding fails."""


def ffmpeg_binary() -> Optional[Path]:
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    for candidate in (
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
    ):
        if Path(candidate).is_file():
            return Path(candidate)
    return None


def _encode(frames: list[Path], out: Path, fps: int, *, gif: bool) -> Path:
    ffmpeg = ffmpeg_binary()
    if ffmpeg is None:
        raise VideoError(
            "ffmpeg not found; install it (winget install Gyan.FFmpeg) or use PNG frames"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(frames[0].parent / "frame_%05d.png")
    if gif:
        command = [
            str(ffmpeg), "-y", "-loglevel", "error",
            "-framerate", str(fps), "-i", pattern,
            "-vf", f"fps={fps},scale=480:-1:flags=lanczos,split[a][b];"
                   "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
            str(out),
        ]
    else:
        command = [
            str(ffmpeg), "-y", "-loglevel", "error",
            "-framerate", str(fps), "-i", pattern,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart",
            str(out),
        ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VideoError(f"ffmpeg failed: {exc}") from exc
    if result.returncode != 0 or not out.is_file():
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise VideoError("ffmpeg failed: " + (detail[-1] if detail else "unknown error"))
    return out


def animate(
    studio,
    spec: CharacterSpec,
    scene: Scene,
    *,
    seconds: float = 3.0,
    fps: int = 12,
    size: int = 512,
    out: Optional[Path] = None,
    gif: bool = False,
) -> Path:
    """Render ``seconds * fps`` frames and encode them locally."""
    if studio.engine_name != "code":
        raise VideoError(
            "animation needs the 'code' engine (deterministic frames); "
            "diffusion frames would flicker"
        )
    seconds = max(0.5, min(float(seconds), 20.0))
    fps = max(4, min(int(fps), 30))
    count = max(4, int(round(seconds * fps)))

    out = Path(out or (studio.out_dir / f"{spec.slug_name}-{scene.pose}.{'gif' if gif else 'mp4'}"))
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="silk_video_") as tmp:
        frames = []
        for index in range(count):
            phase = index / count
            frame_scene = replace(scene, phase=phase)
            image, _ = studio.engine.render(spec, frame_scene, size)
            path = Path(tmp) / f"frame_{index:05d}.png"
            image.convert("RGB").save(path)
            frames.append(path)
        return _encode(frames, out, fps, gif=gif)
