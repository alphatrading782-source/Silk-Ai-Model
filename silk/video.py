"""Video generation module for SILK using Gemini Omni 1.2 Flash."""

from __future__ import annotations

import base64
from pathlib import Path


class VideoGenerator:
    """Generates videos via gemini-omni-1.2-flash using the google-genai Interactions API."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-omni-1.2-flash") -> None:
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "Video generation requires google-genai. Run: pip install -e '.[gemini]'"
            ) from exc

        self.model = model
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        duration_seconds: int = 10,
        aspect_ratio: str = "16:9",
        resolution: str = "720p",
    ) -> Path:
        """Generate a video from a text prompt and save it to output_path."""
        if not 3 <= duration_seconds <= 15:
            raise ValueError("duration_seconds must be between 3 and 15")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        interaction = self.client.interactions.create(
            model=self.model,
            input=prompt,
            generation_config={
                "video": {
                    "duration_seconds": duration_seconds,
                    "aspect_ratio": aspect_ratio,
                    "resolution": resolution,
                }
            },
        )

        video = getattr(interaction, "output_video", None)
        if video is None or not getattr(video, "data", None):
            raise RuntimeError("No video data returned by the model.")

        raw = video.data
        video_bytes = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
        output_path.write_bytes(video_bytes)
        return output_path
