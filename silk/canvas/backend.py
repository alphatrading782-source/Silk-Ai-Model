"""Image backends. The default is SD-Turbo because it runs on CPU.

Every heavy import is lazy so the module (and its tests) work without the
diffusion stack installed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional, Protocol

from PIL import Image, ImageDraw


class BackendUnavailable(RuntimeError):
    """Raised when the diffusion stack or the model weights are missing."""


class ImageBackend(Protocol):
    name: str
    native_size: int

    def generate(
        self,
        prompt: str,
        *,
        negative: str = "",
        seed: int = 0,
        size: int = 512,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
    ) -> Image.Image: ...


@dataclass
class MockBackend:
    """Deterministic, dependency-free backend used by tests."""

    name: str = "mock"
    native_size: int = 512
    calls: int = 0

    def generate(
        self,
        prompt: str,
        *,
        negative: str = "",
        seed: int = 0,
        size: int = 512,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
    ) -> Image.Image:
        self.calls += 1
        digest = hashlib.sha256(f"{prompt}|{seed}".encode("utf-8")).digest()
        color = tuple(digest[:3])
        image = Image.new("RGB", (size, size), color)
        draw = ImageDraw.Draw(image)
        draw.text((8, 8), f"seed {seed}", fill=(255, 255, 255))
        return image


class DiffusersBackend:
    """SD-Turbo / SD 1.5 through diffusers, CPU or CUDA."""

    def __init__(
        self,
        model_id: str = "stabilityai/sd-turbo",
        *,
        device: Optional[str] = None,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
        native_size: int = 512,
    ) -> None:
        self.model_id = model_id
        self.name = model_id.split("/")[-1]
        self.native_size = native_size
        self._device = device
        self._steps = steps
        self._guidance = guidance
        self._pipe = None

    @property
    def device(self) -> str:
        if self._device:
            return self._device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def load(self) -> None:
        if self._pipe is not None:
            return
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
        except Exception as exc:  # pragma: no cover - environment dependent
            raise BackendUnavailable(
                "diffusion stack missing; run: pip install diffusers transformers "
                "accelerate safetensors"
            ) from exc

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            )
        except Exception as exc:  # pragma: no cover
            raise BackendUnavailable(f"cannot load {self.model_id}: {exc}") from exc
        pipe = pipe.to(self.device)
        try:
            pipe.enable_attention_slicing()
            pipe.enable_vae_slicing()
        except Exception:
            pass
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe

    def generate(
        self,
        prompt: str,
        *,
        negative: str = "",
        seed: int = 0,
        size: int = 512,
        steps: Optional[int] = None,
        guidance: Optional[float] = None,
    ) -> Image.Image:
        self.load()
        import torch

        assert self._pipe is not None
        size = max(256, min(int(size), 768))
        size = (size // 8) * 8
        default_steps = self._steps if self._steps is not None else 4
        default_guidance = self._guidance if self._guidance is not None else 0.0
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        with torch.inference_mode():
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative or None,
                num_inference_steps=int(steps or default_steps),
                guidance_scale=float(guidance if guidance is not None else default_guidance),
                width=size,
                height=size,
                generator=generator,
            )
        return result.images[0]


PRESETS = {
    # Fast on CPU: 4 steps, no classifier-free guidance.
    "turbo": dict(model_id="stabilityai/sd-turbo", steps=4, guidance=0.0),
    # Better faces, ~6x slower on CPU.
    "sd15": dict(model_id="runwayml/stable-diffusion-v1-5", steps=25, guidance=7.5),
    # GPU only; 1024px.
    "sdxl": dict(model_id="stabilityai/stable-diffusion-xl-base-1.0", steps=30,
                 guidance=7.0, native_size=1024),
}


def make_backend(preset: str = "turbo", **overrides) -> DiffusersBackend:
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose {', '.join(PRESETS)}")
    config = dict(PRESETS[preset])
    config.update(overrides)
    return DiffusersBackend(**config)
