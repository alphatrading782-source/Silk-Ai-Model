"""Tests for SILK Canvas (offline; rendering is injected)."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw

from silk.canvas.art import RenderError, render_pixels
from silk.canvas.program import Scene, describe, render_svg
from silk.canvas.spec import CharacterSpec
from silk.canvas.studio import CanvasStudio, verify_art

SKIN = "#d9a178"


def fake_renderer(svg: str, size: int) -> Image.Image:
    """A stand-in for the browser: paint every colour named in the SVG."""
    colours: list[str] = []
    for match in re.finditer(r'fill="(#[0-9a-fA-F]{6})"', svg):
        colour = match.group(1)
        if colour not in colours:
            colours.append(colour)
    n = max(1, len(colours))
    image = Image.new("RGB", (size, size), colours[0] if colours else "#20242c")
    draw = ImageDraw.Draw(image)
    for index, colour in enumerate(colours):
        y0 = int(size * index / n)
        y1 = int(size * (index + 1) / n) + 1
        draw.rectangle((0, y0, size, y1), fill=colour)
    for index in range(96):
        x = (index * 37) % size
        y = (index * 61) % size
        base = ImageColor.getrgb(colours[index % n])
        shade = tuple(min(255, channel + (index % 7) * 9) for channel in base)
        draw.rectangle((x, y, x + 3, y + 3), fill=shade)
    return image


_SPECS = []


class SpecTests(unittest.TestCase):
    def test_deterministic(self) -> None:
        a = CharacterSpec.from_seed("Mia", seed=7, description="red hair and green eyes")
        b = CharacterSpec.from_seed("Mia", seed=7, description="red hair and green eyes")
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(a.fingerprint, b.fingerprint)

    def test_seed_changes_face(self) -> None:
        a = CharacterSpec.from_seed("Mia", seed=1)
        b = CharacterSpec.from_seed("Mia", seed=2)
        self.assertNotEqual(a.to_dict(), b.to_dict())

    def test_description_rules(self) -> None:
        spec = CharacterSpec.from_seed("Mia", description="blonde hair with blue eyes and glasses")
        self.assertEqual(spec.face.hair, "#d8b26a")
        self.assertEqual(spec.face.eye, "#3a5f8a")
        self.assertEqual(spec.accessory, "glasses")

    def test_outfit_colour(self) -> None:
        spec = CharacterSpec.from_seed("Mia", description="a red jacket")
        self.assertEqual(spec.outfit.main, "#7f2f3f")

    def test_roundtrip(self) -> None:
        spec = CharacterSpec.from_seed("Mia", seed=3, description="silver hair")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.json"
            spec.save(path)
            loaded = CharacterSpec.load(path)
        self.assertEqual(spec.to_dict(), loaded.to_dict())


class ProgramTests(unittest.TestCase):
    def setUp(self) -> None:
        _SPECS.clear()
        _SPECS.append(CharacterSpec.from_seed("Mia", seed=4))

    def test_svg_is_deterministic(self) -> None:
        spec = _SPECS[-1]
        scene = Scene.parse("waving and smiling", background="studio")
        self.assertEqual(render_svg(spec, scene), render_svg(spec, scene))

    def test_scene_parsing(self) -> None:
        self.assertEqual(Scene.parse("a surprised person waving").pose, "wave")
        self.assertEqual(Scene.parse("a surprised person waving").expression, "surprised")
        self.assertEqual(Scene.parse("x", background="stars").background, "stars")
        with self.assertRaises(RenderError):
            Scene.parse("x", pose="flying")

    def test_svg_contains_parts(self) -> None:
        spec = _SPECS[-1]
        svg = render_svg(spec, Scene.parse("smiling woman"))
        for needle in ("<svg", "</svg>", spec.face.skin, spec.face.eye, spec.face.hair):
            self.assertIn(needle, svg)
        self.assertEqual(svg.count("<svg"), 1)

    def test_phase_moves_the_head_not_the_body(self) -> None:
        spec = _SPECS[-1]
        a = render_svg(spec, Scene.parse("smile", phase=0.0))
        b = render_svg(spec, Scene.parse("smile", phase=0.25))
        self.assertNotEqual(a, b)

    def test_blink_closes_eyes(self) -> None:
        spec = _SPECS[-1]
        open_eye = render_svg(spec, Scene.parse("smile", phase=0.0))
        blink = render_svg(spec, Scene.parse("smile", phase=0.66))
        self.assertNotEqual(open_eye, blink)

    def test_all_options_render(self) -> None:
        spec = _SPECS[-1]
        for pose in ("idle", "wave", "thumbs_up", "point", "arms_crossed"):
            for expression in ("smile", "neutral", "surprised", "wink", "frown"):
                svg = render_svg(spec, Scene(pose=pose, expression=expression))
                self.assertTrue(svg.startswith("<svg"))
                self.assertTrue(svg.endswith("</svg>"))

    def test_describe_is_stable(self) -> None:
        spec = _SPECS[-1]
        self.assertEqual(describe(spec, Scene()), describe(spec, Scene()))


class PixelArtTests(unittest.TestCase):
    def test_render_and_scale(self) -> None:
        image = render_pixels(
            {"palette": {"#": "#ff0000"}, "rows": ["##", "##"]}, scale=10
        )
        self.assertEqual(image.size, (20, 20))
        self.assertEqual(image.getpixel((15, 15)), (255, 0, 0, 255))

    def test_transparent_cells(self) -> None:
        image = render_pixels({"palette": {"#": "#00ff00"}, "rows": ["#."]}, scale=2)
        self.assertEqual(image.getpixel((3, 0))[3], 0)

    def test_errors(self) -> None:
        with self.assertRaises(RenderError):
            render_pixels({"palette": {}, "rows": ["#"]})
        with self.assertRaises(RenderError):
            render_pixels({"palette": {"#": "#fff"}, "rows": ["##", "#"]})
        with self.assertRaises(RenderError):
            render_pixels({"palette": {"#": "not-a-colour"}, "rows": ["#"]})


class StudioTests(unittest.TestCase):
    def setUp(self) -> None:
        _SPECS.clear()
        _SPECS.append(CharacterSpec.from_seed("Mia", seed=5, description="dark hair"))
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.studio = CanvasStudio(self.root, engine="code", renderer=fake_renderer)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_draw_saves_png_svg_and_manifest(self) -> None:
        result = self.studio.draw("Mia smiling", character="Mia")
        self.assertTrue(result.ok, result.verdict.summary)
        self.assertTrue(result.path.is_file())
        self.assertTrue(result.source.is_file())
        self.assertEqual(result.source.suffix, ".svg")
        manifest = json.loads(result.path.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["character"], "Mia")
        self.assertEqual(manifest["scene"]["pose"], "idle")
        self.assertEqual(manifest["verify"]["ok"], True)

    def test_repeat_draw_is_byte_identical(self) -> None:
        first = self.studio.draw("Mia smiling", character="Mia")
        second = self.studio.draw("Mia smiling", character="Mia")
        # different filenames, identical pixels
        self.assertEqual(
            first.path.read_bytes(), second.path.read_bytes()
        )

    def test_blank_image_is_rejected(self) -> None:
        studio = CanvasStudio(
            self.root, engine="code",
            renderer=lambda svg, size: Image.new("RGB", (size, size), "#000000"),
        )
        result = studio.draw("Mia", character="Mia")
        self.assertFalse(result.ok)
        self.assertIn("blank", result.verdict.summary)

    def test_verify_catches_missing_face(self) -> None:
        spec = _SPECS[-1]
        image = Image.new("RGB", (256, 256), spec.outfit.main)
        verdict = verify_art(image, spec)
        self.assertFalse(verdict.ok)
        self.assertIn("skin-toned", verdict.summary)

    def test_character_is_persisted(self) -> None:
        first = self.studio.character("Mia")
        second = self.studio.character("Mia")
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertTrue((self.root / "characters" / "mia" / "spec.json").is_file())

    def test_render_error_is_reported(self) -> None:
        def broken(svg: str, size: int):
            raise RenderError("browser missing")

        studio = CanvasStudio(self.root, engine="code", renderer=broken)
        result = studio.draw("Mia", character="Mia")
        self.assertFalse(result.ok)
        self.assertIsNone(result.path)
        self.assertIn("browser missing", result.verdict.summary)


if __name__ == "__main__":
    unittest.main()
