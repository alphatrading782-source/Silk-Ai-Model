"""Tests for the Studio web verifier (no real browser required)."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from PIL import Image

from silk.studio.server import serve
from silk.studio.webcheck import _analyse_dom, _image_ok, _report, check_page

PAGE = """<!doctype html><html lang="en"><head>
<title>Acme Studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Design studio">
</head><body>
<h1>We design things</h1><h2>Work</h2>
<img src="a.png" alt="A">
<img src="b.png">
<a href="/about">About</a><a href="/work">Work</a>
<canvas></canvas><pre id="silk-report">{"ok": true, "webgl": true, "frames": 12}</pre>
</body></html>"""


class ServerTests(unittest.TestCase):
    def test_serves_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "index.html").write_text("<h1>hi</h1>", encoding="utf-8")
            with serve(Path(tmp)) as (base, port):
                self.assertGreater(port, 0)
                body = urllib.request.urlopen(base + "/index.html", timeout=5).read()
        self.assertIn(b"hi", body)

    def test_missing_directory(self) -> None:
        with self.assertRaises(FileNotFoundError):
            with serve(Path("does-not-exist-silk")):
                pass


class DomTests(unittest.TestCase):
    def test_extracts_page_facts(self) -> None:
        info = _analyse_dom(PAGE)
        self.assertEqual(info["title"], "Acme Studio")
        self.assertEqual(info["lang"], "en")
        self.assertEqual(info["h1"], 1)
        self.assertEqual(info["h2"], 1)
        self.assertEqual(info["images"], 2)
        self.assertEqual(info["images_without_alt"], 1)
        self.assertEqual(info["links"], 2)
        self.assertEqual(info["canvases"], 1)

    def test_missing_everything(self) -> None:
        info = _analyse_dom("<html><body>x</body></html>")
        self.assertIsNone(info["title"])
        self.assertEqual(info["images"], 0)


class ReportTests(unittest.TestCase):
    def test_parses_report(self) -> None:
        report = _report(PAGE)
        self.assertEqual(report["frames"], 12)
        self.assertTrue(report["webgl"])

    def test_missing_report(self) -> None:
        self.assertEqual(_report("<html></html>"), {})

    def test_broken_json(self) -> None:
        self.assertEqual(_report('<pre id="silk-report">{oops}</pre>'), {})


class ScreenshotTests(unittest.TestCase):
    def test_blank_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blank.png"
            Image.new("RGB", (320, 180), "#000000").save(path)
            ok, reason = _image_ok(path)
        self.assertFalse(ok)
        self.assertIn("blank", reason)

    def test_rendered_image_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shot.png"
            image = Image.new("RGB", (320, 180), "#102040")
            for x in range(20, 300, 7):
                for y in range(10, 170, 11):
                    image.putpixel((x, y), (x % 256, y % 256, (x + y) % 256))
            image.save(path)
            ok, reason = _image_ok(path)
        self.assertTrue(ok, reason)


class CheckPageTests(unittest.TestCase):
    def test_missing_entry_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = check_page(Path(tmp))
        self.assertFalse(result.ok)
        self.assertIn("missing entry", result.summary())

    def test_static_report_passes_with_fake_browser(self) -> None:
        # A fake browser lets the whole pipeline run in CI without Edge/Chrome.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text(PAGE, encoding="utf-8")
            script = root / "fake_browser.py"
            script.write_text(
                "import sys\n"
                "from PIL import Image\n"
                "args = sys.argv[1:]\n"
                "shot = [a.split('=', 1)[1] for a in args if a.startswith('--screenshot=')][0]\n"
                "img = Image.new('RGB', (320, 180), '#203040')\n"
                "for x in range(0, 320, 5):\n"
                "    for y in range(0, 180, 5):\n"
                "        img.putpixel((x, y), (x % 256, y % 256, (x * y) % 256))\n"
                "img.save(shot)\n"
                "print('''" + PAGE.replace("'''", "") + "''')\n",
                encoding="utf-8",
            )
            runner = root / "fake_browser.bat"
            runner.write_text(
                f'@echo off\r\n"{__import__("sys").executable}" "{script}" %*\r\n',
                encoding="utf-8",
            )
            result = check_page(root, browser=runner, expect_webgl=True)
        self.assertTrue(result.ok, result.summary())
        self.assertTrue(result.report["webgl"])
        self.assertEqual(result.dom["title"], "Acme Studio")


if __name__ == "__main__":
    unittest.main()
