"""Headless verification for web projects (3D and ordinary websites).

A check is evidence, not an opinion:

1. serve the folder on 127.0.0.1,
2. load it in the real local browser (Edge/Chrome) in headless mode,
3. read the page's own JSON report (WebGL, frames, draw calls, errors),
4. analyse the DOM (title, viewport, headings, images, links),
5. take a screenshot and reject it if it is blank,
6. return one pass/fail with the reasons.

`templates/web3d-basic/runtime.js` implements the report contract; any page can
add the same ten lines.
"""

from __future__ import annotations

import html
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

from ..canvas.art import browser_binary
from .server import serve

REPORT_RE = re.compile(
    r'<pre[^>]*id="silk-report"[^>]*>(.*?)</pre>', re.DOTALL | re.IGNORECASE
)


@dataclass
class WebCheck:
    ok: bool
    url: str
    report: Dict = field(default_factory=dict)
    dom: Dict = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    screenshot: Optional[Path] = None
    seconds: float = 0.0

    def summary(self) -> str:
        state = "PASS" if self.ok else "FAIL"
        bits = [f"[webcheck] {state} {self.url} ({self.seconds:.1f}s)"]
        if self.dom.get("title"):
            bits.append(f"  title: {self.dom['title'][:90]}")
        if self.report:
            bits.append(
                "  report: webgl={webgl} frames={frames} canvases={canvases} "
                "draws={draws}".format(
                    webgl=self.report.get("webgl"),
                    frames=self.report.get("frames"),
                    canvases=self.report.get("canvases"),
                    draws=(self.report.get("info") or {}).get("drawCalls"),
                )
            )
        for note in self.notes:
            bits.append(f"  note: {note}")
        for error in self.errors[:8]:
            bits.append(f"  error: {error[:200]}")
        if self.screenshot:
            bits.append(f"  screenshot: {self.screenshot}")
        return "\n".join(bits)


def _analyse_dom(dom: str) -> Dict:
    def first(pattern: str) -> Optional[str]:
        match = re.search(pattern, dom, re.IGNORECASE | re.DOTALL)
        return html.unescape(match.group(1)).strip() if match else None

    images = re.findall(r"<img\b[^>]*>", dom, re.I)
    without_alt = [tag for tag in images if not re.search(r"\balt\s*=", tag, re.I)]
    links = re.findall(r"<a\b[^>]*href=", dom, re.I)
    return {
        "title": first(r"<title[^>]*>(.*?)</title>"),
        "lang": first(r"<html[^>]*\blang=\"([^\"]+)\""),
        "viewport": first(r'<meta[^>]*name="viewport"[^>]*content="([^"]+)"'),
        "description": first(r'<meta[^>]*name="description"[^>]*content="([^"]+)"'),
        "og_image": first(r'<meta[^>]*property="og:image"[^>]*content="([^"]+)"'),
        "h1": len(re.findall(r"<h1\b", dom, re.I)),
        "h2": len(re.findall(r"<h2\b", dom, re.I)),
        "images": len(images),
        "images_without_alt": len(without_alt),
        "links": len(links),
        "canvases": len(re.findall(r"<canvas\b", dom, re.I)),
        "scripts": len(re.findall(r"<script\b", dom, re.I)),
    }


def _report(dom: str) -> Dict:
    match = REPORT_RE.search(dom)
    if not match:
        return {}
    raw = html.unescape(match.group(1)).strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _image_ok(path: Path) -> Tuple[bool, str]:
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            stats = rgb.resize((128, 128)).getcolors(maxcolors=128 * 128)
            unique = len(stats) if stats else 0
            spread = max(rgb.resize((64, 64)).getextrema(), key=lambda pair: pair[1] - pair[0])
            if unique < 12 or (spread[1] - spread[0]) < 10:
                return False, f"screenshot looks blank ({unique} colours)"
    except OSError as exc:
        return False, f"screenshot unreadable: {exc}"
    return True, ""


def check_page(
    path: Path,
    *,
    entry: Optional[str] = None,
    size: Tuple[int, int] = (1280, 720),
    timeout: float = 60.0,
    screenshot: Optional[Path] = None,
    expect_webgl: bool = False,
    browser: Optional[Path] = None,
    keep_open: bool = False,
) -> WebCheck:
    started = time.time()
    path = Path(path)
    if path.is_file():
        root = path.parent
        entry = entry or path.name
    else:
        root = path
    entry = entry or "index.html"
    if not (root / entry).is_file():
        return WebCheck(
            ok=False, url="", errors=[f"missing entry file: {root / entry}"],
            seconds=time.time() - started,
        )

    executable = browser or browser_binary()
    if executable is None:
        return WebCheck(
            ok=False, url="", errors=["no local browser found (Edge/Chrome)"],
            seconds=time.time() - started,
        )

    notes: List[str] = []
    with tempfile.TemporaryDirectory(prefix="silk_webcheck_") as tmp:
        tmp_path = Path(tmp)
        shot = Path(screenshot) if screenshot else tmp_path / "screen.png"
        shot.parent.mkdir(parents=True, exist_ok=True)
        with serve(root) as (base, _port):
            url = f"{base}/{entry}"
            command = [
                str(executable),
                "--headless=new",
                "--disable-gpu-sandbox",
                "--enable-unsafe-swiftshader",
                "--use-angle=swiftshader",
                "--hide-scrollbars",
                "--no-first-run",
                "--no-default-browser-check",
                "--mute-audio",
                f"--user-data-dir={tmp_path / 'profile'}",
                f"--window-size={int(size[0])},{int(size[1])}",
                "--virtual-time-budget=6000",
                f"--screenshot={shot}",
                "--dump-dom",
                url,
            ]
            try:
                completed = subprocess.run(
                    command, capture_output=True, timeout=timeout,
                    env={**os.environ, "CHROME_HEADLESS": "1"},
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return WebCheck(
                    ok=False, url=url, errors=[f"browser failed: {exc}"],
                    seconds=time.time() - started,
                )

            dom = completed.stdout.decode("utf-8", "replace")
            stderr = completed.stderr.decode("utf-8", "replace")
            if not dom.strip():
                notes.append(f"empty DOM (browser stderr: {stderr.strip()[:160]})")

            report = _report(dom)
            dom_info = _analyse_dom(dom)
            errors = list(report.get("errors") or [])
            if report.get("ok") is False:
                errors.append("page reported ok=false")

            ok = True
            if not report and not keep_open:
                notes.append("page has no silk-report element (runtime.js not included)")
            if expect_webgl and not report.get("webgl"):
                ok = False
                notes.append("expected WebGL but the page reported none")
            if report and report.get("frames", 0) in (0, None):
                ok = False
                notes.append("no animation frames rendered")

            if shot.is_file():
                image_ok, reason = _image_ok(shot)
                if not image_ok:
                    ok = False
                    notes.append(reason)
                if screenshot is None:
                    # keep the evidence next to the project
                    kept = root / ".silk" / "webcheck.png"
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    kept.write_bytes(shot.read_bytes())
                    shot_final: Optional[Path] = kept
                else:
                    shot_final = shot
            else:
                shot_final = None
                ok = False
                notes.append("no screenshot produced")

            if errors:
                ok = False
            if not dom_info.get("title"):
                notes.append("missing <title>")

            return WebCheck(
                ok=ok, url=url, report=report, dom=dom_info,
                errors=errors, notes=notes, screenshot=shot_final,
                seconds=time.time() - started,
            )
