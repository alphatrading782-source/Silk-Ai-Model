"""``python -m silk.canvas`` — draw images and short videos locally."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .program import Scene, describe, render_svg
from .spec import CharacterSpec
from .studio import CanvasStudio


def _studio(args) -> CanvasStudio:
    return CanvasStudio(
        Path(args.root),
        engine=args.engine,
        character_root=Path(args.characters),
        out_dir=Path(args.out_dir),
    )


def cmd_draw(args) -> int:
    studio = _studio(args)
    scene = Scene.parse(args.prompt, background=args.background,
                        framing=args.framing, pose=args.pose,
                        expression=args.expression)
    result = studio.draw(
        args.prompt,
        character=args.character,
        seed=args.seed,
        size=args.size,
        attempts=args.attempts,
        scene=scene,
        out=Path(args.out) if args.out else None,
        name=args.name,
    )
    print(result.report())
    return 0 if result.ok else 2


def cmd_video(args) -> int:
    from .video import VideoError, animate

    studio = _studio(args)
    studio.engine_name = "code"
    from .studio import CodeEngine

    studio.engine = CodeEngine()
    spec = studio.character(args.character or "silk", description=args.prompt)
    scene = Scene.parse(args.prompt, background=args.background,
                        framing=args.framing)
    try:
        path = animate(
            studio, spec, scene,
            seconds=args.seconds, fps=args.fps, size=args.size,
            out=Path(args.out) if args.out else None, gif=args.gif,
        )
    except VideoError as exc:
        print(f"[canvas] video failed: {exc}", file=sys.stderr)
        return 2
    print(f"[canvas] video: {path}")
    print(f"[canvas] {describe(spec, scene)}")
    return 0


def cmd_characters(args) -> int:
    root = Path(args.characters)
    if not root.is_dir():
        print("(no characters yet)")
        return 0
    found = 0
    for folder in sorted(root.iterdir()):
        spec_path = folder / "spec.json"
        if not spec_path.is_file():
            continue
        try:
            spec = CharacterSpec.load(spec_path)
        except (OSError, ValueError, KeyError):
            continue
        print(f"{spec.name:20s} {spec.face.hair_style:9s} hair={spec.face.hair} "
              f"eyes={spec.face.eye} outfit={spec.outfit.main} fp={spec.fingerprint}")
        found += 1
    if not found:
        print("(no characters yet)")
    return 0


def cmd_spec(args) -> int:
    studio = _studio(args)
    spec = studio.character(args.character or "silk", description=args.prompt)
    svg = render_svg(spec, Scene.parse(args.prompt))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(svg, encoding="utf-8")
        print(f"[canvas] svg: {args.out}")
    else:
        print(svg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="silk.canvas", description=__doc__)
    parser.add_argument("--root", default=".", help="project root")
    parser.add_argument("--characters", default="characters", help="character folder")
    parser.add_argument("--out-dir", default="art", help="default output folder")
    parser.add_argument("--engine", choices=["code", "diffusion"], default="code")
    sub = parser.add_subparsers(dest="command", required=True)

    draw = sub.add_parser("draw", help="draw one image")
    draw.add_argument("prompt")
    draw.add_argument("--character")
    draw.add_argument("--name")
    draw.add_argument("--size", type=int, default=512)
    draw.add_argument("--seed", type=int, default=0)
    draw.add_argument("--attempts", type=int, default=3)
    draw.add_argument("--out")
    draw.add_argument("--pose")
    draw.add_argument("--expression")
    draw.add_argument("--background")
    draw.add_argument("--framing")
    draw.set_defaults(func=cmd_draw)

    video = sub.add_parser("video", help="animate a character")
    video.add_argument("prompt")
    video.add_argument("--character")
    video.add_argument("--seconds", type=float, default=3.0)
    video.add_argument("--fps", type=int, default=12)
    video.add_argument("--size", type=int, default=512)
    video.add_argument("--out")
    video.add_argument("--gif", action="store_true")
    video.add_argument("--pose")
    video.add_argument("--expression")
    video.add_argument("--background")
    video.add_argument("--framing")
    video.set_defaults(func=cmd_video)

    chars = sub.add_parser("characters", help="list characters")
    chars.set_defaults(func=cmd_characters)

    spec = sub.add_parser("spec", help="print or save the SVG source")
    spec.add_argument("prompt", nargs="?", default="")
    spec.add_argument("--character")
    spec.add_argument("--out")
    spec.set_defaults(func=cmd_spec)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
