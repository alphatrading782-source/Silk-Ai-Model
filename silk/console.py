"""One command for everything you can use locally.

    python -m silk.console agent "fix the failing test" --repo . --net
    python -m silk.console draw "Mia waving, red hair and green eyes"
    python -m silk.console video "Mia waving" --seconds 3
    python -m silk.console site check templates/site-pro
    python -m silk.console site list
    python -m silk.console status

Everything is local: no cloud model, no API key.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HELP = """SILK — local coding agent, image studio and website verifier.

Usage:
  silk agent "task" --repo . --net     run the coding agent
  silk agent --demo                    scripted demo (no model needed)
  silk draw "Mia waving, red hair"     draw an image
  silk video "Mia waving" --seconds 3  render a short animation
  silk site check <folder>             verify a site in a real browser
  silk site check <folder> --expect-webgl
  silk site list                       list templates
  silk status                          show local state

Run `silk <command> -h` for all options.
"""


def _forward(module: str, function: str, argv: list[str]) -> int:
    mod = importlib.import_module(module)
    return int(getattr(mod, function)(argv))


def _cmd_agent(argv: list[str]) -> int:
    return _forward("silk.agent.cli", "main", argv)


def _cmd_draw(argv: list[str]) -> int:
    return _forward("silk.canvas.__main__", "main", ["draw", *argv])


def _cmd_video(argv: list[str]) -> int:
    return _forward("silk.canvas.__main__", "main", ["video", *argv])


def _cmd_site(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="silk site")
    sub = parser.add_subparsers(dest="action", required=True)

    check = sub.add_parser("check", help="verify a site in a real headless browser")
    check.add_argument("path", nargs="?", default=".")
    check.add_argument("--entry", default="index.html")
    check.add_argument("--expect-webgl", action="store_true")
    check.add_argument("--screenshot")
    check.add_argument("--timeout", type=float, default=60.0)

    sub.add_parser("list", help="list templates")

    args = parser.parse_args(argv)

    if args.action == "list":
        folder = ROOT / "templates"
        for name in sorted(p.name for p in folder.iterdir() if p.is_dir()):
            print(name)
        return 0

    from silk.studio import check_page

    result = check_page(
        Path(args.path),
        entry=args.entry,
        expect_webgl=args.expect_webgl,
        screenshot=Path(args.screenshot) if args.screenshot else None,
        timeout=args.timeout,
    )
    print(result.summary())
    return 0 if result.ok else 2


def _cmd_status(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="silk status")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    import json

    data = {
        "root": str(ROOT),
        "python": sys.version.split()[0],
        "templates": sorted(p.name for p in (ROOT / "templates").glob("*") if p.is_dir()),
        "checkpoints": {
            "root": (ROOT / "silk_data" / "silk_model.pt").is_file(),
            "stage5": (ROOT / "checkpoints" / "silk_stage5.pt").is_file(),
        },
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        import torch

        data["torch"] = torch.__version__
        data["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        data["torch"] = None
        data["cuda"] = False

    if args.json:
        print(json.dumps(data, indent=2))
        return 0

    print(f"SILK root      : {data['root']}")
    print(f"Python / torch : {data['python']} / {data['torch']} (cuda={data['cuda']})")
    print(f"Templates      : {', '.join(data['templates']) or 'none'}")
    print(f"Time           : {data['time']}")
    return 0


HANDLERS = {
    "agent": _cmd_agent,
    "draw": _cmd_draw,
    "video": _cmd_video,
    "site": _cmd_site,
    "status": _cmd_status,
}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0
    command, rest = argv[0], argv[1:]
    handler = HANDLERS.get(command)
    if handler is None:
        print(f"unknown command: {command}\n", file=sys.stderr)
        print(HELP, file=sys.stderr)
        return 1
    return handler(rest)


if __name__ == "__main__":
    raise SystemExit(main())
