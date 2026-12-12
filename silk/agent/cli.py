"""Command line entry point for the SILK coding agent.

    python -m silk.agent.cli --demo
    python -m silk.agent.cli "fix the failing test" --repo . --mode edit --yes
    python -m silk.agent.cli "explain utils.py" --repo . --mode suggest

The model backend is a local SILK checkpoint. Until the agent SFT lands, use
--demo to exercise the harness with a deterministic scripted policy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Optional

from .demo import run_demo
from .loop import AgentLoop
from .tools import Toolbox

DEFAULT_CKPT = Path("checkpoints/silk_300m_chat.pt")


def _confirm_factory(args: argparse.Namespace) -> Optional[Callable[[str], bool]]:
    if args.yes or args.mode == "auto":
        return None
    if args.mode == "suggest":
        return None

    def confirm(action: str) -> bool:
        print(f"\n[confirm] {action}")
        if not sys.stdin.isatty():
            print("[confirm] non-interactive shell: denied (pass --yes to allow)")
            return False
        return input("allow? [y/N] ").strip().lower() in {"y", "yes"}

    return confirm


def _model_backend(checkpoint: Path, tokenizer: Optional[str], device: str,
                   max_new: int) -> Callable[[str], str]:
    import torch

    from silk.chat_local import download, find_tokenizer, load

    ckpt = Path(checkpoint)
    if not ckpt.is_file():
        ckpt = download(ckpt)
    tok_path = find_tokenizer(ckpt, tokenizer)
    model, cfg, tok = load(ckpt, device, tok_path)
    print(
        "[warn] this checkpoint was not trained on the agent protocol; expect format "
        "errors until agent SFT. Use --demo to test the harness.",
        flush=True,
    )

    def backend(prompt: str) -> str:
        ids = tok.encode(prompt, add_bos=True)
        budget = max(64, cfg.block_size - max_new)
        if len(ids) > budget:
            ids = ids[:64] + ids[-(budget - 64):]
        idx = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
        with torch.inference_mode():
            out = model.generate_tokens(
                idx,
                max_new_tokens=max_new,
                temperature=0.2,
                top_k=20,
                top_p=0.9,
                repetition_penalty=1.05,
                eos_id=getattr(tok, "eos_id", None),
            )
        return tok.decode(out[0, len(ids):].tolist())

    return backend


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="silk-agent", description="Local SILK coding agent")
    p.add_argument("task", nargs="*", help="what to do")
    p.add_argument("--repo", default=".", help="repository root (default: .)")
    p.add_argument("--mode", choices=["suggest", "edit", "auto"], default="edit")
    p.add_argument("--yes", action="store_true", help="skip confirmation prompts")
    p.add_argument("--net", action="store_true",
                   help="allow web_search/fetch_url (web content is untrusted data)")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--max-seconds", type=float, default=900.0)
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--device", default="cuda" if _cuda() else "cpu")
    p.add_argument("--max-new-tokens", type=int, default=220)
    p.add_argument("--demo", action="store_true", help="run the scripted end-to-end demo")
    args = p.parse_args(argv)

    if args.demo:
        return run_demo()

    task = " ".join(args.task).strip()
    if not task:
        p.error("provide a task, or use --demo")

    root = Path(args.repo).resolve()
    toolbox = Toolbox(root, mode=args.mode, confirm=_confirm_factory(args), net=args.net)
    backend = _model_backend(Path(args.checkpoint), args.tokenizer, args.device,
                             args.max_new_tokens)
    loop = AgentLoop(backend, toolbox, max_steps=args.max_steps,
                     max_seconds=args.max_seconds)

    print(f"[agent] repo={root} mode={args.mode} tools={len(toolbox.specs())} "
          f"net={'on (untrusted)' if args.net else 'off'}")
    result = loop.run(task)
    print("\n" + "=" * 60)
    print(result.final)
    print("=" * 60)
    print(f"success={result.success} steps={result.steps} reason={result.stopped_reason}")
    if result.files_changed:
        print("changed: " + ", ".join(result.files_changed))
    print(f"log: {root / '.silk' / 'agent.log'}")
    return 0 if result.success else 1


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
