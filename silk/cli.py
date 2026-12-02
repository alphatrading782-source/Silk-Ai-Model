"""Command-line interface for SILK."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import urllib.request
from pathlib import Path

from silk.agent import SilkAgent
from silk.config import SilkConfig
from silk.mcp_client import MCPManager
from silk.memory import MemoryStore
from silk.providers import (
    GeminiProvider,
    ModelProvider,
    OllamaProvider,
    RouterProvider,
    SilkLocalProvider,
)
from silk.train import train_silk_model
from silk.train_advanced import train_silk_model_advanced, MODEL_PRESETS
from silk.video import VideoGenerator


def _build_provider(cfg: SilkConfig) -> ModelProvider:
    if cfg.provider == "silk-local":
        return SilkLocalProvider(str(cfg.data_dir / "silk_model.pt"))
    if cfg.provider == "gemini":
        fast = GeminiProvider(model=cfg.gemini_model, api_key=cfg.gemini_api_key)
        reasoning = GeminiProvider(model="gemini-4-carbon", api_key=cfg.gemini_api_key)
        return RouterProvider(fast=fast, reasoning=reasoning)
    if cfg.provider == "ollama":
        return OllamaProvider(model=cfg.ollama_model, base_url=cfg.ollama_url)
    raise ValueError(
        f"Unsupported SILK_PROVIDER: {cfg.provider!r} (expected 'silk-local', 'ollama', or 'gemini')"
    )


def _cmd_doctor(cfg: SilkConfig) -> int:
    print(f"SILK Provider : {cfg.provider}")
    print(f"Data Dir      : {cfg.data_dir}")
    print(f"MCP Config    : {cfg.mcp_config_path} ({'found' if cfg.mcp_config_path.is_file() else 'not found'})")

    # Check Ollama reachability
    ollama_ok = False
    try:
        with urllib.request.urlopen(f"{cfg.ollama_url}/api/tags", timeout=2) as resp:
            ollama_ok = resp.status == 200
    except Exception:
        ollama_ok = False
    print(f"Ollama ({cfg.ollama_url}): {'reachable' if ollama_ok else 'not running'}")

    # Check optional Gemini SDK & key
    has_genai = importlib.util.find_spec("google.genai") is not None
    print(f"google-genai  : {'installed' if has_genai else 'not installed'}")
    print(f"GEMINI_API_KEY: {'set' if cfg.gemini_api_key else 'not set'}")
    return 0


def _cmd_chat(cfg: SilkConfig) -> int:
    memory = MemoryStore(cfg.db_path)
    mcp = MCPManager(cfg.mcp_config_path)
    for warning in mcp.start_all():
        print(f"[warn] {warning}", file=sys.stderr)

    try:
        provider = _build_provider(cfg)
        agent = SilkAgent(provider=provider, memory=memory, mcp=mcp)
        print(f"SILK ready ({cfg.provider}). Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break
            reply = agent.chat_turn(user_text)
            print(f"\nsilk> {reply}")
    finally:
        mcp.close_all()
    return 0


def _cmd_task(cfg: SilkConfig, args: argparse.Namespace) -> int:
    memory = MemoryStore(cfg.db_path)
    if args.task_action == "add":
        task = memory.create_task(title=args.title, goal=args.goal)
        print(f"Created task #{task.id}: {task.title} [{task.status}]")
        return 0

    if args.task_action == "list":
        tasks = memory.list_tasks(status=args.status)
        if not tasks:
            print("No tasks found.")
            return 0
        for t in tasks:
            print(f"#{t.id} [{t.status}] (steps={t.step_count}) {t.title}")
        return 0

    if args.task_action == "run":
        mcp = MCPManager(cfg.mcp_config_path)
        for warning in mcp.start_all():
            print(f"[warn] {warning}", file=sys.stderr)
        try:
            agent = SilkAgent(provider=_build_provider(cfg), memory=memory, mcp=mcp)
            task = agent.run_task(args.task_id)
            print(f"Task #{task.id} -> {task.status}")
            if task.result:
                print(task.result)
            return 0 if task.status == "completed" else 1
        finally:
            mcp.close_all()

    return 1


def _cmd_video(cfg: SilkConfig, args: argparse.Namespace) -> int:
    gen = VideoGenerator(api_key=cfg.gemini_api_key)
    out = gen.generate(
        prompt=args.prompt,
        output_path=Path(args.output),
        duration_seconds=args.duration,
        aspect_ratio=args.aspect_ratio,
        resolution=args.resolution,
    )
    print(f"Saved video to {out}")
    return 0


def _cmd_train(cfg: SilkConfig, args: argparse.Namespace) -> int:
    ckpt = train_silk_model(
        data_path=Path(args.data),
        out_dir=cfg.data_dir,
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        resume=args.resume,
    )
    print(f"Saved SilkLM checkpoint to {ckpt}")
    return 0


def _cmd_train_advanced(cfg: SilkConfig, args: argparse.Namespace) -> int:
    ckpt = train_silk_model_advanced(
        data_path=Path(args.data),
        out_dir=cfg.data_dir,
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        block_size=args.block_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        stride=args.stride,
        ema_decay=args.ema_decay,
        use_amp=not args.no_amp,
        lr_schedule=args.lr_schedule,
        stable_steps=args.stable_steps,
        resume=args.resume,
        compile_model=args.compile,
    )
    print(f"Saved advanced SilkLM checkpoint to {ckpt}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="silk", description="SILK Agent Framework CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check local/cloud backends and configuration.")
    sub.add_parser("chat", help="Start an interactive SILK chat session.")

    task_parser = sub.add_parser("task", help="Manage and run persistent long-term tasks.")
    task_sub = task_parser.add_subparsers(dest="task_action", required=True)

    add_p = task_sub.add_parser("add", help="Create a new persistent task.")
    add_p.add_argument("title", help="Short task title.")
    add_p.add_argument("--goal", required=True, help="Detailed goal for the task.")

    list_p = task_sub.add_parser("list", help="List tasks.")
    list_p.add_argument("--status", choices=["pending", "in_progress", "completed", "failed"])

    run_p = task_sub.add_parser("run", help="Run or resume a task by ID.")
    run_p.add_argument("task_id", type=int, help="Task ID.")

    vid_p = sub.add_parser("video", help="Generate a video using Gemini Omni 1.2 Flash.")
    vid_p.add_argument("prompt", help="Video prompt.")
    vid_p.add_argument("--duration", type=int, default=10, help="Duration in seconds (3-15).")
    vid_p.add_argument("--aspect-ratio", default="16:9", choices=["16:9", "9:16"])
    vid_p.add_argument("--resolution", default="720p", choices=["360p", "720p", "1080p", "4k"])
    vid_p.add_argument("--output", default="media/silk_video.mp4", help="Output MP4 path.")

    train_p = sub.add_parser("train", help="Train your own SilkLM PyTorch Transformer from scratch (basic).")
    train_p.add_argument("data", help="Path to a UTF-8 file or directory of .txt/.md/.py files.")
    train_p.add_argument("--preset", default="nano", choices=["nano", "small", "medium", "large"])
    train_p.add_argument("--steps", type=int, default=300)
    train_p.add_argument("--batch-size", type=int, default=4)
    train_p.add_argument("--block-size", type=int, default=None)
    train_p.add_argument("--n-layer", type=int, default=None)
    train_p.add_argument("--n-head", type=int, default=None)
    train_p.add_argument("--n-embd", type=int, default=None)
    train_p.add_argument("--resume", action="store_true", help="Resume training from existing checkpoint.")

    # Advanced training with modern best practices
    train_adv_p = sub.add_parser("train-adv", help="Advanced SilkLM training (EMA, AMP, cosine/wsd LR, etc.)")
    train_adv_p.add_argument("data", help="Path to a UTF-8 file or directory of .txt/.md/.py files.")
    train_adv_p.add_argument("--preset", default="small", choices=list(MODEL_PRESETS.keys()))
    train_adv_p.add_argument("--steps", type=int, default=5000)
    train_adv_p.add_argument("--batch-size", type=int, default=8)
    train_adv_p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    train_adv_p.add_argument("--block-size", type=int, default=None)
    train_adv_p.add_argument("--lr", type=float, default=3e-4)
    train_adv_p.add_argument("--min-lr", type=float, default=3e-5)
    train_adv_p.add_argument("--warmup", type=int, default=200)
    train_adv_p.add_argument("--weight-decay", type=float, default=0.1)
    train_adv_p.add_argument("--grad-clip", type=float, default=1.0)
    train_adv_p.add_argument("--eval-every", type=int, default=500)
    train_adv_p.add_argument("--log-every", type=int, default=50)
    train_adv_p.add_argument("--save-every", type=int, default=1000)
    train_adv_p.add_argument("--seed", type=int, default=42)
    train_adv_p.add_argument("--device", default=None, help="cpu or cuda (auto-detect if not set)")
    train_adv_p.add_argument("--num-workers", type=int, default=0)
    train_adv_p.add_argument("--stride", type=int, default=None, help="Stride for token windows (default=block_size)")
    train_adv_p.add_argument("--ema-decay", type=float, default=0.9999)
    train_adv_p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    train_adv_p.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    train_adv_p.add_argument("--stable-steps", type=int, default=0, help="Stable LR steps for WSD schedule")
    train_adv_p.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    train_adv_p.add_argument("--compile", action="store_true", help="Use torch.compile (CUDA only)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = SilkConfig.from_env()

    if args.command == "doctor":
        return _cmd_doctor(cfg)
    if args.command == "chat":
        return _cmd_chat(cfg)
    if args.command == "task":
        return _cmd_task(cfg, args)
    if args.command == "video":
        return _cmd_video(cfg, args)
    if args.command == "train":
        return _cmd_train(cfg, args)
    if args.command == "train-adv":
        return _cmd_train_advanced(cfg, args)
    return 1
