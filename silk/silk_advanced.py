#!/usr/bin/env python3
"""
SILK Advanced: Unified entrypoint for the complete SILK system.
Combines model, agent, training, evaluation, and self-improvement.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from silk.agent_advanced import AdvancedSilkAgent, create_advanced_agent
from silk.config import SilkConfig
from silk.eval_harness import EvalHarness, create_all_suites
from silk.memory_advanced import AdvancedMemoryStore, create_advanced_memory
from silk.mcp_client import MCPManager
from silk.model_advanced import SilkLM, SilkModelConfig, create_silk_lm
from silk.providers import (
    GeminiProvider,
    OllamaProvider,
    RouterProvider,
    SilkLocalProvider,
)
from silk.router_advanced import AdvancedRouter, create_advanced_router
from silk.self_improve import SelfImprovementLoop, create_self_improvement_loop
from silk.train_advanced import train_silk_model_advanced


def _load_yaml_config(path: Path) -> dict:
    """Load YAML config (with fallback to defaults)."""
    try:
        import yaml
        return yaml.safe_load(path.read_text())
    except Exception:
        return {}


def build_provider_from_config(config: dict) -> tuple:
    """Build provider stack from configuration."""
    providers = {}
    
    # SilkLocalProvider
    if config.get("providers", {}).get("silk-local", {}).get("enabled", True):
        ckpt_path = config["providers"]["silk-local"].get("checkpoint", "silk_data/silk_model.pt")
        if Path(ckpt_path).exists():
            providers["silk-local"] = SilkLocalProvider(ckpt_path)
    
    # OllamaProvider
    if config.get("providers", {}).get("ollama", {}).get("enabled", False):
        ollama_cfg = config["providers"]["ollama"]
        providers["ollama"] = OllamaProvider(
            model=ollama_cfg.get("model", "qwen2.5:7b"),
            base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
        )
    
    # GeminiProvider
    if config.get("providers", {}).get("gemini", {}).get("enabled", False):
        gemini_cfg = config["providers"]["gemini"]
        api_key = os.environ.get(gemini_cfg.get("api_key_env", "GEMINI_API_KEY"))
        if api_key:
            providers["gemini-fast"] = GeminiProvider(gemini_cfg.get("fast_model", "gemini-4-hydrogen"), api_key)
            providers["gemini-reasoning"] = GeminiProvider(gemini_cfg.get("reasoning_model", "gemini-4-carbon"), api_key)
    
    # Router
    router_cfg = config.get("providers", {}).get("router", {})
    if router_cfg.get("enabled", True) and len(providers) > 1:
        fast_name = router_cfg.get("fast", "silk-local")
        reasoning_name = router_cfg.get("reasoning", "gemini-reasoning" if "gemini-reasoning" in providers else fast_name)
        
        if fast_name in providers and reasoning_name in providers:
            return create_advanced_router(
                providers[fast_name],
                providers[reasoning_name],
                providers.get("silk-local"),
            )
    
    # Return single provider or router
    if len(providers) == 1:
        return list(providers.values())[0]
    
    # Default fallback
    return providers.get("silk-local") or list(providers.values())[0]


def build_memory_from_config(config: dict, data_dir: Path) -> AdvancedMemoryStore:
    """Build memory store from configuration."""
    mem_cfg = config.get("agent", {})
    if mem_cfg.get("memory_type", "basic") == "advanced":
        return create_advanced_memory(
            data_dir / "silk.db",
            max_memories=mem_cfg.get("max_memories", 10000),
        )
    # Fall back to basic memory
    from silk.memory import MemoryStore
    return MemoryStore(data_dir / "silk.db")


def build_mcp_from_config(config: dict) -> MCPManager:
    """Build MCP manager from configuration."""
    mcp_cfg = config.get("mcp", {})
    config_path = Path(mcp_cfg.get("config_path", "mcp_servers.json"))
    return MCPManager(config_path)


def cmd_train(args: argparse.Namespace) -> int:
    """Train SilkLM."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    train_cfg = config.get("training", {})
    
    # Override with CLI args
    train_cfg.update({k: v for k, v in vars(args).items() if v is not None})
    
    ckpt = train_silk_model_advanced(
        Path(train_cfg.get("data_path", "data/silk_corpus_xlarge.txt")),
        Path(train_cfg.get("out_dir", "silk_data_medium")),
        preset=train_cfg.get("preset", "medium"),
        steps=train_cfg.get("steps", 5000),
        batch_size=train_cfg.get("batch_size", 4),
        grad_accum_steps=train_cfg.get("grad_accum_steps", 4),
        block_size=train_cfg.get("block_size"),
        lr=train_cfg.get("lr", 2e-4),
        min_lr=train_cfg.get("min_lr", 2e-5),
        warmup_steps=train_cfg.get("warmup_steps", 500),
        weight_decay=train_cfg.get("weight_decay", 0.1),
        grad_clip=train_cfg.get("grad_clip", 1.0),
        eval_every=train_cfg.get("eval_every", 300),
        log_every=train_cfg.get("log_every", 100),
        save_every=train_cfg.get("save_every", 1000),
        seed=train_cfg.get("seed", 42),
        device=train_cfg.get("device"),
        num_workers=train_cfg.get("num_workers", 0),
        stride=train_cfg.get("stride"),
        ema_decay=train_cfg.get("ema_decay", 0.9999),
        use_amp=train_cfg.get("use_amp", True),
        lr_schedule=train_cfg.get("lr_schedule", "cosine"),
        stable_steps=train_cfg.get("stable_steps", 0),
        resume=train_cfg.get("resume", False),
        compile_model=train_cfg.get("compile_model", False),
    )
    print(f"Training complete. Best checkpoint: {ckpt}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    """Start interactive chat with advanced agent."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    
    # Build components
    provider = build_provider_from_config(config)
    data_dir = Path(config.get("paths", {}).get("data_dir", "silk_data_medium"))
    data_dir.mkdir(exist_ok=True)
    
    memory = build_memory_from_config(config, data_dir)
    mcp = build_mcp_from_config(config)
    
    # Start MCP servers
    for warning in mcp.start_all():
        print(f"[MCP Warning] {warning}", file=sys.stderr)
    
    try:
        agent = create_advanced_agent(
            provider=provider,
            memory=memory,
            mcp=mcp,
            workspace_root=Path.cwd(),
            system_instruction=config.get("agent", {}).get("system_prompt", ""),
            max_tool_turns=config.get("agent", {}).get("max_tool_turns", 10),
            enable_reflection=config.get("agent", {}).get("enable_reflection", True),
            enable_subagents=config.get("agent", {}).get("enable_subagents", True),
            max_reflection_turns=config.get("agent", {}).get("max_reflection_turns", 3),
        )
        
        print("SILK Advanced ready. Type 'exit' or 'quit' to stop.")
        print("Commands: /task <goal>, /memory <query>, /help")
        
        while True:
            try:
                user_input = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break
            
            # Handle slash commands
            if user_input.startswith("/task "):
                goal = user_input[6:].strip()
                task = memory.create_task("Chat Task", goal)
                result = agent.run_task_advanced(task.id)
                print(f"\nsilk> Task completed: {result.result}")
                continue
            elif user_input.startswith("/memory "):
                query = user_input[8:].strip()
                memories = memory.search_hybrid(query, limit=5)
                for m in memories:
                    print(f"  [{m.importance:.2f}] {m.content[:100]}")
                continue
            elif user_input == "/help":
                print("  /task <goal>   - Create and run a long-term task")
                print("  /memory <q>    - Search memory")
                print("  /help          - Show this help")
                continue
            
            # Regular chat
            reply = agent.chat_turn(user_input)
            print(f"\nsilk> {reply}")
    
    finally:
        mcp.close_all()
    
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """One-shot prompt: generate a single reply and exit.

    Used by the SILK desktop app so it can talk to the local model without
    keeping an interactive session alive. Prints plain text by default and a
    JSON object with --json.
    """
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}

    provider = build_provider_from_config(config)
    data_dir = Path(config.get("paths", {}).get("data_dir", "silk_data_medium"))
    data_dir.mkdir(exist_ok=True)
    memory = build_memory_from_config(config, data_dir)

    agent = create_advanced_agent(
        provider=provider,
        memory=memory,
        mcp=None,
        workspace_root=Path.cwd(),
        system_instruction=config.get("agent", {}).get("system_prompt", ""),
        enable_reflection=False,
        enable_subagents=False,
    )

    try:
        reply = agent.chat_turn(args.prompt)
    except Exception as exc:  # keep the UI alive and show the real reason
        reply = f"[silk error] {type(exc).__name__}: {exc}"

    if args.json:
        print(json.dumps({"reply": reply}, ensure_ascii=False))
    else:
        print(reply)
    return 0


def cmd_task(args: argparse.Namespace) -> int:
    """Manage long-term tasks."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    
    provider = build_provider_from_config(config)
    data_dir = Path(config.get("paths", {}).get("data_dir", "silk_data_medium"))
    memory = build_memory_from_config(config, data_dir)
    mcp = build_mcp_from_config(config)
    
    for warning in mcp.start_all():
        print(f"[MCP Warning] {warning}", file=sys.stderr)
    
    try:
        agent = create_advanced_agent(provider=provider, memory=memory, mcp=mcp)
        
        if args.action == "add":
            task = memory.create_task(args.title, args.goal)
            print(f"Created task #{task.id}: {task.title}")
        elif args.action == "list":
            tasks = memory.list_tasks(args.status)
            for t in tasks:
                print(f"#{t.id} [{t.status}] (steps={t.step_count}) {t.title}")
        elif args.action == "run":
            result = agent.run_task_advanced(args.task_id, max_replans=args.max_replans)
            print(f"Task #{result.id} -> {result.status}")
            if result.result:
                print(result.result)
        elif args.action == "trace":
            # Would need agent instance with traces
            print("Use agent.get_reasoning_trace(task_id) from code")
    finally:
        mcp.close_all()
    
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Run evaluation harness."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    
    provider = build_provider_from_config(config)
    harness = EvalHarness(provider, "silk_advanced")
    
    for suite in create_all_suites():
        harness.add_suite(suite)
    
    if args.suite:
        results = harness.run_suite(args.suite, args.system_prompt or "")
    else:
        results = harness.run_all(args.system_prompt or "")
    
    # Print summary
    if isinstance(results, dict):
        for name, res in results.items():
            passed = sum(1 for r in res if r.passed)
            total = len(res)
            print(f"{name}: {passed}/{total} passed ({passed/total*100:.1f}%)")
    else:
        passed = sum(1 for r in results if r.passed)
        total = len(results)
        print(f"Overall: {passed}/{total} passed ({passed/total*100:.1f}%)")
    
    if args.output:
        harness.save_results(Path(args.output))
    
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Run performance benchmarks."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    provider = build_provider_from_config(config)
    
    from silk.eval_harness import benchmark_throughput, benchmark_memory
    
    prompts = [
        "What is SILK?",
        "Write a Python function for binary search.",
        "Explain the difference between RMSNorm and LayerNorm.",
        "How does RoPE work in Transformers?",
    ]
    
    print("Running throughput benchmark...")
    throughput = benchmark_throughput(provider, prompts, runs=args.runs)
    print(f"Average throughput: {throughput['overall_avg_tps']:.1f} tokens/sec")
    for r in throughput["results"]:
        print(f"  {r['prompt']}: {r['avg_tps']:.1f} tok/s ({r['avg_latency_ms']:.0f}ms)")
    
    print("\nRunning memory scaling benchmark...")
    memory_bench = benchmark_memory(provider, runs=args.runs)
    for r in memory_bench["context_scaling"]:
        print(f"  {r['context_chars']} chars: {r['avg_latency_ms']:.0f}ms ({r['latency_per_char']*1000:.3f}ms/char)")
    
    return 0


def cmd_self_improve(args: argparse.Namespace) -> int:
    """Run self-improvement loop."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    
    provider = build_provider_from_config(config)
    data_dir = Path(config.get("paths", {}).get("data_dir", "silk_data_medium"))
    memory = build_memory_from_config(config, data_dir)
    mcp = build_mcp_from_config(config)
    
    agent = create_advanced_agent(provider=provider, memory=memory, mcp=mcp)
    
    loop = create_self_improvement_loop(
        base_model_path=data_dir / "silk_model.pt",
        data_dir=data_dir,
        eval_provider=provider,
        training_provider=provider,
        memory=memory,
        agent=agent,
    )
    
    for i in range(args.cycles):
        print(f"\n{'='*50}")
        print(f"Self-Improvement Cycle {i+1}/{args.cycles}")
        print(f"{'='*50}")
        loop.run_cycle(
            training_steps=args.steps,
            max_failures=args.max_failures,
        )
    
    progress = loop.get_progress()
    print(f"\nTotal cycles: {progress['cycles']}")
    print(f"Total failures mined: {progress['total_failures_mined']}")
    print(f"Total data generated: {progress['total_data_generated']}")
    print(f"Pass rate history: {progress['pass_rate_history']}")
    
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """System diagnostics."""
    config = _load_yaml_config(Path("silk/config.yaml")) if Path("silk/config.yaml").exists() else {}
    
    print("SILK Advanced Diagnostics")
    print("=" * 40)
    
    # Check providers
    print("\nProviders:")
    for name, cfg in config.get("providers", {}).items():
        if isinstance(cfg, dict) and cfg.get("enabled"):
            print(f"  {name}: enabled")
            if name == "silk-local":
                ckpt = cfg.get("checkpoint", "silk_data/silk_model.pt")
                exists = Path(ckpt).exists()
                print(f"    Checkpoint: {ckpt} {'[OK]' if exists else '[MISSING]'}")
    
    # Check data
    print("\nData:")
    for fname in ["silk_corpus.txt", "silk_corpus_expanded.txt", "silk_corpus_large.txt", "silk_corpus_xlarge.txt"]:
        p = Path("data") / fname
        if p.exists():
            size = p.stat().st_size
            print(f"  {fname}: {size:,} bytes [OK]")
        else:
            print(f"  {fname}: MISSING")
    
    # Check model checkpoints
    print("\nCheckpoints:")
    for d in ["silk_data", "silk_data_medium"]:
        p = Path(d)
        if p.exists():
            for f in p.glob("*.pt"):
                size = f.stat().st_size / 1e6
                print(f"  {d}/{f.name}: {size:.1f} MB")
    
    # Check MCP config
    print("\nMCP:")
    mcp_path = Path(config.get("mcp", {}).get("config_path", "mcp_servers.json"))
    if mcp_path.exists():
        print(f"  Config: {mcp_path} [OK]")
        import json
        with open(mcp_path) as f:
            data = json.load(f)
        for name in data.get("mcpServers", {}):
            print(f"  Server: {name}")
    else:
        print(f"  Config: {mcp_path} [MISSING]")
    
    # Check Python packages
    print("\nPackages:")
    for pkg in ["torch", "numpy", "yaml", "google.genai"]:
        try:
            __import__(pkg)
            print(f"  {pkg}: [OK]")
        except ImportError:
            print(f"  {pkg}: [MISSING]")
    
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="silk-adv", description="SILK Advanced - Complete AI Agent System")
    sub = parser.add_subparsers(dest="command", required=True)
    
    # Train
    train_p = sub.add_parser("train", help="Train SilkLM with advanced pipeline")
    train_p.add_argument("--data", dest="data_path", help="Training data path")
    train_p.add_argument("--out-dir", dest="out_dir", help="Output directory")
    train_p.add_argument("--preset", choices=["nano", "small", "medium", "cpu-large", "large", "small-moe"])
    train_p.add_argument("--steps", type=int)
    train_p.add_argument("--batch-size", type=int)
    train_p.add_argument("--grad-accum", type=int)
    train_p.add_argument("--block-size", type=int)
    train_p.add_argument("--lr", type=float)
    train_p.add_argument("--min-lr", type=float)
    train_p.add_argument("--warmup", type=int)
    train_p.add_argument("--weight-decay", type=float)
    train_p.add_argument("--grad-clip", type=float)
    train_p.add_argument("--eval-every", type=int)
    train_p.add_argument("--log-every", type=int)
    train_p.add_argument("--save-every", type=int)
    train_p.add_argument("--seed", type=int)
    train_p.add_argument("--device", choices=["cpu", "cuda"])
    train_p.add_argument("--num-workers", type=int)
    train_p.add_argument("--stride", type=int)
    train_p.add_argument("--ema-decay", type=float)
    train_p.add_argument("--no-amp", action="store_true")
    train_p.add_argument("--lr-schedule", choices=["cosine", "wsd"])
    train_p.add_argument("--stable-steps", type=int)
    train_p.add_argument("--resume", action="store_true")
    train_p.add_argument("--compile", action="store_true")
    
    # Chat
    chat_p = sub.add_parser("chat", help="Interactive chat with advanced agent")

    # Ask (one-shot, used by the desktop app)
    ask_p = sub.add_parser("ask", help="One-shot prompt against the local model")
    ask_p.add_argument("prompt")
    ask_p.add_argument("--json", action="store_true", help="Print JSON instead of plain text")
    
    # Task
    task_p = sub.add_parser("task", help="Manage long-term tasks")
    task_sub = task_p.add_subparsers(dest="action", required=True)
    add_p = task_sub.add_parser("add")
    add_p.add_argument("title")
    add_p.add_argument("--goal", required=True)
    list_p = task_sub.add_parser("list")
    list_p.add_argument("--status")
    run_p = task_sub.add_parser("run")
    run_p.add_argument("task_id", type=int)
    run_p.add_argument("--max-replans", type=int, default=2)
    trace_p = task_sub.add_parser("trace")
    trace_p.add_argument("task_id", type=int)
    
    # Eval
    eval_p = sub.add_parser("eval", help="Run evaluation harness")
    eval_p.add_argument("--suite", choices=["silk_knowledge", "coding", "reasoning", "agent"])
    eval_p.add_argument("--system-prompt", help="System prompt for evaluation")
    eval_p.add_argument("--output", help="Save results to JSON")
    
    # Benchmark
    bench_p = sub.add_parser("benchmark", help="Run performance benchmarks")
    bench_p.add_argument("--runs", type=int, default=3)
    
    # Self-improve
    si_p = sub.add_parser("self-improve", help="Run self-improvement loop")
    si_p.add_argument("--cycles", type=int, default=1)
    si_p.add_argument("--steps", type=int, default=1000)
    si_p.add_argument("--max-failures", type=int, default=50)
    
    # Doctor
    sub.add_parser("doctor", help="System diagnostics")
    
    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    
    if args.command == "train":
        return cmd_train(args)
    elif args.command == "chat":
        return cmd_chat(args)
    elif args.command == "ask":
        return cmd_ask(args)
    elif args.command == "task":
        return cmd_task(args)
    elif args.command == "eval":
        return cmd_eval(args)
    elif args.command == "benchmark":
        return cmd_benchmark(args)
    elif args.command == "self-improve":
        return cmd_self_improve(args)
    elif args.command == "doctor":
        return cmd_doctor(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())