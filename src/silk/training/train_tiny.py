"""Train SILK's tiny byte-level Transformer on a local UTF-8 text file.

This is a hardware-conscious research prototype, not a recipe for frontier-scale
pretraining. It never downloads or collects training data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on optional installation
    raise SystemExit(
        'PyTorch is required. Install it with: python -m pip install -e ".[training]"'
    ) from exc

from silk.modeling.tiny_transformer import ModelConfig, TinyTransformerLM

MAX_CORPUS_BYTES = 32 * 1024 * 1024


def load_corpus(path: str | Path, *, max_bytes: int = MAX_CORPUS_BYTES) -> torch.Tensor:
    """Read a bounded UTF-8 text corpus and return byte-token IDs."""
    corpus_path = Path(path)
    try:
        size = corpus_path.stat().st_size
    except OSError as exc:
        raise ValueError(f"Cannot access training file: {corpus_path}") from exc
    if size == 0:
        raise ValueError("Training file is empty.")
    if size > max_bytes:
        raise ValueError(
            f"Training file is {size} bytes; limit is {max_bytes} bytes for this prototype."
        )
    try:
        raw = corpus_path.read_bytes()
        raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("Training file must be readable UTF-8 text.") from exc
    if not raw.strip():
        raise ValueError("Training file contains only whitespace.")
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dtype=torch.long)


def sample_batch(
    data: torch.Tensor,
    *,
    batch_size: int,
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create next-byte prediction examples from a one-dimensional token tensor."""
    if data.ndim != 1:
        raise ValueError("data must be a one-dimensional token tensor")
    available_starts = data.numel() - context_length
    if available_starts < 1:
        raise ValueError("dataset split must be longer than context_length")
    starts = torch.randint(0, available_starts, (batch_size,))
    offsets = torch.arange(context_length)
    x = data[starts[:, None] + offsets[None, :]]
    y = data[starts[:, None] + offsets[None, :] + 1]
    return x, y


def estimate_loss(
    model: TinyTransformerLM,
    data: torch.Tensor,
    *,
    batch_size: int,
    eval_batches: int = 5,
) -> float:
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = sample_batch(
                data,
                batch_size=batch_size,
                context_length=model.config.context_length,
            )
            _, loss = model(x, y)
            assert loss is not None
            losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def train_from_text(
    data_path: str | Path,
    output_path: str | Path,
    *,
    steps: int = 200,
    batch_size: int = 4,
    gradient_accumulation: int = 2,
    threads: int = 4,
    learning_rate: float = 3e-4,
    eval_interval: int = 50,
    seed: int = 42,
    config: ModelConfig | None = None,
) -> dict[str, Any]:
    """Train the configured model on CPU and atomically save a checkpoint."""
    for name, value in {
        "steps": steps,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "threads": threads,
        "eval_interval": eval_interval,
    }.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 < learning_rate <= 0.01:
        raise ValueError("learning_rate must be greater than 0 and at most 0.01")

    torch.set_num_threads(min(threads, 8))
    torch.manual_seed(seed)
    model_config = config or ModelConfig()
    if model_config.vocab_size < 256:
        raise ValueError("byte-level training requires vocab_size to be at least 256")
    corpus = load_corpus(data_path)
    split = int(corpus.numel() * 0.9)
    training_data, validation_data = corpus[:split], corpus[split:]
    minimum_split = model_config.context_length + 1
    if training_data.numel() < minimum_split or validation_data.numel() < minimum_split:
        required = (minimum_split / 0.9) + (minimum_split / 0.1)
        raise ValueError(
            "Corpus is too small for a 90/10 split with this context length. "
            f"Provide at least about {int(required)} UTF-8 bytes."
        )

    model = TinyTransformerLM(model_config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.1,
    )
    print(
        f"Training SILK tiny model: {model.parameter_count:,} parameters; "
        f"device=cpu; threads={min(threads, 8)}"
    )

    last_train_loss: float | None = None
    last_validation_loss: float | None = None
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(gradient_accumulation):
            x, y = sample_batch(
                training_data,
                batch_size=batch_size,
                context_length=model_config.context_length,
            )
            _, loss = model(x, y)
            assert loss is not None
            (loss / gradient_accumulation).backward()
            accumulated_loss += float(loss.detach().item()) / gradient_accumulation

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        last_train_loss = accumulated_loss

        if step % eval_interval == 0 or step == steps:
            last_validation_loss = estimate_loss(
                model,
                validation_data,
                batch_size=batch_size,
            )
            print(
                f"step={step}/{steps} "
                f"train_loss={last_train_loss:.4f} "
                f"validation_loss={last_validation_loss:.4f}"
            )

    checkpoint_path = Path(output_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    checkpoint = {
        "format_version": 1,
        "model_name": "SILK Tiny Byte Transformer",
        "tokenizer": "utf8-byte-v1",
        "model_config": model_config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": steps,
        "parameter_count": model.parameter_count,
        "train_loss": last_train_loss,
        "validation_loss": last_validation_loss,
        "training_device": "cpu",
        "seed": seed,
    }
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)
    return {
        "checkpoint": str(checkpoint_path),
        "parameter_count": model.parameter_count,
        "steps": steps,
        "train_loss": last_train_loss,
        "validation_loss": last_validation_loss,
        "device": "cpu",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train the experimental SILK byte-level Transformer on local text."
    )
    parser.add_argument("--data", required=True, help="Path to a UTF-8 text training corpus.")
    parser.add_argument("--output", default="checkpoints/silk-tiny-cpu.pt")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        report = train_from_text(
            args.data,
            args.output,
            steps=args.steps,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation,
            threads=args.threads,
            learning_rate=args.learning_rate,
            eval_interval=args.eval_interval,
            seed=args.seed,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
