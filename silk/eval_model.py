#!/usr/bin/env python3
"""
Evaluate a trained SilkLM checkpoint on a test dataset.
Usage: python eval_model.py --checkpoint <path> --data <path> [--batch-size N] [--device cuda]
"""
import argparse
import json
import os
from pathlib import Path

import torch

from silk.train_advanced import (
    SilkLM,
    SilkModelConfig,
    ByteTokenizer,
    _create_dataloaders,
    _evaluate,
    _load_corpus,
)


def main():
    parser = argparse.ArgumentParser(description="Evaluate SilkLM checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to silk_model.pt or HF repo id")
    parser.add_argument("--data", required=True, help="Path to test data file")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batches", type=int, default=0, help="0 = all batches")
    parser.add_argument("--split", type=float, default=0.05, help="Val split fraction")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"[Config] Device: {device}")

    # Load checkpoint
    if args.checkpoint.startswith("http") or "/" in args.checkpoint and not os.path.exists(args.checkpoint):
        # HF repo
        from huggingface_hub import hf_hub_download
        print(f"[HF] Downloading from {args.checkpoint}...")
        ckpt_path = hf_hub_download(args.checkpoint, "silk_model.pt")
        config_path = hf_hub_download(args.checkpoint, "model_config.json")
    else:
        ckpt_path = Path(args.checkpoint)
        config_path = ckpt_path.parent / "model_config.json"

    print(f"[Load] Checkpoint: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Load config
    if config_path.exists():
        with open(config_path) as f:
            cfg = SilkModelConfig(**json.load(f))
    else:
        cfg = SilkModelConfig(**payload["config"])
    print(f"[Model] {cfg.n_layer}L, {cfg.n_head}H, {cfg.n_kv_head}KV, {cfg.n_embd}D, block={cfg.block_size}")

    # Create model
    model = SilkLM(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    print(f"[Model] Parameters: {model.param_count:,}")

    # Load test data
    print(f"[Data] Loading {args.data}...")
    text = _load_corpus(Path(args.data))
    tokenizer = ByteTokenizer()
    print(f"[Data] Corpus: {len(text):,} chars")

    # Create test loader (use the same split logic as training)
    _, test_loader = _create_dataloaders(
        text, tokenizer, cfg.block_size, args.batch_size,
        val_split=args.split, num_workers=0, pin_memory=(device.type == "cuda"),
    )
    print(f"[Data] Test batches: {len(test_loader)}")

    # Evaluate
    print("[Eval] Running evaluation...")
    test_loss = _evaluate(model, test_loader, device, use_amp=(device.type == "cuda"), max_batches=args.eval_batches)
    test_ppl = torch.exp(torch.tensor(min(test_loss, 20))).item()
    test_bpb = test_loss / torch.log(torch.tensor(2.0)).item()

    print(f"\n{'='*50}")
    print(f"TEST RESULTS")
    print(f"{'='*50}")
    print(f"Loss:     {test_loss:.6f}")
    print(f"Perplexity: {test_ppl:.4f}")
    print(f"BPB:      {test_bpb:.6f}")
    print(f"{'='*50}")

    return test_loss


if __name__ == "__main__":
    main()