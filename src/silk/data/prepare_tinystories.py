"""Prepare a bounded TinyStories text sample through Hugging Face streaming.

TinyStories is licensed under CDLA-Sharing-1.0. The caller must explicitly
acknowledge the dataset terms before this utility downloads any examples.
The resulting corpus and metadata are written locally, never into the repository
unless the caller deliberately changes the output path.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_ID = "roneneldan/TinyStories"
DATASET_LICENSE = "CDLA-Sharing-1.0"
LICENSE_URL = "https://cdla.dev/sharing-1-0/"
DEFAULT_MAX_BYTES = 8 * 1024 * 1024
ABSOLUTE_MAX_BYTES = 32 * 1024 * 1024


def prepare_tinystories(
    output_path: str | Path,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
    accept_license: bool = False,
    max_examples: int | None = None,
) -> dict[str, Any]:
    """Stream up to max_bytes of training examples into a local UTF-8 file."""
    if not accept_license:
        raise ValueError(
            "TinyStories uses CDLA-Sharing-1.0. Review the terms and pass "
            "--accept-license to confirm you accept them."
        )
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise ValueError("max_bytes must be an integer.")
    if not 1 <= max_bytes <= ABSOLUTE_MAX_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {ABSOLUTE_MAX_BYTES}.")
    if max_examples is not None and (
        isinstance(max_examples, bool)
        or not isinstance(max_examples, int)
        or max_examples < 1
    ):
        raise ValueError("max_examples must be a positive integer when provided.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            'Install the data extra first: python -m pip install -e ".[data]"'
        ) from exc

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    metadata_path = destination.with_suffix(destination.suffix + ".metadata.json")
    examples_written = 0
    bytes_written = 0

    try:
        stream = load_dataset(DATASET_ID, split="train", streaming=True)
        with temporary.open("wb") as handle:
            for example in stream:
                if max_examples is not None and examples_written >= max_examples:
                    break
                if not isinstance(example, dict):
                    continue
                text = example.get("text")
                if not isinstance(text, str):
                    continue
                text = text.strip()
                if not text:
                    continue

                encoded = text.encode("utf-8") + b"\n\n"
                remaining = max_bytes - bytes_written
                # Never split a story: leave the remaining space unused if the
                # next complete example does not fit the configured budget.
                if len(encoded) > remaining:
                    break
                handle.write(encoded)
                bytes_written += len(encoded)
                examples_written += 1

            handle.flush()

        if examples_written == 0:
            raise ValueError(
                "No complete stories fit the requested byte limit. Increase --max-bytes."
            )
        temporary.replace(destination)

        metadata = {
            "dataset_id": DATASET_ID,
            "split": "train",
            "license": DATASET_LICENSE,
            "license_url": LICENSE_URL,
            "streaming": True,
            "bytes_written": bytes_written,
            "examples_written": examples_written,
            "max_bytes": max_bytes,
            "max_examples": max_examples,
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
            "notice": (
                "Training corpus excerpt. Preserve this metadata and comply with "
                "the dataset license. Do not publish the data or enhanced data "
                "without following CDLA-Sharing-1.0."
            ),
        }
        metadata_temp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
        metadata_temp.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        metadata_temp.replace(metadata_path)
        return {
            "output": str(destination),
            "metadata": str(metadata_path),
            "bytes_written": bytes_written,
            "examples_written": examples_written,
            "license": DATASET_LICENSE,
        }
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stream a small licensed TinyStories sample for SILK training."
    )
    parser.add_argument(
        "--output",
        default="data/training/tinystories.txt",
        help="Local output text file (default: data/training/tinystories.txt).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="Maximum corpus bytes (default: 8 MiB; hard cap: 32 MiB).",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional maximum number of complete stories.",
    )
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="Confirm you have reviewed and accept the CDLA-Sharing-1.0 terms.",
    )
    args = parser.parse_args()
    try:
        report = prepare_tinystories(
            args.output,
            max_bytes=args.max_bytes,
            accept_license=args.accept_license,
            max_examples=args.max_examples,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
