# SILK local development hardware profile

**Profile supplied by the project owner**

- CPU: 11th Gen Intel Core i7-1165G7, 4 cores / 8 threads, 2.80 GHz base frequency.
- Memory: 16 GB system RAM (Windows reported 15.7 GB usable in the supplied screenshot).
- Graphics: Intel Iris Xe integrated graphics, using shared system memory.
- Storage: NVMe SSD.
- Operating environment shown: Windows Task Manager.

The screenshot showed approximately 9.4 GB of memory in use at that moment. Available RAM changes with running applications; close browsers and other memory-heavy programs before training.

## First training target

Use CPU execution as the supported baseline:

- Decoder-only Transformer, randomly initialized.
- UTF-8 byte tokenizer with a fixed 256-token vocabulary.
- 6 layers, width 256, 4 attention heads, context length 128.
- Batch size 4, gradient accumulation 2, 4 CPU threads by default.
- Approximately 4.9 million parameters.
- Local text corpus capped at 32 MiB by the prototype trainer.

These are conservative prototype settings, not an optimal or frontier-scale configuration. CPU training will be slow compared with a modern dedicated AI GPU. Start with a small legal, UTF-8 corpus to verify the complete training/checkpoint pipeline. A tiny dataset will quickly overfit and will not produce a useful general-purpose assistant.

## Why CPU first

The current PyTorch Intel-GPU documentation's validated client-GPU list names newer Intel Arc and Core Ultra graphics configurations. It does not list this 11th-generation Iris Xe configuration as validated hardware. Therefore SILK must not assume that PyTorch XPU training will work on this laptop. See the [PyTorch Intel GPU prerequisites](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) and [Intel's PyTorch GPU prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-15.html).

The prototype deliberately trains on CPU. A future device-detection experiment can check actual driver/backend availability, but it must fall back safely to CPU and must not promise GPU acceleration.

## Practical limits

This laptop is suitable for software development, tokenizer experiments, small-model architecture tests, and short CPU training runs. It is not a realistic machine for pretraining a frontier-scale foundation model. Larger experiments will require access to substantially more compute, whether rented or provided by a research/compute partner. Do not commit large training runs until data rights, memory use, runtime, and total cost have been measured.
