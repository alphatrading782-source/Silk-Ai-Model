# SILK training data: first experiment

## First controlled experiment: TinyStories

The first training run uses a small excerpt from [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). The dataset contains English short stories generated synthetically for the TinyStories research project. The Hugging Face dataset card reports about 2.14 million training examples and a total dataset size of approximately 7.62 GB.

The dataset card lists **CDLA-Sharing-1.0**. Read the [full agreement](https://cdla.dev/sharing-1-0/) before using it. The agreement grants rights to use data, including computational use. If you publish the received data or enhanced data, it requires attribution, preservation of the agreement, and sharing under the same agreement. The agreement does not impose those sharing conditions on computational-use results, as defined by the agreement. This project is not providing legal advice; preserve the source and licence metadata and review whether your intended use and any planned publication comply.

## Prepare a bounded sample

Install the optional downloader dependency:

    python -m pip install -e ".[data,training]"

Review the licence, then explicitly acknowledge it and stream a sample:

    silk-prepare-tinystories --accept-license --max-bytes 8388608

This defaults to 8 MiB and streams complete stories. It does not download the entire dataset. The script writes:

- `data/training/tinystories.txt` — the sample used as training text.
- `data/training/tinystories.txt.metadata.json` — dataset identity, split, licence, source URL, date, and sample size.

The output directory is in `.gitignore`; do not commit the training data. Keep the metadata file beside the corpus and retain the dataset's source and licence information.

## Train the first prototype

With the data file prepared:

    silk-train --data data/training/tinystories.txt --steps 200 --output checkpoints/silk-tiny-cpu.pt

The default model has about 4.9 million parameters and uses byte-level tokenization. Training is CPU-only and may take time on the i7-1165G7. Start with 200 steps. Check the training and validation loss. A decreasing training loss with a much worse validation loss is a sign of overfitting.

The sample and 200-step run are only a pipeline experiment. TinyStories is a simple-story corpus, so it will teach story-text patterns, not broad factual knowledge, coding, instruction following, or general assistant behaviour. Its byte-level vocabulary and short context are also limitations.

## What comes next

1. Verify the pipeline on TinyStories and record training throughput and peak RAM use.
2. Create an evaluation prompt set that was not used for training.
3. Improve tokenization and context length, then remeasure memory and speed.
4. Build a rights-reviewed, deduplicated, broader text corpus.
5. Add separate instruction-tuning data and evaluations for helpfulness, factuality, code, reasoning, tool use, and safety.
6. Plan larger-scale training only after the data, compute, storage, and budget requirements are measured.

Do not claim the TinyStories-trained prototype is a ChatGPT replacement.
