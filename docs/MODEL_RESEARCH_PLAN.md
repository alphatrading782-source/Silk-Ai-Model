# SILK model research plan: frontier-ambition, evidence-first

**Status:** Research target; not a claim about current capability.

## Goal

Build an independently developed, local-first SILK language model and system that can become competitive with leading general-purpose models on clearly specified tasks. The long-term aspiration is to approach or rival the strongest models available at the time of each evaluation. This is a multi-stage research programme, not a promise that a small local training run can match frontier systems.

As of 28 November 2026, OpenAI's public model release notes list GPT-6.2 Astra and GPT-6.2 Sol as API model releases announced on 17 November 2026. Access and availability can vary by product and account. Use the exact model identifier, date, endpoint, and settings in every comparison. See the [OpenAI model release notes](https://help.openai.com/en/articles/9624314-model-release-notes).

## What "our own model" means

SILK must eventually have its own trained weights, training recipe, tokenizer decisions, data governance, evaluation reports, and local inference path. A reasoning controller wrapped around a third-party model is useful infrastructure, but it is not itself a SILK-trained foundation model.

The codebase should keep these layers distinct:

1. **Foundation model:** tokenizer, model architecture, trained parameters, pretraining and post-training.
2. **SILK intelligence system:** reasoning, verification, planning, memory, retrieval, tool orchestration, and user interaction.
3. **Runtime and safety:** local model serving, permissions, resource limits, auditing, recovery, and human approval.

## Research stages and gates

### Stage A — measurement before scaling

- Maintain a small deterministic smoke-test suite and expand it into a versioned benchmark.
- Add task suites for mathematics, code, knowledge, instruction following, multi-step planning, tool use, calibration, and safety.
- Record exact model/version, prompt, decoding settings, hardware, context length, time, memory, and tokens.
- Run multiple trials and report per-category results, failures, and uncertainty.
- Compare against current external baselines only under transparent, equivalent conditions. Never compare a small internal test score to an unrelated vendor benchmark.

**Gate:** the benchmark can be reproduced from a clean checkout and produces a machine-readable report.

### Stage B — data and tokenizer

- Write a data sourcing, licensing, privacy, and retention policy before collecting data.
- Track source, licence or permission, collection date, transformations, language, quality filters, and dataset version.
- Remove duplicates and evaluate contamination against held-out tests.
- Build a tokenizer only after measuring the target language mix and corpus.
- Keep evaluation data separate from training data and restrict access to held-out answers.

**Gate:** a documented, deduplicated dataset with auditable provenance and uncontaminated held-out splits.

### Stage C — SILK model prototype from scratch

- Select a decoder-only Transformer baseline and document each architectural choice.
- Implement a tiny model first to validate tokenization, causal masking, loss computation, checkpoint save/load, and deterministic sampling.
- Add unit tests for tensor shapes, causal attention (future tokens cannot influence earlier outputs), numerical stability, and checkpoint compatibility.
- Measure throughput, peak memory, and training loss on the actual target machine before selecting any larger parameter count.
- Do not advertise a tiny prototype as a useful general assistant or as frontier-class.

**Gate:** reproducible training from random initialization, with a logged configuration and successful checkpoint reload.

### Stage D — scale pretraining only after feasibility

- Estimate dataset tokens, GPU memory, training FLOPs, wall-clock time, storage, power, and cost before a run.
- Run controlled scaling experiments, save all configurations and checkpoints, and compare validation loss.
- Stop or reduce scale when the measured hardware budget cannot support the experiment.
- Keep the training stack modular so local single-GPU development can later move to distributed training without changing data definitions.

**Gate:** a validated compute and cost plan, stable training, and improving held-out loss.

### Stage E — post-training and system capabilities

- Supervised fine-tuning for instruction following and tool formats.
- Preference or reinforcement learning only after a reliable evaluation and reward design exists.
- Safety tuning, refusal tests, prompt-injection tests, privacy tests, and misuse evaluations.
- Train and evaluate planning, verification, and tool-use behaviours as separate capabilities.
- Preserve a human approval boundary for consequential external actions.

**Gate:** improved task performance without unacceptable regressions in safety, calibration, or reliability.

### Stage F — local deployment

- Build a local inference backend for SILK checkpoints, separate from the Ollama adapter.
- Add quantization only after measuring quality loss and memory savings.
- Test CPU and supported GPU paths, context limits, throughput, cold start, and crash recovery.
- Do not silently route local-only prompts to a hosted provider.

**Gate:** a documented local install that runs a SILK-trained checkpoint with no network requirement at inference time.

## Evaluation standard

A result is not "rivaling ChatGPT" because it produces fluent answers or wins one cherry-picked test. The project should publish:

- task-level accuracy and pass rates;
- repeated-trial variance and confidence intervals;
- calibration and abstention quality;
- coding execution/test pass rate where sandboxed;
- long-horizon task completion and recovery rate;
- tool misuse and policy-violation rate;
- latency, peak memory, tokens per second, and energy or cost where measurable;
- exact model identifiers, prompts, benchmark versions, and hardware.

External comparisons should use public, appropriately licensed benchmark sets and record possible contamination. For proprietary services, record the product, model identifier shown, date, plan or API route, settings, and any access constraints.

## Resource reality

Frontier-level pretraining commonly requires large, carefully curated corpora, substantial accelerator clusters, long training runs, expert engineering, and extensive post-training and evaluation. The repository now contains a small CPU training prototype, but it does not yet have a validated training corpus, a production-scale distributed training stack, a funded compute budget, or useful SILK foundation-model weights.

The project owner's current machine is an 11th Gen Intel Core i7-1165G7 with 16 GB RAM, Intel Iris Xe integrated graphics, and NVMe storage. The first implementation therefore defaults to CPU training, a 4.9-million-parameter byte-level Transformer, a 128-token context, small batches, and a bounded 32 MiB text file. It is a pipeline test only. The current PyTorch documentation's validated Intel client-GPU list does not list this 11th-generation Iris Xe configuration, so GPU acceleration is not assumed.

A sensible first experiment is deliberately small: prove the complete data-to-token-to-loss-to-checkpoint pipeline on the actual laptop, record its throughput and memory use, then scale based on measured compute, data rights, and held-out validation results.

## Current honest status

- SILK has a project-owned structured reasoning controller.
- SILK has local-first inference through an Ollama loopback adapter.
- SILK has deterministic answer-verification utilities and a small benchmark scaffold.
- SILK now has an experimental byte-level Transformer architecture and CPU training/checkpoint pipeline; no full corpus training run has yet been completed.
- SILK does **not** yet have useful pretrained foundation-model weights or a trained general-purpose assistant.
- No claim of GPT-6.2-level performance is supported today.

The ambition remains high; the claims must stay evidence-based.
