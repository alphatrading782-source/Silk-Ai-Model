# Why the 300M chat model is word salad (measured, not guessed)

Date: 2026-12-12. Checkpoint: `alphatrading2/silk-300m-chat` step 880.

## The numbers

| Model | Pretrain val (nats/tok) | SFT val (nats/tok) |
|---|---|---|
| Stage-4 base, step 14,992 | 4.7549 | 4.2665 |
| Stage-4b chat, step 880 | 4.7957 | 4.0131 |

Training curve reported by the SFT run itself: SFT val 4.0418 → 3.9351 over
880 steps. Train loss hovered 3.75–3.87.

Convert the best SFT loss to bits per byte at the corpus ratio
(4.231 chars/token):

`bpb = 3.935 / (0.693 × 4.231) = 1.34`

## What that means

- Coherent English generation needs roughly **1.0–1.1 bpb**. GPT-2-small is
  ~0.98 bpb on web text.
- At 1.34 bpb the model is still choosing between many plausible words at every
  step. Sampling then drifts into high-frequency loops ("the population of the
  population…"), and greedy decoding locks into them.
- SFT moved SFT-val by only **0.25 nats** (4.27 → 4.01) across 2.5 epochs. It
  cannot move it much further: the base has seen **491M tokens for 302M
  parameters — about 1.6 tokens/parameter**, roughly 30× below Chinchilla.
  Instruction tuning shapes a distribution; it cannot create one.

## What this is not

- Not a tokenizer bug: `decode(encode(x)) == x` round-trips exactly.
- Not a format mismatch: inference uses the same `User: …\nAssistant:` layout as
  the corpus.
- Not a sampling bug alone: the in-corpus histogram question also fails, so the
  model is genuinely weak, not just unlucky.

## The fix (in order)

1. **Stage 5 is the real fix** — 3.0B fresh tokens on the same 302M model.
   Realistic outcome: pretrain val **4.2–4.4** (bpb **≈1.5**), SFT val
   **≈3.6–3.8** (bpb **≈1.2–1.3**). That is enough for short templated replies
   and snippets, not for open-ended chat. Reaching ~1.1 bpb needs the 585M
   model plus far more tokens; the 302M model has seen ~11 tokens/parameter
   after Stage 5, versus 300+ for a modern small model.
2. **SFT v2 recipe** (run on the Stage-5 base, not on the Stage-4 base):
   - 1 epoch, not 2.5 (repetition overfits the small corpus);
   - lr `1e-5` → `1e-6`, warmup 100;
   - mix 10% Stage-5 pretrain tokens into each batch to stop distribution
     collapse;
   - keep EOS after every Assistant reply;
   - eval every 100 steps, save every 200, best-val checkpoint wins.
3. **Inference defaults**: `temperature 0.7`, `top_p 0.9`,
   `repetition_penalty 1.15`. Never greedy for chat; greedy is only for tests.
4. **Gate before calling it a chat model**: 50 held-out prompts, scored by
   hand — ≥80% grammatical English, ≥50% on-topic, no 4-gram loop repeated more
   than twice, and at least 10/50 correct on simple facts/math.

## Lesson for the plan

The month plan already trains Stage 5 before chat v2. This diagnosis explains
*why* that order was right: the Stage-4 base was never strong enough for SFT to
help. No SFT hyperparameter would have saved it.

## Update 2026-12-15: the 1.1-bpb target was met on paper and the model still failed

Chat SFT v2 reported SFT val 3.1985 (1.09 bpb at 4.231 chars/token) yet its
50-prompt gate produced fluent-looking, incoherent replies (0/15 facts, almost
none on topic). Three findings override the target logic above:

- The val loss is dominated by template scaffolding ("User:", "Here is...");
  average bits/token on this corpus did not imply answer accuracy.
- SFT v2's 352 "steps" were 22 optimizer updates (6% of one epoch) because
  `--steps` counted micro-batches; the base had also seen only ~125M tokens,
  not 3.5B. So neither the base nor the SFT was trained as planned.
- The gate prepended an untrained `<|bos|>` token (corpora are EOS-separated,
  zero BOS). That poisoned inference on its own.

See `docs/TRAINING_ACCOUNTING_FIX.md`. The "coherent needs ~1.0–1.1 bpb" rule of
thumb should not be used as a pass condition on its own; use the 50-prompt gate.
