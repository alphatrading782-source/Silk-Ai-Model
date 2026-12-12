# SILK Agent — full plan

Goal: turn SILK from "a chat model" into a **local agent** that can read a repo,
write and fix code, run tests, use tools, and reason through multi-step tasks —
100% locally, no cloud APIs.

Status: plan only (no agent code written yet). The Stage-5 pretraining already
approved stays the foundation.

---

## 1. Honest reality check first

A 300M model cannot be "very great at coding" by itself. That is a size wall,
not a training trick. Rough published/observed levels for pass@1 on HumanEval:

| Model size | HumanEval pass@1 (realistic) | What it can do |
|---|---|---|
| 300M | **2–5%** | short functions, simple patches, format-following |
| 600M | 5–10% | small scripts, bug fixes with clear tests |
| 1B | 10–15% | decent small tasks, still weak multi-file |
| 7B+ | 40%+ | "great coding" territory — needs months/years on free T4 |

**But an agent is not just the model.** Most of the work in real agent products
is the *harness*: planning, tools, retrieval, test loops, retries, verification.
A 300M model with a good harness can complete real small tasks (rename/refactor
a function, fix a failing test, add a CLI flag) even though it cannot write a
whole app from scratch.

So the plan is two tracks, both free:

- **Track A (now):** give SILK an agent harness + agent SFT → useful junior agent.
- **Track B (later, optional):** grow to 600M → 1B if Track A shows the harness
  is solid but the model is the bottleneck.

We will not pretend 300M is "great". We will measure it honestly and show the
gap closing as the model grows.

---

## 2. What "SILK Agent" actually is

A local CLI/daemon, like a mini OpenCode, whose brain is the SILK checkpoint:

```
you> fix the failing test in utils.py

SILK plan: 1) read utils.py  2) run tests  3) patch  4) re-run
SILK tool: {"name":"read_file","args":{"path":"utils.py"}}
OBSERVATION: def parse(...): ...
SILK tool: {"name":"run","args":{"cmd":"pytest -q tests/test_utils.py"}}
OBSERVATION: 1 failed: test_parse_empty - IndexError ...
SILK tool: {"name":"edit_file","args":{"path":"utils.py","old":"...","new":"..."}}
...
SILK final: Fixed: guards empty input; 12 tests pass.
```

Capabilities in v1:

- explore a repo (list, read, search)
- edit code with exact old/new replacements
- run allowlisted commands and tests, read the output
- plan → act → observe → verify loop with a step budget
- "thinking mode": generate several candidate plans/patch and pick the one that
  passes tests (test-time compute, the realistic quality lever)
- remember the task and a rolling summary of observations
- refuse/confirm destructive actions

---

## 3. Architecture

### 3.1 Runtime (`silk/agent/`)

| Module | Responsibility |
|---|---|
| `loop.py` | the observe→think→act cycle, step budget, stop conditions |
| `protocol.py` | prompt format, parsing `<tool>…</tool>`, repair on bad JSON |
| `tools/` | `list_dir`, `read_file`, `search`, `edit_file`, `write_file`, `run`, `run_tests`, `finish` |
| `sandbox.py` | path confinement, command allowlist, timeouts, output truncation |
| `memory.py` | task state, rolling observation summary, repo map cache |
| `verify.py` | run the project's tests/linter after edits, feed results back |
| `think.py` | multi-candidate sampling + verifier-based selection |
| `cli.py` | `silk-agent "task"`, `--repo`, `--yes`, `--max-steps` |

### 3.2 Model protocol (must be dead simple for a small model)

```
SYSTEM: You are SILK, a local coding agent. Reply with exactly one block:
<tool>{"name": "...", "args": {...}}</tool>
or
<final>answer</final>

USER: TASK: <goal>
REPO: <tree summary>
STEP 1
ASSISTANT: <tool>{...}</tool>
OBSERVATION: ...
...
```

Rules:

- No free-form chatter in tool turns (small models lose the format otherwise).
- Observations truncated to ~400 tokens; the harness keeps a summary.
- On invalid output: one repair prompt showing the schema and a near example.
- Max 30 steps; each step must either call a tool or finish.

### 3.3 Safety (important, since the agent can edit files)

- All paths confined to the task directory; `..` escaping rejected.
- `run` uses an allowlist: `python`, `pytest`, `git status/diff`, `ls`, `dir`, `type`.
- Writes/deletes outside the task dir require explicit confirmation; `--yes` skips
  prompts but never the path confinement.
- No network access from tools.
- Every action is logged to `silk_agent.log`.

---

## 4. Data plan (the part that decides quality)

Total agent-SFT corpus target: **60–80M tokens** (≈2–3 passes over 250–350 MB).

| Source | Share | How |
|---|---|---|
| **Synthetic agent episodes** (ours) | 40% | generator below: repo snapshots + deterministic tasks + real tool outputs |
| Code instructions | 25% | `nvidia/OpenCodeInstruct`, `bigcode/self-oss-instruct-sc2-exec-filter` (sampled) |
| Tool-call / function-call data | 15% | `Salesforce/xlam-function-calling-60k`, `glaiveai/glaive-function-calling-v2` |
| Reasoning with CoT | 10% | GSM8K train + sample of MetaMathQA (step-by-step) |
| Chat / general / refusal | 10% | existing smol-smoltalk SFT mix |

### 4.1 Synthetic agent episode generator (the key asset)

Deterministic, no teacher model needed:

1. **Seed projects**: small Python packages generated from templates (20–400
   lines), with a test suite, randomized names/structure.
2. **Task recipes** with known ground truth:
   - fix a failing test (inject a bug, keep tests)
   - add a function + its test
   - rename a symbol across files
   - add input validation
   - fix an import / off-by-one / wrong return type
   - answer "where is X defined and how is it used"
3. **Trace generation**: run the *reference* solution through the real harness and
   record every step: reads, command outputs (real pytest text), edits, final
   answer. This gives perfectly formatted, correct traces.
4. **Negative examples**: malformed tool JSON, invalid path, failing test after a
   wrong edit → teach repair and recovery.
5. Target **30–50k episodes** with 4–12 steps each; ~25–35M tokens.

Everything runs on the CPU; no API, no cost. Regenerating with new seeds always
produces fresh data.

### 4.2 Formats

- One episode = one packed sequence: task + steps + observations + final summary.
- EOS after the final answer; block size 2048 for traces (see §5.2).
- Loss only on assistant tokens (tool calls, plans, final), not on observations.
  (`train_advanced.py` needs a small `--mask-observations` extension or we format
  observations as a separate segment and mask them.)

---

## 5. Training plan

### 5.1 Base (already approved)

Stage 5: 300M on 3B fresh tokens (FineWeb-Edu + code + math + mix + SFT),
~62 GPU-hours, ~1.2 weeks. This is the prerequisite — a model that has never
seen code cannot learn tool use.

### 5.2 Agent SFT (after Stage 5)

| Setting | Value |
|---|---|
| Start | Stage-5 base (step ~107k) |
| Tokens | 60–80M, 2–3 epochs |
| Context | **2048** (traces need room), batch 1 × accum 32 |
| LR | 1e-4 → 1e-5 cosine, warmup 300 |
| Steps | ~1,000–1,300 (65,536 tok/step) |
| GPU time | **~2–3 h per run** |
| Save | every 200 steps, eval on agent-val every 100 |

Run at least two SFT variants (different data ratios) and pick by benchmark, not
by val loss alone.

### 5.3 Optional expert iteration (huge lever, cheap)

1. Sample 8 solutions per training task.
2. Keep the ones whose tests pass (or that the verifier accepts).
3. Fine-tune on the kept traces; repeat 1–2 rounds.

This is supervised self-improvement with a unit-test reward — no reward model,
no API. Costs ~10–20 GPU-hours for 300M.

---

## 6. Evaluation (must be honest)

| Benchmark | Sample | Target v1 (300M) | Stretch (600M) |
|---|---|---|---|
| Agent task success (our 40 tasks) | 40 | 30–50% | 55–70% |
| Tool-call validity | 200 turns | >95% | >98% |
| HumanEval pass@1 | 164 | 2–5% | 5–10% |
| GSM8K | 200 | 2–6% | 6–12% |
| Multi-file edit tasks | 20 | 20–40% | 40–60% |

Also track: steps per success, tool-error rate, tokens per task, wall-clock.

Evaluation runs in a throwaway directory with timeouts, so a bad patch cannot
touch your real files.

---

## 7. Roadmap and budget

| Phase | Work | GPU time | Dates |
|---|---|---|---|
| P0 | Stage-5 data + pretraining (approved) | ~62 h | Dec 13–21 |
| P1 | Agent harness + tools + safety | 0 | Dec 15–20 (CPU, parallel) |
| P2 | Synthetic episode generator + public data conversion | 0 | Dec 16–21 |
| P3 | Agent SFT v1 (2 runs) + eval | ~5 h | Dec 22–24 |
| P4 | Expert iteration round 1 + eval | ~15 h | Dec 26–28 |
| P5 | Decide: iterate on data/harness or move to 600M | — | Dec 29 |
| P6 (optional) | 600M base on the same 3B corpus + agent SFT | ~130 h | Jan (2.5 weeks) |

Total free-tier cost for P0–P4: ~82 GPU-hours ≈ 1.5 weeks of the 60 h/week pool.

---

## 8. What "best thinking level" means here

Three concrete levers, in order of value per GPU-hour:

1. **Harness reasoning** (free): plan decomposition, verification loops, retry
   with error feedback, repo retrieval. This is where most of the apparent
   intelligence comes from.
2. **Test-time compute** (cheap): sample N candidate patches, run tests, keep the
   winner. Quality scales with N at inference time, not training time.
3. **Model size** (expensive): 300M → 600M → 1B. Gains are real but slow to buy
   on free T4s.

We start with 1+2 while Stage 5 trains, and only buy 3 if the benchmarks say the
model is the bottleneck.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| 300M cannot follow the tool format | strict short protocol + repair prompt + SFT on 30k traces |
| Agent edits break user files | sandbox, path confinement, tests, `--yes` off by default |
| Synthetic data too easy / template-y | randomize projects, include real public repos, hold out task types |
| SFT overfits the format | eval on unseen task types + public benchmarks |
| Runs out of free quota | P0–P4 ≈ 82 h; 600M only after P5 gate |
| "Great coding" expectation | stated honestly: junior agent at 300M; 600M/1B improvements measured |

---

## 10. Non-goals

- No cloud APIs, no remote inference, no paid GPUs.
- No 7B+ training on free tier (not feasible in any useful timeframe).
- No autonomous file deletion; destructive actions always confirmed.
- No hidden "thinking" claims — every benchmark number will be reproducible.

---

## 11. First concrete deliverables (after approval)

1. `silk/agent/` runtime with 7 tools + sandbox + protocol parser.
2. `silk/agent/gen_episodes.py` synthetic task generator (10 seed project templates).
3. `silk/agent/prepare_sft.py` converts episodes + public datasets into token shards.
4. `kaggle/agent_sft/` kernel (2048 context, masked observations).
5. `silk/agent/eval.py` + 40-task benchmark suite.
6. `docs/SILK_AGENT_PLAN.md` (this file).
