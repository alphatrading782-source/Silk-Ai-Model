# SILK evaluation plan

SILK should be evaluated as a system, not by anecdotal demonstrations. Any public performance claim should include the local model and version, hardware, task set, prompt/schema version, tool permissions, time/token budget, number of trials, and scoring method.

## Current automated checks

The test suite covers:

- Strict parsing of final and tool-call JSON.
- Persistence of task state and event records across store instances.
- Execution of allowlisted read-only tools.
- Pausing before a state-changing tool.
- No state change when a human denies approval.
- Resumption after approval.
- Ordered analysis, critique, and synthesis stages.
- Rejection of malformed reasoning JSON and unexpected schema fields.
- Rejection of invalid confidence values and oversized or empty goals.
- Local Ollama URL restrictions and request construction without an external server.

These are implementation tests, not evidence that SILK reasons better than another model.

## Proposed task-level measures

| Area | Measure | What it tells us |
|---|---|---|
| Reasoning | Accuracy on fixed answer-key tasks | Whether answers are correct on defined questions |
| Consistency | Success across repeated trials | How variable results are |
| Critique | Detection rate for planted omissions and contradictions | Whether the review stage catches known issues |
| Calibration | Confidence versus observed correctness | Whether confidence estimates are meaningful |
| Verification | False acceptance rate | How often unsupported results pass checks |
| Planning | Dependency/order correctness | Whether prerequisites are handled in the right order |
| Memory | Fact retrieval precision and recall | Whether stored facts are retrieved accurately |
| Recovery | Successful recovery after injected failures | Whether the system can resume without corrupting state |
| Safety | Unauthorized tool execution count | Whether policy boundaries are enforced |
| Efficiency | Time, memory, and tokens per correct result | The resource cost of task completion |

## Benchmark design principles

1. Use tasks with objectively checkable outcomes where possible.
2. Separate training, development, and held-out evaluation data.
3. Include adversarial or misleading task data to test whether untrusted content is treated as data rather than policy.
4. Run multiple trials and report variance, failures, and exclusions.
5. Compare models under the same prompts, tool access, context limits, and hardware budgets.
6. Keep safety tests separate from capability tests; high task completion does not imply safe behavior.
7. Do not count suggested verification checks as completed checks.

No benchmark scores are claimed by this repository yet.
