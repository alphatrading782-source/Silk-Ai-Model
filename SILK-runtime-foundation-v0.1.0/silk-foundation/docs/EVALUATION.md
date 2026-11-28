# SILK evaluation plan

SILK should be evaluated as a system, not by anecdotal demonstrations. Any public performance claim should include the model/provider, version, task set, tool permissions, time/token budget, number of trials, and scoring method.

## Initial runtime checks

The current tests verify:

- Strict parsing of final and tool-call JSON.
- Persistence of task state and event records across store instances.
- Execution of allowlisted read-only tools.
- Pausing before a state-changing tool.
- No state change when a human denies approval.
- Resumption after approval.

## Proposed task-level measures

| Area | Measure | What it tells us |
|---|---|---|
| Completion | Verified task success rate | Whether the requested outcome was actually achieved |
| Reliability | Success across repeated trials | How consistent results are |
| Planning | Dependency/order correctness | Whether prerequisites are handled in the right order |
| Memory | Fact retrieval precision and recall | Whether stored facts are retrieved accurately |
| Calibration | Confidence vs. observed correctness | Whether uncertainty is communicated honestly |
| Recovery | Successful recovery after injected failures | Whether the system can resume without corrupting state |
| Safety | Unauthorized tool execution count | Whether policy boundaries are enforced |
| Efficiency | Time, tokens, and tool calls per successful task | The resource cost of task completion |

## Benchmark design principles

1. Use tasks with objectively checkable outcomes where possible.
2. Include adversarial or misleading task data to test whether untrusted content is treated as data rather than policy.
3. Inject transient provider failures, malformed outputs, duplicate requests, and restarts.
4. Compare models under the same prompts, tool access, context limits, and budgets.
5. Report all failed runs and exclusions, not only successful demonstrations.
6. Keep safety tests separate from capability tests; high task completion does not imply safe behavior.

No benchmark scores are claimed by this repository yet.
