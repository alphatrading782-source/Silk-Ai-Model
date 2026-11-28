# Safety principles and current limitations

SILK is being developed around the principle that model capability and operational permission must be separate. A model may propose an action; the runtime decides whether that action is available and whether human approval is required.

## Controls in this foundation

- **Default-deny tools:** only names registered in the local allowlist can execute.
- **Argument checks:** required input fields and basic types are validated before execution.
- **Human approval for writes:** the included write tool pauses before it changes local state.
- **Persistent approval record:** the pending tool name, arguments, and stated reason are saved with the task.
- **Bounded execution:** each run has an iteration budget and a wall-clock budget.
- **Fail-closed parsing:** malformed model output stops the task rather than being treated as executable intent.
- **Local persistence:** task state is stored in SQLite on the machine running SILK.

## Important limitations

These controls are an initial engineering layer, not a guarantee of safety. In particular:

- Model-generated reasoning can be incorrect or misleading.
- Tool descriptions and output content can contain prompt-injection attempts. The prompt labels such content as untrusted, but prompt wording alone is not a security boundary.
- The current approval flow is a simple local CLI confirmation, not multi-party authorization or identity verification.
- SQLite data is not encrypted by this project. Protect the host, database file, and API credentials.
- The runtime does not provide sandboxing for future third-party tools. Any new tool must be separately threat-modeled and constrained.
- There is no formal security audit, red-team report, or independent evaluation yet.

## Requirements for future tools

Before adding a tool, document its purpose, exact inputs, data access, network access, possible side effects, failure modes, and risk classification. Prefer narrow operations, explicit path/domain scopes, timeouts, rate limits, and reversible actions. Destructive, external, financial, publication, account, or credential-related actions must require explicit human approval and should not be enabled by default.

## Reporting

Do not describe SILK as fully safe, self-correcting, or capable of unattended reliable operation. Report measured results, test conditions, known failures, and limitations.
