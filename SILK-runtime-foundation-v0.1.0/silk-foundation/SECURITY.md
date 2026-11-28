# Security policy

SILK is experimental software and should not be used to grant an AI system unrestricted access to important accounts, production infrastructure, financial assets, or sensitive data.

## Reporting a vulnerability

Please do not publish credentials, API keys, personal data, or exploit details in a public issue. If GitHub private vulnerability reporting is enabled for this repository, use it. Otherwise, contact the repository maintainer through a private channel before sharing sensitive details.

## Security expectations

- Never commit secrets or local database files.
- Keep tool permissions narrow and default-deny.
- Require human approval for state-changing operations.
- Treat model outputs and retrieved content as untrusted.
- Review dependencies and workflow permission changes before merging.
