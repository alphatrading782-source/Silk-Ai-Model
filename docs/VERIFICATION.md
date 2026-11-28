# Deterministic verification (v0.3 milestone)

SILK's reasoning engine can suggest checks, but suggestions are not automatically executed. The new deterministic verifier is a separate utility that executes only checks explicitly supplied by the caller.

Supported check types:
- `equals`: exact text comparison.
- `contains`: expected substring appears.
- `regex`: bounded regular expression match.
- `json_valid`: text parses as JSON.
- `numeric_equals`: finite numeric comparison with a fixed absolute tolerance.

Batch checks are limited to 100 entries. Text is limited to 100,000 characters and regular-expression patterns to 500 characters. The verifier has no network, filesystem, shell, or model access.

These checks establish only the properties they test. Passing them is not a general guarantee of correctness, safety, or reasoning quality. For complex or untrusted regular expressions, use caution; the pattern length limit is not a complete defense against regex denial-of-service.
