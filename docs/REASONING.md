# SILK reasoning architecture (v0.2)

## Objective

This milestone introduces a SILK-owned reasoning controller. It makes the reasoning process explicit, bounded, inspectable, and testable rather than relying on one unstructured model response.

## Three-stage pipeline

1. **Analysis** turns the user's objective into a compact representation: known facts, assumptions, unknowns, proposed approach, and success criteria.
2. **Critique** checks the representation for gaps, contradictions, unsupported assumptions, and risk. It returns one of four verdicts: accept, revise, needs_input, or blocked.
3. **Synthesis** produces the user-facing answer, a concise reasoning summary, assumptions, uncertainties, and suggested verification checks.

The controller validates the exact JSON schema at each stage. Invalid output stops the pipeline with a ReasoningError. Goal size, list sizes, and field sizes are bounded.

## Important distinction

The pipeline saves structured decision artefacts, not hidden chain-of-thought. A reasoning summary is an explanation of the result, not a transcript of private internal reasoning. The critique stage uses the same configured model adapter; it is not an independent model or proof that facts are true. The result always reports verification_status as not_verified because suggested checks have not been executed.

## Result statuses

- ready: the critique accepted or requested revision of the approach and synthesis completed.
- needs_input: the critique identified essential missing information.
- blocked: the critique judged the requested objective unsupported for this pipeline.

ready means the reasoning response was assembled. It does not mean the answer has been independently verified or the user's real-world goal has been completed.

## Local inference

The default model backend is Ollama on the loopback interface. SILK sends requests to the local Ollama chat endpoint and rejects non-loopback addresses. The local model generates language; SILK owns the stage sequence, schemas, validation, status mapping, and decision artefact format.

## Next research steps

- Add deterministic reasoning benchmarks with answer keys and repeat trials.
- Add a separate verifier that can run deterministic checks or independent tools.
- Measure model performance on each stage under the same local hardware and context budgets.
- Experiment with SILK-trained small models only after defining datasets, data rights, evaluation splits, compute limits, and reproducibility requirements.
- Keep every claimed capability tied to tests and published evaluation results.
