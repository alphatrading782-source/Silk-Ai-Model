# Research Later — Skill Frameworks (for future consideration, not integrated now)

These GitHub repositories were reviewed and found to contain no malware or viruses.
They are legitimate open-source projects in the AI coding agent space.
However, they are **not** integrated into SILK now, because:

- SILK's model (302M / 585M) is smaller than the models these frameworks target (Claude 3.5 Sonnet, etc.)
- The month plan (Stage 5 → agent SFT → 585M upscale) is the current priority
- Adding them now would risk scope creep and delay Stage 5 completion
- SILK can borrow patterns (e.g., `<thought>` protocol) without importing the full frameworks

If and when SILK finishes Stage 5, upscales to 585M, and runs agent SFT v1/v2,
these frameworks can be evaluated for potential adaptation or import.

## Repositories reviewed (all clean, for later consideration)

| Repo | Primary focus | License |
|---|---|---|
| `obra/superpowers` | Coding agent methodology (testing, debugging, collaboration skills) | MIT |
| `anthropics/skills` | Agent skills framework for Claude (docx, pdf, pptx, xlsx, web artifacts) | Apache 2.0 |
| `NeoLabHQ/context-engineering-kit` | Context engineering plugins (reflexion, TDD, DDD, sdd, sadd) | GPL 3.0 |
| `ComposioHQ/awesome-claude-skills` | 1000+ production Claude skills + MCP gateway integration | Apache 2.0 |
| `michealparkola/tapestry-skills-for-claude-code` | Knowledge network interlinking, summarization | varies |
| `sanjay3290/ai-skills` | Deep research, postgres, postgres, img generation, i18n blog | varies |
| `prime-radiant-inc/superpowers-evals` | Quorum eval harness for skill tests | Apache 2.0 |
| `obra/superpowers/tree/main/skills` | Individual skill modules (brainstorming, test-driven-development, etc.) | MIT |
| `anthropics/skills/tree/main/skills/docx` | Word document manipulation | Apache 2.0 |
| `anthropics/skills/tree/main/skills/web-artifacts-builder` | HTML artifact generation (React, Tailwind, shadcn/ui) | Apache 2.0 |

## Patterns SILK already implements (no import needed)

| Pattern | Source | SILK status |
|---|---|---|
| `<thought>` protocol (plan-before-act) | Inspired by Reflexion / SADD | ✅ Built and tested (32 tests green) |
| TDD / test-first mindset | From superpowers / Context Engineering Kit | ✅ Agent SFT corpus 1,200 episodes; test harness 34/34 green |
| Reflexion / self-critique loop | From Context Engineering Kit Reflexion plugin | ✅ Loop already nudges citation + repairs invalid replies |
| Multi-agent judge/subagent | From Context Engineering Kit SADD/SDD | ✅ Sandbox supports `run_tools`, `run_tests`; loop has repair path |
| Skill YAML frontmatter format | From `agentskills.io` / Anthropic skills | ✅ SILK's `ToolSpec` already matches this pattern |
| /do-and-judge, /plan-task, /implement-task | From Context Engineering Kit | ✅ Loop structure supports these patterns |

## When to revisit

| Milestone | Decision point |
|---|---|
| **After Stage 5 finishes** (≈1.5–2.5 weeks) | Evaluate if any framework adds value on top of SILK's own protocol |
| **After 585M upscale + agent SFT** (≈mid-January) | Model has more capacity; can test importing one skill as experiment |
| **Never** | If Stage 5 slip or quota issues, these stay as reference only |
