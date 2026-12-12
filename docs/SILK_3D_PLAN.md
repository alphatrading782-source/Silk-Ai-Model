# SILK Studio — 3D websites, apps, and 3D games

Goal: SILK should be able to **build and verify** interactive 3D projects locally —
three.js websites, small desktop/web apps, and Godot/three.js 3D games — using real
3D software (Blender, Godot, glTF tooling) through the same sandboxed agent
harness, with no cloud services.

Status: plan. Depends on the agent harness (`docs/SILK_AGENT_PLAN.md`) and the
Stage-5/6 base model.

---

## 1. Reality check (read this first)

"Powerful" here means **a junior technical artist who follows templates, writes
scene code, fixes build errors, and verifies with renders** — not a from-scratch
AAA studio.

| Capability | 585M + Studio harness | 1B (if we ever get there) |
|---|---|---|
| three.js scene from a spec (orbit, lighting, GLB viewer) | **yes**, 60–80% first try | yes, cleaner |
| Procedural low-poly asset generator (Blender Python) | **yes** for primitive/parametric shapes | yes, more variety |
| Small 3D game loop (collect, avoid, score) | **yes**, template + rules | yes |
| Multi-screen 3D website with UI | partial, template-driven | better |
| "Make me a photoreal forest" | **no** (needs diffusion/asset models) | no |
| Full Unity/Unreal project | **no** (licence/size/GPU) | no |
| 3D model from a text prompt | **no** — use procedural + CC0 asset libraries | maybe small mesh model |

The honest win: **a local 3D prototyper**. Give it a spec, it produces a running
project, a screenshot, and a list of what it verified — in minutes, offline.

---

## 2. What "SILK Studio" is

A mode of the same agent CLI, not a separate product:

```
silk-studio "make a 3D landing page: low-poly island, orbiting camera, day/night toggle"
silk-studio --kind game "top-down 3D maze, WASD, collect 5 coins, win screen"
silk-studio --kind app  "todo app with a 3D animated header"
silk-studio --kind asset "low-poly medieval tower, export GLB + preview render"
```

Four project kinds, each with a **working template**, a **contract**, and a
**verification ladder**:

| Kind | Runtime | Build/verify | Preview |
|---|---|---|---|
| `web3d` | three.js + Vite + TypeScript | `npm run build`, headless Chromium, scene assertions | screenshot PNG + live URL |
| `app` | Vite PWA or pywebview desktop | build + Playwright e2e | screenshot + e2e report |
| `game` | Godot 4 headless **or** three.js | headless import + scripted scene tests | screenshot + test log |
| `asset` | Blender `bpy` headless | GLB export + `gltf-validator` + render | turntable PNG |

Everything runs on the user's machine (or a Kaggle CPU notebook); no GPU is
required for verification.

---

## 3. Architecture additions

```
silk/studio/
  templates/
    web3d-basic/        # vite + three + orbit + ground + sky + HUD hook
    web3d-gallery/      # GLB viewer + hotspots + camera paths
    app-pwa/            # vite + react-lite + 3D header canvas
    game-godot/         # Godot 4 min 3D project + test scene + CI script
    game-web/           # three.js game loop, fixed-timestep, deterministic sim
    asset-blender/      # bpy script skeleton: build → stats → GLB → render
  contracts.py          # per-kind required files, scene schema, acceptance rules
  build.py              # detect toolchain, run build with timeouts, parse errors
  preview.py            # static server, screenshot, pixel stats, diff vs previous
  scenecheck.py         # window.__SILK_SCENE assertions (counts, camera, time)
  blender.py            # headless bpy runner, GLB validation, render checks
  godot.py              # headless import/run, GDScript `--check-only`, test scenes
  assets.py             # CC0 asset registry, import/licence checks, thumbnail cache
  report.py             # artifact report: files, tests, screenshots, warnings
```

The Studio layer reuses: `protocol.py` (tool format), `sandbox.py` (paths,
allowlist, timeouts), `policy.py` (risk, approvals, undo), `verify.py` (evidence),
`index.py` (repo map), `state.py` (resume), `retry.py` (error feedback).

### 3.1 Template-first generation

Small models succeed with **scaffolds + parameters**, not blank files. Each
template ships with:

- a pinned `package.json` / `project.godot` that already builds;
- a `SPEC.md` describing the contract (what must exist, what must be true);
- `window.__SILK_SCENE` (or `SceneProbe` for Godot) exposing counts, camera,
  material names, and sim state for assertions;
- 3–5 `examples/` variants the model can imitate.

The model writes **only the parts that vary**: scene setup, object graph,
controls, UI copy, game rules. That keeps the diff small and verifiable.

### 3.2 Artifact contract (example: `web3d`)

```
must exist:  index.html, src/main.ts, src/scene.ts, package.json, README.md
must build:  npm run build  (exit 0, no TS errors)
must run:    no console errors, no unhandled rejection in 5 s
scene probe: __SILK_SCENE = {objects: >=8, meshes: >=5, lights: >=1, camera: "PerspectiveCamera"}
visual:      screenshot 1280x720, non-blank, coverage 15–95%, not one flat colour
assets:      every imported GLB/texture exists and is < 20 MB
```

Failing any check sends the **exact error** back to the model (max 3 attempts),
which is where most of the quality comes from.

### 3.3 Verification ladder

| Level | Check | Cost |
|---|---|---|
| L0 | syntax / TS / GDScript parse | <2 s |
| L1 | build succeeds, imports resolve | 5–30 s |
| L2 | runtime: no console errors, scene probe assertions | 5–15 s |
| L3 | render: screenshot non-blank, framing, colour histogram | 2–5 s |
| L4 | interaction: click/keys via Playwright, game state changes | 10–30 s |
| L5 | asset: GLB valid, tri/vertex budget, materials, textures | 1–5 s |

"Done" requires L0–L3 (+L4 for `game`/`app`, +L5 for `asset`). The final answer
quotes the commands and results — same evidence rule as code tasks.

### 3.4 Preview loop for the user

- `silk-studio` starts a local server and prints `http://127.0.0.1:<port>`.
- Every successful iteration saves `preview/iter_N.png` + `report.md`.
- The user can say "move the camera higher" and SILK edits the diff, rebuilds,
  re-renders, and shows the new screenshot — the fastest feedback loop we can
  offer without a vision model.

Optional later: a local screenshot critic (CLIP-style embedding of "is this a
coherent 3D scene?") — only after the deterministic checks are solid.

---

## 4. Kits and real 3D software

| Kit | Tools | Notes |
|---|---|---|
| `web3d` | `scaffold`, `npm_install` (pinned lockfile only), `build`, `serve`, `screenshot`, `scene_probe` | Node 20+, Playwright Chromium pinned offline |
| `blender` | `bpy_run`, `export_glb`, `render`, `mesh_stats`, `validate_glb` | Blender 4.x LTS, `--factory-startup --disable-autoexec`, CPU render/Workbench |
| `godot` | `godot_import`, `godot_check`, `godot_test`, `godot_run_headless` | Godot 4.x headless; no editor GUI needed |
| `gltf` | `validate`, `inspect`, `optimize` (gltf-transform) | Khronos validator + stats |
| `assets` | `search_cc0`, `import_asset`, `thumbnail`, `licence_check` | local CC0 index (Kenney, Poly Haven, Quaternius), checksum + licence file |
| `app` | `scaffold_app`, `build`, `e2e`, `package` | PWA first; pywebview packaging optional |
| `shader` | `compile_glsl`, `check_uniforms` | glslangValidator; no Shadertoy (licence) |

Sandbox rules for these kits:

- Pinned tool versions; **no arbitrary `npm install`** — only packages already in
  the lockfile or an approved allowlist.
- Blender scripts run with autoexec disabled, no `subprocess`, no network; file
  access confined to the project + `assets/`.
- Godot runs headless with a 60 s cap; no editor plugins.
- Builds/screenshots capped at 5 min, 2 GB RAM, one at a time.
- Asset imports record licence + source URL; anything unknown is rejected.

---

## 5. Project templates

### 5.1 `web3d-basic`
- Vite + TypeScript + three.js, renderer with ACES tone mapping, shadows.
- `scene.ts` builds: sky (gradient shader), ground (procedural material), props.
- OrbitControls + simple HUD + `day/night` uniform hook.
- Probe reports object/mesh/light counts and camera pose.
- **Model tasks**: add props, change palette, add a GLB, add hotspots, add a
  toggle button, tune lighting.

### 5.2 `web3d-gallery`
- GLB loader + camera path + hotspot labels + loading state.
- Probe reports loaded model names, animation clips, bounding boxes.
- **Model tasks**: swap models, add rooms, add info panels, add transitions.

### 5.3 `app-pwa`
- Vite + tiny reactive UI lib + a 3D header canvas + localStorage persistence.
- Playwright e2e: add item → reload → item persists; 3D canvas renders.
- **Model tasks**: add screens, forms, validation, theme, 3D header variations.

### 5.4 `game-godot`
- Godot 4 3D min project: player (CharacterBody3D), camera rig, collectibles,
  score UI, win/lose states.
- `tests/test_scene.gd`: loads the level, asserts spawn points, simulates 120
  physics ticks, asserts score changes, checks no orphan nodes.
- **Model tasks**: new level layout, new pickup type, timer, enemy patrol,
  HUD, sounds (CC0), win screen.

### 5.5 `game-web`
- three.js game loop with fixed timestep (1/60), deterministic seed, simple
  physics (AABB/sphere), input map, score/state machine.
- Headless test: run the simulation for N ticks in Node, assert final state.
- **Model tasks**: maze layout, coins, hazards, timer, HUD, restart, difficulty.

### 5.6 `asset-blender`
- `build.py`: parametric mesh (tower, crate, tree, rock), materials, UVs,
  optimize, export GLB, print JSON stats, render 512² Workbench preview.
- Checks: GLB valid, tris within budget, no non-manifold for closed assets,
  preview non-blank, object fills 20–80% of frame.
- **Model tasks**: dimensions, style knobs (low-poly/high-poly), extra parts,
  material palettes, export variants.

---

## 6. Data plan (3D-specific SFT)

Target: **12–15M tokens**, 2 epochs, on top of the agent SFT corpus.

| Source | Tokens | Licence | What it teaches |
|---|---|---|---|
| Synthetic Studio episodes (ours) | 6M | ours | the whole loop: spec → scaffold → edit → build → fix → screenshot |
| three.js / babylon.js examples + docs (sampled, rewritten) | 2.5M | MIT / Apache-2.0 | scene graphs, materials, controls, loaders |
| MDN / webgl fundamentals code samples | 1.5M | CC0 / MIT | WebGL basics, canvas, shaders |
| Godot demo projects (GDScript, 3D subset) | 2M | MIT | nodes, signals, physics, UI |
| Blender Python recipes (ours + permissive snippets) | 1.5M | ours/MIT | bpy object creation, modifiers, export |
| glTF structure samples + validators docs | 0.5M | Khronos (permissive) | asset formats, PBR fields |
| Failure→fix pairs (black render, missing light, broken import, TS errors) | 1M | ours | recovery, the highest-value skill |

Explicitly **excluded**: Shadertoy (NC), GPL addons (licence contamination),
ripped game assets, anything without a clear licence.

### 6.1 Synthetic episode generator (Studio edition)

Deterministic, no teacher model:

1. Pick a template + a seed.
2. Generate a task from a recipe with a known-good reference solution
   (e.g., "add 12 palm trees in a ring, radius 18, heights 4–7").
3. Execute the **reference** solution through the real harness; record build
   logs, probe output, screenshot stats, and the final diff.
4. Inject 1–2 realistic faults (missing light, wrong import path, NaN scale,
   unlit material, camera inside mesh) and record the failing check + the fix.
5. Emit one packed episode (spec → plan → tool calls → observations → final).

Target 10–14k episodes, 4–10 steps each, context 2048, observations masked from
the loss. **30% are failure→fix** (the screenshot/console feedback is the teacher).

### 6.2 Curriculum

1. Parameter tweaks in a working scene (easiest).
2. Add one object/prop with a contract.
3. Add a control or UI element.
4. Add a game rule + test.
5. Multi-file change (scene + UI + assets).
6. Fix a broken project from the error log alone.

Promote only when the previous tier passes on held-out seeds.

---

## 7. Training plan

### 7.1 Prerequisite: the bigger base

`docs/STAGE6_PLAN.md`: 585M depth-upscaled base + ~1.5B continued tokens, then a
code anneal. Studio quality is capped by the base; 300M can do the easy tiers.

### 7.2 Studio SFT

| Setting | Value |
|---|---|
| Start | Stage-6 base (post-anneal) |
| Tokens | 12–15M × 2 epochs |
| Context | 2048 |
| Batch | 1 × accum 32 (65,536 tok/step) |
| Steps | ~450 |
| LR | 8e-5 → 8e-6 cosine, warmup 150 |
| GPU | **~1.5–2 h** |
| Save/eval | every 150 / 75 |

Two variants:

- **V1**: Studio data mixed into the full agent SFT (one generalist model).
- **V2**: Studio-only adapter/merge (a "3D specialist" 585M merged with the
  generalist via task arithmetic).

Pick by Studio benchmarks, not val loss.

### 7.3 Expert iteration for 3D

Sample 4 attempts per Studio task, run the L0–L3 ladder, keep the first passing
trace, retrain. Two rounds ≈ 8–10 GPU-h. Screenshot/probe checks are the reward;
no human labels.

### 7.4 Why small models can do this at all

Because the hard parts are **outside the weights**: the template already builds,
the probe already reports state, the checks already know what "correct" means.
The model only writes the 20–80 lines that vary — the same reason a junior dev
with a good scaffold ships faster than a senior dev with a blank page.

---

## 8. Evaluation (honest, reproducible)

24 Studio tasks (12 web3d, 4 app, 4 game, 4 asset), each in a fresh temp dir with
timeouts and hidden checks:

| Tier | Example | Pass = |
|---|---|---|
| E1 | "add 8 crates around the origin, shadows on" | build + probe counts + framing |
| E2 | "make a GLB viewer with 3 hotspots" | build + probe + interaction |
| E3 | "day/night toggle with smooth transition" | build + probe uniform + screenshot diff |
| E4 | "top-down maze with 5 coins and a win screen" | build + sim test + state assertions |
| E5 | "low-poly tower, 3 floors, export GLB < 5k tris" | GLB valid + stats + render |
| E6 | "fix this project: canvas is black" | build + non-blank render + root cause in report |

| Metric | 585M target | 300M target |
|---|---|---|
| E1–E2 pass rate | 60–75% | 35–50% |
| E3–E4 pass rate | 35–50% | 15–25% |
| E5 (asset) pass rate | 65–80% | 40–55% |
| Studio task success overall | **45–60%** | 25–35% |
| Build-error recovery (2nd attempt) | 60–75% | 40–55% |
| Median steps per success | 8–14 | 10–18 |
| Screenshot non-blank rate | >98% | >95% |

Also report: tokens/task, wall-clock, tool errors, and whether the user needed to
intervene. Store `bench/studio_report.md` per model version.

---

## 9. Roadmap

| Phase | Work | GPU | Dates |
|---|---|---|---|
| S0 | Studio templates + contracts + build/preview (CPU) | 0 | Dec 18–23 |
| S1 | Blender + glTF kits, asset registry (CPU) | 0 | Dec 20–26 |
| S2 | Godot headless kit + test-scene harness (CPU) | 0 | Dec 22–28 |
| S3 | 3D data conversion + episode generator (CPU) | 0 | Dec 24–31 |
| S4 | Studio SFT v1 on 300M (proves the loop) | ~2 h | Dec 27–28 |
| S5 | Stage-6 base 585M + code anneal (approved plan) | ~80 h | Dec 25–Jan 6 |
| S6 | Studio SFT on 585M (2 variants) + bench | ~4 h | Jan 7–8 |
| S7 | Expert iteration round 1 | ~10 h | Jan 9–11 |
| S8 | Release: chat + agent + studio, report | 0 | Jan 12 |

Total new GPU time: ~16 h (S4/S6/S7), plus Stage 6. Everything else is CPU work
that can run while the GPU jobs train.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| 585M still too weak for game logic | templates + fixed-timestep deterministic tests; ship E1–E3 reliably, E4 as stretch |
| Black/blank renders | explicit lighting contract, L3 pixel checks, failure→fix training |
| Toolchain drift (three/godot/blender versions) | pinned versions + lockfiles + version check at session start |
| `npm install` supply chain | lockfile-only installs, allowlist, offline cache, no postinstall scripts |
| Blender autoexec RCE | `--factory-startup --disable-autoexec`, sandboxed paths, no subprocess |
| Godot crash/hang | headless, 60 s cap, child process kill, no plugins |
| GPL/NC data contamination | licence filter at ingest; generated code built from our templates |
| Visual quality can't be judged automatically | deterministic checks + user preview loop; no fake "looks great" claims |
| Disk/CPU heavy builds | one build at a time, 2 GB cap, temp dirs pruned by policy (proposals only) |
| Scope creep to Unity/Unreal | explicit non-goal: licence, size, and GPU cost |

---

## 11. Non-goals

- No Unity, Unreal, or Maya (licensing, install size, GPU requirements).
- No photoreal text-to-3D (needs diffusion models we do not ship).
- No live internet asset scraping during training; only the offline CC0 registry.
- No auto-publishing; builds stay local unless the user exports.
- No claims of "AAA" or "studio-quality"; the benchmark table is the truth.

---

## 12. Deliverables

1. `silk/studio/` with 6 templates, contracts, build/preview/scene checks.
2. `silk/studio/blender.py`, `godot.py`, `assets.py`, `report.py`.
3. `silk/studio/tasks/` — 24-task benchmark with hidden checks.
4. `silk/studio/gen_episodes.py` — deterministic Studio episode generator.
5. `silk/studio/prepare_sft.py` — 3D corpus → token shards.
6. `kaggle/studio_sft/` — SFT kernel (2048 ctx, masked observations).
7. `silk-studio` CLI wired into the agent (`--kind web3d|app|game|asset`).
8. `docs/SILK_3D_PLAN.md` (this file) + `bench/studio_report.md`.
