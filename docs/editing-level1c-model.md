# Editing the Level 1c Active Inference Model

This guide explains **where equations, parameters, constants, and presets live** in Spirit Realm Level 1c, which files to touch for each kind of change, and how the single-source compiler keeps CPU, WebGPU, autodiff, and MathML UI in sync.

---

## Single-Source Pipeline at a Glance

```mermaid
flowchart LR
  TERMS["LEVEL1C_TERMS<br/>spirit-realm/src/models/level1cModel.ts"]
  CONSTS["Physical Constants & Params<br/>spirit-realm/src/models/level1c/constants.ts"]
  UNIF["Declarative Uniforms<br/>spirit-realm/src/gpu/simUniforms.ts"]

  TERMS -->|"exprTerm + Tape AD"| AD["verifyGradients &lt; 1e-6<br/>adEnv.ts"]
  TERMS -->|"Formatters"| UI["MathML / LaTeX / Unicode<br/>1c · Lab Inspector"]
  TERMS -->|"compileExpr.ts (JS)"| CPU["CPU Dense &amp; Sparse<br/>integrators.ts / worldField.ts"]
  TERMS -->|"compileExpr.ts (WGSL)"| GPU1["Exact-Dense WebGPU (24–1k)<br/>exactDenseShaders.ts"]
  TERMS -->|"compileExpr.ts (WGSL)"| GPU2["Spatial-Hash WebGPU (10k–1M)<br/>level1cShaders.ts"]

  CONSTS --> UNIF
  UNIF -->|"WGSL_SIM_UNIFORMS_STRUCT<br/>WGSL_LEVEL1C_CONSTANTS"| GPU1
  UNIF -->|"WGSL_SIM_UNIFORMS_STRUCT<br/>WGSL_LEVEL1C_CONSTANTS"| GPU2
  UNIF -->|"packSimUniformFloats"| ENGINE["WebGpuLevel1cEngine.ts"]
```

### Layer Boundary Rule

Modules under `spirit-realm/src/models/`, `spirit-realm/src/gpu/`, `spirit-realm/src/ui/`, `spirit-realm/src/levels/`, and `spirit-realm/src/lab/` must **never** import from `../engine/*`. All physics belongs in `spirit-realm/src/models/level1c*` and `@active-inference/aif-ts` (`packages/aif-ts/src/`).

---

## Quick Decision Matrix: Which Files Do I Touch?

| Task | Files to edit | Automatically synced |
|---|---|---|
| **Tweak an existing VFE formula** *(same symbols)* | [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts) (`LEVEL1C_TERMS`) | MathML, `Tape` AD, CPU JS, Exact-Dense WGSL, Spatial-Hash WGSL |
| **Tweak a numerical constant** *(`Z0`, `BODY_K`, `BETA_OCC`, `RING_R0`, ...)* | [`constants.ts`](../spirit-realm/src/models/level1c/constants.ts) | CPU JS, `exprTerm.constants`, and WGSL (`WGSL_LEVEL1C_CONSTANTS`) |
| **Add a new `scope: "local"` term** *(using existing symbols)* | [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts) (+ `formulaRatchet.test.ts` LOO expectation if needed) | Provenance card, `verifyGradients()`, CPU dense/sparse loops, and both WebGPU shaders |
| **Add a new `peer` / `body` / `field` term** | [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts), [`adEnv.ts`](../spirit-realm/src/models/level1c/adEnv.ts) *(if new symbols)*, [`integrators.ts`](../spirit-realm/src/models/level1c/integrators.ts), [`exactDenseShaders.ts`](../spirit-realm/src/gpu/exactDenseShaders.ts), [`level1cShaders.ts`](../spirit-realm/src/gpu/level1cShaders.ts) | Symbolic derivatives & CSE inside each extracted inner kernel |
| **Add a new parameter / slider** | [`constants.ts`](../spirit-realm/src/models/level1c/constants.ts), [`level1cSchema.json`](../spirit-realm/src/data/level1cSchema.json), [`stateFactory.ts`](../spirit-realm/src/models/level1c/stateFactory.ts), [`adEnv.ts`](../spirit-realm/src/models/level1c/adEnv.ts), [`simUniforms.ts`](../spirit-realm/src/gpu/simUniforms.ts), [`WebGpuLevel1cEngine.ts`](../spirit-realm/src/gpu/WebGpuLevel1cEngine.ts), + shaders / public adapter | `1c · Lab` schema slider, `SimUniforms` WGSL struct & `f32` byte offsets |
| **Add or adjust presets / layouts** | [`didacticPresets.json`](../spirit-realm/src/data/didacticPresets.json), [`level1cPresets.json`](../spirit-realm/src/data/level1cPresets.json), [`level1cLayouts.json`](../spirit-realm/src/data/level1cLayouts.json) | Public `Spirit Realm` & `1c · Lab` preset pills |

---

## Step-by-Step Recipes

### 1. Tweaking an Existing Equation (`1 file`)

Edit the `formula` string (and optional `constants`) inside `LEVEL1C_TERMS` in [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts).

- Keep any new `constants` used in `formula` declared in `constants: { ... }` (`createExprTermFactory` throws on unused constants and automatically computes `dof`).
- Supported math builtins (`packages/aif-ts/src/math/expr.ts` + `compileExpr.ts`):
  - Arithmetic & vector norms: `+`, `-`, `*`, `/`, integer `^`, `[x]_+` (`posPart`), `||v||`, `||v||^2`, `v.x`, `v.y`
  - Differentiable functions: `sq`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `sigmoid`, `softplus`, `logCosh`, `welsch`, `kl(w, ell)`
  - Non-differentiated parameter clamp: `clamp(x, lo, hi)`
  - For WGSL compatibility, keep exponents on non-trivial subexpressions as small positive integers (`^2`, `^3`, `^4`) so [`compileExpr.ts`](../packages/aif-ts/src/math/compileExpr.ts) emits multiplications with zero `pow(` calls, and only apply `[...]_+^p` with `p >= 2` so gradients remain continuous.

### 2. Tweaking a Physics Constant (`1 file`)

Edit [`constants.ts`](../spirit-realm/src/models/level1c/constants.ts).

- Constants passed via `LEVEL1C_TERMS.*.constants` (`RING_R0`, `BIN_M`, `BIN_K`, `SPEED_WELL_K`, `ARENA_K`, `BELIEF_BOUND_R`, `BELIEF_BOUND_K`, `Z0`, `BETA_OCC`, `OCC_EPS_D2`, etc.) are substituted straight into compiled JS & WGSL.
- Constants used in shader helpers (`Z0`, `INV_Z0`, `SIGMA_REF2`, `LEVEL1C_MIN_SIG2`, `LEVEL1C_MAX_SIG2`, `BODY_K`, `SPACE_K`, `GATE_LOGIT_MIN`, `GATE_LOGIT_MAX`, `BETA_OCC`, `OCC_EPS_D2`, `PRIOR_LOGIT_BIAS`) are interpolated directly into WGSL via `WGSL_LEVEL1C_CONSTANTS` in [`simUniforms.ts`](../spirit-realm/src/gpu/simUniforms.ts).

### 3. Adding a New Single-Agent Local Term (`1 file`)

Any single-agent term (no `sum(...)` over peers/cells) can be added in [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts) alone as long as it uses already-mapped symbols (`b_i`, `b0_i`, `s_i`, `v_i`, `x_i`, `g_i`, `ell_g0`, `pi_self`, `pi_auth`, `k_ring`, `g_bin`, `v_pref`, `kappa_g`, `pi_w`, `pi_c`, `pi_bms`, `c_0`, `E_out`, `A_aim`, `E_pref`, `kappa_E`, `gamma_w`, `w_soc`, `R_arena`, `r_body`):

1. Add the `exprTerm({ id, label, scope: "local", zeroGuard?, constants?, formula })` entry to `LEVEL1C_TERMS`.
2. Add `LEVEL1C_TERMS.<your_term>` to the appropriate tier array (`inference`, `world`, or `priors`) inside `buildLevel1cEnergy()`.
3. Notice `scope: "local"` causes:
   - [`integrators.ts`](../spirit-realm/src/models/level1c/integrators.ts) to compile & run both primal energy and Float64 JS gradients in dense and sparse CPU loops,
   - [`exactDenseShaders.ts`](../spirit-realm/src/gpu/exactDenseShaders.ts) to splice derived `f32` WGSL into `EXACT_DENSE_LOCAL_TERMS_WGSL`,
   - [`level1cShaders.ts`](../spirit-realm/src/gpu/level1cShaders.ts) to partition by `v_pref` dependency and splice derived `f32` WGSL into `STEP_AGENTS_WGSL`.
4. To skip zero-weight computation cleanly at runtime, set `zeroGuard: "<param_symbol>"` (e.g. `zeroGuard: "k_ring"`).

### 4. Adding a New Pairwise (`peer`/`body`) or Field Term

Sum/field loops are currently wired per domain (`"peers"`, `"nearbyBodies"`, `"cells"`, `"workCells"`, `"occPeers"`, `"influencedPeers"`, `"sites"`):

1. Define the `exprTerm` in [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts) with `scope: "peer" | "body" | "field"` and place it in `buildLevel1cEnergy()`.
2. If you introduce new variables/domains, bind them inside `createEnv()` in [`adEnv.ts`](../spirit-realm/src/models/level1c/adEnv.ts) (if it needs a new coordinate gradient, add it to `scatterGrad()`).
3. Use the AST extractors from [`compileExpr.ts`](../packages/aif-ts/src/math/compileExpr.ts) (`extractAggSummand`, `findAggBody`, `extractNonAggResidual`, `extractLetBinding`, `extractLetBody`, `unwrapLet`) to compile the inner kernel inside:
   - [`integrators.ts`](../spirit-realm/src/models/level1c/integrators.ts) (both `integrateDenseSubstep` and `integrateSparseStep`)
   - [`exactDenseShaders.ts`](../spirit-realm/src/gpu/exactDenseShaders.ts)
   - [`level1cShaders.ts`](../spirit-realm/src/gpu/level1cShaders.ts)

### 5. Adding a New Parameter & Slider

1. Add the field & default value to `Level1cParams` and `DEFAULT_LEVEL1C_PARAMS` in [`constants.ts`](../spirit-realm/src/models/level1c/constants.ts).
2. Declare its UI metadata in [`level1cSchema.json`](../spirit-realm/src/data/level1cSchema.json) (`1c · Lab` renders its slider automatically).
3. If per-agent overrides apply, mirror in `Level1cAgentState`/`Level1cAgentOverrides` and [`stateFactory.ts`](../spirit-realm/src/models/level1c/stateFactory.ts).
4. Expose the symbol in [`adEnv.ts`](../spirit-realm/src/models/level1c/adEnv.ts) (`scalars`) and in the local symbol maps in `integrators.ts`, `exactDenseShaders.ts`, and `level1cShaders.ts` if local terms reference it.
5. Append the field name to `SIM_UNIFORM_FLOAT_FIELDS` in [`simUniforms.ts`](../spirit-realm/src/gpu/simUniforms.ts) — `SIM_UNIFORM_BYTES`, `WGSL_SIM_UNIFORMS_STRUCT`, `SIM_UNIFORM_INDEX`, and `SIM_UNIFORM_WGSL.<yourParam>` update automatically — then pass it in `packSimUniformFloats(...)` inside [`WebGpuLevel1cEngine.ts`](../spirit-realm/src/gpu/WebGpuLevel1cEngine.ts). *(Tip: append to the end of `SIM_UNIFORM_FLOAT_FIELDS` to avoid shifting existing uniform slots in tests.)*
6. To expose it in the public **Spirit Realm** UI, wire it in [`level1cDidacticAdapter.ts`](../spirit-realm/src/models/level1cDidacticAdapter.ts), [`Controls.tsx`](../spirit-realm/src/ui/Controls.tsx), and [`SelectionDock.tsx`](../spirit-realm/src/ui/SelectionDock.tsx).

---

## Current Boundaries (Still Imperative)

Three pieces still live outside `LEVEL1C_TERMS` across CPU & GPU backends:

1. **Gradient-descent update rates, step clamps, and agent packing** (`Agent` is 4 tightly packed `vec4<f32>` in WGSL — 64 bytes with zero spare floats).
2. **Quasistatic Laplace posterior variance `sigma2`** (tracked as `laplaceVarianceAux` provenance with `exactGrad: false`).
3. **Opt-in `Needs` resource ecology & vitality state** — foraging forces and epistemic gate drive live in `LEVEL1C_TERMS.needs_foraging` (auto-compiled across Tape AD, MathML, CPU dense/sparse, Exact-Dense WGSL, and 10k–1M Spatial-Hash WGSL), leaving only external resource-site energy dynamics (`stepResourceSites` in [`level1cNeeds.ts`](../spirit-realm/src/models/level1cNeeds.ts)) and metabolic `vitality` integration outside `LEVEL1C_TERMS`.

---

## Built-in Guardrails & Diagnostics

The framework validates incomplete or mismatched edits early with targeted error messages:

- **Import-time symbol & domain validation (`envSchema`)**: [`adEnv.ts`](../spirit-realm/src/models/level1c/adEnv.ts) declares `LEVEL1C_ENV_SCHEMA`, so unbound symbols, scalar/vector type errors, or unknown domains fail immediately on module load (even inside empty domains) with close-match suggestions and fix locations.
- **Compiler diagnostics (`compileExpr.ts`)**: Missing `symbolMap` entries report the offending backend/term `context` plus closest symbol suggestions, and unintended non-integer WGSL exponents (`pow(`) throw at compile time unless `allowWgslPow: true` is set.
- **Cross-backend term exhaustiveness (`assertAllTermsHandled`)**: [`level1cModel.ts`](../spirit-realm/src/models/level1cModel.ts), [`integrators.ts`](../spirit-realm/src/models/level1c/integrators.ts), [`exactDenseShaders.ts`](../spirit-realm/src/gpu/exactDenseShaders.ts), and [`level1cShaders.ts`](../spirit-realm/src/gpu/level1cShaders.ts) assert that every registered term is handled (or tagged `scope: "local"`) so CPU and GPU backends never drift silently.
- **Compile-time uniform exhaustiveness (`simUniforms.ts`)**: Adding an entry to `SIM_UNIFORM_FLOAT_FIELDS` causes a TypeScript error in [`WebGpuLevel1cEngine.ts`](../spirit-realm/src/gpu/WebGpuLevel1cEngine.ts) until `packSimUniformFloats(...)` packs it.

---

## Verification Gate

Always run local workspace binaries directly (never `npx`/`npm`, which invoke Corepack outside the workspace):

```bash
# 1. aif-ts compiler & math tests (from repo root)
./spirit-realm/node_modules/.bin/tsc -p packages/aif-ts/tsconfig.json --noEmit
./spirit-realm/node_modules/.bin/vitest run \
  packages/aif-ts/src/math/expr.test.ts \
  packages/aif-ts/src/math/compileExpr.test.ts \
  packages/aif-ts/src/dsl/autodiffTerm.test.ts

# 2. Spirit Realm types, lint, build & all unit/ratchet/GPU tests
cd spirit-realm
./node_modules/.bin/tsc --noEmit
./node_modules/.bin/eslint src
./node_modules/.bin/vite build
./node_modules/.bin/vitest run
```

When verifying GPU changes live in Chrome, always perform a **hard reload** (`Cmd+R`), test both `1k` (exact-dense WebGPU) and `10k` (spatial-hash WebGPU), trigger presets/`Shock`, and confirm `0` console/WebGPU validation errors.
