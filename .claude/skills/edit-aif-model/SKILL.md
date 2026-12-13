# Edit Active Inference Model Skill

Workflow and guardrails for modifying the Level 1c Active Inference physics, VFE equations, constants, parameters, or WebGPU compute kernels in this repository.

## 1. Pick the Minimum Touchpoint Path

Read [`docs/editing-level1c-model.md`](../../../docs/editing-level1c-model.md) for full recipes.

- **Formula tweak (`1 file`):** Edit `LEVEL1C_TERMS` in `spirit-realm/src/models/level1cModel.ts`. MathML/LaTeX, `Tape` AD (`adEnv.ts`), CPU JS (`integrators.ts`), Exact-Dense WGSL (`exactDenseShaders.ts`), and 1M Spatial-Hash WGSL (`level1cShaders.ts`) regenerate automatically.
- **Constant tweak (`1 file`):** Edit `spirit-realm/src/models/level1c/constants.ts`. Both `term.constants` and `WGSL_LEVEL1C_CONSTANTS` in `spirit-realm/src/gpu/simUniforms.ts` sync automatically.
- **New `scope: "local" | "peer" | "body" | "sites"` term (`1 file`):** Add `exprTerm({ id, label, scope, zeroGuard?, constants?, formula })` to `LEVEL1C_TERMS` and register it in `buildLevel1cEnergy()`. Provided it only uses mapped symbols (`LEVEL1C_ENV_SCHEMA`), CPU dense/sparse loops (`integrators.ts`, via `compileClosedFormJS` / `compileDomainTermJS`) and both WebGPU shaders (`exactDenseShaders.ts`, `level1cShaders.ts`, via `emitClosedFormBlock` / `emitDomainLoopBlock`) compile single-domain `sum` and `logSumExp` terms (plus outer local factors and residuals) automatically.
- **New `scope: "field"` (multi-pass grid PDE) term:** Add to `LEVEL1C_TERMS` + `buildLevel1cEnergy()`, bind any new symbols in `spirit-realm/src/models/level1c/adEnv.ts`, and splice `compileClosedFormJS` / `emitClosedFormBlock` (using `extractAggSummand`, `findAggBody`, `extractNonAggResidual`, `extractLetBinding`, `extractLetBody`, `unwrapLet` from `packages/aif-ts/src/math/compileExpr.ts`) into `integrators.ts`, `exactDenseShaders.ts`, and `level1cShaders.ts`.
- **New parameter + uniform:** Update `constants.ts`, `spirit-realm/src/data/level1cSchema.json`, `stateFactory.ts`, `adEnv.ts`, append to `SIM_UNIFORM_FLOAT_FIELDS` in `spirit-realm/src/gpu/simUniforms.ts` (never reorder existing entries), pass in `packSimUniformFloats(...)` in `WebGpuLevel1cEngine.ts`, and reference via `SIM_UNIFORM_WGSL.<name>`.

## 2. Hard Invariants (Never Violate)

1. **Zero `../engine/*` imports** inside `spirit-realm/src/models/`, `src/gpu/`, `src/ui/`, `src/levels/`, and `src/lab/`.
2. **Exact analytical gradients `< 1e-6` vs central FD:** Do not introduce non-variational force grafts (`T3_GRAFT_DEBT` must remain `0` on `Level1cModel`). Keep `[...]_+^p` powers at `p >= 2` for continuous derivatives.
3. **Zero `pow(` in WGSL:** Keep exponents on compound expressions as small positive integers (`^2`, `^3`, `^4`) so `compileExpr.ts` expands multiplications cleanly. Give every spliced WGSL block a unique `tempPrefix`.
4. **Separate data from logic:** Put new presets, coordinates, and parameter UI metadata in `spirit-realm/src/data/*.json`, never hardcoded in physics loops.
5. **Dual-dispatch GPU note:** Every GPU physics change must update BOTH `exactDenseShaders.ts` (`<= 1k` agents, `exactDense` path) and `level1cShaders.ts` (`>= 10k` agents, spatial-hash path).

## 3. Error & Diagnostic Standards

When extending the DSL, schemas, compilers, or model bindings:

1. **Fail as early as possible:** Prefer TypeScript compile time (`Record<Union, ...>`) > module import (`envSchema`, `assertAllTermsHandled`) > runtime constructor > frame loop.
2. **Answer 3 things in every framework error:** *where* (`[file :: termId]` via `context:` / `envLabel`), *what mismatched* (plus `suggestSimilarSymbols()` on name lookups), and *how to fix it* (exact file/symbol).
3. **No silent multi-backend fan-out:** Any spec consumed across backends (CPU, Exact-Dense GPU, Spatial-Hash GPU, UI) must enforce exhaustiveness (`assertAllTermsHandled`, `context:` on every `compileClosedFormJS`/`emitClosedFormBlock` call, or TS `Record`).
4. **Test the failure path:** Every new guardrail must include a negative unit test asserting the error names the offending item and fix hint.

## 4. Mandatory Verification Commands

Do NOT use `npm` or `npx` inside the sandbox (Corepack fails). Invoke local binaries directly:

```bash
# packages/aif-ts
./spirit-realm/node_modules/.bin/tsc -p packages/aif-ts/tsconfig.json --noEmit
./spirit-realm/node_modules/.bin/vitest run \
  packages/aif-ts/src/math/expr.test.ts \
  packages/aif-ts/src/math/compileExpr.test.ts \
  packages/aif-ts/src/dsl/autodiffTerm.test.ts

# spirit-realm
cd spirit-realm && \
  ./node_modules/.bin/tsc --noEmit && \
  ./node_modules/.bin/eslint src && \
  ./node_modules/.bin/vite build && \
  ./node_modules/.bin/vitest run
```

For shader or physics changes, hard-reload (`Cmd+R`) the running dev server (`http://localhost:5174/`) and verify both `1k` (exact-dense WebGPU) and `10k` (spatial-hash WebGPU) run smoothly with `0` console/WebGPU validation errors.
