/**
 * Static & Reference Verification Suite for the Level 1c WebGPU Engine
 * (`src/gpu/webgpuEngine.test.ts`).
 *
 * Verifies:
 *   1. Strict layer boundary: ZERO `../engine/*` imports anywhere in `src/gpu/`.
 *   2. WGSL shader structural integrity: all entry points, 16-byte struct alignment,
 *      `HASH_DIM` / `FIELD_DIM` constant parity, zero dynamic-indexed module `const` arrays.
 *   3. Uniform buffer packing from `DidacticControls` + `Level1cParams` (no NaNs, exact offsets).
 *   4. CPU reference test of the exact 2-level Blelloch exclusive prefix sum & spatial hash bounds.
 *   5. Population scaling geometry across 10k, 100k, and 1M agents.
 */

import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  DIDACTIC_PRESETS,
  didacticControlsToLevel1cPatch,
  type DidacticControls,
} from "../models/level1cDidacticAdapter.js";
import {
  DEFAULT_LEVEL1C_PARAMS,
  LEVEL1C_TERMS,
  type Level1cParams,
} from "../models/level1cModel.js";
import { emitDomainLoopBlock } from "../../../packages/aif-ts/src/math/compileExpr.js";
import { BETA_OCC, BODY_K, SPACE_K, Z0, computeArenaBounds } from "../models/level1c/constants.js";
import {
  SIM_UNIFORM_INDEX,
  SIM_UNIFORM_WGSL,
  WGSL_LEVEL1C_CONSTANTS,
} from "./simUniforms.js";
import {
  computeNeedsGridScale,
  createInitialResourceGrid,
  MAX_LOCAL_RESOURCE_PIXELS,
  NEEDS_EXACT_UNIFORM_BYTES,
  NEEDS_EXACT_UNIFORM_FLOATS,
  NEEDS_UNIFORM_BYTES,
  NEEDS_UNIFORM_FLOATS,
  packDenseNeedsUniforms,
  packNeedsUniforms,
  packTagVitality,
  recommendedResourceGridDim,
  RESOURCE_GRID_DIM,
  RESOURCE_GRID_EXACT_MAX_CELLS,
  RESOURCE_GRID_EXACT_MAX_DIM,
  RESOURCE_GRID_MAX_CELLS,
  RESOURCE_GRID_MAX_DIM,
  stepResourceGrid,
  unpackGroupTagCode,
  unpackTagVitality,
} from "../models/level1cNeeds.js";
import {
  DENSE_WG_SIZE,
  EXACT_DENSE_WGSL_SHADERS,
  EXACT_EDGE_SEGS_PER_AGENT,
  EXACT_ELL_DELTA_STRIDE_FLOATS,
  EXACT_ELL_MAX_UPDATES,
  EXACT_HASH_BUF_U32S,
  EXACT_HASH_DIM,
  EXACT_HASH_META_U32S,
  EXACT_HASH_SLOTS,
  EXACT_LARGE_EDGE_SEGS_PER_AGENT,
  EXACT_OVERRIDE_BYTES,
  EXACT_OVERRIDE_FLOATS,
  EXACT_PRE_BYTES,
  EXACT_PRE_FLOATS,
  EXACT_PRETELEM_PRE_OFFSET_VEC4,
  EXACT_PRETELEM_VEC4S_PRE,
  EXACT_PRETELEM_VEC4S_TELEM,
  EXACT_TELEM_BYTES,
  EXACT_TELEM_FLOATS,
  EXACT_TRAIL_LEN,
  EXACT_TRAIL_STRIDE_VEC2,
  MAX_EXACT_AGENTS,
} from "./exactDenseShaders.js";
import {
  AGENT_STRIDE_BYTES,
  AGENT_STRIDE_FLOATS,
  FIELD_ATOMIC_SCALE,
  FIELD_CELLS,
  FIELD_DIM,
  HASH_CELLS,
  HASH_DIM,
  LEVEL1C_WGSL_SHADERS,
  MAX_NEIGHBORS,
  PREFIX_BLOCKS,
  RENDER_UNIFORM_BYTES,
  RENDER_UNIFORM_FLOATS,
  SIM_FLAG_COMM_CUT,
  SIM_FLAG_ENV_SMOOTH,
  SIM_FLAG_ERRORS_ON,
  SIM_FLAG_LOOP_ENABLED,
  SIM_FLAG_PAINT_ACTIVE,
  SIM_FLAG_PATCH_ACTIVE,
  SIM_FLAG_RECORD_TRAIL,
  SIM_UNIFORM_BYTES,
  SIM_UNIFORM_FLOATS,
  SUBSAMPLE_COUNT,
  WG_SIZE,
} from "./level1cShaders.js";
import {
  MAX_EXTERNAL_GPU_AGENTS,
  MAX_EXTERNAL_GPU_EDGE_VERTS,
  buildInitialAgentsBuffer,
  computeExactGpuGeometry,
  computeGpuScaleGeometry,
  cpuReferenceTwoLevelPrefixSum,
  packRenderUniforms,
  packSimUniforms,
} from "./WebGpuLevel1cEngine.js";
import { isWebGpuSupported } from "./webgpuTypes.js";

const GPU_DIR = dirname(fileURLToPath(import.meta.url));

describe("WebGPU Level 1c Engine — Architecture, Shaders, Packing & Scaling", () => {
  it("enforces strict layer boundary: zero ../engine/* imports in src/gpu/", () => {
    const files = readdirSync(GPU_DIR).filter((f) => f.endsWith(".ts") || f.endsWith(".tsx"));
    expect(files.length).toBeGreaterThanOrEqual(3);
    for (const f of files) {
      const src = readFileSync(join(GPU_DIR, f), "utf8");
      expect(src, `${f} must never import from ../engine/*`).not.toMatch(/from\s+["']\.\.\/engine\//);
    }
  });

  it("validates WGSL shader entry points, constants, and 16-byte uniform/struct alignment", () => {
    // 16-byte WGSL uniform & storage struct alignment invariants
    expect(AGENT_STRIDE_BYTES % 16).toBe(0);
    expect(AGENT_STRIDE_BYTES).toBe(AGENT_STRIDE_FLOATS * 4);
    expect(SIM_UNIFORM_BYTES % 16).toBe(0);
    expect(SIM_UNIFORM_BYTES).toBe(SIM_UNIFORM_FLOATS * 4);
    expect(RENDER_UNIFORM_BYTES % 16).toBe(0);
    expect(RENDER_UNIFORM_BYTES).toBe(RENDER_UNIFORM_FLOATS * 4);

    // Spatial hash & field dimension invariants
    expect(HASH_DIM).toBe(128);
    expect(HASH_CELLS).toBe(16_384);
    expect(FIELD_DIM).toBe(64);
    expect(FIELD_CELLS).toBe(4_096);
    expect(PREFIX_BLOCKS).toBe(HASH_CELLS / WG_SIZE);
    expect(FIELD_ATOMIC_SCALE).toBe(1024);
    expect(MAX_NEIGHBORS).toBe(36);
    expect(SUBSAMPLE_COUNT).toBe(128);

    // Every required compute & render entry point exists
    expect(LEVEL1C_WGSL_SHADERS.clearHash).toContain("fn clear_hash(");
    expect(LEVEL1C_WGSL_SHADERS.countSplat).toContain("fn clear_and_count(");
    expect(LEVEL1C_WGSL_SHADERS.prefixSumLocal).toContain("fn prefix_sum_local(");
    expect(LEVEL1C_WGSL_SHADERS.prefixSumBlocks).toContain("fn prefix_sum_blocks(");
    expect(LEVEL1C_WGSL_SHADERS.prefixSumAdd).toContain("fn prefix_sum_add(");
    expect(LEVEL1C_WGSL_SHADERS.scatterSort).toContain("fn scatter_sort(");
    expect(LEVEL1C_WGSL_SHADERS.stepWorldField).toContain("fn step_world_field(");
    expect(LEVEL1C_WGSL_SHADERS.splatNeeds).toContain("fn splat_needs(");
    expect(LEVEL1C_WGSL_SHADERS.stepResourceGrid).toContain("fn step_resource_grid(");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("fn step_agents(");
    expect(LEVEL1C_WGSL_SHADERS.extractSubsample).toContain("fn extract_subsample(");
    expect(LEVEL1C_WGSL_SHADERS.renderField).toContain("fn vs_field(");
    expect(LEVEL1C_WGSL_SHADERS.renderField).toContain("fn fs_field(");
    expect(LEVEL1C_WGSL_SHADERS.renderEdges).toContain("fn vs_edges(");
    expect(LEVEL1C_WGSL_SHADERS.renderEdges).toContain("fn fs_edges(");
    expect(LEVEL1C_WGSL_SHADERS.renderAgents).toContain("fn vs_agents(");
    expect(LEVEL1C_WGSL_SHADERS.renderAgents).toContain("fn fs_agents(");
    expect(LEVEL1C_WGSL_SHADERS.renderAgents).toContain("fn sdMorphMind(");
    expect(LEVEL1C_WGSL_SHADERS.renderLabels).toContain("fn vs_labels(");
    expect(LEVEL1C_WGSL_SHADERS.renderLabels).toContain("fn fs_labels(");
    expect(LEVEL1C_WGSL_SHADERS.renderLabels).toContain("fn glyphMask5x7(");

    // Constants embedded inside WGSL match TS constants
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain(`const HASH_DIM: u32 = ${HASH_DIM}u;`);
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain(`const FIELD_DIM: u32 = ${FIELD_DIM}u;`);
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain(`const MAX_NEIGHBORS: u32 = ${MAX_NEIGHBORS}u;`);
    expect(LEVEL1C_WGSL_SHADERS.renderField).toContain(`const FIELD_DIM: u32 = ${FIELD_DIM}u;`);

    // Auto-derived 12/12 VFE terms are spliced into exact-dense & 1M-scale compute kernels
    expect(EXACT_DENSE_WGSL_SHADERS.densePrepass).toContain("Auto-derived from LEVEL1C_TERMS.world_likelihood");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("Auto-derived from LEVEL1C_TERMS via compileExpr.ts");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("Auto-derived from LEVEL1C_TERMS.social_belief_bms");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("Auto-derived from LEVEL1C_TERMS.binary_worldview (peers)");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("Auto-derived from LEVEL1C_TERMS.body_space_arena");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("Auto-derived from LEVEL1C_TERMS.agency_empowerment");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("needs_foraging");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("Auto-derived from LEVEL1C_TERMS via compileExpr.ts");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("Auto-derived from LEVEL1C_TERMS.binary_worldview (peers)");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("Auto-derived from LEVEL1C_TERMS.world_likelihood");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("Auto-derived from LEVEL1C_TERMS.body_space_arena");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("Auto-derived from LEVEL1C_TERMS.agency_empowerment");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("needs_foraging");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("var<storage, read> needs: NeedsUniforms");
    expect(LEVEL1C_WGSL_SHADERS.renderField).toContain("var<storage, read> needs: NeedsUniforms");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("var<uniform> needs: DenseNeedsUniforms");
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).toContain("fn bernoulliKLGrad(");
    expect(LEVEL1C_WGSL_SHADERS.renderField).toContain("fn sdRoundedRect(");
    expect(EXACT_DENSE_WGSL_SHADERS.densePrepass).not.toMatch(/\bpow\(/);
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).not.toMatch(/\bpow\(/);
    expect(LEVEL1C_WGSL_SHADERS.splatNeeds).not.toMatch(/\bpow\(/);
    expect(LEVEL1C_WGSL_SHADERS.stepResourceGrid).not.toMatch(/\bpow\(/);
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).not.toMatch(/\bpow\(/);
    expect(LEVEL1C_WGSL_SHADERS.renderField).not.toMatch(/\bpow\(/);

    const dynamicSiteWgsl = emitDomainLoopBlock({
      expr: LEVEL1C_TERMS.needs_foraging.expr!,
      domain: "sites",
      target: "wgsl",
      itemCountExpr: "siteCount",
      indexVar: "sIdx",
      maxItems: MAX_LOCAL_RESOURCE_PIXELS,
      constants: LEVEL1C_TERMS.needs_foraging.constants,
      vectors: {
        x_i: { x: "x", y: "y" },
        x_s: { x: "xs", y: "ys" },
        v_i: { x: "vxN", y: "vyN" },
      },
      wrt: ["x", "y", "vxN", "vyN", "g_i"],
      symbolMap: {
        x: "x",
        y: "y",
        vxN: "vxN",
        vyN: "vyN",
        xs: "siteX[sIdx]",
        ys: "siteY[sIdx]",
        R_s: "siteReward[sIdx]",
        E_s: "siteEpistemic[sIdx]",
        c_dist: "cDist",
        c_v: "cV",
        g_i: "gate",
        lambda_bio: "lambdaBio",
      },
      energyTarget: "acc.totalF",
      gradTargets: {
        x: "acc.dFdx",
        y: "acc.dFdy",
        vxN: "acc.dFdvx",
        vyN: "acc.dFdvy",
        g_i: "dFdg",
      },
      tempPrefix: "_tsite_",
      context: "webgpuEngine.test.ts :: sites/needs_foraging",
    });
    expect(dynamicSiteWgsl).not.toMatch(/\bpow\(/);
    expect(dynamicSiteWgsl).toContain("for (var sIdx");
    expect(dynamicSiteWgsl).toContain("acc.dFdvx = acc.dFdvx +");
    expect(dynamicSiteWgsl).toContain("dFdg = dFdg +");

    // Declarative SimUniforms & single-source constants from constants.ts
    expect(WGSL_LEVEL1C_CONSTANTS).toContain(`const Z0: f32 = ${Z0}.0;`);
    expect(WGSL_LEVEL1C_CONSTANTS).toContain(`const BODY_K: f32 = ${BODY_K}.0;`);
    expect(WGSL_LEVEL1C_CONSTANTS).toContain(`const SPACE_K: f32 = ${SPACE_K}.0;`);
    expect(WGSL_LEVEL1C_CONSTANTS).toContain(`const BETA_OCC: f32 = ${BETA_OCC};`);
    expect(SIM_UNIFORM_INDEX.kRing).toBe(21);
    expect(SIM_UNIFORM_WGSL.kRing).toBe("sim.f4.y");
    expect(SIM_UNIFORM_WGSL.paintBy).toBe("sim.f13.w");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).not.toMatch(/\bconst\s+(?:RING_R0|BIN_M|SPEED_WELL_K)\b/);
    expect(LEVEL1C_WGSL_SHADERS.stepAgents).not.toMatch(/\bconst\s+(?:RING_R0|BIN_M|SPEED_WELL_K)\b/);

    // Balanced braces, zero WGSL reserved keywords & no module-scope `const ... : array<` that breaks Tint dynamic indexing
    for (const [name, src] of Object.entries(LEVEL1C_WGSL_SHADERS)) {
      const noComments = src.replace(/\/\/[^\n]*/g, "");
      const opens = (noComments.match(/\{/g) ?? []).length;
      const closes = (noComments.match(/\}/g) ?? []).length;
      expect(opens, `${name} must have balanced braces`).toBe(closes);
      expect(noComments, `${name} must not declare module-scope const arrays`).not.toMatch(
        /\bconst\s+[A-Z0-9_]+\s*:\s*array</,
      );
      expect(noComments, `${name} must not use WGSL reserved identifier 'meta'`).not.toMatch(/\bmeta\b/);
      expect(noComments.trimEnd(), `${name} must return after discard rather than ending a function on discard;`).not.toMatch(
        /discard\s*;\s*\}$/,
      );
    }

    // Static WGSL @binding audit across both shader suites: contiguous 0..N-1 & <= 8 storage buffers per stage
    for (const [suiteName, suite] of [
      ["LEVEL1C_WGSL_SHADERS", LEVEL1C_WGSL_SHADERS],
      ["EXACT_DENSE_WGSL_SHADERS", EXACT_DENSE_WGSL_SHADERS],
    ] as const) {
      for (const [shaderName, src] of Object.entries(suite)) {
        const noComments = src.replace(/\/\/[^\n]*/g, "");
        const bindings = [...noComments.matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var(?:<([^>]+)>)?/g)].map(
          (m) => ({ idx: Number(m[1]), addrSpace: m[2] ?? "" }),
        );
        expect(bindings.length, `${suiteName}.${shaderName} must declare bindings`).toBeGreaterThan(0);
        const sortedIdx = bindings.map((b) => b.idx).sort((a, b) => a - b);
        expect(
          sortedIdx,
          `${suiteName}.${shaderName} must have contiguous @binding(0..N-1) without gaps or duplicates`,
        ).toEqual(Array.from({ length: bindings.length }, (_, k) => k));
        const storageCount = bindings.filter((b) => b.addrSpace.startsWith("storage")).length;
        expect(
          storageCount,
          `${suiteName}.${shaderName} exceeds WebGPU baseline maxStorageBuffersPerShaderStage = 8`,
        ).toBeLessThanOrEqual(8);
        expect(noComments, `${suiteName}.${shaderName} must not use JS hypot()`).not.toMatch(
          /\bhypot\(/,
        );
        expect(noComments, `${suiteName}.${shaderName} must not use JS Math.*`).not.toMatch(
          /\bMath\./,
        );

        // Guard against WGSL same-scope `let`/`var` redeclarations (which fail runtime Dawn compilation)
        const scopeStack: Set<string>[] = [new Set()];
        let pendingForVar: string | null = null;
        let parenDepth = 0;
        let stmt = "";
        for (let idx = 0; idx < noComments.length; idx++) {
          const ch = noComments[idx]!;
          if (ch === "(") {
            parenDepth += 1;
            stmt += ch;
          } else if (ch === ")") {
            parenDepth = Math.max(0, parenDepth - 1);
            stmt += ch;
            if (parenDepth === 0) {
              const forM = /\bfor\s*\(\s*var\s+([A-Za-z_][A-Za-z0-9_]*)\b/.exec(stmt);
              if (forM) {
                pendingForVar = forM[1]!;
              }
            }
          } else if (ch === "{" && parenDepth === 0) {
            const inner = new Set<string>();
            if (pendingForVar !== null) {
              inner.add(pendingForVar);
              pendingForVar = null;
            }
            scopeStack.push(inner);
            stmt = "";
          } else if (ch === "}" && parenDepth === 0) {
            if (scopeStack.length > 1) scopeStack.pop();
            stmt = "";
          } else if (ch === ";" && parenDepth === 0) {
            const declM = /^\s*(?:let|var(?:<[^>]+>)?)\s+([A-Za-z_][A-Za-z0-9_]*)\b/.exec(stmt);
            if (declM) {
              const ident = declM[1]!;
              const curScope = scopeStack[scopeStack.length - 1]!;
              expect(
                curScope.has(ident),
                `${suiteName}.${shaderName} redeclares '${ident}' in same block scope`,
              ).toBe(false);
              curScope.add(ident);
            }
            stmt = "";
          } else {
            stmt += ch;
          }
        }
      }
    }

    // Feature detector returns boolean cleanly in Node
    expect(typeof isWebGpuSupported()).toBe("boolean");
  });

  it("packs SimUniforms and RenderUniforms from DidacticControls + Level1cParams with zero NaNs and exact offsets", () => {
    const controls: DidacticControls = {
      realityExposure: 0.72,
      worldMalleability: 0.64,
      disagreementSensitivity: 0.81,
      certaintyDeference: 0.55,
      binaryThinking: 0.4,
      conformityPressure: 0.68,
      agencyDrive: 0.77,
      terrainMode: "pockets_and_basins",
      needsEnabled: false,
      loopEnabled: true,
    };
    const patch = didacticControlsToLevel1cPatch(controls);
    const params: Level1cParams = {
      ...DEFAULT_LEVEL1C_PARAMS,
      ...patch,
      envGrainMode: "smooth_field",
      commCut: true,
      patchActive: true,
      patchX: 2.5,
      patchY: -1.25,
      patchRadius: 1.8,
      patchStrength: 4.2,
      patchBx: -0.75,
      patchBy: 0.35,
    };

    const geom = computeGpuScaleGeometry(100_000);
    const raw = new ArrayBuffer(SIM_UNIFORM_BYTES);
    const f32 = new Float32Array(raw);
    const u32 = new Uint32Array(raw);

    packSimUniforms(f32, u32, {
      params,
      geom,
      count: 100_000,
      stepIdx: 17,
      dt: 0.016,
      time: 4.5,
      loopEnabled: true,
      grainPhase1: 0.7,
      grainPhase2: 1.4,
      grainPhase3: 2.1,
      paint: { x: 1.1, y: -0.8, radius: 1.5, bx: 0.8, by: -0.2, strength: 0.5 },
    });

    // Exact u0 fields
    expect(u32[0]).toBe(100_000);
    expect(u32[1]).toBe(17);
    expect(u32[2]).toBe(
      SIM_FLAG_LOOP_ENABLED |
        SIM_FLAG_COMM_CUT |
        SIM_FLAG_PATCH_ACTIVE |
        SIM_FLAG_ENV_SMOOTH |
        SIM_FLAG_PAINT_ACTIVE,
    );
    expect(u32[3]! & 0xffff).toBe(1); // pockets_and_basins
    expect(u32[3]! >>> 16).toBe(96); // activeHashDim for 100k

    // Exact float offsets & zero NaNs
    for (let i = 4; i < SIM_UNIFORM_FLOATS; i++) {
      expect(Number.isFinite(f32[i]!), `SimUniforms f32[${i}] must be finite`).toBe(true);
    }
    expect(f32[4]).toBeCloseTo(0.016, 5);
    expect(f32[6]).toBeCloseTo(geom.arenaRadius, 4);
    expect(f32[12]).toBeCloseTo(params.piBms, 4);
    expect(f32[14]).toBeCloseTo(params.eOut, 4);
    expect(f32[17]).toBeCloseTo(params.piConformity, 4);
    expect(f32[22]).toBeCloseTo(params.gBinary, 4);
    expect(f32[23]).toBeCloseTo(params.piWorld, 4);
    expect(f32[24]).toBeCloseTo(params.etaW, 4);
    expect(f32[34]).toBeCloseTo(params.ePref, 4);
    expect(f32[36]).toBeCloseTo(params.g0, 4);
    expect(f32[44]).toBeCloseTo(2.5, 4);
    expect(f32[48]).toBeCloseTo(-0.75, 4);
    expect(f32[54]).toBeCloseTo(1.1, 4);
    expect(f32[57]).toBeCloseTo(0.5, 4);

    // RenderUniforms
    const ren = new Float32Array(RENDER_UNIFORM_FLOATS);
    packRenderUniforms(
      ren,
      {
        viewportW: 1440,
        viewportH: 820,
        vpCx: 740,
        vpCy: 420,
        worldScale: 24,
        dpr: 2,
        padLeft: 344,
        padTop: 96,
        baseCx: 740,
        baseCy: 420,
      },
      geom,
      "pockets_and_basins",
      4.5,
    );
    for (let i = 0; i < RENDER_UNIFORM_FLOATS; i++) {
      expect(Number.isFinite(ren[i]!), `RenderUniforms f32[${i}] must be finite`).toBe(true);
    }
    expect(ren[0]).toBe(1440);
    expect(ren[1]).toBe(820);
    expect(ren[6]).toBeCloseTo(geom.arenaRadius, 4);
    expect(ren[8]).toBeGreaterThanOrEqual(1.25);
    expect(ren[9]).toBe(100_000);
    expect(ren[10]).toBe(1);
  });

  it("matches exact sequential prefix sum across 16,384 spatial-hash cells (Blelloch 2-level reference)", () => {
    const counts = new Uint32Array(HASH_CELLS);
    // Adversarial mix: empty regions, dense hot spots, boundary cells, and pseudo-random occupancy
    let seed = 1337;
    let total = 0;
    for (let c = 0; c < HASH_CELLS; c++) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const v = c % 97 === 0 ? 420 : c % 5 === 0 ? 0 : seed % 19;
      counts[c] = v;
      total += v;
    }

    const { cellStart, cellEnd } = cpuReferenceTwoLevelPrefixSum(counts);

    let running = 0;
    for (let c = 0; c < HASH_CELLS; c++) {
      expect(cellStart[c]).toBe(running);
      expect(cellEnd[c]).toBe(running + counts[c]!);
      running += counts[c]!;
    }
    expect(running).toBe(total);
    expect(cellEnd[HASH_CELLS - 1]).toBe(total);
  });

  it("maintains healthy spatial-hash cell geometry and VRAM bounds across 1k, 10k, 100k, and 1M agents", () => {
    const tiers = [1_000, 10_000, 100_000, 1_000_000] as const;
    let prevArena = 0;

    for (const n of tiers) {
      const g = computeGpuScaleGeometry(n);
      const expectedHash = n <= 2500 ? 16 : n <= 25_000 ? 48 : n <= 250_000 ? 96 : 128;
      expect(g.hashDim).toBe(expectedHash);
      expect(g.arenaRadius).toBeGreaterThan(prevArena);
      prevArena = g.arenaRadius;

      // Neighbor & exclusion radii must fit cleanly inside 3x3 hash cell search
      expect(g.bodyRadius).toBeGreaterThan(0);
      expect(g.bodyRadius).toBeLessThan(g.meanSpacing);
      expect(g.spaceRadius).toBeGreaterThan(g.bodyRadius);
      expect(g.spaceRadius).toBeLessThan(g.hashCellWidth);
      expect(g.senseRadius).toBeGreaterThan(g.bodyRadius);
      expect(g.senseRadius).toBeLessThan(g.hashCellWidth);

      // Average agents per hash cell stays well-balanced (never 100k crushed into 1 cell)
      expect(g.avgAgentsPerHashCell).toBeGreaterThan(0.5);
      expect(g.avgAgentsPerHashCell).toBeLessThan(160);

      // Single storage buffer fits within WebGPU baseline 128 MB maxStorageBufferBindingSize
      const singleBufBytes = n * AGENT_STRIDE_BYTES;
      expect(singleBufBytes).toBeLessThanOrEqual(64 * 1024 * 1024);

      // 1D workgroup dispatch stays well under WebGPU 65,535 maxComputeWorkgroupsPerDimension
      expect(Math.ceil(n / WG_SIZE)).toBeLessThan(65_535);
    }
  });

  it("initializes all 6 didactic presets cleanly with finite coordinates inside arena bounds", () => {
    const geom = computeGpuScaleGeometry(10_000);
    for (const preset of DIDACTIC_PRESETS) {
      const params: Level1cParams = { ...DEFAULT_LEVEL1C_PARAMS, ...preset.params };
      const buf = buildInitialAgentsBuffer(1024, preset.id, params, geom, 42);
      expect(buf.length).toBe(1024 * AGENT_STRIDE_FLOATS);
      for (let i = 0; i < 1024; i++) {
        const off = i * AGENT_STRIDE_FLOATS;
        const x = buf[off]!;
        const y = buf[off + 1]!;
        const sigma2 = buf[off + 10]!;
        expect(Number.isFinite(x) && Number.isFinite(y)).toBe(true);
        expect(Math.abs(x)).toBeLessThanOrEqual(geom.gridHalfExtent);
        expect(Math.abs(y)).toBeLessThanOrEqual(geom.gridHalfExtent);
        expect(sigma2).toBeGreaterThanOrEqual(0.015);
        expect(sigma2).toBeLessThanOrEqual(0.9);
      }
    }
  });

  it("validates all 10 Exact-Dense WGSL shaders, alignment constants, storage binding limits, and reserved keywords", () => {
    expect(RENDER_UNIFORM_BYTES).toBe(112);
    expect(RENDER_UNIFORM_FLOATS).toBe(28);
    expect(EXACT_OVERRIDE_BYTES % 16).toBe(0);
    expect(EXACT_OVERRIDE_BYTES).toBe(EXACT_OVERRIDE_FLOATS * 4);
    expect(EXACT_PRE_BYTES % 16).toBe(0);
    expect(EXACT_PRE_BYTES).toBe(EXACT_PRE_FLOATS * 4);
    expect(EXACT_TELEM_BYTES % 16).toBe(0);
    expect(EXACT_TELEM_BYTES).toBe(EXACT_TELEM_FLOATS * 4);
    expect(EXACT_TRAIL_STRIDE_VEC2).toBe(EXACT_TRAIL_LEN + 1);
    expect(EXACT_EDGE_SEGS_PER_AGENT).toBe(24);
    expect(EXACT_LARGE_EDGE_SEGS_PER_AGENT).toBe(10);
    expect(EXACT_HASH_DIM).toBe(10);
    expect(EXACT_HASH_SLOTS).toBe(128);
    expect(EXACT_HASH_META_U32S).toBe(512);
    expect(EXACT_HASH_BUF_U32S).toBe(512 + MAX_EXACT_AGENTS);
    expect(EXACT_PRETELEM_PRE_OFFSET_VEC4).toBe(0);
    expect(EXACT_PRETELEM_VEC4S_PRE).toBe(2);
    expect(EXACT_PRETELEM_VEC4S_TELEM).toBe(6);
    expect(EXACT_ELL_MAX_UPDATES).toBe(96);
    expect(EXACT_ELL_DELTA_STRIDE_FLOATS).toBe(2 + 96 * 2);
    expect(MAX_EXACT_AGENTS).toBe(1280);
    expect(DENSE_WG_SIZE).toBe(64);
    expect(MAX_EXTERNAL_GPU_AGENTS).toBe(1280);
    expect(MAX_EXTERNAL_GPU_EDGE_VERTS).toBe(24_576);

    expect(EXACT_DENSE_WGSL_SHADERS.denseHashClear).toContain("fn dense_hash_clear(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseHashCount).toContain("fn dense_hash_count(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseHashScan).toContain("fn dense_hash_scan(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseHashScatter).toContain("fn dense_hash_scatter(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseScatterEll).toContain("fn dense_scatter_ell(");
    expect(EXACT_DENSE_WGSL_SHADERS.densePrepass).toContain("fn dense_prepass(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseSplatField).toContain("fn dense_splat_field(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseStepAgents).toContain("fn dense_step_agents(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseAdvanceField).toContain("fn dense_advance_field(");
    expect(EXACT_DENSE_WGSL_SHADERS.denseBuildEdges).toContain("fn dense_build_edges(");

    // Strip comments before checking WGSL reserved keyword identifiers & braces
    for (const [name, src] of Object.entries(EXACT_DENSE_WGSL_SHADERS)) {
      const noComments = src.replace(/\/\/[^\n]*/g, "");
      const opens = (noComments.match(/\{/g) ?? []).length;
      const closes = (noComments.match(/\}/g) ?? []).length;
      expect(opens, `${name} must have balanced braces`).toBe(closes);
      expect(noComments, `${name} must not declare module-scope const arrays`).not.toMatch(
        /\bconst\s+[A-Z0-9_]+\s*:\s*array</,
      );
      expect(noComments, `${name} must not use WGSL reserved identifier 'meta'`).not.toMatch(/\bmeta\b/);
      expect(noComments, `${name} must not use WGSL reserved identifier 'override'`).not.toMatch(
        /\boverride\b/,
      );

      // WebGPU baseline maxStorageBuffersPerShaderStage = 8
      const storageCount = (noComments.match(/var<storage,/g) ?? []).length;
      expect(storageCount, `${name} must use <= 8 storage buffers`).toBeGreaterThan(0);
      expect(storageCount, `${name} must use <= 8 storage buffers`).toBeLessThanOrEqual(8);
    }
  });

  it("computes exact-dense geometry invariants across 24, 100, and 1000 agents and packs exact uniforms", () => {
    const g24 = computeExactGpuGeometry(24);
    expect(g24.count).toBe(24);
    expect(g24.arenaRadius).toBe(0.98);
    expect(g24.gridHalfExtent).toBeCloseTo(1.15, 5);
    expect(g24.fieldDim).toBe(16);
    expect(g24.bodyRadius).toBe(0.145);
    expect(g24.spaceRadius).toBe(0.27);
    expect(g24.senseRadius).toBe(0.36);
    expect(g24.worldRadius).toBe(0.22);
    expect(g24.velScale).toBe(1.0);
    expect(g24.bodyRadius).toBeLessThan(g24.meanSpacing);

    const g100 = computeExactGpuGeometry(100);
    expect(g100.count).toBe(100);
    expect(g100.arenaRadius).toBeGreaterThan(g24.arenaRadius);
    expect(g100.fieldDim).toBe(32);
    expect(g100.bodyRadius).toBe(0.145);
    expect(g100.velScale).toBe(1.0);
    expect(g100.bodyRadius).toBeLessThan(g100.meanSpacing);

    const g1000 = computeExactGpuGeometry(1000);
    expect(g1000.count).toBe(1000);
    expect(g1000.arenaRadius).toBe(4.5);
    expect(g1000.fieldDim).toBe(32);
    expect(g1000.bodyRadius).toBe(0.105);
    expect(g1000.spaceRadius).toBe(0.195);
    expect(g1000.senseRadius).toBe(0.3);
    expect(g1000.worldRadius).toBe(0.38);
    expect(g1000.velScale).toBeCloseTo(Math.pow(4.5, 0.55), 5);
    expect(g1000.bodyRadius).toBeLessThan(g1000.meanSpacing);

    // Exact SimUniforms + RenderUniforms packing
    const raw = new ArrayBuffer(SIM_UNIFORM_BYTES);
    const f32 = new Float32Array(raw);
    const u32 = new Uint32Array(raw);
    packSimUniforms(f32, u32, {
      params: { ...DEFAULT_LEVEL1C_PARAMS, terrainMode: "pockets_and_basins" },
      geom: g1000,
      count: 1000,
      stepIdx: 5,
      dt: 0.016,
      time: 1.2,
      loopEnabled: true,
      grainPhase1: 0.5,
      grainPhase2: 1.1,
      grainPhase3: 2.3,
      exactMode: true,
      exactFieldDim: g1000.fieldDim,
      exactEllStride: 1280,
      recordTrail: true,
      errorsOn: true,
    });
    expect(u32[2]! & SIM_FLAG_RECORD_TRAIL).toBe(SIM_FLAG_RECORD_TRAIL);
    expect(u32[2]! & SIM_FLAG_ERRORS_ON).toBe(SIM_FLAG_ERRORS_ON);
    expect(u32[3]! & 0xff).toBe(1);
    expect((u32[3]! >>> 8) & 0xff).toBe(32);
    expect((u32[3]! >>> 16) & 0xffff).toBe(1280);

    const ren = new Float32Array(RENDER_UNIFORM_FLOATS);
    packRenderUniforms(
      ren,
      {
        viewportW: 1280,
        viewportH: 720,
        vpCx: 640,
        vpCy: 360,
        worldScale: 90,
        dpr: 2,
        padLeft: 344,
        padTop: 96,
        baseCx: 640,
        baseCy: 360,
      },
      g1000,
      "pockets_and_basins",
      1.2,
      { fieldDim: 32, exactMode: true, apexId: 7, hierarchyAsym: 0.65 },
      { active: true, x: 1.5, y: -0.75, radius: 1.2, bx: -0.8, by: 0.25, selected: true },
    );
    expect(ren[16]).toBe(32);
    expect(ren[17]).toBe(1);
    expect(ren[18]).toBe(7);
    expect(ren[19]).toBeCloseTo(0.65, 5);
    expect(ren[20]).toBe(2);
    expect(ren[21]).toBeCloseTo(1.5, 5);
    expect(ren[22]).toBeCloseTo(-0.75, 5);
    expect(ren[23]).toBeCloseTo(1.2, 5);
    expect(ren[24]).toBeCloseTo(-0.8, 5);
    expect(ren[25]).toBeCloseTo(0.25, 5);
    expect(ren[26]).toBe(0);
    expect(ren[27]).toBe(0);
  });

  it("packs NeedsUniforms cleanly as a 524304-byte storage buffer and scales dim to 256 at 100k", () => {
    expect(NEEDS_UNIFORM_BYTES).toBe(524304);
    expect(NEEDS_UNIFORM_BYTES % 16).toBe(0);
    expect(NEEDS_EXACT_UNIFORM_BYTES).toBe(51216);
    expect(NEEDS_EXACT_UNIFORM_BYTES).toBeLessThan(65536);
    expect(NEEDS_EXACT_UNIFORM_BYTES % 16).toBe(0);

    const exact80 = createInitialResourceGrid(4.5, 42, 0, RESOURCE_GRID_EXACT_MAX_DIM);
    const exactBuf = new Float32Array(NEEDS_EXACT_UNIFORM_FLOATS);
    packDenseNeedsUniforms(exactBuf, true, exact80, 0.72);
    expect(exactBuf[0]).toBe(1);
    expect(exactBuf[1]).toBe(RESOURCE_GRID_EXACT_MAX_DIM);
    expect(exactBuf[4 + RESOURCE_GRID_EXACT_MAX_CELLS]).toBe(0);
    const dim24 = recommendedResourceGridDim(24, 0.98, 0);
    const dim100 = recommendedResourceGridDim(100, 1.5, 0);
    const dim1k = recommendedResourceGridDim(1_000, 4.5, 0);
    const dim10k = recommendedResourceGridDim(10_000, 8.26, 0);
    const dim100k = recommendedResourceGridDim(100_000, 18.48, 0);
    expect(dim24).toBe(RESOURCE_GRID_DIM);
    expect(dim100).toBeGreaterThan(dim24);
    expect(dim1k).toBeGreaterThan(dim100);
    expect(dim10k).toBeGreaterThan(dim1k);
    expect(dim100k).toBe(RESOURCE_GRID_MAX_DIM);

    const grid = createInitialResourceGrid(0.92);
    const buf = new Float32Array(NEEDS_UNIFORM_FLOATS);
    packNeedsUniforms(buf, true, grid, 0.72);
    expect(buf[0]).toBe(1);
    expect(buf[1]).toBe(RESOURCE_GRID_DIM);
    expect(buf[2]).toBeGreaterThan(0.5);
    expect(buf[3]).toBeCloseTo(0.72, 5);
    for (let i = 0; i < buf.length; i++) {
      expect(Number.isFinite(buf[i]!)).toBe(true);
    }
  });

  it("scales 100k WebGPU resource grid across the full arenaRadius with outer-quadrant 256x256 macro forms", () => {
    const geom100k = computeGpuScaleGeometry(100_000);
    const dim100k = recommendedResourceGridDim(100_000, geom100k.arenaRadius, 0);
    const grid = createInitialResourceGrid(geom100k.arenaRadius, 42, 0, dim100k);
    expect(grid.dim).toBe(RESOURCE_GRID_MAX_DIM);
    const expectedHalfExt = geom100k.arenaRadius * 1.1;
    expect(grid.halfExtent).toBeCloseTo(expectedHalfExt, 4);

    stepResourceGrid(
      grid,
      [{ x: 0, y: 0, work: 0.9 }],
      0.025,
      0.72,
      geom100k.arenaRadius,
    );
    const buf = new Float32Array(NEEDS_UNIFORM_FLOATS);
    packNeedsUniforms(buf, true, grid, 0.72);
    expect(buf[1]).toBe(RESOURCE_GRID_MAX_DIM);
    expect(buf[2]).toBeCloseTo(expectedHalfExt, 3);
    expect(buf[4 + RESOURCE_GRID_MAX_CELLS + RESOURCE_GRID_MAX_CELLS - 1]).toBe(0);

    const cellSize = (2 * grid.halfExtent) / grid.dim;
    const outerRadius = 0.5 * geom100k.arenaRadius;
    const quadrants = [false, false, false, false];
    for (let gy = 0; gy < grid.dim; gy++) {
      const py = -grid.halfExtent + (gy + 0.5) * cellSize;
      for (let gx = 0; gx < grid.dim; gx++) {
        const px = -grid.halfExtent + (gx + 0.5) * cellSize;
        if (Math.hypot(px, py) <= outerRadius) continue;
        const d = grid.density[gy * grid.dim + gx]!;
        if (Math.abs(d) > 0.01) {
          const q = (px >= 0 ? 1 : 0) + (py >= 0 ? 2 : 0);
          quadrants[q] = true;
        }
      }
    }
    expect(quadrants).toEqual([true, true, true, true]);
  });

  it("packs rectangular arena bounds in SimUniforms and RenderUniforms for Exact and Swarm geometries", () => {
    const geomSwarm = computeGpuScaleGeometry(100_000, 1.6);
    const bSwarm = computeArenaBounds(geomSwarm.arenaRadius, 1.6);
    expect(geomSwarm.arenaHalfX).toBeCloseTo(bSwarm.halfX, 6);
    expect(geomSwarm.arenaHalfY).toBeCloseTo(bSwarm.halfY, 6);
    expect(geomSwarm.gridHalfExtent).toBeCloseTo(
      Math.max(geomSwarm.arenaRadius, bSwarm.maxHalf) * 1.15,
      5,
    );

    const raw = new ArrayBuffer(SIM_UNIFORM_BYTES);
    const f32 = new Float32Array(raw);
    const u32 = new Uint32Array(raw);
    packSimUniforms(f32, u32, {
      params: { ...DEFAULT_LEVEL1C_PARAMS, arenaAspect: 1.6 },
      geom: geomSwarm,
      count: 100_000,
      stepIdx: 1,
      dt: 0.016,
      time: 0.5,
      loopEnabled: true,
      grainPhase1: 0.5,
      grainPhase2: 1.1,
      grainPhase3: 2.3,
    });
    expect(f32[SIM_UNIFORM_INDEX.circArena]).toBe(0);
    expect(f32[SIM_UNIFORM_INDEX.rectArena]).toBe(1);
    expect(f32[SIM_UNIFORM_INDEX.arenaHalfX]).toBeCloseTo(bSwarm.halfX, 4);
    expect(f32[SIM_UNIFORM_INDEX.arenaHalfY]).toBeCloseTo(bSwarm.halfY, 4);

    const geomExact = computeExactGpuGeometry(100, { arenaAspect: 1.6 });
    const bExact = computeArenaBounds(geomExact.arenaRadius, 1.6);
    const ren = new Float32Array(RENDER_UNIFORM_FLOATS);
    packRenderUniforms(
      ren,
      {
        viewportW: 1600,
        viewportH: 1000,
        vpCx: 800,
        vpCy: 500,
        worldScale: 120,
        dpr: 2,
        padLeft: 10,
        padTop: 10,
        baseCx: 800,
        baseCy: 500,
      },
      geomExact,
      "uniform",
      0.5,
    );
    expect(ren[26]).toBeCloseTo(bExact.halfX, 4);
    expect(ren[27]).toBeCloseTo(bExact.halfY, 4);
  });

  it("round-trips packTagVitality / unpackGroupTagCode / unpackTagVitality cleanly across tags 0..3", () => {
    for (const tag of [0, 1, 2, 3]) {
      for (const vit of [0, 0.001, 0.25, 0.5, 0.78, 1.0]) {
        const packed = packTagVitality(tag, vit);
        expect(unpackGroupTagCode(packed)).toBe(tag);
        expect(unpackTagVitality(packed)).toBeCloseTo(vit, 5);
      }
    }
  });

  it("preserves Hill yield across 100..100k while scaling macro-tile biomassDepth monotonically across 24..1M", () => {
    const s24 = computeNeedsGridScale(24, 40);
    const s100 = computeNeedsGridScale(100, 56);
    const s1k = computeNeedsGridScale(1_000, 80);
    const s10k = computeNeedsGridScale(10_000, 160);
    const s100k = computeNeedsGridScale(100_000, 256);
    const s1m = computeNeedsGridScale(1_000_000, 256);

    expect(s24).toEqual({ popNorm: 1, biomassDepth: 1 });
    expect(s100.popNorm).toBe(1);
    expect(s1k.popNorm).toBe(1);
    expect(s10k.popNorm).toBe(1);
    expect(s100k.popNorm).toBe(1);
    expect(s1m.popNorm).toBeLessThan(0.2);

    expect(s100.biomassDepth).toBeGreaterThan(s24.biomassDepth);
    expect(s1k.biomassDepth).toBeGreaterThan(s100.biomassDepth);
    expect(s10k.biomassDepth).toBeGreaterThan(s1k.biomassDepth);
    expect(s100k.biomassDepth).toBeGreaterThan(s10k.biomassDepth);
    expect(s1m.biomassDepth).toBeGreaterThan(s100k.biomassDepth);

    // 1k agents grazing a soft pixel on an 80x80 grid keep full Hill yield (> 0.6) instead of starving on food
    const g1k = createInitialResourceGrid(4.5, 42, 0, 80);
    const cellSize = (2 * g1k.halfExtent) / g1k.dim;
    let softX = 0;
    let softY = 0;
    let softIdx = -1;
    for (let gy = 0; gy < g1k.dim && softIdx < 0; gy++) {
      for (let gx = 0; gx < g1k.dim; gx++) {
        const idx = gy * g1k.dim + gx;
        if (g1k.density[idx]! > 0.4) {
          softX = -g1k.halfExtent + (gx + 0.5) * cellSize;
          softY = -g1k.halfExtent + (gy + 0.5) * cellSize;
          softIdx = idx;
          break;
        }
      }
    }
    expect(softIdx).toBeGreaterThanOrEqual(0);
    const dummyAgents = Array.from({ length: 1_000 }, (_, i) => ({
      x: i === 0 ? softX : g1k.halfExtent * 0.9,
      y: i === 0 ? softY : g1k.halfExtent * 0.9,
      work: i === 0 ? 0.9 : 0,
    }));
    stepResourceGrid(g1k, dummyAgents, 0.025, 0.55, 4.5);
    expect(g1k.yieldGrid[softIdx]!).toBeGreaterThan(0.6);
  });
});
