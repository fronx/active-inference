/**
 * Shared WGSL Term Partitioning, Symbol Tables & Scope Emitters (`wgslTermCompiler.ts`).
 *
 * Eliminates duplication between `exactDenseShaders.ts` (`<= 1k` Exact-Dense GPU)
 * and `level1cShaders.ts` (`10k-1M` Swarm Spatial-Hash GPU) for auto-compiled
 * `local`, `peer`, `body`, and `sites` Level 1c VFE terms.
 *
 * Layer boundary: ZERO imports from `../engine/*`.
 */

import { assertAllTermsHandled, type EnergyTerm } from "../../../packages/aif-ts/src/dsl/energy.js";
import {
  decomposeDomainTerm,
  emitClosedFormBlock,
  emitDomainLoopBlock,
  type DomainTermDecomposition,
} from "../../../packages/aif-ts/src/math/compileExpr.js";
import { bin, type Expr } from "../../../packages/aif-ts/src/math/expr.js";
import { LEVEL1C_TERMS } from "../models/level1cModel.js";
import { MAX_LOCAL_RESOURCE_PIXELS } from "../models/level1cNeeds.js";
import { SIM_UNIFORM_WGSL } from "./simUniforms.js";

const U = SIM_UNIFORM_WGSL;

export const WGSL_LOCAL_VECTORS = {
  b_i: { x: "bx", y: "by" },
  b0_i: { x: "b0x", y: "b0y" },
  s_i: { x: "sx", y: "sy" },
  v_i: { x: "vx", y: "vy" },
  x_i: { x: "x", y: "y" },
} as const;

export const WGSL_LOCAL_WRT = ["bx", "by", "sx", "sy", "vx", "vy", "x", "y", "g_i"] as const;

export const WGSL_LOCAL_SYMBOL_MAP: Readonly<Record<string, string>> = {
  bx: "bx",
  by: "by",
  b0x: "b0x",
  b0y: "b0y",
  sx: "sx",
  sy: "sy",
  vx: "vxN",
  vy: "vyN",
  x: "x",
  y: "y",
  g_i: "gate",
  ell_g0: "ellG0",
  pi_self: "ap.piSelf",
  pi_auth: "ap.piAuth",
  k_ring: U.kRing,
  g_bin: U.gBinary,
  v_pref: "vPrefN",
  kappa_g: U.kappaG,
  pi_w: U.piWorld,
  pi_c: "ap.piConformity",
  pi_bms: "ap.piBms",
  c_0: "ap.c0",
  E_out: "ap.eOut",
  A_aim: "actionAim",
  E_pref: "ap.ePref",
  kappa_E: U.kappaE,
  gamma_w: U.gammaW,
  w_soc: U.wSoc,
  R_arena: "arenaR",
  circ_arena: U.circArena,
  rect_arena: U.rectArena,
  R_ax: U.arenaHalfX,
  R_ay: U.arenaHalfY,
  r_body: "bodyR",
};

export const WGSL_PEER_VECTORS = {
  ...WGSL_LOCAL_VECTORS,
  s_j: { x: "sjx", y: "sjy" },
  v_j: { x: "vjx", y: "vjy" },
  x_j: { x: "xjx", y: "xjy" },
} as const;

export const WGSL_PEER_SYMBOL_MAP: Readonly<Record<string, string>> = {
  ...WGSL_LOCAL_SYMBOL_MAP,
  vx: "vx",
  vy: "vy",
  sjx: "b.beliefSpeech.z",
  sjy: "b.beliefSpeech.w",
  vjx: "b.posVel.z",
  vjy: "b.posVel.w",
  xjx: "b.posVel.x",
  xjy: "b.posVel.y",
  K_ij: "K",
  W_ij: "w",
  ell_ij: "ellPrior",
  vel_align: "(velAlign * invVelScale2)",
  Z_0: "6.0",
};

export const WGSL_BODY_PAIR_VECTORS = {
  x_i: { x: "dx", y: "dy" },
  x_j: { x: "xj", y: "yj" },
} as const;

export const WGSL_SITE_VECTORS = {
  ...WGSL_LOCAL_VECTORS,
  x_s: { x: "xs", y: "ys" },
} as const;

export const WGSL_SITE_SYMBOL_MAP: Readonly<Record<string, string>> = {
  ...WGSL_LOCAL_SYMBOL_MAP,
  xs: "siteX[sIdx]",
  ys: "siteY[sIdx]",
  R_s: "siteReward[sIdx]",
  c_dist: "cDist",
  c_v: "cV",
  kappa_need: "kappaNeed",
  kappa_g_need: "kappaGNeed",
};

/** Filter out declared `constants` already bound symbolically in `symbolMap` (e.g. `Z_0`, `k_space`). */
export function omitMappedConstants(
  constants: Readonly<Record<string, number>> | undefined,
  symbolMap: Readonly<Record<string, string>>,
): Readonly<Record<string, number>> | undefined {
  if (!constants) return undefined;
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(constants)) {
    if (!(k in symbolMap)) {
      out[k] = v;
    }
  }
  return out;
}

/** Resolve an optional `zeroGuard` symbol into a WGSL positivity condition with contextual error hints. */
export function resolveWgslGuard(
  zeroGuard: string | undefined,
  symbolMap: Readonly<Record<string, string>>,
  context: string,
): string | undefined {
  if (!zeroGuard) return undefined;
  const mapped = symbolMap[zeroGuard];
  if (!mapped) {
    throw new Error(`[${context}] Missing symbolMap entry for zeroGuard "${zeroGuard}".`);
  }
  return `${mapped} > 0.0`;
}

export interface DecomposedWgslTerm {
  readonly term: EnergyTerm<never, never, never>;
  readonly decomp: DomainTermDecomposition;
}

export interface PartitionedLevel1cWgslTerms {
  readonly local: readonly DecomposedWgslTerm["term"][];
  readonly peer: readonly DecomposedWgslTerm[];
  readonly body: readonly DecomposedWgslTerm[];
  readonly sites: readonly DecomposedWgslTerm["term"][];
}

function decomposeSumTerms(
  terms: readonly DecomposedWgslTerm["term"][],
  expectedDomain: string,
  backendTag: string,
  scopeName: string,
): DecomposedWgslTerm[] {
  return terms.map((term) => {
    const ctx = `${backendTag} :: ${scopeName}/${term.id}`;
    const decomp = decomposeDomainTerm(term.expr!, expectedDomain, ctx);
    if (decomp.aggOp !== "sum") {
      throw new Error(`[${ctx}] Expected aggOp "sum", got "${decomp.aggOp}".`);
    }
    return { term, decomp };
  });
}

/** Partition `LEVEL1C_TERMS` by scope, enforce exhaustiveness, and pre-decompose peer & body terms. */
export function partitionLevel1cWgslTerms(
  backendTag: string,
  backendLabel: string,
): PartitionedLevel1cWgslTerms {
  const all = Object.values(LEVEL1C_TERMS) as unknown as readonly DecomposedWgslTerm["term"][];
  const local = all.filter((t) => t.scope === "local");
  const peerTerms = all.filter((t) => t.scope === "peer");
  const bodyTerms = all.filter((t) => t.scope === "body");
  const sites = all.filter((t) => t.scope === "sites");

  assertAllTermsHandled(
    Object.keys(LEVEL1C_TERMS),
    [
      ...local.map((t) => t.id),
      ...peerTerms.map((t) => t.id),
      ...bodyTerms.map((t) => t.id),
      ...sites.map((t) => t.id),
      "world_likelihood",
      "agency_empowerment",
    ],
    backendLabel,
  );

  return {
    local,
    peer: decomposeSumTerms(peerTerms, "peers", backendTag, "peer"),
    body: decomposeSumTerms(bodyTerms, "nearbyBodies", backendTag, "body"),
    sites,
  };
}

export interface EmitWgslLocalEntry {
  readonly id: string;
  readonly expr: Expr;
  readonly constants?: Readonly<Record<string, number>>;
  readonly zeroGuard?: string;
}

/** Emit WGSL statements for local closed-form terms or extracted domain residuals. */
export function emitWgslLocalBlocks(spec: {
  readonly entries: readonly EmitWgslLocalEntry[];
  readonly includeEnergy: boolean;
  readonly energyTarget?: string;
  readonly gradTargets: Readonly<Record<string, string>>;
  readonly tempPrefix: string;
  readonly indent: string;
  readonly contextTag: string;
  readonly commentFor?: (id: string) => string | undefined;
}): string[] {
  return spec.entries.map((entry, idx) => {
    const ctx = `${spec.contextTag}/${entry.id}`;
    const comment = spec.commentFor?.(entry.id);
    const body = emitClosedFormBlock({
      expr: entry.expr,
      constants: entry.constants,
      vectors: WGSL_LOCAL_VECTORS,
      wrt: WGSL_LOCAL_WRT,
      symbolMap: WGSL_LOCAL_SYMBOL_MAP,
      target: "wgsl",
      includeEnergy: spec.includeEnergy,
      energyTarget: spec.energyTarget,
      gradTargets: spec.gradTargets,
      guard: resolveWgslGuard(entry.zeroGuard, WGSL_LOCAL_SYMBOL_MAP, ctx),
      context: ctx,
      indent: spec.indent,
      tempPrefix: `${spec.tempPrefix}${idx}_`,
    });
    return comment ? `${spec.indent}// ${comment}\n${body}` : body;
  });
}

/** Emit WGSL peer-loop statements for decomposed `scope: "peer"` terms. */
export function emitWgslPeerBlocks(spec: {
  readonly entries: readonly DecomposedWgslTerm[];
  readonly wrt: readonly string[];
  readonly includeEnergy: boolean;
  readonly energyTarget?: string;
  readonly gradTargets: Readonly<Record<string, string>>;
  readonly indent: string;
  readonly tempPrefix: string;
  readonly contextTag: string;
}): string {
  return spec.entries
    .map(({ term: t, decomp }, idx) => {
      const ctx = `${spec.contextTag} :: peer/${t.id}`;
      return [
        `${spec.indent}// Auto-derived from LEVEL1C_TERMS.${t.id} (peers)`,
        emitClosedFormBlock({
          expr: bin("*", decomp.outerFactor, decomp.aggBody),
          constants: omitMappedConstants(t.constants, WGSL_PEER_SYMBOL_MAP),
          vectors: WGSL_PEER_VECTORS,
          wrt: spec.wrt,
          symbolMap: WGSL_PEER_SYMBOL_MAP,
          target: "wgsl",
          includeEnergy: spec.includeEnergy,
          energyTarget: spec.energyTarget,
          gradTargets: spec.gradTargets,
          guard: resolveWgslGuard(t.zeroGuard, WGSL_PEER_SYMBOL_MAP, ctx),
          context: ctx,
          indent: spec.indent,
          tempPrefix: `${spec.tempPrefix}${idx}_`,
        }),
      ].join("\n");
    })
    .join("\n");
}

/** Emit WGSL pairwise body-exclusion statements for decomposed `scope: "body"` terms. */
export function emitWgslBodyPairBlocks(spec: {
  readonly entries: readonly DecomposedWgslTerm[];
  readonly kSpaceExpr: string;
  readonly kBodyExpr: string;
  readonly baseGuard: string;
  readonly includeEnergy: boolean;
  readonly energyTarget?: string;
  readonly gradTargets: Readonly<Record<string, string>>;
  readonly indent: string;
  readonly tempPrefix: string;
  readonly contextTag: string;
}): string {
  const symbolMap: Readonly<Record<string, string>> = {
    ...WGSL_LOCAL_SYMBOL_MAP,
    vx: "vx",
    vy: "vy",
    dx: "dx",
    dy: "dy",
    r_space: "spaceR",
    r_body: "bodyR",
    k_space: spec.kSpaceExpr,
    k_body: spec.kBodyExpr,
  };
  return spec.entries
    .map(({ term: t, decomp }, idx) => {
      const ctx = `${spec.contextTag} :: body/${t.id} (pair)`;
      const zeroGuard = resolveWgslGuard(t.zeroGuard, symbolMap, ctx);
      return [
        `${spec.indent}// Auto-derived from LEVEL1C_TERMS.${t.id} (nearbyBodies)`,
        emitClosedFormBlock({
          expr: bin("*", decomp.outerFactor, decomp.aggBody),
          constants: { ...omitMappedConstants(t.constants, symbolMap), xj: 0, yj: 0 },
          vectors: WGSL_BODY_PAIR_VECTORS,
          wrt: ["dx", "dy"],
          symbolMap,
          target: "wgsl",
          includeEnergy: spec.includeEnergy,
          energyTarget: spec.energyTarget,
          gradTargets: spec.gradTargets,
          guard: zeroGuard ? `${spec.baseGuard} && (${zeroGuard})` : spec.baseGuard,
          context: ctx,
          indent: spec.indent,
          tempPrefix: `${spec.tempPrefix}${idx}_`,
        }),
      ].join("\n");
    })
    .join("\n");
}

/** Emit WGSL loop + residual blocks for all `scope: "sites"` terms via `emitDomainLoopBlock`. */
export function emitWgslSiteBlocks(spec: {
  readonly entries: readonly DecomposedWgslTerm["term"][];
  readonly includeEnergy: boolean;
  readonly energyTarget?: string;
  readonly gradTargets: Readonly<Record<string, string>>;
  readonly indent: string;
  readonly tempPrefix: string;
  readonly contextTag: string;
}): string {
  return spec.entries
    .map((t, idx) => {
      const ctx = `${spec.contextTag} :: sites/${t.id}`;
      return [
        `${spec.indent}// Auto-derived from LEVEL1C_TERMS.${t.id} (sites)`,
        emitDomainLoopBlock({
          expr: t.expr!,
          domain: "sites",
          target: "wgsl",
          itemCountExpr: "siteCount",
          indexVar: "sIdx",
          maxItems: MAX_LOCAL_RESOURCE_PIXELS,
          includeEnergy: spec.includeEnergy,
          constants: omitMappedConstants(t.constants, WGSL_SITE_SYMBOL_MAP),
          vectors: WGSL_SITE_VECTORS,
          wrt: WGSL_LOCAL_WRT,
          symbolMap: WGSL_SITE_SYMBOL_MAP,
          energyTarget: spec.energyTarget,
          gradTargets: spec.gradTargets,
          guard: resolveWgslGuard(t.zeroGuard, WGSL_SITE_SYMBOL_MAP, ctx),
          indent: spec.indent,
          tempPrefix: `${spec.tempPrefix}${idx}_`,
          allowWgslPow: false,
          context: ctx,
        }),
      ].join("\n");
    })
    .join("\n");
}
