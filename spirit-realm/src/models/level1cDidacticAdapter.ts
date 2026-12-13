/**
 * Level 1c Didactic Adapter (`level1cDidacticAdapter.ts`).
 *
 * Translates between the simplified public Spirit Realm controls/presets/tools
 * (`src/levels/SpiritRealmView.tsx` & `src/ui/*`) and the zero-graft-debt Level 1c
 * physics model (`Level1cModel` on `packages/aif-ts/`).
 *
 * Strictly Layer 2/3 adapter: ZERO imports from `../engine/*`.
 */

import rawDidacticData from "../data/didacticPresets.json";
import { expandLayoutGroup, getAgentArchetype } from "./level1cLayoutLoader.js";
import {
  DEFAULT_LEVEL1C_PARAMS,
  LEVEL1C_MAX_SIG2,
  LEVEL1C_MIN_SIG2,
  LEVEL1C_PRESETS,
  LEVEL1C_SPARSE_THRESHOLD,
  Level1cModel,
  computeArenaBounds,
  hasCustomLevel1cOverrides,
  recommendedArenaRadius,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cParams,
  type Level1cPresetId,
  type Level1cSpawnAgentSpec,
  type Level1cTerrainMode,
} from "./level1cModel.js";
import {
  createWorldFrameSoA,
  type MutableWorldFrameSoA,
} from "../../../packages/aif-ts/src/runtime/session.js";
import { SOFT_SITE_THRESHOLD, STUBBORN_SITE_THRESHOLD } from "./level1cNeeds.js";
import { beliefVecColor, certaintyWord, clamp } from "../ui/colorMap.js";
import type {
  RealmAgent,
  RealmCluster,
  RealmEdge,
  RealmErrorItem,
  RealmForceItem,
  RealmHoverTarget,
  RealmHoverText,
  RealmMetrics,
  RealmSnapshot,
} from "../ui/realmTypes.js";

export type DidacticPresetId =
  | "solo"
  | "flock"
  | "tribes"
  | "hierarchy"
  | "evangelists"
  | "cult"
  | "cult_vs_mainstream";

export type DidacticExplainKey =
  | "exposure"
  | "malleability"
  | "intolerance"
  | "certainty"
  | "binary"
  | "mask"
  | "agency"
  | "needs";

export interface DidacticControls {
  realityExposure: number;
  worldMalleability: number;
  disagreementSensitivity: number;
  certaintyDeference: number;
  binaryThinking: number;
  conformityPressure: number;
  agencyDrive: number;
  terrainMode: Level1cTerrainMode;
  needsEnabled: boolean;
  loopEnabled: boolean;
}

export interface DidacticPresetSpec {
  readonly id: DidacticPresetId;
  readonly label: string;
  readonly summary: string;
  readonly params: Partial<Level1cParams>;
  readonly warmupSteps?: number;
}

export interface DidacticScenarioSpec {
  readonly key: DidacticExplainKey;
  readonly label: string;
  readonly presetId?: DidacticPresetId;
  readonly clearSelection?: boolean;
  readonly targetControls: Partial<DidacticControls>;
  readonly patch?: Partial<Level1cParams>;
  readonly duration?: number;
  readonly focusRole?: "apex" | "exposed";
}

// ---------------------------------------------------------------------------
// Invertible Monotonic Confidence & Didactic Slider Mappings
// ---------------------------------------------------------------------------

const LOG_SIG2_RANGE = Math.log(LEVEL1C_MAX_SIG2 / LEVEL1C_MIN_SIG2);
const SIGMA_SOC_LO = 2.2;
const SIGMA_SOC_HI = 0.008;
const LOG_SIGMA_SOC_RATIO = Math.log(SIGMA_SOC_HI / SIGMA_SOC_LO);

/** Maps posterior variance `sigma2` in `[0.015, 0.90]` to normalized confidence `[0, 1]`. */
export function sigma2ToConfidence(sigma2: number): number {
  const s = clamp(sigma2, LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
  return clamp(Math.log(LEVEL1C_MAX_SIG2 / s) / LOG_SIG2_RANGE, 0, 1);
}

/** Exact log-linear inverse of `sigma2ToConfidence`. */
export function confidenceToSigma2(conf: number): number {
  const c = clamp(conf, 0, 1);
  return clamp(LEVEL1C_MAX_SIG2 * Math.exp(-c * LOG_SIG2_RANGE), LEVEL1C_MIN_SIG2, LEVEL1C_MAX_SIG2);
}

export function didacticControlsToLevel1cPatch(
  controls: Partial<DidacticControls>,
): Partial<Level1cParams> {
  const out: Record<string, unknown> = {};
  if (controls.realityExposure !== undefined) {
    const v = clamp(controls.realityExposure, 0, 1);
    out.piWorld = 0.12 + 2.08 * v;
    out.g0 = 0.18 + 0.72 * v;
  }
  if (controls.worldMalleability !== undefined) {
    const v = clamp(controls.worldMalleability, 0, 1);
    out.etaW = 0.15 + 2.05 * v;
  }
  if (controls.disagreementSensitivity !== undefined) {
    const v = clamp(controls.disagreementSensitivity, 0, 1);
    out.piBms = 1.2 + 9.8 * v;
    out.eOut = 0.04 + 0.88 * v;
  }
  if (controls.certaintyDeference !== undefined) {
    const v = clamp(controls.certaintyDeference, 0, 1);
    out.sigmaSoc2 = SIGMA_SOC_LO * Math.pow(SIGMA_SOC_HI / SIGMA_SOC_LO, v);
    out.igWeight = 0.25 + 1.15 * v;
  }
  if (controls.binaryThinking !== undefined) {
    const v = clamp(controls.binaryThinking, 0, 1);
    out.gBinary = 1.6 * v;
  }
  if (controls.conformityPressure !== undefined) {
    const v = clamp(controls.conformityPressure, 0, 1);
    out.piConformity = 0.15 + 5.35 * v;
    out.piAuth = 1.35 - 0.95 * v;
  }
  if (controls.agencyDrive !== undefined) {
    const v = clamp(controls.agencyDrive, 0, 1);
    out.ePref = 0.2 + 0.68 * v;
    out.kappaE = 18.0 * v;
  }
  if (controls.terrainMode !== undefined) {
    out.terrainMode = controls.terrainMode;
  }
  if (controls.needsEnabled !== undefined) {
    out.needsEnabled = controls.needsEnabled;
  }
  return out as Partial<Level1cParams>;
}

export function level1cParamsToDidacticControls(
  params: Level1cParams,
  loopEnabled = true,
): DidacticControls {
  const realityExposure = clamp((params.piWorld - 0.12) / 2.08, 0, 1);
  const worldMalleability = clamp((params.etaW - 0.15) / 2.05, 0, 1);
  const disagreementSensitivity = clamp((params.piBms - 1.2) / 9.8, 0, 1);
  const sigSoc = clamp(params.sigmaSoc2, SIGMA_SOC_HI, SIGMA_SOC_LO);
  const certaintyDeference = clamp(Math.log(sigSoc / SIGMA_SOC_LO) / LOG_SIGMA_SOC_RATIO, 0, 1);
  const binaryThinking = clamp(params.gBinary / 1.6, 0, 1);
  const conformityPressure = clamp((params.piConformity - 0.15) / 5.35, 0, 1);
  const agencyDrive = params.kappaE <= 1e-6 ? 0 : clamp((params.ePref - 0.2) / 0.68, 0, 1);

  return {
    realityExposure,
    worldMalleability,
    disagreementSensitivity,
    certaintyDeference,
    binaryThinking,
    conformityPressure,
    agencyDrive,
    terrainMode: params.terrainMode,
    needsEnabled: Boolean(params.needsEnabled),
    loopEnabled,
  };
}

export type DidacticAgentOverrideKey =
  | "realityExposure"
  | "disagreementSensitivity"
  | "certaintyDeference"
  | "conformityPressure"
  | "agencyDrive";

export function didacticFromAgent(a: Level1cAgentState): {
  realityExposure: number;
  disagreementSensitivity: number;
  certaintyDeference: number;
  conformityPressure: number;
  agencyDrive: number;
} {
  const sigSoc = clamp(a.sigmaSoc2, SIGMA_SOC_HI, SIGMA_SOC_LO);
  return {
    realityExposure: clamp((a.g0 - 0.18) / 0.72, 0, 1),
    disagreementSensitivity: clamp((a.piBms - 1.2) / 9.8, 0, 1),
    certaintyDeference: clamp(Math.log(sigSoc / SIGMA_SOC_LO) / LOG_SIGMA_SOC_RATIO, 0, 1),
    conformityPressure: clamp((a.piConformity - 0.15) / 5.35, 0, 1),
    agencyDrive: clamp((a.ePref - 0.2) / 0.68, 0, 1),
  };
}

export function agentOverridesFromDidactic(
  patch: Partial<Record<DidacticAgentOverrideKey, number | null>>,
): Partial<Record<keyof Level1cAgentOverrides, number | null>> {
  const out: Partial<Record<keyof Level1cAgentOverrides, number | null>> = {};
  if (patch.realityExposure !== undefined) {
    if (patch.realityExposure === null) {
      out.g0 = null;
    } else {
      const p = didacticControlsToLevel1cPatch({ realityExposure: patch.realityExposure });
      out.g0 = p.g0 ?? null;
    }
  }
  if (patch.certaintyDeference !== undefined) {
    if (patch.certaintyDeference === null) {
      out.sigmaSoc2 = null;
      out.igWeight = null;
    } else {
      const p = didacticControlsToLevel1cPatch({ certaintyDeference: patch.certaintyDeference });
      out.sigmaSoc2 = p.sigmaSoc2 ?? null;
      out.igWeight = p.igWeight ?? null;
    }
  }
  if (patch.disagreementSensitivity !== undefined) {
    if (patch.disagreementSensitivity === null) {
      out.piBms = null;
      out.eOut = null;
    } else {
      const p = didacticControlsToLevel1cPatch({
        disagreementSensitivity: patch.disagreementSensitivity,
      });
      out.piBms = p.piBms ?? null;
      out.eOut = p.eOut ?? null;
    }
  }
  if (patch.conformityPressure !== undefined) {
    if (patch.conformityPressure === null) {
      out.piConformity = null;
      out.piAuth = null;
    } else {
      const p = didacticControlsToLevel1cPatch({ conformityPressure: patch.conformityPressure });
      out.piConformity = p.piConformity ?? null;
      out.piAuth = p.piAuth ?? null;
    }
  }
  if (patch.agencyDrive !== undefined) {
    if (patch.agencyDrive === null) {
      out.ePref = null;
    } else {
      const p = didacticControlsToLevel1cPatch({ agencyDrive: patch.agencyDrive });
      out.ePref = p.ePref ?? null;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// 6 Public Didactic Presets & 7 Explainer Scenarios (loaded from src/data/)
// ---------------------------------------------------------------------------

function presetById(id: Level1cPresetId): Partial<Level1cParams> {
  return LEVEL1C_PRESETS.find((p) => p.id === id)?.params ?? DEFAULT_LEVEL1C_PARAMS;
}

interface RawDidacticPresetEntry {
  readonly id: DidacticPresetId;
  readonly label: string;
  readonly summary: string;
  readonly basePresetId?: Level1cPresetId;
  readonly params?: Partial<Level1cParams>;
  readonly warmupSteps?: number;
}

export const DIDACTIC_PRESETS: readonly DidacticPresetSpec[] = (
  rawDidacticData.presets as readonly RawDidacticPresetEntry[]
).map((entry) => ({
  id: entry.id,
  label: entry.label,
  summary: entry.summary,
  warmupSteps: entry.warmupSteps,
  params: {
    ...(entry.basePresetId ? presetById(entry.basePresetId) : DEFAULT_LEVEL1C_PARAMS),
    ...(entry.params ?? {}),
  },
}));

export const DIDACTIC_SCENARIOS: Record<DidacticExplainKey, DidacticScenarioSpec> =
  rawDidacticData.scenarios as unknown as Record<DidacticExplainKey, DidacticScenarioSpec>;

// ---------------------------------------------------------------------------
// Group & Outsider Spawners (driven by shared archetypes in src/data/)
// ---------------------------------------------------------------------------

const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
let outsiderSpawnCounter = 0;

export function createOutsiderSpec(
  wx: number,
  wy: number,
  model?: Level1cModel,
  diversityIndex?: number,
  rng: () => number = Math.random,
): Level1cSpawnAgentSpec {
  const arch = getAgentArchetype("outsider");
  let meanBx = 0;
  let meanBy = 0;
  if (model && model.state.agents.length > 0) {
    for (const a of model.state.agents) {
      meanBx += a.bx;
      meanBy += a.by;
    }
    meanBx /= model.state.agents.length;
    meanBy /= model.state.agents.length;
  }
  const len = Math.hypot(meanBx, meanBy);
  const idx = diversityIndex ?? outsiderSpawnCounter++;
  // First outsider directly opposes a tight consensus; rapid subsequent clicks sweep across
  // the pluralistic 2D outside world via the golden angle + organic jitter so every outsider
  // brings a distinct view/color.
  const baseAng =
    len > 0.12
      ? Math.atan2(meanBy, meanBx) + Math.PI
      : Math.atan2(arch?.belief?.[1] ?? 0.28, arch?.belief?.[0] ?? -0.82);
  let ang = baseAng + idx * GOLDEN_ANGLE + (rng() - 0.5) * 0.36;
  if (len > 0.35 && idx > 0) {
    // Keep outside-world arrivals noticeably distinct from a tight consensus core (> 42° away)
    const consAng = Math.atan2(meanBy, meanBx);
    const diff = Math.atan2(Math.sin(ang - consAng), Math.cos(ang - consAng));
    if (Math.abs(diff) < 0.75) {
      ang += diff >= 0 ? 0.85 : -0.85;
    }
  }
  const mag = 0.62 + 0.32 * rng();
  const bx = Math.cos(ang) * mag;
  const by = Math.sin(ang) * mag;

  // Independence spectrum: weighted toward non-assimilating mavericks while spanning [0, 1]
  // down to sociable/joiner-leaning newcomers.
  const indep = clamp(Math.pow(clamp(rng(), 0, 1), 0.72), 0, 1);
  const c0 = clamp((1 - indep) * 0.75 + rng() * 0.30, 0.04, 1.05);
  const piSelf = clamp(0.25 + indep * 1.65 + rng() * 0.70, 0.25, 2.60);

  const realityExposure = clamp(0.12 + rng() * 0.86, 0.12, 0.98);
  const disagreementSensitivity = clamp(0.05 + rng() * 0.90, 0.05, 0.95);
  const certaintyDeference = clamp(rng() * (1.15 - 0.8 * indep), 0, 0.92);
  const conformityPressure = clamp(rng() * (1.10 - 0.75 * indep), 0, 0.88);
  const agencyDrive = clamp(0.15 + rng() * 0.80, 0.15, 0.95);

  const traitPatch = didacticControlsToLevel1cPatch({
    realityExposure,
    disagreementSensitivity,
    certaintyDeference,
    conformityPressure,
    agencyDrive,
  });
  const g0 = traitPatch.g0 ?? 0.5;
  const gateLogit = clamp(Math.log(g0 / (1 - g0)), -3.0, 3.2);
  const sigma2 = clamp(confidenceToSigma2(rng()), 0.022, 0.68);
  const vAng = rng() * Math.PI * 2;
  const vSpd = 0.05 + 0.14 * rng();

  const overrides: Level1cAgentOverrides = {
    g0,
    piBms: traitPatch.piBms ?? 5.5,
    eOut: traitPatch.eOut ?? 0.48,
    sigmaSoc2: traitPatch.sigmaSoc2 ?? 0.5,
    igWeight: traitPatch.igWeight ?? 0.6,
    piConformity: traitPatch.piConformity ?? 1.2,
    piAuth: traitPatch.piAuth ?? 1.1,
    ePref: traitPatch.ePref ?? 0.54,
    c0,
    piSelf,
  };

  return {
    x: wx,
    y: wy,
    vx: Math.cos(vAng) * vSpd,
    vy: Math.sin(vAng) * vSpd,
    bx,
    by,
    sx: bx,
    sy: by,
    sigma2,
    gateLogit,
    groupTag: arch?.groupTag ?? "outsider",
    overrides,
  };
}

export function createCultGroupSpecs(wx: number, wy: number, count = 8): Level1cSpawnAgentSpec[] {
  const n = Math.max(3, count);
  const innerN = Math.min(3, Math.floor((n - 1) / 2));
  const outerN = Math.max(1, n - 1 - innerN);
  return expandLayoutGroup({
    kind: "concentric",
    center: [wx, wy],
    archetype: "cult",
    rings: [
      { count: 1, r: 0, sigma2: 0.025 },
      { count: innerN, r: 0.085, sigma2: 0.055 },
      { count: outerN, r: 0.175, sigma2: 0.15 },
    ],
  }).map((pl) => ({
    x: pl.x,
    y: pl.y,
    vx: pl.vx,
    vy: pl.vy,
    bx: pl.bx,
    by: pl.by,
    sx: pl.bx,
    sy: pl.by,
    sigma2: pl.sigma2,
    gateLogit: pl.gateLogit,
    groupTag: pl.groupTag,
    overrides: pl.overrides as Partial<Level1cAgentOverrides> | undefined,
  }));
}

export function createMainstreamGroupSpecs(
  wx: number,
  wy: number,
  count = 8,
): Level1cSpawnAgentSpec[] {
  const n = Math.max(3, count);
  return expandLayoutGroup({
    kind: "ring",
    count: n,
    center: [wx, wy],
    innerCount: 2,
    innerRadius: 0.09,
    rx: 0.22,
    ry: 0.22,
    swirlSpeed: 0.06,
    archetype: "mainstream",
  }).map((pl) => ({
    x: pl.x,
    y: pl.y,
    vx: pl.vx,
    vy: pl.vy,
    bx: pl.bx,
    by: pl.by,
    sx: pl.bx,
    sy: pl.by,
    sigma2: pl.sigma2,
    gateLogit: pl.gateLogit,
    groupTag: pl.groupTag,
    overrides: pl.overrides as Partial<Level1cAgentOverrides> | undefined,
  }));
}

// ---------------------------------------------------------------------------
// Hover Decomposition Tooltips (`describeLevel1cHover`)
// ---------------------------------------------------------------------------

export function describeLevel1cHover(
  target: RealmHoverTarget,
  snapshot: RealmSnapshot,
  showErrors: boolean,
): RealmHoverText | null {
  if (target.kind === "reality") {
    const patch = snapshot.patch;
    return {
      composite: [
        { type: "dot", fill: beliefVecColor(patch.bx, patch.by), stroke: "#ffffff" },
        { type: "ring", color: "#fbbf24", dash: "3 2" },
      ],
      title: "Reality Evidence Patch ◎",
      sub: `Strength ${patch.strength.toFixed(1)} · Radius ${patch.radius.toFixed(2)}`,
      layers: [
        {
          icon: { type: "fill", color: beliefVecColor(patch.bx, patch.by) },
          name: "Direct-contact signal",
          text: `Un-gated exogenous evidence pulling nearby agents toward (${patch.bx.toFixed(2)}, ${patch.by.toFixed(2)}), bypassing shelter and voluntary eye-closing.`,
        },
        {
          icon: { type: "ring", color: "#fbbf24", dash: "3 2" },
          name: "Reach",
          text: "Drag the gold ring on the map to reposition evidence across the room.",
        },
      ],
      hint: "Click to tune radius, strength, or signal in the bottom dock.",
    };
  }

  if (target.kind === "site") {
    const rg = snapshot.resourceGrid;
    if (!rg) return null;
    const dVal = rg.density[target.id] ?? 0;
    if (Math.abs(dVal) <= 0.01) return null;
    const yVal = rg.yieldGrid[target.id] ?? 0;
    const isStubborn = dVal < 0;
    const color = isStubborn ? "#f59e0b" : "#34d399";
    const pctDensity = Math.round(clamp(Math.abs(dVal), 0, 1) * 100);
    const pctYield = Math.round(clamp(yVal, 0, 1) * 100);
    const thresh = isStubborn ? STUBBORN_SITE_THRESHOLD : SOFT_SITE_THRESHOLD;
    const gx = target.id % rg.dim;
    const gy = Math.floor(target.id / rg.dim);
    return {
      composite: [
        { type: "dot", fill: color, stroke: "#ffffff" },
        { type: "ring", color, dash: isStubborn ? "4 3" : undefined, width: 1.5 },
      ],
      title: isStubborn
        ? `Stubborn Collective Pixel (${gx}, ${gy})`
        : `Soft Resource Pixel (${gx}, ${gy})`,
      sub: `Density ${pctDensity}% · Threshold K=${thresh.toFixed(2)} · Yield ${pctYield}%`,
      layers: [
        {
          icon: { type: "dot", fill: color, stroke: "#ffffff" },
          name: isStubborn ? "Cooperative work seam" : "Beak-contact grazing",
          text: isStubborn
            ? "Too tough for one agent alone (<25% yield). Needs a group gathered along the seam + Shapeable world."
            : "Bitten away pixel-by-pixel whenever an agent touches it, leaving visible ragged outlines.",
        },
        {
          icon: { type: "ring", color, width: 1.5 },
          name: "Natural steady regrowth",
          text: "Untouched fertile pixels regrow organically over time without spawning sudden deposits.",
        },
      ],
      hint: "Raise Shapeable world (η_W) to soften resistance across both soft meadows and stubborn veins.",
    };
  }

  if (target.kind === "edge") {
    const a = snapshot.agents[target.from];
    const b = snapshot.agents[target.to];
    const w = snapshot.W[target.from * snapshot.agents.length + target.to] ?? 0;
    if (!a || !b) return null;
    const gap = Math.hypot(a.bx - b.sx, a.by - b.sy);
    return {
      composite: [
        {
          type: "line",
          color: target.branch ? "#fde047" : "#38bdf8",
          width: target.branch ? 3 : 2,
        },
      ],
      title: `#${a.id} → #${b.id}${target.branch ? " · Primary Parent" : " · Peer Trust"}`,
      sub: `Weight W=${Math.round(w * 100)}% · Speech gap ${gap.toFixed(2)}`,
      layers: [
        {
          icon: { type: "line", color: target.branch ? "#fde047" : "#38bdf8", width: 2.5 },
          name: "Bayesian trust",
          text:
            target.branch
              ? `#${a.id} looks up to #${b.id} as its most trusted epistemic anchor.`
              : `#${a.id} listens to #${b.id}'s speech at weight ${Math.round(w * 100)}%.`,
        },
      ],
      hint: showErrors
        ? "Red dashed halos show where speech disagreement creates epistemic surprise."
        : undefined,
    };
  }

  const a = snapshot.agents[target.id];
  if (!a) return null;
  const tagLabel =
    a.groupTag === "cult"
      ? "Cult member"
      : a.groupTag === "mainstream"
        ? "Mainstream member"
        : a.groupTag === "outsider"
          ? "Outsider"
          : a.authority > 0.62
            ? "Epistemic anchor"
            : "Agent";
  return {
    composite: [
      { type: "fill", color: beliefVecColor(a.bx, a.by) },
      { type: "outline", color: beliefVecColor(a.sx, a.sy), width: 2 },
      { type: "ring", color: "rgba(255,255,255,0.65)", width: 1.2 },
    ],
    title: `#${a.id} · ${tagLabel}`,
    sub: `${certaintyWord(a.sigma2)} (σ²=${a.sigma2.toFixed(2)}) · Agency ${Math.round(a.empowerment * 100)}%`,
    layers: [
      {
        icon: { type: "fill", color: beliefVecColor(a.bx, a.by) },
        name: "Private belief bᵢ",
        text: `Holds (${a.bx.toFixed(2)}, ${a.by.toFixed(2)}) with openness gate g=${Math.round(a.gate * 100)}%.`,
      },
      {
        icon: { type: "outline", color: beliefVecColor(a.sx, a.sy), width: 2.5 },
        name: "Public speech sᵢ",
        text:
          a.maskGap > 0.14
            ? `Masks private doubt behind compliant speech (${Math.round(a.maskGap * 100)}% split).`
            : "Public expression aligns closely with private conviction.",
      },
      {
        icon: { type: "reach", color: "#38bdf8" },
        name: "World & Social Agency",
        text: `World pull ${a.worldResp.toFixed(2)} · Peer influence ${a.socialResp.toFixed(2)} · Free energy ${a.freeEnergy.toFixed(2)}.`,
      },
      ...(snapshot.needsEnabled && a.vitality !== undefined
        ? [
            {
              icon: {
                type: "ring" as const,
                color: a.vitality > 0.45 ? "#34d399" : "#f59e0b",
                width: 2,
              },
              name: "Metabolic Vitality",
              text: `${Math.round(a.vitality * 100)}% full — depletes with motion and refills when harvesting nearby resource sites.`,
            },
          ]
        : []),
    ],
    hint: "Click to inspect forces, pin belief/certainty, or tune personal sensitivity.",
  };
}

// ---------------------------------------------------------------------------
// Controller: Stateful Didactic Simulation + Glide & Snapshot Builder
// ---------------------------------------------------------------------------

interface ActiveGlide {
  start: DidacticControls;
  target: DidacticControls;
  progress: number;
  duration: number;
  focusRole?: "apex" | "exposed";
}

function smoothstep(x: number): number {
  const t = clamp(x, 0, 1);
  return t * t * (3 - 2 * t);
}

const TERM_FORCE_COLORS: Readonly<Record<string, { readonly label: string; readonly color: string }>> =
  rawDidacticData.termForces;

export class Level1cDidacticController {
  public model: Level1cModel;
  private activePreset: DidacticPresetSpec;
  private seed: number;
  private glide: ActiveGlide | null = null;
  private trailX: number[][] = [];
  private trailY: number[][] = [];
  private lastTrailRecordT = -1;
  private soaBuf: MutableWorldFrameSoA | null = null;
  private soaFrameId = 0;

  constructor(
    initialPresetId: DidacticPresetId = "flock",
    seed = 42,
    initialOverrides?: Partial<Level1cParams>,
  ) {
    this.seed = seed;
    const spec = DIDACTIC_PRESETS.find((p) => p.id === initialPresetId) ?? DIDACTIC_PRESETS[0]!;
    this.activePreset = spec;
    const mergedParams = initialOverrides
      ? { ...spec.params, ...initialOverrides }
      : spec.params;
    this.model = new Level1cModel(mergedParams, seed);
    this.postInitPreset(spec);
  }

  private postInitPreset(spec: DidacticPresetSpec): void {
    this.trailX = [];
    this.trailY = [];
    this.lastTrailRecordT = -1;
    this.soaBuf = null;
    const warm = spec.warmupSteps ?? 20;
    for (let k = 0; k < warm; k++) {
      this.model.step(0.025);
    }
    this.syncTrailBuffers();
  }

  public setPopulation(nAgents: number): void {
    const n = Math.max(1, Math.min(3000, Math.round(nAgents)));
    const controls = this.getControls();
    const cur = this.model.state.params;
    const isLarge = n > LEVEL1C_SPARSE_THRESHOLD;
    const bodyRadius = isLarge ? 0.09 : 0.145;
    const arenaRadius = isLarge ? recommendedArenaRadius(n, bodyRadius) : Math.max(0.98, recommendedArenaRadius(n, bodyRadius));
    const worldRadius = isLarge ? 0.46 : 0.22;
    const senseRadius = isLarge ? 0.32 : 0.36;
    const patch = didacticControlsToLevel1cPatch(controls);
    this.glide = null;
    this.trailX = [];
    this.trailY = [];
    this.lastTrailRecordT = -1;
    this.soaBuf = null;
    this.model = new Level1cModel(
      {
        ...cur,
        ...patch,
        nAgents: n,
        arenaRadius,
        bodyRadius,
        worldRadius,
        senseRadius,
        presetLayout: "default",
      },
      this.seed,
    );
    const warm = isLarge ? 4 : 16;
    for (let k = 0; k < warm; k++) {
      this.model.step(0.025);
    }
    this.syncTrailBuffers();
  }

  private syncTrailBuffers(): void {
    const agents = this.model.state.agents;
    while (this.trailX.length < agents.length) {
      this.trailX.push([]);
      this.trailY.push([]);
    }
    if (this.model.state.time - this.lastTrailRecordT >= 0.06 || this.lastTrailRecordT < 0) {
      this.lastTrailRecordT = this.model.state.time;
      for (let i = 0; i < agents.length; i++) {
        const tx = this.trailX[i]!;
        const ty = this.trailY[i]!;
        tx.push(agents[i]!.x);
        ty.push(agents[i]!.y);
        if (tx.length > 18) {
          tx.shift();
          ty.shift();
        }
      }
    }
  }

  public getControls(): DidacticControls {
    return level1cParamsToDidacticControls(this.model.state.params, this.model.isLoopEnabled());
  }

  public setControls(patch: Partial<DidacticControls>, cancelGlide = true): void {
    if (cancelGlide) this.glide = null;
    if (patch.loopEnabled !== undefined) {
      this.model.setLoopEnabled(patch.loopEnabled);
    }
    const levelPatch = didacticControlsToLevel1cPatch(patch);
    if (Object.keys(levelPatch).length > 0) {
      this.model.setParamsInPlace(levelPatch);
    }
  }

  public applyPreset(presetId: DidacticPresetId): void {
    const spec = DIDACTIC_PRESETS.find((p) => p.id === presetId) ?? DIDACTIC_PRESETS[0]!;
    this.activePreset = spec;
    this.glide = null;
    const curAspect = this.model.state.params.arenaAspect;
    this.model = new Level1cModel(
      curAspect > 0 ? { ...spec.params, arenaAspect: curAspect } : spec.params,
      this.seed,
    );
    this.postInitPreset(spec);
  }

  public startPresetGlide(presetId: DidacticPresetId): void {
    const spec = DIDACTIC_PRESETS.find((p) => p.id === presetId) ?? DIDACTIC_PRESETS[0]!;

    // Only Cult vs. Mainstream (heterogeneous layout) and Solo (N = 1 quest) reset the scene.
    // All uniform regime presets smoothly glide the 7 sliders in-place without resetting agents
    // or toggling the active Needs layer.
    if (presetId === "cult_vs_mainstream" || presetId === "solo") {
      this.applyPreset(presetId);
      return;
    }

    const startControls = this.getControls();
    const targetParams: Level1cParams = { ...DEFAULT_LEVEL1C_PARAMS, ...spec.params };
    const targetControls: DidacticControls = {
      ...level1cParamsToDidacticControls(targetParams, true),
      needsEnabled: startControls.needsEnabled,
    };

    // Clear group-level cult/mainstream overrides when gliding into a uniform regime so every
    // member responds to the gliding sliders (preserving any user-dropped outsiders).
    const groupIdsToClear: number[] = [];
    for (const a of this.model.state.agents) {
      if (a.groupTag === "cult" || a.groupTag === "mainstream") {
        a.groupTag = null;
        groupIdsToClear.push(a.id);
      }
    }
    if (groupIdsToClear.length > 0) {
      this.model.setAgentOverrides(groupIdsToClear, {
        piBms: null,
        c0: null,
        eOut: null,
        igWeight: null,
        sigmaSoc2: null,
        piConformity: null,
        piAuth: null,
        g0: null,
        ePref: null,
        piSelf: null,
      });
    }

    const startControlsNow = this.getControls();
    this.activePreset = spec;
    this.model.setLoopEnabled(true);
    this.glide = {
      start: startControlsNow,
      target: targetControls,
      progress: 0,
      duration: 1.15,
    };
  }

  /**
   * Apply a regime preset's agent-level traits exclusively to `ids` via per-agent overrides
   * without disturbing unselected agents or global room sliders.
   */
  public applyPresetToSelection(presetId: DidacticPresetId, ids: readonly number[]): boolean {
    const validIds = ids.filter((id) => Boolean(this.model.state.agents[id]));
    if (validIds.length === 0) return false;

    if (presetId === "cult_vs_mainstream" && validIds.length >= 2) {
      const cultOvr = getAgentArchetype("cult")?.overrides ?? {};
      const mainOvr = getAgentArchetype("mainstream")?.overrides ?? {};
      const split = Math.ceil(validIds.length / 2);
      const cultIds = validIds.slice(0, split);
      const mainIds = validIds.slice(split);
      this.model.setAgentOverrides(cultIds, cultOvr);
      for (const id of cultIds) {
        const a = this.model.state.agents[id];
        if (a) a.groupTag = "cult";
      }
      this.model.setAgentOverrides(mainIds, mainOvr);
      for (const id of mainIds) {
        const a = this.model.state.agents[id];
        if (a) a.groupTag = "mainstream";
      }
      this.model.setLoopEnabled(true);
      return true;
    }

    const effectiveId: DidacticPresetId =
      presetId === "cult_vs_mainstream" ? "cult" : presetId;
    const spec = DIDACTIC_PRESETS.find((p) => p.id === effectiveId) ?? DIDACTIC_PRESETS[0]!;
    const targetParams: Level1cParams = { ...DEFAULT_LEVEL1C_PARAMS, ...spec.params };
    const targetCtrl = level1cParamsToDidacticControls(targetParams, true);
    const ovr = agentOverridesFromDidactic({
      realityExposure: targetCtrl.realityExposure,
      disagreementSensitivity: targetCtrl.disagreementSensitivity,
      certaintyDeference: targetCtrl.certaintyDeference,
      conformityPressure: targetCtrl.conformityPressure,
      agencyDrive: targetCtrl.agencyDrive,
    });
    this.model.setAgentOverrides(validIds, ovr);
    for (const id of validIds) {
      const a = this.model.state.agents[id];
      if (a && a.groupTag !== "outsider") {
        a.groupTag = effectiveId === "cult" ? "cult" : null;
      }
    }
    this.model.setLoopEnabled(true);
    return true;
  }

  public startScenarioGlide(sc: DidacticScenarioSpec): void {
    if (sc.presetId && sc.presetId !== this.activePreset.id) {
      this.applyPreset(sc.presetId);
    }
    this.model.setLoopEnabled(true);
    if (sc.patch) {
      this.model.setParamsInPlace(sc.patch);
    }
    const start = this.getControls();
    const target: DidacticControls = { ...start, ...sc.targetControls, loopEnabled: true };
    this.glide = {
      start,
      target,
      progress: 0,
      duration: sc.duration ?? 1.4,
      focusRole: sc.focusRole,
    };
  }

  public reset(): void {
    this.applyPreset(this.activePreset.id);
  }

  public isGliding(): boolean {
    return this.glide !== null;
  }

  public advanceGlideOnly(
    dtSim: number,
    wallElapsedSec: number,
  ): { readonly glideCompletedAgentId?: number } {
    let glideCompletedAgentId: number | undefined;
    if (this.glide) {
      const dtWall = wallElapsedSec > 0 ? wallElapsedSec : Math.max(0.016, dtSim);
      this.glide.progress = Math.min(1, this.glide.progress + dtWall / Math.max(0.2, this.glide.duration));
      const s = smoothstep(this.glide.progress);
      const a = this.glide.start;
      const b = this.glide.target;
      const blended: DidacticControls = {
        realityExposure: a.realityExposure + (b.realityExposure - a.realityExposure) * s,
        worldMalleability: a.worldMalleability + (b.worldMalleability - a.worldMalleability) * s,
        disagreementSensitivity:
          a.disagreementSensitivity + (b.disagreementSensitivity - a.disagreementSensitivity) * s,
        certaintyDeference: a.certaintyDeference + (b.certaintyDeference - a.certaintyDeference) * s,
        binaryThinking: a.binaryThinking + (b.binaryThinking - a.binaryThinking) * s,
        conformityPressure: a.conformityPressure + (b.conformityPressure - a.conformityPressure) * s,
        agencyDrive: a.agencyDrive + (b.agencyDrive - a.agencyDrive) * s,
        terrainMode: s < 0.15 ? a.terrainMode : b.terrainMode,
        needsEnabled: s < 0.15 ? a.needsEnabled : b.needsEnabled,
        loopEnabled: true,
      };
      this.setControls(blended, false);
      if (this.glide.progress >= 1) {
        const role = this.glide.focusRole;
        this.glide = null;
        if (role) {
          glideCompletedAgentId = this.pickFocusAgentId(role);
        }
      }
    }
    return glideCompletedAgentId !== undefined ? { glideCompletedAgentId } : {};
  }

  public step(
    dtSim: number,
    wallElapsedSec: number,
  ): { readonly glideCompletedAgentId?: number } {
    const glideRes = this.advanceGlideOnly(dtSim, wallElapsedSec);
    this.model.step(dtSim);
    this.syncTrailBuffers();
    return glideRes;
  }

  private pickFocusAgentId(role: "apex" | "exposed"): number | undefined {
    const agents = this.model.state.agents;
    if (agents.length === 0) return undefined;
    let bestId = agents[0]!.id;
    let bestScore = -Infinity;
    for (const a of agents) {
      const score = role === "apex" ? 1 / Math.max(0.02, a.sigma2) : a.geomExposure + a.maskGap * 1.4;
      if (score > bestScore) {
        bestScore = score;
        bestId = a.id;
      }
    }
    return bestId;
  }

  public spawnOutsiderAt(wx: number, wy: number): number[] {
    const ids = this.model.addAgents([createOutsiderSpec(wx, wy, this.model)]);
    this.syncTrailBuffers();
    return ids;
  }

  public spawnCultGroupAt(wx: number, wy: number, count = 8): number[] {
    const ids = this.model.addAgents(createCultGroupSpecs(wx, wy, count));
    this.syncTrailBuffers();
    return ids;
  }

  public spawnMainstreamGroupAt(wx: number, wy: number, count = 8): number[] {
    const ids = this.model.addAgents(createMainstreamGroupSpecs(wx, wy, count));
    this.syncTrailBuffers();
    return ids;
  }

  public buildSnapshot(selectedFocalId: number | null, includeForces = true): RealmSnapshot {
    const st = this.model.state;
    const P = st.params;
    const rawAgents = st.agents;
    const N = rawAgents.length;

    if (st.sparseMode) {
      return this.buildSparseSnapshot(selectedFocalId, includeForces);
    }

    const W = new Float64Array(N * N);

    if (!st.sparseMode && st.channel && !P.commCut) {
      W.set(st.channel.weights.subarray(0, N * N));
    }

    // Compute symmetric spatial kernel K_ij ONCE (N*(N-1)/2 exp calls instead of 3*N^2)
    const pairK = new Float64Array(N * N);
    const rSense = Math.max(1e-4, P.senseRadius);
    const inv2rSense2 = 1 / (2 * rSense * rSense);
    for (let i = 0; i < N; i++) {
      const ai = rawAgents[i]!;
      const rowI = i * N;
      for (let j = i + 1; j < N; j++) {
        const aj = rawAgents[j]!;
        const dx = ai.x - aj.x;
        const dy = ai.y - aj.y;
        const k = Math.exp(-(dx * dx + dy * dy) * inv2rSense2);
        pairK[rowI + j] = k;
        pairK[j * N + i] = k;
      }
    }

    const inTrust = new Float64Array(N);
    const outTrust = new Float64Array(N);
    const kSum = new Float64Array(N);
    const parentId = new Int32Array(N).fill(-1);
    const bestOutW = new Float64Array(N);

    for (let i = 0; i < N; i++) {
      const ai = rawAgents[i]!;
      const rowI = i * N;
      let bestW = 0.24;
      let bestJ = -1;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const aj = rawAgents[j]!;
        const w = W[rowI + j]!;
        const K = pairK[rowI + j]!;
        outTrust[i] += w * K;
        inTrust[j] += w * K;
        kSum[i] += K;
        if (w > bestW && aj.sigma2 < ai.sigma2 * 0.94) {
          bestW = w;
          bestJ = j;
        }
      }
      parentId[i] = bestJ;
      bestOutW[i] = bestJ >= 0 ? bestW : 0;
    }
    for (let i = 0; i < N; i++) {
      const ks = kSum[i]!;
      if (ks > 0.05) {
        outTrust[i] /= ks;
        inTrust[i] /= ks;
      } else {
        outTrust[i] = 0;
        inTrust[i] = 0;
      }
    }

    // Break any cycle when computing tree tier depth from anchor downward
    const tierDepth = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      let cur = parentId[i]!;
      let depth = 0;
      let steps = 0;
      while (cur >= 0 && steps < N) {
        depth++;
        if (cur === i) {
          depth = 0;
          break;
        }
        cur = parentId[cur]!;
        steps++;
      }
      tierDepth[i] = depth;
    }

    // Authority score: incoming support + precision certainty
    const authority = new Float64Array(N);
    let apexId = 0;
    let bestAuth = -Infinity;
    for (let i = 0; i < N; i++) {
      const a = rawAgents[i]!;
      const cert = sigma2ToConfidence(a.sigma2);
      const auth = clamp(0.45 * Math.min(1, inTrust[i]! * 1.45) + 0.55 * cert, 0, 1);
      authority[i] = auth;
      if (auth > bestAuth) {
        bestAuth = auth;
        apexId = a.id;
      }
    }

    // Connected components -> clusters & cult membrane enclosure depth
    const clusterIdArr = new Int32Array(N).fill(-1);
    const clusters: RealmCluster[] = [];
    const proxCut = Math.max(0.32, P.senseRadius * 1.45);
    let nextCid = 0;

    for (let i = 0; i < N; i++) {
      if (clusterIdArr[i]! >= 0) continue;
      const queue = [i];
      const members: number[] = [];
      clusterIdArr[i] = nextCid;
      while (queue.length > 0) {
        const u = queue.shift()!;
        members.push(u);
        const au = rawAgents[u]!;
        for (let v = 0; v < N; v++) {
          if (clusterIdArr[v]! >= 0) continue;
          const av = rawAgents[v]!;
          const dist = Math.hypot(au.x - av.x, au.y - av.y);
          const strongLink =
            !P.commCut && (W[u * N + v]! >= 0.28 || W[v * N + u]! >= 0.28);
          const closeBelief = Math.hypot(au.bx - av.bx, au.by - av.by) < 0.72;
          if (dist <= proxCut && closeBelief && (strongLink || dist <= P.bodyRadius * 2.1)) {
            clusterIdArr[v] = nextCid;
            queue.push(v);
          }
        }
      }

      const size = members.length;
      if (size >= 2) {
        const memberSet = new Set(members);
        let mx = 0;
        let my = 0;
        let mbx = 0;
        let mby = 0;
        let meanGate = 0;
        let meanGeom = 0;
        let meanMask = 0;
        let minSig2 = Infinity;
        let meanSig2 = 0;
        let maxClInTrust = 0;
        let sumClInTrust = 0;
        let inWSum = 0;
        let inWCount = 0;
        let outWSum = 0;
        let outWCount = 0;
        for (const m of members) {
          const am = rawAgents[m]!;
          mx += am.x;
          my += am.y;
          mbx += am.bx;
          mby += am.by;
          meanGate += am.gate;
          meanGeom += am.geomExposure;
          meanMask += am.maskGap;
          if (am.sigma2 < minSig2) minSig2 = am.sigma2;
          meanSig2 += am.sigma2;
          if (inTrust[m]! > maxClInTrust) maxClInTrust = inTrust[m]!;
          sumClInTrust += inTrust[m]!;
          if (!P.commCut) {
            for (let j = 0; j < N; j++) {
              if (j === m) continue;
              const w = W[m * N + j]!;
              if (memberSet.has(j)) {
                inWSum += w;
                inWCount++;
              } else {
                outWSum += w;
                outWCount++;
              }
            }
          }
        }
        mx /= size;
        my /= size;
        mbx /= size;
        mby /= size;
        meanGate /= size;
        meanGeom /= size;
        meanMask /= size;
        meanSig2 /= size;
        const meanClInTrust = sumClInTrust / size;
        const avgInW = inWCount > 0 ? inWSum / inWCount : 0;
        const avgOutW = outWCount > 0 ? outWSum / outWCount : 0;

        let maxR = P.bodyRadius * 1.4;
        for (const m of members) {
          const am = rawAgents[m]!;
          maxR = Math.max(maxR, Math.hypot(am.x - mx, am.y - my) + P.bodyRadius * 0.75);
        }

        // Pure emergent enclosure readout: zero parameter sniffing
        const coherence = clamp(Math.hypot(mbx, mby) / 0.78, 0, 1);
        const gateShelter = clamp((0.64 - meanGate) / 0.44, 0, 1);
        const geomShelter = clamp((0.54 - meanGeom) / 0.32, 0, 1);
        const shelterFactor =
          gateShelter > 0
            ? clamp(Math.pow(gateShelter, 0.75) * (0.55 + 0.45 * geomShelter), 0, 1)
            : 0;
        const apexCert = clamp((sigma2ToConfidence(minSig2) - 0.55) / 0.4, 0, 1);
        const meanCert = clamp((sigma2ToConfidence(meanSig2) - 0.4) / 0.48, 0, 1);
        const trustFocus = clamp((maxClInTrust - meanClInTrust) * 2.5, 0, 1);
        const coreFactor = clamp(0.45 * apexCert + 0.35 * meanCert + 0.2 * trustFocus, 0, 1);
        const maskFactor = clamp(meanMask / 0.22, 0, 1);
        const insularity =
          outWCount > 0
            ? clamp((avgInW - avgOutW) / 0.4, 0, 1)
            : clamp((avgInW - 0.46) / 0.22, 0, 1);
        const socialClosure = clamp(0.65 * insularity + 0.35 * maskFactor, 0, 1);
        const rawEnc =
          size >= 4
            ? coherence * shelterFactor * (0.55 * coreFactor + 0.45 * socialClosure)
            : 0;
        const enclosure = rawEnc > 0.08 ? clamp(rawEnc * 1.25, 0, 1) : 0;

        clusters.push({
          id: nextCid,
          x: mx,
          y: my,
          radius: maxR,
          size,
          meanBx: mbx,
          meanBy: mby,
          enclosure,
        });
      }
      nextCid++;
    }

    const pinnedBeliefId = this.model.getPinnedBeliefId();
    const edges: RealmEdge[] = [];
    const effCutoff = N > 32 ? 0.12 : 0.08;
    const maxPeerEdgesPerAgent = N > 32 ? 6 : N;
    for (let i = 0; i < N; i++) {
      const a = rawAgents[i]!;
      const rowI = i * N;
      const rowCandidates: RealmEdge[] = [];
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const w = W[rowI + j]!;
        const isBranch = parentId[i] === j;
        const K = pairK[rowI + j]!;
        const effWeight = w * K;
        if (!isBranch && (w < 0.14 || effWeight < effCutoff)) continue;
        const b = rawAgents[j]!;
        const surprise = 0.5 * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const edge: RealmEdge = {
          from: i,
          to: j,
          weight: w,
          effWeight,
          isPrimaryBranch: isBranch,
          surprise,
          maskStrain: b.maskGap,
        };
        if (isBranch) {
          edges.push(edge);
        } else {
          rowCandidates.push(edge);
        }
      }
      if (rowCandidates.length > maxPeerEdgesPerAgent) {
        rowCandidates.sort((u, v) => v.effWeight - u.effWeight);
        for (let k = 0; k < maxPeerEdgesPerAgent; k++) edges.push(rowCandidates[k]!);
      } else {
        for (let k = 0; k < rowCandidates.length; k++) edges.push(rowCandidates[k]!);
      }
    }

    this.syncTrailBuffers();
    const agents: RealmAgent[] = new Array(N);
    const clusterEncById = new Float64Array(Math.max(1, nextCid));
    for (const cl of clusters) {
      clusterEncById[cl.id] = cl.enclosure;
    }
    let maxTierDepth = 0;
    let maskingCount = 0;
    let isolatedCount = 0;
    let sumEmp = 0;
    let sumCoh = 0;
    let covX = 0;
    let covY = 0;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;

    for (let i = 0; i < N; i++) {
      const a = rawAgents[i]!;
      const localZ = this.model.sampleLocalWorldFast(a.x, a.y);
      const speed = Math.hypot(a.vx, a.vy);
      const cid = clusterIdArr[i]!;
      const clEnc = cid >= 0 ? clusterEncById[cid]! : 0;
      const wingMorph = clamp((speed / 0.32) * (1 - 0.65 * clEnc), 0, 1);

      const xiWorld = clamp(Math.hypot(a.bx - localZ.zx, a.by - localZ.zy) * a.effExposure, 0, 1.5);
      const xiMask = clamp(a.maskGap, 0, 1.5);
      let xiPeers = 0;
      if (!P.commCut) {
        const rowI = i * N;
        let peerGapNum = 0;
        let peerGapDen = 0;
        for (let j = 0; j < N; j++) {
          if (i === j) continue;
          const K = pairK[rowI + j]!;
          if (K < 0.135) continue; // exp(-2) = 0.135 -> equivalent to d <= 2 * rSense
          const b = rawAgents[j]!;
          peerGapNum += K * Math.hypot(a.bx - b.sx, a.by - b.sy);
          peerGapDen += K;
        }
        if (peerGapDen > 1e-6) {
          xiPeers = clamp(peerGapNum / peerGapDen, 0, 1.5);
        }
      }
      const realityStrain = clamp(a.worldErr * 0.65 + xiMask * 0.45, 0, 1);

      if (a.alive) {
        if (tierDepth[i]! > maxTierDepth) maxTierDepth = tierDepth[i]!;
        if (a.maskGap > 0.16) maskingCount++;
        if (inTrust[i]! < 0.08 && outTrust[i]! < 0.08) isolatedCount++;
        sumEmp += a.empowerment;
        sumCoh += Math.hypot(a.bx, a.by);
        covX += a.bx;
        covY += a.by;
        sxx += a.bx * a.bx;
        sxy += a.bx * a.by;
        syy += a.by * a.by;
      }

      agents[i] = {
        id: a.id,
        alive: a.alive,
        x: a.x,
        y: a.y,
        vx: a.vx,
        vy: a.vy,
        bx: a.bx,
        by: a.by,
        sx: a.sx,
        sy: a.sy,
        sigma2: a.sigma2,
        pinnedSigma2: a.pinnedSigma2,
        isBeliefPinned: pinnedBeliefId === a.id,
        gate: a.gate,
        geomExposure: a.geomExposure,
        effExposure: a.effExposure,
        actionAim: a.actionAim,
        empowerment: a.empowerment,
        worldResp: a.worldResp,
        socialResp: a.socialResp,
        agencyDeficit: a.agencyDeficit,
        freeEnergy: a.freeEnergy,
        maskGap: a.maskGap,
        inTrust: inTrust[i]!,
        outTrust: outTrust[i]!,
        authority: authority[i]!,
        parentId: parentId[i]!,
        tierDepth: tierDepth[i]!,
        clusterId: cid,
        wingMorph,
        localWorldBx: localZ.zx,
        localWorldBy: localZ.zy,
        realityStrain,
        xiWorld,
        xiPeers,
        xiMask,
        vitality: P.needsEnabled ? a.vitality : undefined,
        groupTag: a.groupTag,
        hasCustomOverrides: hasCustomLevel1cOverrides(a),
        trailX: this.trailX[i] ?? [],
        trailY: this.trailY[i] ?? [],
      };
    }

    // 2D belief covariance dimensionality (1 = 1D polarized, 2 = rich 2D hue wheel)
    let aliveCount = 0;
    for (let i = 0; i < N; i++) {
      if (st.agents[i]!.alive) aliveCount += 1;
    }

    let dimensionality = 1.0;
    if (aliveCount >= 2) {
      const mx = covX / aliveCount;
      const my = covY / aliveCount;
      const cxx = Math.max(0, sxx / aliveCount - mx * mx);
      const cyy = Math.max(0, syy / aliveCount - my * my);
      const cxy = sxy / aliveCount - mx * my;
      const tr = cxx + cyy;
      const det = Math.max(0, cxx * cyy - cxy * cxy);
      const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
      const l1 = 0.5 * (tr + disc);
      const l2 = 0.5 * (tr - disc);
      dimensionality = l1 > 1e-5 ? clamp(1 + l2 / l1, 1, 2) : 1.0;
    }

    // Grid projection & world shaping coverage fraction
    const fld = st.field;
    const cellN = fld.cellCount;
    const alpha = new Float32Array(cellN);
    const zxF = new Float32Array(cellN);
    const zyF = new Float32Array(cellN);
    const lamF = new Float32Array(cellN);
    let alphaSum = 0;
    for (let g = 0; g < cellN; g++) {
      zxF[g] = fld.zx[g]!;
      zyF[g] = fld.zy[g]!;
      lamF[g] = fld.lambda[g]!;
      const cg = fld.gridC[g]!;
      const den = lamF[g]! + cg;
      const aVal = den > 1e-9 ? clamp(cg / den, 0, 1) : 0;
      alpha[g] = aVal;
      alphaSum += aVal;
    }
    const worldCoverage = cellN > 0 ? clamp((alphaSum / cellN) * 2.8, 0, 1) : 0;

    // Hierarchy asymmetry (Gini / peak spread on inTrust)
    let maxIn = 0;
    let avgIn = 0;
    for (let i = 0; i < N; i++) {
      if (inTrust[i]! > maxIn) maxIn = inTrust[i]!;
      avgIn += inTrust[i]!;
    }
    avgIn /= Math.max(1, N);
    const hierarchyAsymmetry = clamp((maxIn - avgIn) * 3.8, 0, 1);

    const focalId =
      selectedFocalId !== null && selectedFocalId >= 0 && selectedFocalId < N
        ? selectedFocalId
        : apexId;
    const focalAgent = agents[focalId];
    const breakdown = includeForces && N > 0 ? this.model.evalTermBreakdown(focalId) : null;
    const focalForces: RealmForceItem[] = [];
    if (breakdown) {
      for (const term of breakdown.terms) {
        if (!term.enabled || !term.grad) continue;
        const meta = TERM_FORCE_COLORS[term.id];
        if (!meta) continue;
        const fx = -term.grad.dFdx;
        const fy = -term.grad.dFdy;
        const mag = Math.hypot(fx, fy);
        if (!Number.isFinite(mag) || mag <= 1e-6) continue;
        focalForces.push({
          id: term.id,
          label: meta.label,
          color: meta.color,
          x: fx,
          y: fy,
          mag,
        });
      }
      focalForces.sort((a, b) => b.mag - a.mag);
    }

    const focalErrors: RealmErrorItem[] = focalAgent
      ? [
          { label: "World discrepancy ξ_world", color: "#34d399", val: focalAgent.xiWorld },
          { label: "Peer disagreement ξ_peers", color: "#38bdf8", val: focalAgent.xiPeers },
          { label: "Mask split |bᵢ − sᵢ|", color: "#fbbf24", val: focalAgent.xiMask },
          { label: "Agency deficit ΔEᵢ", color: "#f472b6", val: focalAgent.agencyDeficit },
        ]
      : [];

    const enclosedClusters = clusters.filter((c) => c.enclosure >= 0.18).length;
    const openClusters = clusters.filter((c) => c.enclosure < 0.08).length;
    const maxEnclosure = clusters.reduce((m, c) => Math.max(m, c.enclosure), 0);
    const localCoherence = aliveCount > 0 ? clamp(sumCoh / aliveCount, 0, 1) : 0;
    const meanEmpowerment = aliveCount > 0 ? clamp(sumEmp / aliveCount, 0, 1) : 0;
    const regimeLabel =
      !this.model.isLoopEnabled()
        ? "Free drift"
        : P.commCut
          ? "Isolated minds"
          : enclosedClusters >= 1 && openClusters >= 1
            ? "Cult vs. Mainstream"
            : maxEnclosure >= 0.22
              ? "Enclosed cult"
              : meanEmpowerment > 0.55 && localCoherence > 0.48
                ? "Evang. outreach"
                : dimensionality < 1.18 && clusters.length >= 2
                  ? "Polarized tribes"
                  : hierarchyAsymmetry > 0.35
                    ? "Epistemic pyramid"
                    : "Open flock";

    const metrics: RealmMetrics = {
      aliveCount,
      apexId,
      hierarchyAsymmetry,
      maxTierDepth,
      maskingCount,
      isolatedCount,
      clusterCount: clusters.length,
      dimensionality,
      localCoherence,
      meanEmpowerment,
      worldCoverage,
      regimeLabel,
    };

    const arenaBounds = computeArenaBounds(P.arenaRadius, P.arenaAspect);
    return {
      t: st.time,
      arenaRadius: P.arenaRadius,
      arenaAspect: arenaBounds.isRect ? P.arenaAspect : 0,
      arenaHalfX: arenaBounds.halfX,
      arenaHalfY: arenaBounds.halfY,
      terrainMode: P.terrainMode,
      loopEnabled: this.model.isLoopEnabled(),
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
      needsEnabled: Boolean(P.needsEnabled),
      resourceGrid: P.needsEnabled
        ? {
            dim: st.resourceGrid.dim,
            halfExtent: st.resourceGrid.halfExtent,
            density: new Float32Array(st.resourceGrid.density),
            yieldGrid: new Float32Array(st.resourceGrid.yieldGrid),
          }
        : undefined,
      agents,
      clusters,
      edges,
      W,
      grid: {
        gridN: fld.gridN,
        halfExtent: fld.halfExtent,
        zx: zxF,
        zy: zyF,
        lambda: lamF,
        alpha,
      },
      patch: {
        active: P.patchActive,
        x: P.patchX,
        y: P.patchY,
        radius: P.patchRadius,
        strength: P.patchStrength,
        bx: P.patchBx,
        by: P.patchBy,
      },
      metrics,
      focalId,
      focalForces,
      focalErrors,
    };
  }

  /**
   * O(N * k) zero-N^2-allocation snapshot builder for sparse crowds (`N > 120`, e.g. 1,000+ nodes).
   * Populates a reusable `WorldFrameSoA` for single-call WebGL2 instanced rendering.
   */
  private buildSparseSnapshot(selectedFocalId: number | null, includeForces: boolean): RealmSnapshot {
    const st = this.model.state;
    const P = st.params;
    const rawAgents = st.agents;
    const N = rawAgents.length;
    const fld = st.field;
    const cellN = fld.cellCount;
    const maxEdges = 4_096;

    if (
      !this.soaBuf ||
      this.soaBuf.count !== N ||
      this.soaBuf.grid?.gridN !== fld.gridN
    ) {
      this.soaBuf = createWorldFrameSoA(N, {
        gridN: fld.gridN,
        gridHalfExtent: fld.halfExtent,
        edgeCapacity: maxEdges,
        arenaRadius: P.arenaRadius,
        commCutActive: P.commCut,
      });
    }
    const soa = this.soaBuf;
    this.soaFrameId += 1;
    soa.frameId = this.soaFrameId;
    soa.t = st.time;
    soa.arenaRadius = P.arenaRadius;
    soa.commCutActive = P.commCut;

    // Fill SoA agent typed arrays + aggregate metrics in O(N)
    const agents: RealmAgent[] = new Array(N);
    let apexId = 0;
    let bestCert = -Infinity;
    let maskingCount = 0;
    let sumEmp = 0;
    let sumCoh = 0;
    let covX = 0;
    let covY = 0;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;

    // Extract sparse trust edges & per-agent out/in trust in O(N * slotCapacity)
    const inTrust = new Float32Array(N);
    const outTrust = new Float32Array(N);
    const outDeg = new Uint16Array(N);
    const inDeg = new Uint16Array(N);
    let edgeCount = 0;
    const sp = st.sparseChannel;
    if (sp && !P.commCut) {
      const cap = sp.slotCapacity;
      const peers = sp.slotPeer;
      const weights = sp.slotW;
      const eSrc = soa.edgeSrc!;
      const eDst = soa.edgeDst!;
      const eW = soa.edgeWeight!;
      for (let i = 0; i < N; i++) {
        const base = i * cap;
        let topJ1 = -1;
        let topW1 = 0.28;
        let topJ2 = -1;
        let topW2 = 0.28;
        for (let s = 0; s < cap; s++) {
          const j = peers[base + s]!;
          if (j === -1) continue;
          const w = weights[base + s]!;
          outTrust[i] += w;
          outDeg[i] += 1;
          inTrust[j] += w;
          inDeg[j] += 1;
          if (w > topW1) {
            topW2 = topW1;
            topJ2 = topJ1;
            topW1 = w;
            topJ1 = j;
          } else if (w > topW2) {
            topW2 = w;
            topJ2 = j;
          }
        }
        if (topJ1 >= 0 && edgeCount < maxEdges) {
          eSrc[edgeCount] = i;
          eDst[edgeCount] = topJ1;
          eW[edgeCount] = topW1;
          edgeCount++;
        }
        if (topJ2 >= 0 && edgeCount < maxEdges) {
          eSrc[edgeCount] = i;
          eDst[edgeCount] = topJ2;
          eW[edgeCount] = topW2;
          edgeCount++;
        }
      }
    }
    soa.edgeCount = edgeCount;

    let maxIn = 0;
    let avgIn = 0;
    let isolatedCount = 0;
    const emptyTrail: number[] = [];

    for (let i = 0; i < N; i++) {
      const a = rawAgents[i]!;
      const outT = outDeg[i]! > 0 ? outTrust[i]! / outDeg[i]! : 0;
      const inT = inDeg[i]! > 0 ? inTrust[i]! / inDeg[i]! : 0;
      if (inT > maxIn) maxIn = inT;
      avgIn += inT;
      if (inT < 0.08 && outT < 0.08) isolatedCount++;

      soa.x[i] = a.x;
      soa.y[i] = a.y;
      soa.vx[i] = a.vx;
      soa.vy[i] = a.vy;
      soa.bx[i] = a.bx;
      soa.by[i] = a.by;
      soa.sx[i] = a.sx;
      soa.sy[i] = a.sy;
      soa.sigma2[i] = a.sigma2;
      soa.empowerment[i] = a.empowerment;
      soa.maskGap[i] = a.maskGap;
      soa.gate[i] = a.gate;

      const cert = sigma2ToConfidence(a.sigma2);
      const auth = clamp(0.45 * Math.min(1, inT * 2.4) + 0.55 * cert, 0, 1);
      if (auth > bestCert) {
        bestCert = auth;
        apexId = a.id;
      }
      if (a.alive) {
        if (a.maskGap > 0.16) maskingCount++;
        sumEmp += a.empowerment;
        sumCoh += Math.hypot(a.bx, a.by);
        covX += a.bx;
        covY += a.by;
        sxx += a.bx * a.bx;
        sxy += a.bx * a.by;
        syy += a.by * a.by;
      }

      const localZ = this.model.sampleLocalWorldFast(a.x, a.y);
      const xiWorld = clamp(Math.hypot(a.bx - localZ.zx, a.by - localZ.zy) * a.effExposure, 0, 1.5);
      const xiMask = clamp(a.maskGap, 0, 1.5);

      agents[i] = {
        id: a.id,
        alive: a.alive,
        x: a.x,
        y: a.y,
        vx: a.vx,
        vy: a.vy,
        bx: a.bx,
        by: a.by,
        sx: a.sx,
        sy: a.sy,
        sigma2: a.sigma2,
        pinnedSigma2: a.pinnedSigma2,
        isBeliefPinned: this.model.getPinnedBeliefId() === a.id,
        gate: a.gate,
        geomExposure: a.geomExposure,
        effExposure: a.effExposure,
        actionAim: a.actionAim,
        empowerment: a.empowerment,
        worldResp: a.worldResp,
        socialResp: a.socialResp,
        agencyDeficit: a.agencyDeficit,
        freeEnergy: a.freeEnergy,
        maskGap: a.maskGap,
        inTrust: inT,
        outTrust: outT,
        authority: auth,
        parentId: -1,
        tierDepth: 0,
        clusterId: -1,
        wingMorph: 0,
        localWorldBx: localZ.zx,
        localWorldBy: localZ.zy,
        realityStrain: clamp(a.worldErr * 0.65 + xiMask * 0.45, 0, 1),
        xiWorld,
        xiPeers: 0,
        xiMask,
        vitality: P.needsEnabled ? a.vitality : undefined,
        groupTag: a.groupTag,
        hasCustomOverrides: hasCustomLevel1cOverrides(a),
        trailX: emptyTrail,
        trailY: emptyTrail,
      };
    }
    avgIn /= Math.max(1, N);
    const hierarchyAsymmetry = clamp((maxIn - avgIn) * 3.0, 0, 1);

    let aliveCountFast = 0;
    for (let i = 0; i < N; i++) {
      if (st.agents[i]!.alive) aliveCountFast += 1;
    }

    let dimensionality = 1.0;
    if (aliveCountFast >= 2) {
      const mx = covX / aliveCountFast;
      const my = covY / aliveCountFast;
      const cxx = Math.max(0, sxx / aliveCountFast - mx * mx);
      const cyy = Math.max(0, syy / aliveCountFast - my * my);
      const cxy = sxy / aliveCountFast - mx * my;
      const tr = cxx + cyy;
      const det = Math.max(0, cxx * cyy - cxy * cxy);
      const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
      const l1 = 0.5 * (tr + disc);
      const l2 = 0.5 * (tr - disc);
      dimensionality = l1 > 1e-5 ? clamp(1 + l2 / l1, 1, 2) : 1.0;
    }

    const gOut = soa.grid!;
    let alphaSum = 0;
    for (let g = 0; g < cellN; g++) {
      gOut.zx[g] = fld.zx[g]!;
      gOut.zy[g] = fld.zy[g]!;
      const lam = fld.lambda[g]!;
      gOut.lambda[g] = lam;
      const cg = fld.gridC[g]!;
      const den = lam + cg;
      const aVal = den > 1e-9 ? clamp(cg / den, 0, 1) : 0;
      gOut.alpha[g] = aVal;
      alphaSum += aVal;
    }
    const worldCoverage = cellN > 0 ? clamp((alphaSum / cellN) * 2.8, 0, 1) : 0;

    const focalId =
      selectedFocalId !== null && selectedFocalId >= 0 && selectedFocalId < N
        ? selectedFocalId
        : apexId;
    const focalAgent = agents[focalId];
    const breakdown = includeForces && N > 0 ? this.model.evalTermBreakdown(focalId) : null;
    const focalForces: RealmForceItem[] = [];
    if (breakdown) {
      for (const term of breakdown.terms) {
        if (!term.enabled || !term.grad) continue;
        const meta = TERM_FORCE_COLORS[term.id];
        if (!meta) continue;
        const fx = -term.grad.dFdx;
        const fy = -term.grad.dFdy;
        const mag = Math.hypot(fx, fy);
        if (!Number.isFinite(mag) || mag <= 1e-6) continue;
        focalForces.push({ id: term.id, label: meta.label, color: meta.color, x: fx, y: fy, mag });
      }
      focalForces.sort((a, b) => b.mag - a.mag);
    }

    const focalErrors: RealmErrorItem[] = focalAgent
      ? [
          { label: "World discrepancy ξ_world", color: "#34d399", val: focalAgent.xiWorld },
          { label: "Peer disagreement ξ_peers", color: "#38bdf8", val: focalAgent.xiPeers },
          { label: "Mask split |bᵢ − sᵢ|", color: "#fbbf24", val: focalAgent.xiMask },
          { label: "Agency deficit ΔEᵢ", color: "#f472b6", val: focalAgent.agencyDeficit },
        ]
      : [];

    const regimeLabel = !this.model.isLoopEnabled()
      ? "Free drift"
      : P.commCut
        ? "Isolated minds"
        : dimensionality < 1.18
          ? "Polarized crowd"
          : hierarchyAsymmetry > 0.35
            ? "Epistemic pyramid"
            : `WebGL2 crowd (${N})`;

    const arenaBounds = computeArenaBounds(P.arenaRadius, P.arenaAspect);
    return {
      t: st.time,
      arenaRadius: P.arenaRadius,
      arenaAspect: arenaBounds.isRect ? P.arenaAspect : 0,
      arenaHalfX: arenaBounds.halfX,
      arenaHalfY: arenaBounds.halfY,
      terrainMode: P.terrainMode,
      loopEnabled: this.model.isLoopEnabled(),
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
      needsEnabled: Boolean(P.needsEnabled),
      resourceGrid: P.needsEnabled
        ? {
            dim: st.resourceGrid.dim,
            halfExtent: st.resourceGrid.halfExtent,
            density: new Float32Array(st.resourceGrid.density),
            yieldGrid: new Float32Array(st.resourceGrid.yieldGrid),
          }
        : undefined,
      agents,
      clusters: [],
      edges: [],
      W: new Float64Array(0),
      grid: {
        gridN: fld.gridN,
        halfExtent: fld.halfExtent,
        zx: gOut.zx,
        zy: gOut.zy,
        lambda: gOut.lambda,
        alpha: gOut.alpha,
      },
      patch: {
        active: P.patchActive,
        x: P.patchX,
        y: P.patchY,
        radius: P.patchRadius,
        strength: P.patchStrength,
        bx: P.patchBx,
        by: P.patchBy,
      },
      metrics: {
        aliveCount: aliveCountFast,
        apexId,
        hierarchyAsymmetry,
        maxTierDepth: 0,
        maskingCount,
        isolatedCount,
        clusterCount: 0,
        dimensionality,
        localCoherence: aliveCountFast > 0 ? clamp(sumCoh / aliveCountFast, 0, 1) : 0,
        meanEmpowerment: aliveCountFast > 0 ? clamp(sumEmp / aliveCountFast, 0, 1) : 0,
        worldCoverage,
        regimeLabel,
      },
      focalId,
      focalForces,
      focalErrors,
      soa,
    };
  }
}
