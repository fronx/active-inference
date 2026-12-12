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
  Level1cModel,
  hasCustomLevel1cOverrides,
  type Level1cAgentOverrides,
  type Level1cAgentState,
  type Level1cParams,
  type Level1cPresetId,
  type Level1cSpawnAgentSpec,
  type Level1cTerrainMode,
} from "./level1cModel.js";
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
  | "agency";

export interface DidacticControls {
  realityExposure: number;
  worldMalleability: number;
  disagreementSensitivity: number;
  certaintyDeference: number;
  binaryThinking: number;
  conformityPressure: number;
  agencyDrive: number;
  terrainMode: Level1cTerrainMode;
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
    out.c0 = 1.05 - 0.45 * v;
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
    out.kappaE = 4.0 + 14.0 * v;
  }
  if (controls.terrainMode !== undefined) {
    out.terrainMode = controls.terrainMode;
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
  const agencyDrive = clamp((params.ePref - 0.2) / 0.68, 0, 1);

  return {
    realityExposure,
    worldMalleability,
    disagreementSensitivity,
    certaintyDeference,
    binaryThinking,
    conformityPressure,
    agencyDrive,
    terrainMode: params.terrainMode,
    loopEnabled,
  };
}

export function didacticFromAgent(a: Level1cAgentState): {
  certaintyDeference: number;
  disagreementSensitivity: number;
  conformityPressure: number;
} {
  const sigSoc = clamp(a.sigmaSoc2, SIGMA_SOC_HI, SIGMA_SOC_LO);
  return {
    certaintyDeference: clamp(Math.log(sigSoc / SIGMA_SOC_LO) / LOG_SIGMA_SOC_RATIO, 0, 1),
    disagreementSensitivity: clamp((a.piBms - 1.2) / 9.8, 0, 1),
    conformityPressure: clamp((a.piConformity - 0.15) / 5.35, 0, 1),
  };
}

export function agentOverridesFromDidactic(
  patch: Partial<
    Record<"certaintyDeference" | "disagreementSensitivity" | "conformityPressure", number | null>
  >,
): Partial<Record<keyof Level1cAgentOverrides, number | null>> {
  const out: Partial<Record<keyof Level1cAgentOverrides, number | null>> = {};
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
      out.c0 = null;
      out.eOut = null;
    } else {
      const p = didacticControlsToLevel1cPatch({
        disagreementSensitivity: patch.disagreementSensitivity,
      });
      out.piBms = p.piBms ?? null;
      out.c0 = p.c0 ?? null;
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

export function createOutsiderSpec(
  wx: number,
  wy: number,
  model?: Level1cModel,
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
  const bx = len > 0.12 ? -(meanBx / len) * 0.86 : (arch?.belief?.[0] ?? -0.82);
  const by = len > 0.12 ? -(meanBy / len) * 0.86 : (arch?.belief?.[1] ?? 0.28);
  return {
    x: wx,
    y: wy,
    vx: 0,
    vy: 0,
    bx,
    by,
    sx: bx,
    sy: by,
    sigma2: arch?.sigma2 ?? 0.055,
    gateLogit: arch?.gateLogit ?? 1.75,
    groupTag: arch?.groupTag ?? "outsider",
    overrides: arch?.overrides ? { ...(arch.overrides as Partial<Level1cAgentOverrides>) } : undefined,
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
          name: "Signal",
          text: `Pulls open-eyed nearby agents toward (${patch.bx.toFixed(2)}, ${patch.by.toFixed(2)}).`,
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

  constructor(initialPresetId: DidacticPresetId = "flock", seed = 42) {
    this.seed = seed;
    const spec = DIDACTIC_PRESETS.find((p) => p.id === initialPresetId) ?? DIDACTIC_PRESETS[0]!;
    this.activePreset = spec;
    this.model = new Level1cModel(spec.params, seed);
    this.postInitPreset(spec);
  }

  private postInitPreset(spec: DidacticPresetSpec): void {
    this.trailX = [];
    this.trailY = [];
    this.lastTrailRecordT = -1;
    const warm = spec.warmupSteps ?? 20;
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
    this.model = new Level1cModel(spec.params, this.seed);
    this.postInitPreset(spec);
  }

  public startPresetGlide(presetId: DidacticPresetId): void {
    const spec = DIDACTIC_PRESETS.find((p) => p.id === presetId) ?? DIDACTIC_PRESETS[0]!;
    const targetParams: Level1cParams = { ...DEFAULT_LEVEL1C_PARAMS, ...spec.params };
    const targetControls = level1cParamsToDidacticControls(targetParams, true);

    const needsReset =
      targetParams.nAgents !== this.model.state.agents.length ||
      spec.params.presetLayout !== this.activePreset.params.presetLayout ||
      presetId === "cult_vs_mainstream" ||
      presetId === "tribes" ||
      presetId === "evangelists";

    if (needsReset) {
      this.applyPreset(presetId);
      return;
    }

    const startControls = this.getControls();
    this.activePreset = spec;
    this.model.setLoopEnabled(true);
    this.glide = {
      start: startControls,
      target: targetControls,
      progress: 0,
      duration: 1.15,
    };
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

  public step(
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

    this.model.step(dtSim);
    this.syncTrailBuffers();
    return glideCompletedAgentId !== undefined ? { glideCompletedAgentId } : {};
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

  public buildSnapshot(selectedFocalId: number | null): RealmSnapshot {
    const st = this.model.state;
    const P = st.params;
    const rawAgents = st.agents;
    const N = rawAgents.length;
    const W = new Float64Array(N * N);

    if (!st.sparseMode && st.channel && !P.commCut) {
      W.set(st.channel.weights.subarray(0, N * N));
    }

    const inTrust = new Float64Array(N);
    const outTrust = new Float64Array(N);
    const parentId = new Int32Array(N).fill(-1);
    const bestOutW = new Float64Array(N);

    for (let i = 0; i < N; i++) {
      let bestW = 0.24;
      let bestJ = -1;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const w = W[i * N + j]!;
        outTrust[i] += w;
        inTrust[j] += w;
        if (w > bestW && rawAgents[j]!.sigma2 < rawAgents[i]!.sigma2 * 0.94) {
          bestW = w;
          bestJ = j;
        }
      }
      if (N > 1) {
        outTrust[i] /= N - 1;
        inTrust[i] /= N - 1;
      }
      parentId[i] = bestJ;
      bestOutW[i] = bestJ >= 0 ? bestW : 0;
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
      const auth = clamp(0.45 * Math.min(1, inTrust[i]! * 3.0) + 0.55 * cert, 0, 1);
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
        let mx = 0;
        let my = 0;
        let mbx = 0;
        let mby = 0;
        let meanGate = 0;
        let meanPiBms = 0;
        let meanConf = 0;
        let meanSigSoc = 0;
        for (const m of members) {
          const am = rawAgents[m]!;
          mx += am.x;
          my += am.y;
          mbx += am.bx;
          mby += am.by;
          meanGate += am.gate;
          meanPiBms += am.piBms;
          meanConf += am.piConformity;
          meanSigSoc += am.sigmaSoc2;
        }
        mx /= size;
        my /= size;
        mbx /= size;
        mby /= size;
        meanGate /= size;
        meanPiBms /= size;
        meanConf /= size;
        meanSigSoc /= size;

        let maxR = P.bodyRadius * 1.4;
        for (const m of members) {
          const am = rawAgents[m]!;
          maxR = Math.max(maxR, Math.hypot(am.x - mx, am.y - my) + P.bodyRadius * 0.75);
        }

        const coherence = clamp(Math.hypot(mbx, mby) / 0.78, 0, 1);
        const shelterFactor = clamp((0.52 - meanGate) / 0.34, 0, 1);
        const intoleranceFactor = clamp((meanPiBms - 3.2) / 4.2, 0, 1);
        const conformFactor = clamp((meanConf - 1.6) / 3.2, 0, 1);
        const asymFactor = clamp((0.45 - meanSigSoc) / 0.44, 0, 1);
        const rawEnc =
          size >= 4
            ? coherence *
              shelterFactor *
              (0.45 * intoleranceFactor + 0.35 * conformFactor + 0.2 * asymFactor)
            : 0;
        const enclosure = rawEnc > 0.06 ? clamp(rawEnc * 1.35, 0, 1) : 0;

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
    for (let i = 0; i < N; i++) {
      const a = rawAgents[i]!;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const w = W[i * N + j]!;
        const isBranch = parentId[i] === j;
        if (w < 0.14 && !isBranch) continue;
        const b = rawAgents[j]!;
        const K = st.channel ? st.channel.spatialKernel(a.x - b.x, a.y - b.y) : 1;
        const surprise = 0.5 * ((a.bx - b.sx) ** 2 + (a.by - b.sy) ** 2);
        const maskStrain = b.maskGap;
        edges.push({
          from: i,
          to: j,
          weight: w,
          effWeight: w * K,
          isPrimaryBranch: isBranch,
          surprise,
          maskStrain,
        });
      }
    }

    this.syncTrailBuffers();
    const agents: RealmAgent[] = new Array(N);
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
      const localZ = this.model.sampleLocalWorldAt(a.x, a.y);
      const speed = Math.hypot(a.vx, a.vy);
      const cid = clusterIdArr[i]!;
      const clEnc = cid >= 0 ? clusters.find((c) => c.id === cid)?.enclosure ?? 0 : 0;
      const wingMorph = clamp((speed / 0.32) * (1 - 0.65 * clEnc), 0, 1);

      const xiWorld = clamp(Math.hypot(a.bx - localZ.zx, a.by - localZ.zy) * a.effExposure, 0, 1.5);
      const xiMask = clamp(a.maskGap, 0, 1.5);
      const xiPeers = clamp((1 - clamp(outTrust[i]! * 3, 0, 1)) * 0.6 + a.worldErr * 0.4, 0, 1.5);
      const realityStrain = clamp(a.worldErr * 0.65 + xiMask * 0.45, 0, 1);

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

      agents[i] = {
        id: a.id,
        alive: true,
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
        groupTag: a.groupTag,
        hasCustomOverrides: hasCustomLevel1cOverrides(a),
        trailX: this.trailX[i] ?? [],
        trailY: this.trailY[i] ?? [],
      };
    }

    // 2D belief covariance dimensionality (1 = 1D polarized, 2 = rich 2D hue wheel)
    let dimensionality = 1.0;
    if (N >= 2) {
      const mx = covX / N;
      const my = covY / N;
      const cxx = Math.max(0, sxx / N - mx * mx);
      const cyy = Math.max(0, syy / N - my * my);
      const cxy = sxy / N - mx * my;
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
    const hierarchyAsymmetry = clamp((maxIn - avgIn) * 2.2, 0, 1);

    const focalId =
      selectedFocalId !== null && selectedFocalId >= 0 && selectedFocalId < N
        ? selectedFocalId
        : apexId;
    const focalAgent = agents[focalId];
    const breakdown = N > 0 ? this.model.evalTermBreakdown(focalId) : null;
    const focalForces: RealmForceItem[] = [];
    if (breakdown) {
      for (const term of breakdown.terms) {
        if (!term.enabled || !term.grad) continue;
        const meta = TERM_FORCE_COLORS[term.id];
        if (!meta) continue;
        const fx = -term.grad.dFdx;
        const fy = -term.grad.dFdy;
        const mag = Math.hypot(fx, fy);
        if (!Number.isFinite(mag)) continue;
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

    const maxEnclosure = clusters.reduce((m, c) => Math.max(m, c.enclosure), 0);
    const regimeLabel =
      !this.model.isLoopEnabled()
        ? "Free drift"
        : P.commCut
          ? "Isolated minds"
          : maxEnclosure > 0.35 && P.gBinary < 0.35
            ? this.activePreset.id === "cult_vs_mainstream"
              ? "Cult vs. Mainstream"
              : "Enclosed cult"
            : P.gBinary > 0.45
              ? "Polarized tribes"
              : hierarchyAsymmetry > 0.35
                ? "Epistemic pyramid"
                : P.ePref > 0.72
                  ? "Evang. outreach"
                  : "Open flock";

    const metrics: RealmMetrics = {
      aliveCount: N,
      apexId,
      hierarchyAsymmetry,
      maxTierDepth,
      maskingCount,
      isolatedCount,
      clusterCount: clusters.length,
      dimensionality,
      localCoherence: N > 0 ? clamp(sumCoh / N, 0, 1) : 0,
      meanEmpowerment: N > 0 ? clamp(sumEmp / N, 0, 1) : 0,
      worldCoverage,
      regimeLabel,
    };

    return {
      t: st.time,
      arenaRadius: P.arenaRadius,
      terrainMode: P.terrainMode,
      loopEnabled: this.model.isLoopEnabled(),
      commCut: P.commCut,
      binaryActive: P.gBinary > 0.35,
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
}
