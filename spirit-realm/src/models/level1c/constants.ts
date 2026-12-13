/**
 * Shared Constants, Parameter Specs, `Vec2`-backed Agent/Gradient Classes,
 * State Container & Milestone Definitions for Spirit Realm Level 1c.
 *
 * Strictly zero imports from `../engine/*`.
 */

import rawLevel1cPresetsData from "../../data/level1cPresets.json";
import rawLevel1cSchemaData from "../../data/level1cSchema.json";
import type { CouplingChannel } from "../../../../packages/aif-ts/src/dsl/blanket.js";
import type { SpatialGridField } from "../../../../packages/aif-ts/src/dsl/field.js";
import { Vec2 } from "../../../../packages/aif-ts/src/math/vec2.js";
import type {
  ModelSpecMetadata,
  ParameterSchema,
  PresetSpec,
} from "../../../../packages/aif-ts/src/runtime/protocol.js";
import type { CompactKernel2D, KernelEvalOut } from "../../../../packages/aif-ts/src/spatial/kernels.js";
import type { SparseCouplingChannel } from "../../../../packages/aif-ts/src/spatial/sparseChannel.js";
import type { SpatialIndex2D } from "../../../../packages/aif-ts/src/spatial/spatialHash.js";
import type { MilestoneRecord } from "../../../../packages/aif-ts/src/workbench/ledger.js";
import type { ResourceGrid } from "../level1cNeeds.js";

// ---------------------------------------------------------------------------
// Constants (Matched 1:1 with Verified Level 1c Pass 1)
// ---------------------------------------------------------------------------

export const LEVEL1C_SPARSE_THRESHOLD = 120;
export const LEVEL1C_GRID_N = 16;
export const LEVEL1C_DEFAULT_GRID_HALF = 1.15;
export const LEVEL1C_MIN_SIG2 = 0.015;
export const LEVEL1C_MAX_SIG2 = 0.9;

export const Z0 = 6.0;
export const INV_Z0 = 1 / Z0;
export const SIGMA_REF2 = 0.3;
export const RING_R0 = 0.78;
export const BIN_M = 0.88;
export const BIN_K = 4.0;
export const BODY_K = 56.0;
export const BASE_BODY_R = 0.145;
export const BASE_SPACE_R = 0.27;
export const SPACE_K = 16.0;
export const ARENA_K = 9.0;
export const BELIEF_BOUND_R = 1.15;
export const BELIEF_BOUND_K = 8.0;
export const SPEED_WELL_K = 28.0;
export const GATE_LOGIT_MIN = -4.5;
export const GATE_LOGIT_MAX = 4.5;
export const OCC_RAYS = 8;
export const BETA_OCC = 2.2;
export const OCC_EPS_D2 = 0.0004;
export const PRIOR_LOGIT_BIAS = -0.15;
export const SPARSE_SLOT_CAPACITY = 32;

export const RAY_UX = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.cos((2 * Math.PI * m) / OCC_RAYS),
);
export const RAY_UY = Float64Array.from({ length: OCC_RAYS }, (_, m) =>
  Math.sin((2 * Math.PI * m) / OCC_RAYS),
);

export const BASE_ARENA_R: number = rawLevel1cPresetsData.terrain.baseArenaR;
export const BASE_SOFT_POCKETS: ReadonlyArray<{
  readonly x: number;
  readonly y: number;
  readonly radius: number;
}> = rawLevel1cPresetsData.terrain.softPockets;

// ---------------------------------------------------------------------------
// Parameters, Presets & Declarative ParameterSchema
// ---------------------------------------------------------------------------

export type Level1cTerrainMode = "uniform" | "pockets_and_basins";
export type Level1cEnvGrainMode = "uniform" | "smooth_field";
export type Level1cPresetId =
  | "craft_pockets"
  | "living_flock"
  | "kalman_hierarchy"
  | "bunker_vs_craft"
  | "evangelical_outreach"
  | "territorial_competition"
  | "cult_vs_mainstream"
  | "crowd_1000_webgl2"
  | "crowd_3000_webgl2";

export interface Level1cParams {
  readonly nAgents: number;
  readonly senseRadius: number;
  readonly bodyRadius: number;
  readonly arenaRadius: number;
  /** Rectangular arena aspect ratio (`halfX / halfY`). `<= 0` selects the classic circular arena. */
  readonly arenaAspect: number;

  readonly piBms: number;
  readonly c0: number;
  readonly eOut: number;
  readonly sigmaSoc2: number;
  readonly igWeight: number;
  readonly piConformity: number;
  readonly piAuth: number;
  readonly piSelf: number;
  readonly priorLearnRate: number;
  readonly kRing: number;
  readonly gBinary: number;

  readonly piWorld: number;
  readonly worldRadius: number;
  readonly etaW: number;
  readonly terrainMode: Level1cTerrainMode;
  readonly lambdaBase: number;
  readonly lambdaLow: number;
  readonly lambdaHigh: number;
  readonly envAmp: number;
  readonly envGrainMode: Level1cEnvGrainMode;
  readonly envGrainAngle: number;
  readonly envDriftSpeed: number;

  readonly gammaW: number;
  readonly wSoc: number;
  readonly kappaE: number;
  readonly ePref: number;
  readonly ePrefSpread: number;
  readonly kappaG: number;
  readonly g0: number;
  readonly kappaQ: number;

  readonly cruiseSpeed: number;
  readonly velAlign: number;
  readonly mobilityX: number;
  readonly noiseX: number;
  readonly noiseB: number;

  readonly patchActive: boolean;
  readonly patchX: number;
  readonly patchY: number;
  readonly patchRadius: number;
  readonly patchStrength: number;
  readonly patchBx: number;
  readonly patchBy: number;

  /** Optional Needs layer toggle (off by default): metabolic Vitality + World Resource Sites */
  readonly needsEnabled?: boolean;
  /** Atlas Tile 01 falsification toggle: sever all inter-agent social coupling while preserving world sensing */
  readonly commCut: boolean;
  /** Optional named initial layout defined in `src/data/level1cLayouts.json` */
  readonly presetLayout?: Level1cPresetId | "cult_24" | "default";
}

/** Default Level 1c parameters — loaded from `src/data/level1cPresets.json`. */
export const DEFAULT_LEVEL1C_PARAMS: Level1cParams =
  rawLevel1cPresetsData.defaults as unknown as Level1cParams;

export interface ArenaBounds {
  readonly isRect: boolean;
  readonly halfX: number;
  readonly halfY: number;
  readonly maxHalf: number;
}

/**
 * Compute arena half-extents from `arenaRadius` and `arenaAspect`.
 * When `arenaAspect <= 0`, returns the classic circular radius; when `arenaAspect > 0`,
 * clamps aspect to `[0.55, 2.6]` and preserves circle area `4 * halfX * halfY = PI * R^2`.
 */
export function computeArenaBounds(arenaRadius: number, arenaAspect = 0): ArenaBounds {
  if (!(arenaAspect > 0)) {
    return {
      isRect: false,
      halfX: arenaRadius,
      halfY: arenaRadius,
      maxHalf: arenaRadius,
    };
  }
  const aspect = Math.min(2.6, Math.max(0.55, arenaAspect));
  const halfY = (arenaRadius / 2) * Math.sqrt(Math.PI / aspect);
  const halfX = aspect * halfY;
  return {
    isRect: true,
    halfX,
    halfY,
    maxHalf: Math.max(halfX, halfY),
  };
}

export const LEVEL1C_PARAMETER_SCHEMA: ParameterSchema<Level1cParams> =
  rawLevel1cSchemaData as unknown as ParameterSchema<Level1cParams>;

export const LEVEL1C_PRESETS: readonly PresetSpec<Level1cParams>[] =
  rawLevel1cPresetsData.presets.map((entry) => ({
    id: entry.id,
    label: entry.label,
    summary: entry.summary,
    params: {
      ...DEFAULT_LEVEL1C_PARAMS,
      ...(entry.params as unknown as Partial<Level1cParams>),
    },
  }));

export const LEVEL1C_MODEL_SPEC: ModelSpecMetadata<Level1cParams> = {
  id: "spirit_realm_level1c_aif_ts",
  label: "Level 1c · Zero-Debt Mutable World",
  levelBadge: "1c · aif-ts",
  mode: "realtime-vfe",
  defaults: DEFAULT_LEVEL1C_PARAMS,
  parameters: LEVEL1C_PARAMETER_SCHEMA,
  presets: LEVEL1C_PRESETS,
};

// ---------------------------------------------------------------------------
// Agent Overrides & Spawn Specs
// ---------------------------------------------------------------------------

export interface Level1cAgentOverrides {
  piBms?: number;
  c0?: number;
  eOut?: number;
  igWeight?: number;
  sigmaSoc2?: number;
  piConformity?: number;
  piAuth?: number;
  g0?: number;
  ePref?: number;
  piSelf?: number;
}

export function hasCustomLevel1cOverrides(
  a: Pick<Level1cAgentState, "overrides">,
): boolean {
  const ov = a.overrides;
  return (
    ov.piBms !== undefined ||
    ov.c0 !== undefined ||
    ov.eOut !== undefined ||
    ov.igWeight !== undefined ||
    ov.sigmaSoc2 !== undefined ||
    ov.piConformity !== undefined ||
    ov.piAuth !== undefined ||
    ov.g0 !== undefined ||
    ov.ePref !== undefined ||
    ov.piSelf !== undefined
  );
}

export interface Level1cSpawnAgentSpec {
  readonly x: number;
  readonly y: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly bx: number;
  readonly by: number;
  readonly sx?: number;
  readonly sy?: number;
  readonly b0x?: number;
  readonly b0y?: number;
  readonly sigma2?: number;
  readonly gateLogit?: number;
  readonly groupTag?: string | null;
  readonly overrides?: Partial<Level1cAgentOverrides>;
}

// ---------------------------------------------------------------------------
// Vec2-Backed Agent State & Gradient Accumulator
// ---------------------------------------------------------------------------

export interface Level1cAgentState {
  readonly id: number;
  readonly pos: Vec2;
  readonly vel: Vec2;
  readonly belief: Vec2;
  readonly anchor: Vec2;
  readonly speech: Vec2;

  x: number;
  y: number;
  vx: number;
  vy: number;
  bx: number;
  by: number;
  b0x: number;
  b0y: number;
  sx: number;
  sy: number;

  sigma2: number;
  pinnedSigma2: number | null;
  gateLogit: number;
  gate: number;
  geomExposure: number;
  effExposure: number;
  actionAim: number;
  totalBeliefPrec: number;
  authJacobian: number;
  worldResp: number;
  socialResp: number;
  responsiveness: number;
  empowerment: number;
  agencyDeficit: number;
  vPref: number;
  worldErr: number;
  freeEnergy: number;
  maskGap: number;
  piBms: number;
  eOut: number;
  piConformity: number;
  igWeight: number;
  g0: number;
  ePref: number;
  sigmaSoc2: number;
  piAuth: number;
  piSelf: number;
  c0: number;
  vitality: number;
  alive: boolean;
  groupTag: string | null;
  overrides: Partial<Level1cAgentOverrides>;
}

export class Level1cAgent implements Level1cAgentState {
  public readonly id: number;
  public readonly pos: Vec2;
  public readonly vel: Vec2;
  public readonly belief: Vec2;
  public readonly anchor: Vec2;
  public readonly speech: Vec2;

  public sigma2: number;
  public pinnedSigma2: number | null;
  public gateLogit: number;
  public gate: number;
  public geomExposure: number;
  public effExposure: number;
  public actionAim: number;
  public totalBeliefPrec: number;
  public authJacobian: number;
  public worldResp: number;
  public socialResp: number;
  public responsiveness: number;
  public empowerment: number;
  public agencyDeficit: number;
  public vPref: number;
  public worldErr: number;
  public freeEnergy: number;
  public maskGap: number;
  public piBms: number;
  public eOut: number;
  public piConformity: number;
  public igWeight: number;
  public g0: number;
  public ePref: number;
  public sigmaSoc2: number;
  public piAuth: number;
  public piSelf: number;
  public c0: number;
  public vitality: number;
  public alive: boolean;
  public groupTag: string | null;
  public overrides: Partial<Level1cAgentOverrides>;

  constructor(init: {
    id: number;
    x: number;
    y: number;
    vx: number;
    vy: number;
    bx: number;
    by: number;
    b0x: number;
    b0y: number;
    sx: number;
    sy: number;
    sigma2: number;
    pinnedSigma2: number | null;
    gateLogit: number;
    gate: number;
    geomExposure: number;
    effExposure: number;
    actionAim: number;
    totalBeliefPrec: number;
    authJacobian: number;
    worldResp: number;
    socialResp: number;
    responsiveness: number;
    empowerment: number;
    agencyDeficit: number;
    vPref: number;
    worldErr: number;
    freeEnergy: number;
    maskGap: number;
    piBms: number;
    eOut: number;
    piConformity: number;
    igWeight: number;
    g0: number;
    ePref: number;
    sigmaSoc2: number;
    piAuth: number;
    piSelf: number;
    c0: number;
    vitality: number;
    alive?: boolean;
    groupTag: string | null;
    overrides: Partial<Level1cAgentOverrides>;
  }) {
    this.id = init.id;
    this.pos = new Vec2(init.x, init.y);
    this.vel = new Vec2(init.vx, init.vy);
    this.belief = new Vec2(init.bx, init.by);
    this.anchor = new Vec2(init.b0x, init.b0y);
    this.speech = new Vec2(init.sx, init.sy);
    this.sigma2 = init.sigma2;
    this.pinnedSigma2 = init.pinnedSigma2;
    this.gateLogit = init.gateLogit;
    this.gate = init.gate;
    this.geomExposure = init.geomExposure;
    this.effExposure = init.effExposure;
    this.actionAim = init.actionAim;
    this.totalBeliefPrec = init.totalBeliefPrec;
    this.authJacobian = init.authJacobian;
    this.worldResp = init.worldResp;
    this.socialResp = init.socialResp;
    this.responsiveness = init.responsiveness;
    this.empowerment = init.empowerment;
    this.agencyDeficit = init.agencyDeficit;
    this.vPref = init.vPref;
    this.worldErr = init.worldErr;
    this.freeEnergy = init.freeEnergy;
    this.maskGap = init.maskGap;
    this.piBms = init.piBms;
    this.eOut = init.eOut;
    this.piConformity = init.piConformity;
    this.igWeight = init.igWeight;
    this.g0 = init.g0;
    this.ePref = init.ePref;
    this.sigmaSoc2 = init.sigmaSoc2;
    this.piAuth = init.piAuth;
    this.piSelf = init.piSelf;
    this.c0 = init.c0;
    this.vitality = init.vitality;
    this.alive = init.alive ?? true;
    this.groupTag = init.groupTag;
    this.overrides = init.overrides;
  }

  public get x(): number { return this.pos.x; }
  public set x(v: number) { this.pos.x = v; }
  public get y(): number { return this.pos.y; }
  public set y(v: number) { this.pos.y = v; }
  public get vx(): number { return this.vel.x; }
  public set vx(v: number) { this.vel.x = v; }
  public get vy(): number { return this.vel.y; }
  public set vy(v: number) { this.vel.y = v; }
  public get bx(): number { return this.belief.x; }
  public set bx(v: number) { this.belief.x = v; }
  public get by(): number { return this.belief.y; }
  public set by(v: number) { this.belief.y = v; }
  public get b0x(): number { return this.anchor.x; }
  public set b0x(v: number) { this.anchor.x = v; }
  public get b0y(): number { return this.anchor.y; }
  public set b0y(v: number) { this.anchor.y = v; }
  public get sx(): number { return this.speech.x; }
  public set sx(v: number) { this.speech.x = v; }
  public get sy(): number { return this.speech.y; }
  public set sy(v: number) { this.speech.y = v; }
}

export interface Level1cAgentGrad {
  readonly belief: Vec2;
  readonly speech: Vec2;
  readonly pos: Vec2;
  readonly vel: Vec2;
  gate: number;
  readonly trust: Float64Array;

  dFdbx: number;
  dFdby: number;
  dFdsx: number;
  dFdsy: number;
  dFdx: number;
  dFdy: number;
  dFdvx: number;
  dFdvy: number;
  dFdg: number;
  readonly dFdW: Float64Array;
}

export class Level1cGrad implements Level1cAgentGrad {
  public readonly belief = new Vec2();
  public readonly speech = new Vec2();
  public readonly pos = new Vec2();
  public readonly vel = new Vec2();
  public gate = 0;
  public readonly trust: Float64Array;

  constructor(wLen: number) {
    this.trust = new Float64Array(wLen);
  }

  public get dFdbx(): number { return this.belief.x; }
  public set dFdbx(v: number) { this.belief.x = v; }
  public get dFdby(): number { return this.belief.y; }
  public set dFdby(v: number) { this.belief.y = v; }
  public get dFdsx(): number { return this.speech.x; }
  public set dFdsx(v: number) { this.speech.x = v; }
  public get dFdsy(): number { return this.speech.y; }
  public set dFdsy(v: number) { this.speech.y = v; }
  public get dFdx(): number { return this.pos.x; }
  public set dFdx(v: number) { this.pos.x = v; }
  public get dFdy(): number { return this.pos.y; }
  public set dFdy(v: number) { this.pos.y = v; }
  public get dFdvx(): number { return this.vel.x; }
  public set dFdvx(v: number) { this.vel.x = v; }
  public get dFdvy(): number { return this.vel.y; }
  public set dFdvy(v: number) { this.vel.y = v; }
  public get dFdg(): number { return this.gate; }
  public set dFdg(v: number) { this.gate = v; }
  public get dFdW(): Float64Array { return this.trust; }

  public zero(): void {
    this.belief.zero();
    this.speech.zero();
    this.pos.zero();
    this.vel.zero();
    this.gate = 0;
    this.trust.fill(0);
  }
}

export function createLevel1cGrad(wLen: number): Level1cAgentGrad {
  return new Level1cGrad(wLen);
}

export function zeroLevel1cGrad(g: Level1cAgentGrad): void {
  if (g instanceof Level1cGrad) {
    g.zero();
    return;
  }
  g.dFdbx = 0;
  g.dFdby = 0;
  g.dFdsx = 0;
  g.dFdsy = 0;
  g.dFdx = 0;
  g.dFdy = 0;
  g.dFdvx = 0;
  g.dFdvy = 0;
  g.dFdg = 0;
  g.dFdW.fill(0);
}

export interface Level1cEvalCtx {
  readonly agentIndex: number;
}

export interface Level1cState {
  params: Level1cParams;
  readonly agents: Level1cAgentState[];
  field: SpatialGridField;
  readonly sparseMode: boolean;
  channel: CouplingChannel | null;
  ell: Float64Array | null;
  readonly sparseChannel: SparseCouplingChannel | null;
  spatialIndex: SpatialIndex2D | null;
  socialKernel: CompactKernel2D | null;
  occKernel: CompactKernel2D | null;
  posX: Float64Array;
  posY: Float64Array;
  sig2Arr: Float64Array;
  agentRefX: Float64Array;
  agentRefY: Float64Array;
  agentRefBaseC: Float64Array;
  readonly tauRay: Float64Array;
  readonly dTauRayDx: Float64Array;
  readonly dTauRayDy: Float64Array;
  readonly kernelOut: KernelEvalOut;
  grainPhase1: number;
  grainPhase2: number;
  grainPhase3: number;
  resourceGrid: ResourceGrid;
  time: number;
  stepCount: number;
}

// ---------------------------------------------------------------------------
// Reference Pass-0 Predecessor Milestone (Two-Stroke Ratchet Verification)
// ---------------------------------------------------------------------------

export const LEVEL1C_VERIFIED_PHENOMENA: readonly string[] = [
  "living_flock",
  "plurality_2d",
  "binary_tribes",
  "hierarchy_insulation",
  "mask_snap_excomm",
  "vitality_breakout",
  "solo_craft",
  "team_amplification",
  "adaptive_tracking",
  "evangelical_outreach",
  "defensive_shunning",
  "purity_vs_actualization",
  "territorial_competition",
];

export const LEVEL1C_PASS0_EXPLORE_MILESTONE: MilestoneRecord = {
  id: "level_1c_pass0_explore",
  label: "Level 1c (Pass 0 EXPLORE) — Mutable World with Residual v_pref Mobilization Graft",
  phase: "EXPLORE",
  maxGradErr: null,
  verifiedPhenomena: [
    "living_flock",
    "hierarchy_insulation",
    "mask_snap_excomm",
    "solo_craft",
    "team_amplification",
    "adaptive_tracking",
    "evangelical_outreach",
    "defensive_shunning",
    "purity_vs_actualization",
    "territorial_competition",
  ],
  terms: [
    {
      id: "pass0_vpref_mobilization_graft",
      label: "Residual Piecewise Mobilization Heuristic for v_pref",
      equation: "v_pref = v_max * clamp((E - 0.1)/0.38, 0.04, 1) * (0.2 + 0.8*authFrac)",
      provenance: "T3_GRAFT_DEBT",
      dof: 6,
      exactGrad: false,
    },
  ],
};
