/**
 * Reference Continuous Active Inference Psychology Models.
 *
 * Includes BOTH:
 * 1. **Psychology v2** (`buildPsychologyModel`, `buildPsychologyTherapyModel`, `extractPsychologyTraces`):
 *    First-principles strict shared-physics model (`python/src/aif/models/psychology.py`) where
 *    `healthy`, `depressed`, and `manic` share the EXACT same body dynamics (`G`), generative
 *    model equations (`M`), and initial physiological state — differing ONLY in chronic
 *    self-efficacy prior `U` and precision balance (`M2V`, `M1V`).
 * 2. **Psychology Legacy / SPM12 Parity** (`buildLegacyPsychologyModel`, `extractLegacyPsychologyTraces`):
 *    Exact port of `python/src/aif/models/psychology_legacy.py` (`dem_psychology_core.m`) for
 *    1:1 numerical parity verification against `packages/aif-ts/fixtures/psychology_regimes.json`.
 */

import { StateLayout } from "../core/layout.js";
import type { SimulationResult } from "../core/types.js";
import { invSigmoid, invSoftplus, sigmoid, softplus } from "../dsl/population.js";
import { ContinuousModel } from "../dsl/system.js";
import { matDiag, matZeros } from "../math/linalg.js";
import type { ADEMResult } from "../solvers/adem.js";

export type PsychologyRegime = "healthy" | "depressed" | "manic";

// ===========================================================================
// PART 1: Psychology v2 (Strict Shared-Physics Reference Model)
// ===========================================================================

export interface PsychologyParams {
  readonly softplusScale: number;
  readonly eMax: number;
  readonly tauE: number;
  readonly actionGain: number;

  // Opportunity wave stream (exogenous cause C)
  readonly opportunityBase: number;
  readonly opportunityAmp: number;
  readonly opportunityWidth: number;
  readonly opportunityCenters: readonly number[];

  // Shared body dynamics (reserves, fatigue, slow allostatic capacity)
  readonly kRec: number;
  readonly kSpend: number;
  readonly kFat: number;
  readonly betaStrain: number;
  readonly kDecay: number;

  readonly kHomeo: number;
  readonly cBase: number;
  readonly kBuild: number;
  readonly kAtrophy: number;
  readonly kDamage: number;
  readonly moderateCenter: number;
  readonly moderateWidth: number;
  readonly underuseThreshold: number;
  readonly underuseScale: number;
  readonly overuseFatigueThreshold: number;
  readonly overuseFatigueScale: number;

  // Reward & subjective vitality readout
  readonly kReward: number;
  readonly KReward: number;
  readonly fatRewardPen: number;
  readonly worldRewardScale: number;
  readonly feltEnergyOppBoost: number;
  readonly feltEnergyFatPen: number;

  // Shared mobilization policy parameters in M(1).f
  readonly b0: number;
  readonly wOpp: number;
  readonly wEff: number;
  readonly wFat: number;
  readonly wRes: number;

  // Shared initial body state
  readonly reserves0: number;
  readonly fatigue0: number;
  readonly mobilization0: number;
  readonly capacity0: number;
}

export const DEFAULT_PSYCHOLOGY_PARAMS: PsychologyParams = {
  softplusScale: 4.0,
  eMax: 1.25,
  tauE: 0.7,
  actionGain: 2.0,

  opportunityBase: 0.08,
  opportunityAmp: 0.9,
  opportunityWidth: 0.048,
  opportunityCenters: [0.1, 0.3, 0.5, 0.7, 0.9],

  kRec: 0.45,
  kSpend: 0.38,
  kFat: 0.34,
  betaStrain: 1.35,
  kDecay: 0.38,

  kHomeo: 0.03,
  cBase: 1.0,
  kBuild: 0.045,
  kAtrophy: 0.055,
  kDamage: 0.075,
  moderateCenter: 0.26,
  moderateWidth: 0.14,
  underuseThreshold: 0.12,
  underuseScale: 0.035,
  overuseFatigueThreshold: 0.42,
  overuseFatigueScale: 0.08,

  kReward: 1.6,
  KReward: 0.4,
  fatRewardPen: 0.06,
  worldRewardScale: 1.0,
  feltEnergyOppBoost: 0.12,
  feltEnergyFatPen: 0.2,

  b0: -2.05,
  wOpp: 3.1,
  wEff: 3.0,
  wFat: 1.35,
  wRes: 0.85,

  reserves0: 0.85,
  fatigue0: 0.12,
  mobilization0: 0.14,
  capacity0: 1.0,
};

export interface PsychologyRegimeSpec {
  readonly efficacyPrior: number;
  readonly priorPrecisionExp: number;
  readonly sensoryPrecisionExp: number;
  readonly timesteps: number;
}

export function psychologyRegimeSpec(regime: PsychologyRegime = "healthy"): PsychologyRegimeSpec {
  if (regime === "healthy") {
    return {
      efficacyPrior: 0.0,
      priorPrecisionExp: -1.5,
      sensoryPrecisionExp: 3.0,
      timesteps: 48,
    };
  }
  if (regime === "depressed") {
    return {
      efficacyPrior: -2.0,
      priorPrecisionExp: 4.0,
      sensoryPrecisionExp: 0.0,
      timesteps: 48,
    };
  }
  if (regime === "manic") {
    return {
      efficacyPrior: 2.0,
      priorPrecisionExp: 4.0,
      sensoryPrecisionExp: 0.0,
      timesteps: 48,
    };
  }
  throw new Error(`Unknown psychology regime: ${String(regime)}`);
}

export function psychologyOpportunityStream(
  timesteps: number,
  params: PsychologyParams = DEFAULT_PSYCHOLOGY_PARAMS,
): Float64Array {
  const out = new Float64Array(timesteps);
  const centers = params.opportunityCenters;
  for (let i = 0; i < timesteps; i++) {
    const tau = (i + 1) / timesteps;
    let pulse = 0;
    for (let c = 0; c < centers.length; c++) {
      const d = (tau - centers[c]!) / params.opportunityWidth;
      pulse += Math.exp(-0.5 * d * d);
    }
    out[i] = params.opportunityBase + params.opportunityAmp * (1.0 - Math.exp(-pulse));
  }
  return out;
}

export function initialBodyState(
  params: PsychologyParams = DEFAULT_PSYCHOLOGY_PARAMS,
): Float64Array {
  return Float64Array.from([
    invSoftplus(params.reserves0, params.softplusScale),
    invSoftplus(params.fatigue0, params.softplusScale),
    invSigmoid(params.mobilization0 / params.eMax),
    invSoftplus(params.capacity0, params.softplusScale),
  ]);
}

function unpackBody(x: Float64Array, P: PsychologyParams) {
  const s = P.softplusScale;
  const reserves = softplus(x[0]!, s);
  const fatigue = softplus(x[1]!, s);
  const mobilization = P.eMax * sigmoid(x[2]!);
  const capacity = softplus(x[3]!, s);
  const energy = reserves * mobilization;
  return { reserves, fatigue, mobilization, capacity, energy };
}

function sharedBodyRhs(
  reserves: number,
  fatigue: number,
  mobilization: number,
  capacity: number,
  energy: number,
  opp: number,
  P: PsychologyParams,
) {
  const rest = Math.max(1.0 - mobilization / P.eMax, 0.0);
  const dr = P.kRec * (capacity - reserves) * rest - P.kSpend * energy;

  const availability = reserves / Math.max(capacity, 0.1);
  const strain = 1.0 + (P.betaStrain * energy) / Math.max(availability, 0.25);
  const df = P.kFat * energy * strain - P.kDecay * (0.3 + 0.7 * rest) * fatigue;

  const de = energy - P.moderateCenter;
  const moderate = opp * Math.exp(-(de * de) / (2.0 * P.moderateWidth * P.moderateWidth));
  const underuse = opp * sigmoid((P.underuseThreshold - energy) / P.underuseScale);
  const overuse = sigmoid((fatigue - P.overuseFatigueThreshold) / P.overuseFatigueScale);
  const dc =
    P.kHomeo * (P.cBase - capacity) +
    P.kBuild * moderate -
    P.kAtrophy * underuse -
    P.kDamage * overuse;

  return { dr, df, dc };
}

function psychV2ProcessF(
  x: Float64Array,
  v: Float64Array,
  a: Float64Array,
  Praw: unknown,
  _t: number,
): Float64Array {
  const P = Praw as PsychologyParams;
  const opp = v[0]!;
  const { reserves, fatigue, mobilization, capacity, energy } = unpackBody(x, P);
  const { dr, df, dc } = sharedBodyRhs(reserves, fatigue, mobilization, capacity, energy, opp, P);
  const s = P.softplusScale;
  const dx0 = dr / Math.max(sigmoid(s * x[0]!), 0.05);
  const dx1 = df / Math.max(sigmoid(s * x[1]!), 0.05);
  const dx2 = P.actionGain * a[0]! - x[2]! / 16.0;
  const dx3 = dc / Math.max(sigmoid(s * x[3]!), 0.05);
  return Float64Array.from([dx0, dx1, dx2, dx3]);
}

function psychV2ProcessG(
  x: Float64Array,
  v: Float64Array,
  _a: Float64Array,
  Praw: unknown,
  _t: number,
): Float64Array {
  const P = Praw as PsychologyParams;
  const opp = v[0]!;
  const { reserves, fatigue, mobilization, energy } = unpackBody(x, P);
  const reward =
    opp * P.worldRewardScale * ((P.kReward * energy) / (P.KReward + energy)) -
    P.fatRewardPen * fatigue;
  return Float64Array.from([mobilization, reward, fatigue, reserves, opp]);
}

function psychV2ModelF(
  x: Float64Array,
  v: Float64Array,
  Praw: unknown,
  _t: number,
): Float64Array {
  const P = Praw as PsychologyParams;
  const theta = v[0]!;
  const opp = v[1]!;
  const eta = sigmoid(theta);
  const { reserves, fatigue, mobilization, capacity, energy } = unpackBody(x, P);
  const { dr, df, dc } = sharedBodyRhs(reserves, fatigue, mobilization, capacity, energy, opp, P);
  const s = P.softplusScale;
  const xTarget =
    P.b0 +
    P.wOpp * (0.15 + 1.7 * eta) * opp +
    P.wEff * (eta - 0.5) -
    P.wFat * (1.3 - 0.9 * eta) * fatigue -
    P.wRes * softplus(capacity - reserves, s);

  const dx0 = dr / Math.max(sigmoid(s * x[0]!), 0.05);
  const dx1 = df / Math.max(sigmoid(s * x[1]!), 0.05);
  const dx2 = (xTarget - x[2]!) / P.tauE;
  const dx3 = dc / Math.max(sigmoid(s * x[3]!), 0.05);
  return Float64Array.from([dx0, dx1, dx2, dx3]);
}

function psychV2ModelG(
  x: Float64Array,
  v: Float64Array,
  Praw: unknown,
  _t: number,
): Float64Array {
  const P = Praw as PsychologyParams;
  const theta = v[0]!;
  const opp = v[1]!;
  const eta = sigmoid(theta);
  const { reserves, fatigue, mobilization, energy } = unpackBody(x, P);
  const believedGain = 0.4 + 1.2 * eta;
  const reward =
    opp * believedGain * ((P.kReward * energy) / (P.KReward + energy)) -
    P.fatRewardPen * fatigue;
  return Float64Array.from([mobilization, reward, fatigue, reserves, opp]);
}

export interface BuildPsychologyOptions {
  readonly timesteps?: number;
  readonly efficacyPrior?: number;
  readonly initialEfficacy?: number;
  readonly priorPrecisionExp?: number;
  readonly sensoryPrecisionExp?: number;
  readonly worldRewardScale?: number;
  readonly params?: PsychologyParams;
  readonly name?: string;
}

/**
 * Build the v2 continuous Psychology active inference model (`healthy` / `depressed` / `manic`).
 * Strictly honors shared physics across regimes (`assertSharedPhysics`).
 */
export function buildPsychologyModel(
  regime: PsychologyRegime = "healthy",
  options: BuildPsychologyOptions = {},
): ContinuousModel {
  const spec = psychologyRegimeSpec(regime);
  const N = options.timesteps ?? spec.timesteps;
  const thPrior = options.efficacyPrior ?? spec.efficacyPrior;
  const thInit = options.initialEfficacy ?? thPrior;
  const m2v = options.priorPrecisionExp ?? spec.priorPrecisionExp;
  const m1v = options.sensoryPrecisionExp ?? spec.sensoryPrecisionExp;

  const PM = options.params ?? DEFAULT_PSYCHOLOGY_PARAMS;
  const PG =
    options.worldRewardScale === undefined
      ? PM
      : { ...PM, worldRewardScale: options.worldRewardScale };

  const opp = psychologyOpportunityStream(N, PG);
  const x0 = initialBodyState(PG);

  const actionU = matDiag([Math.exp(5.0), 0.0, 0.0, 0.0, 0.0]);
  const sensoryV = matDiag([
    Math.exp(4.5),
    Math.exp(m1v + 1.5),
    Math.exp(m1v + 1.0),
    Math.exp(m1v + 1.0),
    Math.exp(6.0),
  ]);
  const stateW = matDiag([Math.exp(3.0), Math.exp(3.0), Math.exp(0.5), Math.exp(3.0)]);
  const priorV = matDiag([Math.exp(m2v), Math.exp(8.0)]);

  const obsLayout = StateLayout.fromNames([
    "mobilization",
    "reward",
    "fatigue",
    "reserves",
    "opportunity",
  ]);
  const belLayout = StateLayout.fromNames(["efficacy", "opportunity"]);
  const actLayout = StateLayout.fromNames(["drive"]);
  const stateLayout = StateLayout.fromNames([
    "reserves_raw",
    "fatigue_raw",
    "mobilization_raw",
    "capacity_raw",
  ]);
  const exogLayout = StateLayout.fromNames(["opportunity"]);

  const yProc0 = psychV2ProcessG(x0, Float64Array.from([opp[0]!]), Float64Array.from([0]), PG, 0.0);
  const yMod0 = psychV2ModelG(x0, Float64Array.from([thInit, opp[0]!]), PM, 0.0);

  const causePriors = matZeros(2, N);
  const exogInput = matZeros(1, N);
  for (let t = 0; t < N; t++) {
    causePriors.data[t] = thPrior;
    causePriors.data[N + t] = opp[t]!;
    exogInput.data[t] = opp[t]!;
  }

  return new ContinuousModel({
    name: options.name ?? `psychology_v2:${regime}`,
    timesteps: N,
    observations: obsLayout,
    beliefs: belLayout,
    actions: actLayout,
    processStates: stateLayout,
    modelStates: stateLayout,
    exogenousCauses: exogLayout,
    observe: psychV2ProcessG,
    expect: psychV2ModelG,
    processDynamics: psychV2ProcessF,
    modelDynamics: psychV2ModelF,
    processParams: PG,
    modelParams: PM,
    initialObservations: yProc0,
    initialExpectedObservations: yMod0,
    initialBeliefs: Float64Array.from([thInit, opp[0]!]),
    initialActions: Float64Array.from([0.0]),
    initialProcessStates: x0,
    initialModelStates: x0,
    causePriors,
    exogenousInput: exogInput,
    sensoryPrecision: sensoryV,
    statePrecision: stateW,
    priorPrecision: priorV,
    processObsPrecision: Math.exp(16.0),
    processStatePrecision: Math.exp(16.0),
    processCausePrecision: Math.exp(16.0),
    actionPrecision: actionU,
    actionPriorPrecision: Math.exp(-4.0),
    restrictionMatrix: null,
    options: { d: 2, n: 3, s: 0.5 },
    vectorized: true,
  });
}

/**
 * Precision-intervention therapy model starting from a dysregulated belief state
 * (`depressed` or `manic`) while restoring healthy precision balance and neutral prior.
 */
export function buildPsychologyTherapyModel(
  startingRegime: "depressed" | "manic",
  options: { readonly timesteps?: number; readonly worldRewardScale?: number } = {},
): ContinuousModel {
  const startSpec = psychologyRegimeSpec(startingRegime);
  const healthySpec = psychologyRegimeSpec("healthy");
  return buildPsychologyModel("healthy", {
    timesteps: options.timesteps ?? 48,
    initialEfficacy: startSpec.efficacyPrior,
    efficacyPrior: healthySpec.efficacyPrior,
    priorPrecisionExp: healthySpec.priorPrecisionExp,
    sensoryPrecisionExp: healthySpec.sensoryPrecisionExp,
    worldRewardScale: options.worldRewardScale,
    name: `psychology_v2:therapy_from_${startingRegime}`,
  });
}

export interface PsychologyTraces {
  readonly efficacy: Float64Array;
  readonly efficacyProb: Float64Array;
  readonly mobilization: Float64Array;
  readonly activation: Float64Array;
  readonly energy: Float64Array;
  readonly feltEnergy: Float64Array;
  readonly reward: Float64Array;
  readonly fatigue: Float64Array;
  readonly reserves: Float64Array;
  readonly capacity: Float64Array;
  readonly opportunity: Float64Array;
  readonly actionDrive: Float64Array;
  readonly freeEnergy: Float64Array;
}

export function extractPsychologyTraces(
  result: SimulationResult<ADEMResult>,
  params: PsychologyParams = DEFAULT_PSYCHOLOGY_PARAMS,
): PsychologyTraces {
  const xProc = result.raw.pU.x[0]!; // (4, N)
  const N = xProc.cols;
  const s = params.softplusScale;

  const reserves = new Float64Array(N);
  const fatigue = new Float64Array(N);
  const mobilization = new Float64Array(N);
  const capacity = new Float64Array(N);
  const energy = new Float64Array(N);
  const efficacy = result.beliefs.efficacy as Float64Array;
  const efficacyProb = new Float64Array(N);
  const opp = result.observations.opportunity as Float64Array;
  const feltEnergy = new Float64Array(N);
  const freeEnergy = new Float64Array(N);

  for (let t = 0; t < N; t++) {
    const r = softplus(xProc.data[0 * N + t]!, s);
    const f = softplus(xProc.data[1 * N + t]!, s);
    const mob = params.eMax * sigmoid(xProc.data[2 * N + t]!);
    const cap = softplus(xProc.data[3 * N + t]!, s);
    reserves[t] = r;
    fatigue[t] = f;
    mobilization[t] = mob;
    capacity[t] = cap;
    energy[t] = r * mob;
    efficacyProb[t] = sigmoid(efficacy[t]!);
    feltEnergy[t] = Math.max(
      mob + params.feltEnergyOppBoost * opp[t]! - params.feltEnergyFatPen * f,
      0.0,
    );
    freeEnergy[t] = -result.freeEnergy.variational[t]!;
  }

  return {
    efficacy,
    efficacyProb,
    mobilization,
    activation: mobilization,
    energy,
    feltEnergy,
    reward: result.observations.reward as Float64Array,
    fatigue,
    reserves,
    capacity,
    opportunity: opp,
    actionDrive: result.actions.drive as Float64Array,
    freeEnergy,
  };
}

// ===========================================================================
// PART 2: Psychology Legacy (1:1 SPM12 / psychology_regimes.json Parity)
// ===========================================================================

export interface LegacyPsychologyParams {
  readonly softplusScale: number;
  readonly activationMax: number;
  readonly opportunityBase: number;
  readonly opportunityAmp: number;
  readonly opportunityWidth: number;
  readonly opportunityCenters: readonly number[];
  readonly opportunityBeliefBase: number;
  readonly reserveRecover: number;
  readonly reserveSpend: number;
  readonly fatigueBuild: number;
  readonly fatigueDecay: number;
  readonly activationTau: number;
  readonly activationBaseline: number;
  readonly activationOpportunity: number;
  readonly activationFatigueDrag: number;
  readonly activationReserveDrag: number;
  readonly actionActivationGain: number;
  readonly capacityBaseline: number;
  readonly capacityHomeostasis: number;
  readonly capacityBuild: number;
  readonly capacityAtrophy: number;
  readonly capacityDamage: number;
  readonly moderateUseCenter: number;
  readonly moderateUseWidth: number;
  readonly underuseThreshold: number;
  readonly underuseScale: number;
  readonly overuseThreshold: number;
  readonly overuseScale: number;
  readonly rewardFatiguePenalty: number;
  readonly observedFatigueLoad: number;
  readonly feltEnergyOpportunityBoost: number;
  readonly feltEnergyFatiguePenalty: number;
  readonly modelDriveEnergy: number;
  readonly modelDriveReward: number;
  readonly modelDriveFatigue: number;
  readonly modelDriveImbalance: number;
  readonly beliefWeightEnergy: number;
  readonly beliefWeightReward: number;
  readonly beliefWeightFatigue: number;
}

export const DEFAULT_LEGACY_PSYCHOLOGY_PARAMS: LegacyPsychologyParams = {
  softplusScale: 2.6,
  activationMax: 1.55,
  opportunityBase: 0.04,
  opportunityAmp: 0.96,
  opportunityWidth: 0.045,
  opportunityCenters: [0.1, 0.3, 0.5, 0.7, 0.9],
  opportunityBeliefBase: 0.18,
  reserveRecover: 0.48,
  reserveSpend: 0.95,
  fatigueBuild: 0.88,
  fatigueDecay: 0.14,
  activationTau: 0.4,
  activationBaseline: -1.45,
  activationOpportunity: 2.1,
  activationFatigueDrag: 1.8,
  activationReserveDrag: 1.35,
  actionActivationGain: 2.05,
  capacityBaseline: 1.05,
  capacityHomeostasis: 0.05,
  capacityBuild: 0.02,
  capacityAtrophy: 0.12,
  capacityDamage: 0.18,
  moderateUseCenter: 0.3,
  moderateUseWidth: 0.1,
  underuseThreshold: 0.1,
  underuseScale: 0.04,
  overuseThreshold: 0.4,
  overuseScale: 0.06,
  rewardFatiguePenalty: 0.09,
  observedFatigueLoad: 0.24,
  feltEnergyOpportunityBoost: 0.12,
  feltEnergyFatiguePenalty: 0.14,
  modelDriveEnergy: 0.55,
  modelDriveReward: 1.3,
  modelDriveFatigue: 1.9,
  modelDriveImbalance: 1.4,
  beliefWeightEnergy: 0.38,
  beliefWeightReward: 0.54,
  beliefWeightFatigue: 0.04,
};

function clamp01(x: number): number {
  return Math.min(Math.max(x, 1e-4), 1.0 - 1e-4);
}

export function legacyPsychologyRegimeParams(regime: PsychologyRegime = "healthy"): {
  readonly timesteps: number;
  readonly beliefPrior: Float64Array;
  readonly priorPrecisionExp: number;
  readonly sensoryPrecisionExp: number;
} {
  if (regime === "healthy") {
    return {
      timesteps: 48,
      beliefPrior: Float64Array.from([1.0, 0.5, 0.3]),
      priorPrecisionExp: -2.0,
      sensoryPrecisionExp: 3.0,
    };
  }
  if (regime === "depressed") {
    return {
      timesteps: 48,
      beliefPrior: Float64Array.from([0.6, 0.2, 0.8]),
      priorPrecisionExp: 4.0,
      sensoryPrecisionExp: 0.0,
    };
  }
  if (regime === "manic") {
    return {
      timesteps: 48,
      beliefPrior: Float64Array.from([1.4, 0.8, 0.2]),
      priorPrecisionExp: 4.0,
      sensoryPrecisionExp: 0.0,
    };
  }
  throw new Error(`Unknown legacy psychology regime: ${String(regime)}`);
}

export function legacyPsychologyDefaults(beliefPrior?: ArrayLike<number>): {
  readonly PG: LegacyPsychologyParams;
  readonly PM: LegacyPsychologyParams;
  readonly xG0: Float64Array;
  readonly xM0: Float64Array;
} {
  const bp = beliefPrior ? Float64Array.from(beliefPrior) : Float64Array.from([1.0, 0.5, 0.3]);
  const bias = 0.8 * (bp[0]! - 1.0) + 1.1 * (bp[1]! - 0.5) - 0.9 * (bp[2]! - 0.3);
  const maniaBias = Math.max(bias, 0.0);
  const depressionBias = Math.max(-bias, 0.0);

  const PG = DEFAULT_LEGACY_PSYCHOLOGY_PARAMS;
  const PM: LegacyPsychologyParams = {
    ...PG,
    activationBaseline: PG.activationBaseline + 0.25 * maniaBias - 1.2 * depressionBias,
    activationOpportunity: PG.activationOpportunity * Math.exp(0.35 * maniaBias - 1.1 * depressionBias),
    activationFatigueDrag: PG.activationFatigueDrag * Math.exp(-0.25 * maniaBias + 1.2 * depressionBias),
    activationReserveDrag: PG.activationReserveDrag * Math.exp(-0.12 * maniaBias + 0.55 * depressionBias),
    modelDriveEnergy: 0.55 * Math.exp(0.15 * maniaBias - 0.45 * depressionBias),
    modelDriveReward: 1.3 * Math.exp(0.45 * maniaBias - 1.2 * depressionBias),
    modelDriveFatigue: 1.9 * Math.exp(-0.45 * maniaBias + 1.3 * depressionBias),
  };

  const capacity0 = 1.0;
  const reserves0 = 0.82;
  const fatigue0 = 0.12;
  const activation0 = 0.1;

  const capacityM = capacity0 * Math.exp(0.1 * bias);
  const reservesM = reserves0 * Math.exp(0.08 * bias);
  const fatigueM = fatigue0 * Math.exp(-0.18 * bias);
  const activationM = activation0 + 0.1 * maniaBias - 0.3 * depressionBias;

  const xG0 = Float64Array.from([
    invSoftplus(reserves0, PG.softplusScale),
    invSoftplus(fatigue0, PG.softplusScale),
    invSigmoid(activation0 / PG.activationMax),
    invSoftplus(capacity0, PG.softplusScale),
  ]);
  const xM0 = Float64Array.from([
    invSoftplus(reservesM, PM.softplusScale),
    invSoftplus(fatigueM, PM.softplusScale),
    invSigmoid(clamp01(activationM / PM.activationMax)),
    invSoftplus(capacityM, PM.softplusScale),
  ]);

  return { PG, PM, xG0, xM0 };
}

function legacyOpportunity(P: LegacyPsychologyParams, tau: number): number {
  let pulseMass = 0;
  for (let i = 0; i < P.opportunityCenters.length; i++) {
    const d = (tau - P.opportunityCenters[i]!) / P.opportunityWidth;
    pulseMass += Math.exp(-0.5 * d * d);
  }
  return P.opportunityBase + P.opportunityAmp * (1.0 - Math.exp(-pulseMass));
}

function legacyUnpack(x: Float64Array, P: LegacyPsychologyParams, actionShift: number, tau: number) {
  const opp = legacyOpportunity(P, tau);
  const reserves = softplus(x[0]!, P.softplusScale);
  const fatigueState = softplus(x[1]!, P.softplusScale);
  const activation = P.activationMax * sigmoid(x[2]! + actionShift);
  const capacity = softplus(x[3]!, P.softplusScale);
  const energy = reserves * activation;
  const bodyAvailability = Math.min(reserves / Math.max(capacity, Math.exp(-8.0)), 1.0);
  const feltEnergy = Math.max(
    activation + P.feltEnergyOpportunityBoost * opp - P.feltEnergyFatiguePenalty * fatigueState,
    0.0,
  );
  const reward = opp * (energy / (1.0 + energy)) - P.rewardFatiguePenalty * fatigueState;
  const fatigue = fatigueState + P.observedFatigueLoad * energy * energy;
  return {
    reserves,
    fatigueState,
    activation,
    capacity,
    energy,
    opportunity: opp,
    bodyAvailability,
    feltEnergy,
    reward,
    fatigue,
  };
}

function legacySharedDeriv(
  x: Float64Array,
  st: ReturnType<typeof legacyUnpack>,
  targetActivation: number,
  P: LegacyPsychologyParams,
): Float64Array {
  const rest = Math.max(1.0 - st.activation / P.activationMax, 0.0);
  const de = st.energy - P.moderateUseCenter;
  const moderate =
    st.opportunity * Math.exp(-(de * de) / (2.0 * P.moderateUseWidth * P.moderateUseWidth));
  const underuse =
    st.opportunity * sigmoid((P.underuseThreshold - st.energy) / P.underuseScale);
  const overuse =
    st.opportunity * sigmoid((st.energy - P.overuseThreshold) / P.overuseScale);

  const dx0 = P.reserveRecover * (st.capacity - st.reserves) * rest - P.reserveSpend * st.energy;
  const dx1 = P.fatigueBuild * st.energy - P.fatigueDecay * rest * st.fatigueState;
  const dx2 = (targetActivation - x[2]!) / P.activationTau;
  const dx3 =
    P.capacityHomeostasis * (P.capacityBaseline - st.capacity) +
    P.capacityBuild * moderate -
    P.capacityAtrophy * underuse -
    P.capacityDamage * overuse;

  return Float64Array.from([dx0, dx1, dx2, dx3]);
}

function legacyObserveVec(
  x: Float64Array,
  _v: Float64Array,
  a: Float64Array,
  Praw: unknown,
  t: number,
): Float64Array {
  const P = Praw as LegacyPsychologyParams;
  const st0 = legacyUnpack(x, P, 0.0, t);
  const shift = P.actionActivationGain * a[0]! * st0.bodyAvailability;
  const st = legacyUnpack(x, P, shift, t);
  return Float64Array.from([st.energy, st.feltEnergy, st.reward, st.fatigue, st.opportunity]);
}

function legacyExpectVec(
  x: Float64Array,
  v: Float64Array,
  Praw: unknown,
  t: number,
): Float64Array {
  const P = Praw as LegacyPsychologyParams;
  const st = legacyUnpack(x, P, 0.0, t);
  const availability =
    P.opportunityBeliefBase + (1.0 - P.opportunityBeliefBase) * st.opportunity;
  return Float64Array.from([
    st.energy,
    (1.0 - P.beliefWeightEnergy) * st.feltEnergy + P.beliefWeightEnergy * availability * v[0]!,
    (1.0 - P.beliefWeightReward) * st.reward + P.beliefWeightReward * st.opportunity * v[1]!,
    (1.0 - P.beliefWeightFatigue) * st.fatigue + P.beliefWeightFatigue * v[2]!,
    st.opportunity,
  ]);
}

function legacyProcessFVec(
  x: Float64Array,
  _v: Float64Array,
  a: Float64Array,
  Praw: unknown,
  t: number,
): Float64Array {
  const P = Praw as LegacyPsychologyParams;
  const st0 = legacyUnpack(x, P, 0.0, t);
  const shift = P.actionActivationGain * a[0]! * st0.bodyAvailability;
  const st = legacyUnpack(x, P, shift, t);
  const targetActivation =
    P.activationBaseline +
    P.activationOpportunity * st.opportunity -
    P.activationFatigueDrag * st.fatigueState -
    P.activationReserveDrag * softplus(st.capacity - st.reserves, P.softplusScale);
  return legacySharedDeriv(x, st, targetActivation, P);
}

function legacyModelFVec(
  x: Float64Array,
  v: Float64Array,
  Praw: unknown,
  t: number,
): Float64Array {
  const P = Praw as LegacyPsychologyParams;
  const st = legacyUnpack(x, P, 0.0, t);
  const imbalance = softplus(v[2]! - v[1]!, P.softplusScale);
  const targetActivation =
    P.activationBaseline +
    P.activationOpportunity * st.opportunity +
    P.modelDriveEnergy * v[0]! +
    P.modelDriveReward * v[1]! -
    P.modelDriveFatigue * v[2]! -
    P.modelDriveImbalance * imbalance -
    P.activationFatigueDrag * st.fatigueState -
    P.activationReserveDrag * softplus(st.capacity - st.reserves, P.softplusScale);
  return legacySharedDeriv(x, st, targetActivation, P);
}

/**
 * Build the legacy SPM12-parity Psychology model matching `packages/aif-ts/fixtures/psychology_regimes.json`.
 */
export function buildLegacyPsychologyModel(
  regime: PsychologyRegime = "healthy",
  options: {
    readonly timesteps?: number;
    readonly beliefPrior?: ArrayLike<number>;
    readonly priorPrecisionExp?: number;
    readonly sensoryPrecisionExp?: number;
  } = {},
): ContinuousModel {
  const def = legacyPsychologyRegimeParams(regime);
  const N = options.timesteps ?? def.timesteps;
  const bp = options.beliefPrior ? Float64Array.from(options.beliefPrior) : def.beliefPrior;
  const m2v = options.priorPrecisionExp ?? def.priorPrecisionExp;
  const m1v = options.sensoryPrecisionExp ?? def.sensoryPrecisionExp;

  const { PG, PM, xG0, xM0 } = legacyPsychologyDefaults(bp);
  const y0 = legacyObserveVec(xG0, Float64Array.from([0]), Float64Array.from([0]), PG, 0.0);

  const causePriors = matZeros(3, N);
  for (let r = 0; r < 3; r++) {
    for (let t = 0; t < N; t++) {
      causePriors.data[r * N + t] = bp[r]!;
    }
  }

  return new ContinuousModel({
    name: `psychology_legacy:${regime}`,
    timesteps: N,
    observations: StateLayout.fromNames([
      "energy",
      "feltEnergy",
      "reward",
      "fatigue",
      "opportunity",
    ]),
    beliefs: StateLayout.fromNames(["expected_energy", "expected_reward", "expected_fatigue"]),
    actions: StateLayout.fromNames(["energy"]),
    processStates: StateLayout.fromNames([
      "reserves_raw",
      "fatigue_raw",
      "activation_raw",
      "capacity_raw",
    ]),
    modelStates: StateLayout.fromNames([
      "reserves_raw",
      "fatigue_raw",
      "activation_raw",
      "capacity_raw",
    ]),
    observe: legacyObserveVec,
    expect: legacyExpectVec,
    processDynamics: legacyProcessFVec,
    modelDynamics: legacyModelFVec,
    processParams: PG,
    modelParams: PM,
    initialObservations: y0,
    initialExpectedObservations: y0,
    initialBeliefs: bp,
    initialActions: Float64Array.from([0]),
    initialProcessStates: xG0,
    initialModelStates: xM0,
    causePriors,
    exogenousInput: matZeros(1, N),
    sensoryPrecision: Math.exp(m1v),
    statePrecision: Math.exp(1.0),
    priorPrecision: Math.exp(m2v),
    processObsPrecision: Math.exp(16.0),
    processStatePrecision: Math.exp(16.0),
    processCausePrecision: Math.exp(16.0),
    actionPrecision: Math.exp(2.0),
    restrictionMatrix: null,
    options: { d: 2, n: 3, s: 1.0 },
    vectorized: true,
  });
}

export interface LegacyPsychologyTraces {
  readonly energy: Float64Array;
  readonly feltEnergy: Float64Array;
  readonly reward: Float64Array;
  readonly fatigue: Float64Array;
  readonly reserves: Float64Array;
  readonly activation: Float64Array;
  readonly effort: Float64Array;
  readonly fatigueState: Float64Array;
  readonly capacity: Float64Array;
  readonly actionTarget: Float64Array;
  readonly opportunity: Float64Array;
}

export function extractLegacyPsychologyTraces(
  result: SimulationResult<ADEMResult>,
  params: LegacyPsychologyParams = DEFAULT_LEGACY_PSYCHOLOGY_PARAMS,
): LegacyPsychologyTraces {
  const N = result.timesteps;
  const xProc = result.raw.pU.x[0]!; // (4, N)
  const aAct = result.raw.qU.a[1]!; // (1, N)

  const reserves = new Float64Array(N);
  const activation = new Float64Array(N);
  const fatigueState = new Float64Array(N);
  const capacity = new Float64Array(N);
  const opportunity = new Float64Array(N);
  const xCol = new Float64Array(4);

  for (let idx = 0; idx < N; idx++) {
    const tau = (idx + 1) / N;
    for (let r = 0; r < 4; r++) xCol[r] = xProc.data[r * N + idx]!;
    const st0 = legacyUnpack(xCol, params, 0.0, tau);
    const shift = params.actionActivationGain * aAct.data[idx]! * st0.bodyAvailability;
    const st = legacyUnpack(xCol, params, shift, tau);
    reserves[idx] = st.reserves;
    activation[idx] = st.activation;
    fatigueState[idx] = st.fatigueState;
    capacity[idx] = st.capacity;
    opportunity[idx] = st.opportunity;
  }

  return {
    actionTarget: result.actions.energy as Float64Array,
    energy: result.observations.energy as Float64Array,
    feltEnergy: result.observations.feltEnergy as Float64Array,
    reward: result.observations.reward as Float64Array,
    fatigue: result.observations.fatigue as Float64Array,
    reserves,
    activation,
    effort: activation,
    fatigueState,
    capacity,
    opportunity,
  };
}
