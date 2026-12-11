import type { DiagnosticReport } from "./cultTypes";

export type AgencyPresetName =
  | "orthogonal_pluralism"
  | "aligned_community"
  | "last_days_mortgage"
  | "competing_membranes"
  | "strict_hierarchy"
  | "custom";

export interface AgencyParams {
  cultAngleDeg: number;
  cultScope: number;
  selfAttenuation: number;
  cultExclusivity: number;
  cultPolicing: number;
  allyStrength: number;
  cultInitialMembership: number;
  allyInitialMembership: number;
  N: number;
}

export interface AgencyStatePayload {
  name: string;
  direction: [number, number];
  axisPrecisions: [number, number];
  effectivePrecisionsEnd: [number, number];
  finalAxisShares: [number, number];
  membership: number[];
  isEmbodied: boolean;
  color: string;
  description: string;
}

export interface AgencyResult {
  timesteps: number[];
  elapsedMs: number;
  cached?: boolean;
  axes: [string, string];
  agencies: AgencyStatePayload[];
  belief: [number[], number[]];
  expression: [number[], number[]];
  pimoGap: number[];
  residualGuilt: number[];
  hierarchyIndex: number[];
  rankDominance: number[];
  freeEnergy: number[];
  dominantAgency: string;
  regimeLabel: string;
  regimeTone: string;
  pairwise: Array<{ pair: [string, string]; cosine: number; subspaceOverlap: number }>;
  diagnostics: DiagnosticReport;
  dslAnatomy: Record<string, unknown>;
}

export interface AgencyPhaseMapParams {
  cultAngleDeg: number;
  cultPolicing: number;
  allyStrength: number;
  gridSize: number;
  N: number;
}

export interface AgencyPhaseMapCell {
  xi: number;
  yi: number;
  cultScope: number;
  subsumption: number;
  hierarchyIndex: number;
  residualGuilt: number;
  pimoGap: number;
  wCult: number;
  wAlly: number;
  beliefX: number;
  beliefY: number;
  regimeLabel: string;
  regimeTone: string;
}

export interface AgencyPhaseMapResult {
  xLabel: string;
  yLabel: string;
  scopes: number[];
  subsumptions: number[];
  cells: AgencyPhaseMapCell[];
  hierarchyFraction: number;
  elapsedMs: number;
  cached?: boolean;
}
