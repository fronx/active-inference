export type CultRegimeName =
  | "murmuration"
  | "open_community"
  | "echo_chamber"
  | "cult"
  | "internalized_cult";

export type EdgeRoleName = "conformist" | "doubter" | "whistleblower";

export type CultPresetName =
  | "murmuration"
  | "open_community"
  | "echo_chamber_whistle"
  | "cult_whistle"
  | "internalized_pimo"
  | "internalized_whistle"
  | "custom";

export interface CultParams {
  regime: CultRegimeName;
  edgeRole?: EdgeRoleName;
  edgeRealityPrecision: number;
  edgeInitialStanding: number;
  coreRealityPrecision: number;
  socialPrecision: number;
  policeActionPrecision: number;
  membranePrecision: number;
  realityShock: boolean;
  nAgents: number;
  N: number;
}

export interface DiagnosticIssue {
  severity: "info" | "warning" | "error";
  code: string;
  message: string;
  detail?: Record<string, unknown>;
}

export interface DiagnosticReport {
  modelName: string;
  ok: boolean;
  errorCount: number;
  warningCount: number;
  infoCount: number;
  issues: DiagnosticIssue[];
  checks: Record<string, unknown>;
}

export interface DslChannelAnatomy {
  name: string;
  shape: number[];
  gate: string | (string | null)[] | null;
  controlledBy: string | string[] | null;
  description: string;
}

export interface DslAnatomy {
  name: string;
  population: { size: number; roles: Record<string, number[]> } | null;
  exogenous: Record<string, Record<string, unknown>>;
  states: Array<{ name: string; shape: number[]; scope: string; description: string }>;
  beliefs: Array<{ name: string; shape: number[]; description: string }>;
  actions: Array<{ name: string; shape: number[]; description: string }>;
  channels: DslChannelAnatomy[];
  regimes: Array<{ name: string; description: string }>;
}

export interface CultResult {
  timesteps: number[];
  elapsedMs: number;
  cached?: boolean;
  nAgents: number;
  regime: CultRegimeName;
  hasLeader: boolean;
  roles: string[];
  reality: number[];
  doctrine: number[];
  consensus: number[];
  coreBelief: number[];
  corePolicing: number[];
  edgeBelief: number[];
  edgeExpression: number[];
  edgeStanding: number[];
  edgePrefFals: number[];
  rawDissent: number[];
  freeEnergy: number[];
  agents: {
    belief: number[][];
    expression: number[][];
    standing: number[][];
    policing: number[][];
    prefFals: number[][];
  };
  diagnostics: DiagnosticReport;
  dslAnatomy: DslAnatomy;
}

export interface CultSweepParams {
  regime: CultRegimeName;
  coreRealityPrecision: number;
  socialPrecision: number;
  policeActionPrecision: number;
  membranePrecision: number;
  realityShock: boolean;
  nAgents: number;
  minEdgePrec: number;
  maxEdgePrec: number;
  steps: number;
  N: number;
}

export interface CultSweepResult {
  paramName: string;
  values: number[];
  branchALabel: string;
  branchBLabel: string;
  branchA: {
    standing: number[];
    edgeBelief: number[];
    edgeExpression: number[];
    prefFals: number[];
    coreBelief: number[];
    peakPolicing: number[];
  };
  branchB: {
    standing: number[];
    edgeBelief: number[];
    edgeExpression: number[];
    prefFals: number[];
    coreBelief: number[];
    peakPolicing: number[];
  };
  gapMetric: string;
  gaps: number[];
  bistableIndices: number[];
  bistableRange: [number, number] | null;
  elapsedMs: number;
  cached?: boolean;
}
