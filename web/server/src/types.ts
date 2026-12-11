export interface SimulationParams {
  efficacyPrior: number; // chronic belief prior U on self-efficacy theta
  initialEfficacy: number; // starting belief theta_0
  M2V: number; // prior precision exponent
  M1V: number; // sensory precision exponent
  worldRewardScale: number; // environment richness (1.0 = calibrated)
  N: number; // time steps
}

export interface SimulationResult {
  timesteps: number[];
  elapsedMs: number;
  freeEnergy: number[];
  efficacy: number[];
  efficacyProb: number[];
  believedGain: number[];
  mobilization: number[];
  energy: number[];
  feltEnergy: number[];
  reward: number[];
  fatigue: number[];
  reserves: number[];
  capacity: number[];
  opportunity: number[];
  actionDrive: number[];
}

export type CultRegimeName =
  | "murmuration"
  | "open_community"
  | "echo_chamber"
  | "cult"
  | "internalized_cult";

export type EdgeRoleName = "conformist" | "doubter" | "whistleblower";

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

export interface CultResult {
  timesteps: number[];
  elapsedMs: number;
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
  dslAnatomy: Record<string, unknown>;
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
  branchA: Record<string, number[]>;
  branchB: Record<string, number[]>;
  gapMetric: string;
  gaps: number[];
  bistableIndices: number[];
  bistableRange: [number, number] | null;
  elapsedMs: number;
}
