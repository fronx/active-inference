export interface SimulationParams {
  efficacyPrior: number; // chronic belief prior U on self-efficacy theta (-3..+3)
  initialEfficacy: number; // starting belief theta_0 (-3..+3)
  M2V: number; // prior precision exponent
  M1V: number; // sensory precision exponent
  worldRewardScale: number; // environment richness (1.0 = calibrated)
  N: number; // time steps
}

export interface SimulationMeta {
  elapsedMs: number;
  cached: boolean;
}

export interface TimeStep {
  t: number;
  freeEnergy: number;
  efficacy: number;
  efficacyProb: number;
  believedGain: number;
  mobilization: number;
  energy: number;
  feltEnergy: number;
  reward: number;
  fatigue: number;
  reserves: number;
  capacity: number;
  opportunity: number;
  actionDrive: number;
}

export type PresetName =
  | "healthy"
  | "depressed"
  | "manic"
  | "therapyDepressed"
  | "therapyManic"
  | "custom";
