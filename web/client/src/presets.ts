import type { SimulationParams, PresetName } from "./types";

export type BuiltinPreset = Exclude<PresetName, "custom">;

export const PRESET_LABELS: Record<BuiltinPreset, string> = {
  healthy: "Healthy",
  depressed: "Depressed",
  manic: "Manic",
  therapyDepressed: "Therapy (from Dep)",
  therapyManic: "Therapy (from Manic)",
};

export const PRESETS: Record<BuiltinPreset, SimulationParams> = {
  healthy: {
    efficacyPrior: 0,
    initialEfficacy: 0,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
  depressed: {
    efficacyPrior: -2,
    initialEfficacy: -2,
    M2V: 4,
    M1V: 0,
    worldRewardScale: 1.0,
    N: 48,
  },
  manic: {
    efficacyPrior: 2,
    initialEfficacy: 2,
    M2V: 4,
    M1V: 0,
    worldRewardScale: 1.0,
    N: 48,
  },
  therapyDepressed: {
    efficacyPrior: 0,
    initialEfficacy: -2,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
  therapyManic: {
    efficacyPrior: 0,
    initialEfficacy: 2,
    M2V: -1.5,
    M1V: 3,
    worldRewardScale: 1.0,
    N: 48,
  },
};
