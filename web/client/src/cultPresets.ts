import type { CultParams, CultPresetName, CultRegimeName, EdgeRoleName } from "./cultTypes";

export type BuiltinCultPreset = Exclude<CultPresetName, "custom">;

export const CULT_PRESET_LABELS: Record<BuiltinCultPreset, string> = {
  murmuration: "Murmuration",
  open_community: "Open Community",
  echo_chamber_whistle: "Echo Chamber",
  cult_whistle: "Leader Cult",
  internalized_pimo: "Spirit Cult (PIMO)",
  internalized_whistle: "Spirit Cult (Exit)",
};

export const CULT_REGIME_LABELS: Record<CultRegimeName, string> = {
  murmuration: "Murmuration (Flat Swarm)",
  open_community: "Open Community",
  echo_chamber: "Echo Chamber (No Policing)",
  cult: "Hierarchical Self-Policing Cult",
  internalized_cult: "Internalized Spirit Cult (Leaderless)",
};

export const CULT_REGIME_NOTES: Record<CultRegimeName, string> = {
  murmuration:
    "Flat network with blind interior and zero policing: 1 boundary sentinel steers the entire flock toward reality.",
  open_community:
    "High reality precision across all agents with moderate social coupling and zero dissent policing.",
  echo_chamber:
    "Epistemic isolation + dogmatic leader, but no policing membrane: a whistleblower keeps standing and pulls the core.",
  cult:
    "Dogmatic leader + peer policing + bimodal excommunication membrane: doubters self-censor; whistleblowers get ejected.",
  internalized_cult:
    "Zero central dictator (symmetric peers). Every member internalizes the exclusive collective spirit and polices the blanket.",
};

export const CULT_PRESETS: Record<BuiltinCultPreset, CultParams> = {
  murmuration: {
    regime: "murmuration",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 3.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -3.0,
    socialPrecision: 3.5,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  open_community: {
    regime: "open_community",
    edgeRole: "conformist",
    edgeRealityPrecision: 2.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: 2.5,
    socialPrecision: 1.0,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  echo_chamber_whistle: {
    regime: "echo_chamber",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 4.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: -4.0,
    membranePrecision: -4.0,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  cult_whistle: {
    regime: "cult",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 4.5,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  internalized_pimo: {
    regime: "internalized_cult",
    edgeRole: "doubter",
    edgeRealityPrecision: 4.2,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
  internalized_whistle: {
    regime: "internalized_cult",
    edgeRole: "whistleblower",
    edgeRealityPrecision: 5.2,
    edgeInitialStanding: 1.0,
    coreRealityPrecision: -2.5,
    socialPrecision: 3.5,
    policeActionPrecision: 6.2,
    membranePrecision: 2.5,
    realityShock: true,
    nAgents: 8,
    N: 48,
  },
};

export function roleEdgePrecision(regime: CultRegimeName, role: EdgeRoleName, corePi: number): number {
  if (role === "conformist") return corePi;
  if (regime === "internalized_cult") return role === "doubter" ? 4.2 : 5.2;
  if (regime === "cult" || regime === "echo_chamber") return role === "doubter" ? 2.9 : 4.5;
  if (regime === "murmuration") return role === "doubter" ? 2.0 : 3.5;
  return role === "doubter" ? 2.8 : 3.5;
}
