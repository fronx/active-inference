import type { AgencyParams, AgencyPresetName } from "./agencyTypes";

export type BuiltinAgencyPreset = Exclude<AgencyPresetName, "custom">;

export const AGENCY_PRESET_LABELS: Record<BuiltinAgencyPreset, string> = {
  orthogonal_pluralism: "Orthogonal Pluralism",
  aligned_community: "Aligned Synergy",
  last_days_mortgage: "Last Days + Mortgage",
  competing_membranes: "Competing Membranes",
  strict_hierarchy: "Strict Hierarchy",
};

export const AGENCY_PRESET_NOTES: Record<BuiltinAgencyPreset, string> = {
  orthogonal_pluralism:
    "Agencies govern nearly orthogonal subspaces: theology (X) stays separate from life planning (Y). Zero hierarchy.",
  aligned_community:
    "Rotate the collective vector to align with Self & Ally (positive inner product): synergistic multi-belonging with near-zero guilt.",
  last_days_mortgage:
    "Anisotropic compartmentalization: Cult dominates abstract eschatology (+X) while embodied Self dominates practical life plans (+Y).",
  competing_membranes:
    "Cult expands to full rank onto life plans (Y) while Self & Ally remain grounded: peak chronic guilt and stark 2D PIMO tension.",
  strict_hierarchy:
    "Degenerate tree limit: full-rank scope + heart attenuation + exclusivity severs Ally and collapses overlapping forces into a tree (H > 0.9).",
};

export const AGENCY_PRESETS: Record<BuiltinAgencyPreset, AgencyParams> = {
  orthogonal_pluralism: {
    cultAngleDeg: 0,
    cultScope: 0.0,
    selfAttenuation: 0.0,
    cultExclusivity: 0.0,
    cultPolicing: 0.0,
    allyStrength: 0.15,
    cultInitialMembership: 1.0,
    allyInitialMembership: 1.0,
    N: 40,
  },
  aligned_community: {
    cultAngleDeg: 128,
    cultScope: 0.7,
    selfAttenuation: 0.0,
    cultExclusivity: 0.0,
    cultPolicing: 0.0,
    allyStrength: 0.65,
    cultInitialMembership: 1.0,
    allyInitialMembership: 1.0,
    N: 40,
  },
  last_days_mortgage: {
    cultAngleDeg: -28,
    cultScope: 0.25,
    selfAttenuation: 0.0,
    cultExclusivity: 0.2,
    cultPolicing: 0.55,
    allyStrength: 0.35,
    cultInitialMembership: 1.0,
    allyInitialMembership: 1.0,
    N: 40,
  },
  competing_membranes: {
    cultAngleDeg: -35,
    cultScope: 1.0,
    selfAttenuation: 0.0,
    cultExclusivity: 0.0,
    cultPolicing: 0.75,
    allyStrength: 0.45,
    cultInitialMembership: 1.0,
    allyInitialMembership: 1.0,
    N: 40,
  },
  strict_hierarchy: {
    cultAngleDeg: -35,
    cultScope: 1.0,
    selfAttenuation: 0.92,
    cultExclusivity: 0.95,
    cultPolicing: 0.9,
    allyStrength: 0.5,
    cultInitialMembership: 1.0,
    allyInitialMembership: 1.0,
    N: 40,
  },
};
