/**
 * Canonical Active Inference / Markov Blanket roles.
 * One persistent semantic palette shared across all interactive levels and equations.
 */
export type AifRole = "world" | "sense" | "internal" | "precision" | "active" | "energy";

export interface AifRoleMeta {
  id: AifRole;
  symbol: string;
  short: string;
  label: string;
  color: string;
  tint: string;
  border: string;
  summary: string;
}

export const AIF_ROLES: Record<AifRole, AifRoleMeta> = {
  world: {
    id: "world",
    symbol: "η",
    short: "World η",
    label: "External World (η)",
    color: "#fb923c",
    tint: "rgba(251, 146, 60, 0.14)",
    border: "rgba(251, 146, 60, 0.45)",
    summary:
      "Everything outside the agent's blanket: mutable world substrate, neighbors, and outside evidence.",
  },
  sense: {
    id: "sense",
    symbol: "o",
    short: "Sensation o",
    label: "Sensory States (o)",
    color: "#67e8f9",
    tint: "rgba(103, 232, 249, 0.14)",
    border: "rgba(103, 232, 249, 0.45)",
    summary:
      "Incoming signals crossing the blanket: local world evidence z(x) and peers' public speech s_j.",
  },
  internal: {
    id: "internal",
    symbol: "μ",
    short: "Internal μ",
    label: "Internal / Hidden States (μ)",
    color: "#38bdf8",
    tint: "rgba(56, 189, 248, 0.14)",
    border: "rgba(56, 189, 248, 0.48)",
    summary:
      "The agent's hidden generative model: private belief vector b_i ∈ ℝ² and posterior variance σ_i².",
  },
  precision: {
    id: "precision",
    symbol: "Π, W",
    short: "Precision / Gate",
    label: "Precision & Blanket Gate (Π, σ², W, g)",
    color: "#fbbf24",
    tint: "rgba(251, 191, 36, 0.14)",
    border: "rgba(251, 191, 36, 0.48)",
    summary:
      "Inverse variance weights, Bayesian trust gates W_ij, and active sensory gate g_i.",
  },
  active: {
    id: "active",
    symbol: "a",
    short: "Action a",
    label: "Active States (a)",
    color: "#c084fc",
    tint: "rgba(192, 132, 252, 0.15)",
    border: "rgba(192, 132, 252, 0.50)",
    summary:
      "Outgoing actions crossing back into the world: public speech/work s_i, openness g_i, and motion v_i.",
  },
  energy: {
    id: "energy",
    symbol: "F",
    short: "Free Energy",
    label: "Variational Free Energy (F)",
    color: "#f8fafc",
    tint: "rgba(248, 250, 252, 0.10)",
    border: "rgba(226, 232, 240, 0.40)",
    summary:
      "The single scalar objective unifying perception, gating, trust, speech, and physical action.",
  },
};

export interface MathSymbolInfo {
  id: string;
  role: AifRole;
  sym: string;
  name: string;
  val?: string;
  meaning: string;
}
