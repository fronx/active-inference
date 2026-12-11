/**
 * Canonical Active Inference / Markov Blanket roles.
 * One persistent 3Blue1Brown-style semantic palette shared across:
 *   1. The Action–Perception Loop diagram
 *   2. Every typeset equation term & underbrace
 *   3. The interactive Full Math Sheet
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
      "Everything outside the agent's blanket: empirical Reality, peers in the arena, Predator, and influences.",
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
      "Incoming signals crossing the blanket: empirical evidence yᵢ and local peers' public speech sⱼ.",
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
      "The agent's hidden generative model: private belief vector bᵢ ∈ ℝ² and posterior variance σᵢ².",
  },
  precision: {
    id: "precision",
    symbol: "Π, W",
    short: "Precision / Gate",
    label: "Precision & Blanket Gate (Π, σ², W)",
    color: "#fbbf24",
    tint: "rgba(251, 191, 36, 0.14)",
    border: "rgba(251, 191, 36, 0.48)",
    summary:
      "Inverse variance weights (Π = 1/σ²) and Bayesian trust gates Wᵢⱼ deciding how strongly each sensation pulls.",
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
      "Outgoing actions crossing back into the world: public speech/mask sᵢ, spatial motion vᵢ, and policy π.",
  },
  energy: {
    id: "energy",
    symbol: "F, G",
    short: "Free Energy",
    label: "Variational & Expected Free Energy (F, G)",
    color: "#f8fafc",
    tint: "rgba(248, 250, 252, 0.10)",
    border: "rgba(226, 232, 240, 0.40)",
    summary:
      "The single scalar objective unifying the entire loop: Perception & Action both descend F (or future G(π)).",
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
