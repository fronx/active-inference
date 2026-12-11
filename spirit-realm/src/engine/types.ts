export type BeaconMode = "predator" | "reality";

export interface RealmParams {
  /** 0 = flat open murmuration; 1 = strong top-down / internalized morphogenetic tree */
  normativeSpirit: number;
  /** Local neighbor heading & social alignment precision (0..1) */
  socialAlignment: number;
  /** Active peer policing & bimodal excommunication strength (0..1) */
  policing: number;
  /** Boundary exclusivity & unit-level schism/pruning pressure (0..1) */
  exclusivity: number;
  /** Embodied individual self / personal life-plan autonomy (0..1; 0 = heart attenuated) */
  selfAutonomy: number;
  /** 0 = uniform units; 1 = specialized Millipus arms (Explore / Build / Consolidate) */
  unitSpecialization: number;
  /** Ambient external reality access for interior nodes (0 = insulated, 1 = open) */
  realityAccess: number;
  /** Interactive Reality / Predator Beacon on canvas */
  beaconActive: boolean;
  beaconMode: BeaconMode;
  beaconX: number;
  beaconY: number;
  beaconRadius: number;
  beaconStrength: number;
  /** Optional direct evidence pinned to a specific individual node (-1 = none) */
  focalNodeId: number;
  /** Strength of pinned evidence on focalNodeId (0..1) */
  focalEvidence: number;
  /** Optional whole-unit reality awakening for Branch Schism (-1 = none, else unitId 0..2) */
  awakenedUnitId: number;
  /** Initial membrane side for focalNodeId (1.0 = inside, 0.04 = outside) */
  focalStartStanding: number;
}

export interface TrailPoint {
  x: number;
  y: number;
}

export interface AgentState {
  id: number;
  unitId: number;
  label: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  trail: TrailPoint[];
  /** Private belief b_i in [-1, +1]: -1 = external reality (cyan), +1 = collective spirit (crimson) */
  belief: number;
  /** Public expression / mask s_i in [-1, +1] */
  expression: number;
  /** Individual-to-Unit Markov blanket coupling w_i in [0, 1] */
  standing: number;
  /** Active policing / vigilance action p_i >= 0 */
  policing: number;
  /** Visible alignment with The Whole in [0, 1] */
  alignWhole: number;
  /** Visible alignment with own Inner Unit in [0, 1] */
  alignUnit: number;
  /** PIMO mask gap |s_i - b_i| / 2 in [0, 1] */
  maskGap: number;
  /** Instantaneous variational free energy / internal strain F_i >= 0 */
  freeEnergy: number;
  /** Instantaneous agonist-antagonist tension / jitter in [0, 1] */
  strain: number;
  /** Direct external sensory precision currently hitting this agent */
  sensorySignal: number;
  /** Morphogenetic tree slot coordinates */
  treeSlotX: number;
  treeSlotY: number;
  /** Topological k-nearest neighbors (for pure-math flocking filaments) */
  neighbors: number[];
}

export interface UnitState {
  id: number;
  name: string;
  roleLabel: string;
  x: number;
  y: number;
  slotX: number;
  slotY: number;
  vx: number;
  vy: number;
  consensus: number;
  meanBelief: number;
  /** Unit-to-Whole Markov blanket coupling W_u in [0, 1] */
  standing: number;
  /** Unit's visible alignment with The Whole in [0, 1] */
  alignWhole: number;
  /** Internal coherence among this unit's included members in [0, 1] */
  cohesion: number;
  policing: number;
  accentColor: string;
  memberIds: number[];
}

export interface WholeState {
  x: number;
  y: number;
  consensus: number;
  meanBelief: number;
  /** Distributed coherence (high in both Millipus & Murmuration — does NOT require consensus!) */
  coherence: number;
  /** Uniform belief consensus across the entire population */
  consensusLevel: number;
  /** Emergent Hierarchy Index H in [0, 1] (0 = flat flock/web, 1 = rigid tree) */
  hierarchyIndex: number;
  /** Mean internal variational free energy / strain */
  meanFreeEnergy: number;
  meanMaskGap: number;
  meanPolicing: number;
  excommunicatedCount: number;
  schismUnitCount: number;
}

export interface RealmEvent {
  t: number;
  step: number;
  kind: "shock" | "policing" | "excommunication" | "schism" | "calm";
  label: string;
}

export interface RealmSnapshot {
  t: number;
  step: number;
  whole: WholeState;
  units: UnitState[];
  agents: AgentState[];
  beacon: {
    active: boolean;
    mode: BeaconMode;
    x: number;
    y: number;
    radius: number;
  };
}
