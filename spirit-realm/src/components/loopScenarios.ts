import type { FieldEventKind, FieldParams } from "../engine/fieldEngine";
import type { FieldTransitionRequest } from "./LearnPanel";
import type { ExplainKey } from "./SlotExplainer";

/**
 * "Try it" scenarios, one per explained control. These replace the old Toolkit Tour chapters 02–06:
 * each glides the simulation (no reset) into a setup where that control's effect is easy to see.
 */
export interface LoopScenario {
  /** Button text, e.g. "Try it: outside evidence hits an exposed group" */
  label: string;
  request: FieldTransitionRequest;
  /** Applied instantly before the glide (for discrete switches the glide can't animate) */
  patch?: Partial<FieldParams>;
  /** Fired once the glide has finished */
  afterEvent?: FieldEventKind;
  /** Clear the agent selection so the diagrams follow the group, not one agent */
  clearSelection?: boolean;
}

const QUIET = { predatorSusceptibility: 0, apostateDrive: 0 } as const;

export const LOOP_SCENARIOS: Record<ExplainKey, LoopScenario> = {
  exposure: {
    label: "Try it: outside evidence hits an exposed group",
    request: {
      id: "try-exposure",
      label: "Outside evidence vs. peers",
      target: {
        ...QUIET,
        certaintyFeedback: 0.84,
        bmsSelectivity: 0.32,
        binaryPrior: 0,
        conformityCost: 0.32,
        realityExposure: 0.66,
        beaconActive: true,
        beaconMode: "reality",
        beaconRadius: 0.145,
      },
      trackBeacon: "edgeLeaf",
      duration: 2.1,
    },
  },
  mask: {
    label: "Try it: heavy pressure to fit in",
    request: {
      id: "try-mask",
      label: "Masks under pressure",
      target: {
        ...QUIET,
        certaintyFeedback: 0.9,
        bmsSelectivity: 0.36,
        binaryPrior: 0,
        conformityCost: 0.94,
        realityExposure: 0.72,
        beaconActive: true,
        beaconMode: "reality",
        beaconRadius: 0.135,
      },
      trackBeacon: "edgeLeaf",
      duration: 2.1,
    },
  },
  intolerance: {
    label: "Try it: a very sensitive, sheltered group",
    request: {
      id: "try-intolerance",
      label: "Disagreement breaks trust",
      target: {
        ...QUIET,
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.86,
        binaryPrior: 0,
        conformityCost: 0.3,
        realityExposure: 0.08,
        beaconActive: false,
      },
      duration: 2.1,
    },
    afterEvent: "wedge",
    clearSelection: true,
  },
  binary: {
    label: "Try it: split the group into two camps",
    request: {
      id: "try-binary",
      label: "Black-and-white camps",
      target: {
        ...QUIET,
        certaintyFeedback: 0.02,
        bmsSelectivity: 0.86,
        binaryPrior: 1,
        conformityCost: 0.3,
        realityExposure: 0.08,
        beaconActive: false,
      },
      duration: 2.1,
    },
    afterEvent: "wedge",
    clearSelection: true,
  },
  certainty: {
    label: "Try it: a confident core forms a pyramid",
    request: {
      id: "try-certainty",
      label: "Pyramid of the confident",
      target: {
        ...QUIET,
        certaintyFeedback: 0.92,
        bmsSelectivity: 0.34,
        binaryPrior: 0,
        conformityCost: 0.82,
        realityExposure: 0.78,
        beaconActive: false,
      },
      duration: 2.3,
    },
    clearSelection: true,
  },
  planner: {
    label: "Try it: agents plan around a predator",
    request: {
      id: "try-planner",
      label: "Planning ahead",
      target: {
        ...QUIET,
        certaintyFeedback: 0,
        bmsSelectivity: 0.18,
        binaryPrior: 0,
        conformityCost: 0.22,
        realityExposure: 0.22,
        beaconActive: true,
        beaconMode: "predator",
        beaconX: 0.34,
        beaconY: 0.02,
        beaconRadius: 0.23,
      },
      duration: 2.0,
    },
    patch: { enablePlanning: true },
  },
};
