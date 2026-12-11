import type { RealmParams } from "./engine/types";

export interface ChapterAction {
  label: string;
  patch: Partial<RealmParams>;
  reset?: boolean;
  /** Smoothly glide dials over ~3 seconds instead of jumping abruptly. */
  morph?: boolean;
  /** Stage normativeSpirit ahead of exclusivity/policing for ideological capture. */
  stagedCapture?: boolean;
  morphLabel?: string;
}

export interface TourChapter {
  id: string;
  number: number;
  title: string;
  subtitle: string;
  narrative: string;
  watchFor: string;
  params: RealmParams;
  focusNodeId?: number;
  tryActions: ChapterAction[];
}

const DEFAULT_BASE: RealmParams = {
  normativeSpirit: 0,
  socialAlignment: 0.88,
  policing: 0,
  exclusivity: 0,
  selfAutonomy: 0,
  unitSpecialization: 0,
  realityAccess: 0,
  outgroupRepulsion: 0,
  selectiveAttention: 0,
  beaconActive: false,
  beaconMode: "predator",
  beaconX: 0.22,
  beaconY: 0.0,
  beaconRadius: 0.24,
  beaconStrength: 1.0,
  focalNodeId: -1,
  focalEvidence: 0,
  awakenedUnitId: -1,
  focalStartStanding: 1.0,
};

export const TOUR_CHAPTERS: TourChapter[] = [
  {
    id: "murmuration",
    number: 1,
    title: "The Living Flock",
    subtitle: "Murmuration · Surprise Minimization in Flight",
    narrative:
      "Every bird senses only its six nearest neighbors and minimizes prediction error on heading and spacing. When a threat enters the edge of the flock, just two boundary birds sense it—yet high social alignment ripples that turn across the entire body in fractions of a second.",
    watchFor:
      "Drag the pulsing cyan Predator Beacon through the flock. High alignment without dogma turns a flat crowd into a collective super-sensor.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0,
      socialAlignment: 0.92,
      beaconActive: true,
      beaconMode: "predator",
      beaconX: 0.24,
      beaconY: 0.02,
      beaconRadius: 0.23,
      beaconStrength: 1.0,
    },
    tryActions: [
      {
        label: "Crystallize into a Tree →",
        patch: { normativeSpirit: 0.92, policing: 0.7, exclusivity: 0.7, beaconActive: false },
      },
      {
        label: "Scatter Alignment",
        patch: { socialAlignment: 0.12 },
      },
    ],
  },
  {
    id: "millipus",
    number: 2,
    title: "Coherence Without Consensus",
    subtitle: "The Millipus · Specialized Arms, One Body",
    narrative:
      "One person can only move in one direction at a time, but a collective is a thousand-armed beast. Here three inner units—Consolidators, Builders, and Explorers—pull in complementary directions. Each arm stays tightly coherent within itself without forcing global uniformity.",
    watchFor:
      "Compare the top gauges: Distributed Coherence stays above 85% even while Global Consensus stays low, and every node's right-hand Unit Alignment arc glows bright.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.14,
      unitSpecialization: 0.96,
      socialAlignment: 0.85,
      policing: 0,
      exclusivity: 0,
      beaconActive: false,
    },
    tryActions: [
      {
        label: "Polarize into Political Tribes →",
        morph: true,
        morphLabel: "Political Tribes",
        patch: {
          unitSpecialization: 0.18,
          normativeSpirit: 0.06,
          outgroupRepulsion: 0.92,
          selectiveAttention: 0.86,
          policing: 0.36,
          exclusivity: 0.18,
        },
      },
      {
        label: "Force Uniform Consensus (Cult) →",
        morph: true,
        stagedCapture: true,
        morphLabel: "Totalizing Cult",
        patch: {
          unitSpecialization: 0,
          normativeSpirit: 0.94,
          policing: 0.86,
          exclusivity: 0.85,
          outgroupRepulsion: 0,
          selectiveAttention: 0.1,
        },
      },
    ],
  },
  {
    id: "shared-spirit",
    number: 3,
    title: "The Shared Spirit",
    subtitle: "Social Morphogenesis · How Hierarchy Crystallizes",
    narrative:
      "Raise a single shared normative ideal inside every mind and watch the flock self-assemble into a hierarchical tree—not because a dictator physically drags each node into place, but because every individual carries the same internalized blueprint and acts locally to eliminate deviation.",
    watchFor:
      "Watch the flying nodes settle into The Whole → 3 Inner Units → 24 Individuals as the Hierarchy Index climbs past 85%. Lower Normative Spirit in Sandbox to watch the tree take flight again.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.94,
      socialAlignment: 0.86,
      policing: 0.82,
      exclusivity: 0.85,
      selfAutonomy: 0.04,
      beaconActive: false,
    },
    tryActions: [
      {
        label: "Dissolve Spirit (Take Flight)",
        patch: { normativeSpirit: 0, policing: 0, exclusivity: 0, beaconActive: true, beaconMode: "predator" },
      },
      {
        label: "Wake Embodied Self",
        patch: { selfAutonomy: 0.82 },
      },
    ],
  },
  {
    id: "split-self",
    number: 4,
    title: "Agonist & Antagonist",
    subtitle: "The Split Self · Life Plans in the “Last Days”",
    narrative:
      "Alignment is never 100%. Every person carries an embodied self—survival, curiosity, long-term life plans—pulling obliquely against the collective spirit. Like trying to sing freely while constraining volume, competing inner forces create chronic residual strain across the whole tree.",
    watchFor:
      "Notice the warm tension aura and why every node's Whole Alignment plateaus around 60–75% instead of 100%—until doctrinal “heart attenuation” turns Self Autonomy down toward zero.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.88,
      socialAlignment: 0.80,
      policing: 0.55,
      exclusivity: 0.45,
      selfAutonomy: 0.85,
      beaconActive: false,
    },
    tryActions: [
      {
        label: "Attenuate Self (“Die to Self”)",
        patch: { selfAutonomy: 0.02, exclusivity: 0.92, policing: 0.88 },
      },
      {
        label: "Restore Grounded Self",
        patch: { selfAutonomy: 0.85 },
      },
    ],
  },
  {
    id: "pimo-membrane",
    number: 5,
    title: "Inside the Membrane",
    subtitle: "PIMO · Private Doubt Behind a Public Mask",
    narrative:
      "Give one member (Outer 8) moderate direct evidence of external reality. Their private belief turns cool cyan—yet because their standing w ≈ 1 is still high, the threat of losing belonging pulls their public expression back into crimson orthodoxy.",
    watchFor:
      "Inspect the highlighted bottom-right node: a luminous cyan inner core wrapped inside a crimson public shell, with its Whole-alignment arc dropping while its membrane tether holds firm.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 0.66,
      focalStartStanding: 1.0,
      beaconActive: true,
      beaconMode: "reality",
      beaconX: 0.84,
      beaconY: 0.36,
      beaconRadius: 0.14,
      beaconStrength: 0.15,
    },
    focusNodeId: 23,
    tryActions: [
      {
        label: "Flip Starting Side → Start Outside",
        patch: { focalStartStanding: 0.04 },
      },
      {
        label: "Push Past the Membrane Wall →",
        patch: { focalEvidence: 1.0, focalStartStanding: 1.0 },
      },
    ],
  },
  {
    id: "excommunication",
    number: 6,
    title: "Crossing the Wall",
    subtitle: "Excommunication · A Bimodal Collective Membrane",
    narrative:
      "When evidence crosses the critical threshold, dissent leaks through the mask. Neighboring peers surge amber policing and sever the branch (w → 0). The instant standing collapses, the group loses all leverage—the mask dissolves, the person flies free, and the remaining tree heals right back to blind orthodoxy.",
    watchFor:
      "Watch the sequence unfold in real time: amber policing wave → branch snaps → Outer 8 physically breaks off the tree and turns pure cyan → policing calms back down.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.92,
      socialAlignment: 0.85,
      policing: 0.92,
      exclusivity: 0.80,
      focalNodeId: 23,
      focalEvidence: 1.0,
      focalStartStanding: 1.0,
      beaconActive: false,
    },
    focusNodeId: 23,
    tryActions: [
      {
        label: "Turn Off Policing (Echo Chamber)",
        patch: { policing: 0, exclusivity: 0 },
        reset: true,
      },
      {
        label: "Replay Rupture",
        patch: { focalEvidence: 1.0, focalStartStanding: 1.0 },
        reset: true,
      },
    ],
  },
  {
    id: "branch-schism",
    number: 7,
    title: "Branch Schism",
    subtitle: "Unit vs. Whole · When an Inner Unit Breaks Away Together",
    narrative:
      "What happens when an entire inner unit—a family or local cell—encounters reality together? Because all 8 members stay aligned with one another, their local Unit Alignment stays near 95% even as their Whole Alignment collapses. The Whole prunes the entire branch, and the unit flies away as its own coherent flock.",
    watchFor:
      "Look at each Outer Family node's two arcs: the right arc (Unit) stays glowing cyan-green while the left arc (Whole) drops dark, and the entire right branch detaches together.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.90,
      socialAlignment: 0.88,
      policing: 0.92,
      exclusivity: 0.95,
      awakenedUnitId: 2,
      beaconActive: false,
    },
    tryActions: [
      {
        label: "Drag a Live Reality Beacon",
        patch: {
          awakenedUnitId: -1,
          beaconActive: true,
          beaconMode: "reality",
          beaconX: 0.56,
          beaconY: 0.25,
          beaconRadius: 0.22,
          beaconStrength: 1.0,
        },
        reset: true,
      },
      {
        label: "Dissolve Back to Open Flock →",
        morph: true,
        morphLabel: "Murmuration",
        patch: {
          normativeSpirit: 0,
          policing: 0,
          exclusivity: 0,
          outgroupRepulsion: 0,
          selectiveAttention: 0,
          awakenedUnitId: -1,
          beaconActive: true,
          beaconMode: "predator",
          beaconX: 0.2,
          beaconY: 0,
        },
      },
    ],
  },
  {
    id: "political-tribes",
    number: 8,
    title: "Political Tribes",
    subtitle: "Bipolar Echo Chambers · Between Millipus and Cult",
    narrative:
      "Tribal politics is a softer, two-pole cousin of a cult. Instead of one Spirit behind an excommunication cliff, two rival camps repel each other while bottom-up selective attention filters out the other side. Moderates sit on a precarious double-well ridge—and turning just a few dials morphs this smoothly into a Millipus, a Cult, or a Schism.",
    watchFor:
      "Open Layer 3 (Landscape) on the highlighted Bridge moderate to see the live double-well bowl between Red and Blue valleys. Then trigger a smooth morph below—or open Free Sandbox to steer the Phase Compass yourself.",
    params: {
      ...DEFAULT_BASE,
      normativeSpirit: 0.06,
      socialAlignment: 0.86,
      policing: 0.36,
      exclusivity: 0.18,
      selfAutonomy: 0.12,
      unitSpecialization: 0.18,
      outgroupRepulsion: 0.92,
      selectiveAttention: 0.86,
      beaconActive: false,
    },
    focusNodeId: 11,
    tryActions: [
      {
        label: "Bridge Back into Millipus →",
        morph: true,
        morphLabel: "Millipus",
        patch: {
          outgroupRepulsion: 0,
          selectiveAttention: 0,
          policing: 0,
          exclusivity: 0,
          unitSpecialization: 0.96,
          normativeSpirit: 0.12,
        },
      },
      {
        label: "Capture Both Tribes into a Cult →",
        morph: true,
        stagedCapture: true,
        morphLabel: "Totalizing Cult",
        patch: {
          normativeSpirit: 0.94,
          outgroupRepulsion: 0,
          selectiveAttention: 0.10,
          policing: 0.86,
          exclusivity: 0.85,
          unitSpecialization: 0,
          selfAutonomy: 0.04,
        },
      },
    ],
  },
];
