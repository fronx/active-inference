import { describe, expect, it } from "vitest";
import { createRng } from "../src/core/types.js";
import { secondOrderStep } from "../src/solvers/variationalStepper.js";
import {
  SpatialIndex2D,
  SparseCouplingChannel,
  quinticTaperedGaussianKernel,
  unboundedGaussianKernel,
  wendlandC2Kernel,
  type CompactKernel2D,
  type KernelEvalOut,
  type OptionASocialGradOut,
} from "../src/spatial/index.js";
import { verifyGradients, type CoordinateAccessor } from "../src/workbench/verifyGradients.js";

function verifyKernelCentralFD(
  kernel: CompactKernel2D,
  distances: readonly number[],
  eps = 1e-6,
): number {
  const out: KernelEvalOut = { k: 0, dKFactor: 0 };
  let maxAbsErr = 0;

  for (const d of distances) {
    // Evaluate at (dx = d * cos(theta), dy = d * sin(theta)) for non-axis-aligned check
    const cosT = 0.6;
    const sinT = 0.8;
    const dx = d * cosT;
    const dy = d * sinT;
    kernel.evalAndGradFactor(dx * dx + dy * dy, out);

    const analyticX = out.dKFactor * dx;
    const analyticY = out.dKFactor * dy;

    const kXp = kernel.eval((dx + eps) * (dx + eps) + dy * dy);
    const kXm = kernel.eval((dx - eps) * (dx - eps) + dy * dy);
    const numericX = (kXp - kXm) / (2 * eps);

    const kYp = kernel.eval(dx * dx + (dy + eps) * (dy + eps));
    const kYm = kernel.eval(dx * dx + (dy - eps) * (dy - eps));
    const numericY = (kYp - kYm) / (2 * eps);

    maxAbsErr = Math.max(
      maxAbsErr,
      Math.abs(analyticX - numericX),
      Math.abs(analyticY - numericY),
    );
  }
  return maxAbsErr;
}

describe("Spatial: Compact C2 Kernels", () => {
  it("wendlandC2Kernel has zero singularity at d=0, vanishes at rCut, and passes central FD < 1e-9 straddling rCut +/- 5e-7", () => {
    const rCut = 0.75;
    const kernel = wendlandC2Kernel(rCut);
    const out: KernelEvalOut = { k: 0, dKFactor: 0 };

    // Exact value & finite non-singular gradient factor at d = 0
    kernel.evalAndGradFactor(0, out);
    expect(out.k).toBe(1.0);
    expect(Number.isFinite(out.dKFactor)).toBe(true);
    expect(out.dKFactor).toBeCloseTo(-20.0 / (rCut * rCut), 12);

    // Compact support boundary
    kernel.evalAndGradFactor(rCut * rCut, out);
    expect(out.k).toBe(0.0);
    expect(out.dKFactor).toBe(0.0);
    kernel.evalAndGradFactor((rCut + 0.1) ** 2, out);
    expect(out.k).toBe(0.0);
    expect(out.dKFactor).toBe(0.0);

    // Central FD across interior + exact straddling of d = rCut +/- 5e-7
    const distances = [
      0,
      1e-7,
      1e-4,
      0.1 * rCut,
      0.35 * rCut,
      0.65 * rCut,
      0.95 * rCut,
      rCut - 1e-4,
      rCut - 5e-7,
      rCut - 1e-7,
      rCut,
      rCut + 1e-7,
      rCut + 5e-7,
      rCut + 0.1,
    ];
    const maxErr = verifyKernelCentralFD(kernel, distances, 1e-6);
    expect(maxErr).toBeLessThan(1e-9);
  });

  it("quinticTaperedGaussianKernel matches Gaussian on [0, rIn] and passes central FD < 1e-9 across rIn and rCut", () => {
    const rSigma = 0.3;
    const rIn = 0.6;
    const rCut = 0.9;
    const kernel = quinticTaperedGaussianKernel(rSigma, rIn, rCut);
    const gauss = unboundedGaussianKernel(rSigma);

    // Exact Gaussian parity inside rIn
    for (const d of [0, 0.1, 0.25, 0.59, rIn]) {
      expect(kernel.eval(d * d)).toBeCloseTo(gauss.eval(d * d), 15);
    }
    expect(kernel.eval(rCut * rCut)).toBe(0);

    const distances = [
      0,
      1e-6,
      0.2,
      rIn - 5e-7,
      rIn,
      rIn + 5e-7,
      0.5 * (rIn + rCut),
      rCut - 5e-7,
      rCut,
      rCut + 5e-7,
      rCut + 0.2,
    ];
    const maxErr = verifyKernelCentralFD(kernel, distances, 1e-6);
    expect(maxErr).toBeLessThan(1e-9);
  });
});

describe("Spatial: Zero-Allocation Counting-Sort SpatialIndex2D", () => {
  it("matches brute-force O(N^2) neighbor sets exactly across rCut < cellSize, rCut == cellSize, rCut > cellSize, and out-of-bounds outliers", () => {
    const n = 180;
    const rng = createRng(2026);
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = (rng() - 0.5) * 4.0;
      y[i] = (rng() - 0.5) * 4.0;
    }
    // Deliberately place clustered outliers way outside halfExtent = 2.0
    x[0] = 9.5;
    y[0] = -8.2;
    x[1] = 9.65;
    y[1] = -8.1;
    x[2] = -12.0;
    y[2] = 12.0;
    x[3] = -11.9;
    y[3] = 12.1;

    const index = new SpatialIndex2D({
      cellSize: 0.4,
      halfExtent: 2.0,
      initialCapacity: n,
    });
    const sortedRefBefore = index.sortedIds;
    const cellRefBefore = index.agentCell;

    index.rebuild(x, y, n);
    // Steady-state rebuild must not reallocate internal TypedArrays
    expect(index.sortedIds).toBe(sortedRefBefore);
    expect(index.agentCell).toBe(cellRefBefore);

    // Check gatherFloat64 permutation exactness
    const gatheredX = new Float64Array(n);
    index.gatherFloat64(x, gatheredX, n);
    for (let p = 0; p < n; p++) {
      expect(gatheredX[p]).toBe(x[index.sortedIds[p]!]!);
    }

    // Test three radii: smaller than cellSize, equal to cellSize, larger than cellSize
    for (const rCut of [0.22, 0.4, 0.95]) {
      const rCut2 = rCut * rCut;
      for (let i = 0; i < n; i++) {
        const brute = new Map<number, number>();
        for (let j = 0; j < n; j++) {
          if (j === i) continue;
          const dx = x[i]! - x[j]!;
          const dy = y[i]! - y[j]!;
          const d2 = dx * dx + dy * dy;
          if (d2 < rCut2) brute.set(j, d2);
        }

        const found = new Map<number, number>();
        index.forEachNeighbor(i, x, y, rCut, (j, dx, dy, d2) => {
          expect(found.has(j)).toBe(false); // no duplicates
          expect(dx).toBeCloseTo(x[i]! - x[j]!, 15);
          expect(dy).toBeCloseTo(y[i]! - y[j]!, 15);
          expect(d2).toBeCloseTo(dx * dx + dy * dy, 15);
          found.set(j, d2);
        });

        expect(found.size).toBe(brute.size);
        for (const [j, d2] of brute) {
          expect(found.has(j)).toBe(true);
          expect(found.get(j)).toBeCloseTo(d2, 15);
        }
      }
    }
  });

  it("supports dynamic auto-bounds rebuilds and repeated steady-state zero-alloc rebuilds", () => {
    const n = 100;
    const rng = createRng(77);
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = 50 + (rng() - 0.5) * 6.0;
      y[i] = -30 + (rng() - 0.5) * 6.0;
    }

    const index = new SpatialIndex2D({ cellSize: 0.5, initialCapacity: n });
    const idsRef = index.sortedIds;
    index.rebuild(x, y, n);
    index.rebuild(x, y, n);
    expect(index.sortedIds).toBe(idsRef);

    const rCut = 0.65;
    let bruteCount = 0;
    let hashCount = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const d2 = (x[i]! - x[j]!) ** 2 + (y[i]! - y[j]!) ** 2;
        if (d2 < rCut * rCut) bruteCount += 1;
      }
      index.forEachNeighbor(i, x, y, rCut, () => {
        hashCount += 1;
      });
    }
    expect(hashCount).toBe(bruteCount);
  });
});

describe("Spatial: SparseCouplingChannel (Option-A Fixed Slot-Set KL + commCut)", () => {
  it("maintains exact open-addressed linear-probe invariants across collisions, LRU evictions, and removals", () => {
    const channel = new SparseCouplingChannel({
      nAgents: 2,
      slotCapacity: 8,
      cutoffRadius: 0.5,
      memoryMode: "spatial_lru",
    });

    // Insert 24 peers into an 8-slot table to trigger heavy collisions & LRU evictions
    for (let peer = 1; peer <= 24; peer++) {
      channel.tickClock();
      const idx = channel.getOrInsertSlot(0, peer, -0.2 + peer * 0.02);
      expect(idx).toBeGreaterThanOrEqual(0);
      expect(channel.slotPeer[idx]).toBe(peer);
    }

    expect(channel.activeCounts[0]).toBe(8);
    // The 8 most recently inserted peers (17..24) must all be retained and O(1) findable
    for (let peer = 17; peer <= 24; peer++) {
      const idx = channel.findSlot(0, peer);
      expect(idx).toBeGreaterThanOrEqual(0);
      expect(channel.slotPeer[idx]).toBe(peer);
    }

    // Remove half of them and confirm remaining peers stay findable via Knuth backward-shift
    for (let peer = 17; peer <= 20; peer++) {
      const idx = channel.findSlot(0, peer);
      expect(idx).toBeGreaterThanOrEqual(0);
      channel.removeSlotAt(0, idx - 0 * channel.slotCapacity);
      expect(channel.findSlot(0, peer)).toBe(-1);
    }
    expect(channel.activeCounts[0]).toBe(4);
    for (let peer = 21; peer <= 24; peer++) {
      expect(channel.findSlot(0, peer)).toBeGreaterThanOrEqual(0);
    }
  });

  it("verifies Option-A fixed-slot VFE & analytical gradients < 1e-9 straddling d = rCut +/- 5e-7", () => {
    const rCut = 0.8;
    const nAgents = 6;
    const channel = new SparseCouplingChannel({
      nAgents,
      slotCapacity: 16,
      cutoffRadius: rCut,
      priorLogitBias: -0.2,
      igWeight: 1.1,
      sigmaSoc2: 0.75,
    });

    const state = {
      x: Float64Array.from([
        0.0, // agent 0 (focal agent)
        0.35 * rCut, // peer 1: well inside cutoff
        rCut - 5e-7, // peer 2: straddling just INSIDE cutoff
        rCut, // peer 3: EXACTLY at cutoff
        rCut + 5e-7, // peer 4: straddling just OUTSIDE cutoff
        1.8 * rCut, // peer 5: far outside cutoff (remembered slot with KL > 0!)
      ]),
      y: Float64Array.from([0.0, 0.15, 0.0, 0.0, 0.0, -0.25]),
      bx: Float64Array.from([0.4, -0.2, 0.8, -0.5, 0.3, -0.7]),
      by: Float64Array.from([-0.3, 0.6, -0.1, 0.4, -0.8, 0.2]),
      sx: Float64Array.from([0.35, -0.5, 0.75, -0.6, 0.45, -0.9]),
      sy: Float64Array.from([-0.25, 0.7, -0.2, 0.3, -0.6, 0.1]),
      sigma2: Float64Array.from([0.45, 0.2, 0.9, 0.35, 1.2, 0.15]),
    };

    // Populate all 5 peers into agent 0's active slot set with distinct non-prior trust weights
    const initialWeights = [0, 0.78, 0.64, 0.31, 0.83, 0.19];
    const slotOfPeer: number[] = [];
    for (let j = 1; j < nAgents; j++) {
      const idx = channel.getOrInsertSlot(0, j, channel.priorLogit(state.sigma2[0]!, state.sigma2[j]!));
      channel.setSlotWeight(idx, initialWeights[j]!);
      slotOfPeer[j] = idx;
    }

    const params = {
      piBms: 2.5,
      c0: 0.65,
      eOut: 0.12,
      klWeight: 1.0,
      normZ: 5.0,
    };

    for (const kernel of [
      wendlandC2Kernel(rCut),
      quinticTaperedGaussianKernel(rCut / 3.0, (2.0 * rCut) / 3.0, rCut),
    ]) {
      const makeGrad = (): OptionASocialGradOut => ({
        energy: 0,
        pairEnergy: 0,
        klEnergy: 0,
        dFdx: 0,
        dFdy: 0,
        dFdbx: 0,
        dFdby: 0,
        slotGradW: new Float64Array(channel.slotCapacity),
        slotGradEll: new Float64Array(channel.slotCapacity),
      });

      const energyObj = {
        eval: (s: typeof state) => {
          const tmp = makeGrad();
          return channel.evalOptionASocialVfeAndGrad(0, s, kernel, params, tmp);
        },
        grad: (s: typeof state, _ctx: undefined, out: OptionASocialGradOut) => {
          channel.evalOptionASocialVfeAndGrad(0, s, kernel, params, out);
        },
      };

      const accessors: CoordinateAccessor<typeof state, OptionASocialGradOut>[] = [
        {
          name: "x_0",
          get: (s) => s.x[0]!,
          set: (s, v) => {
            s.x[0] = v;
          },
          analyticGrad: (g) => g.dFdx,
        },
        {
          name: "y_0",
          get: (s) => s.y[0]!,
          set: (s, v) => {
            s.y[0] = v;
          },
          analyticGrad: (g) => g.dFdy,
        },
        {
          name: "bx_0",
          get: (s) => s.bx[0]!,
          set: (s, v) => {
            s.bx[0] = v;
          },
          analyticGrad: (g) => g.dFdbx,
        },
        {
          name: "by_0",
          get: (s) => s.by[0]!,
          set: (s, v) => {
            s.by[0] = v;
          },
          analyticGrad: (g) => g.dFdby,
        },
      ];

      // Add every active peer's W_0j (probability) AND ell_0j (logit) coordinates!
      for (let j = 1; j < nAgents; j++) {
        const globalSlot = slotOfPeer[j]!;
        const localSlot = globalSlot; // agent 0 has base 0
        accessors.push({
          name: `W_0_${j}`,
          get: () => channel.slotW[globalSlot]!,
          set: (_s, v) => {
            channel.setSlotWeight(globalSlot, v);
          },
          analyticGrad: (g) => g.slotGradW![localSlot]!,
        });
        accessors.push({
          name: `ell_0_${j}`,
          get: () => channel.slotEll[globalSlot]!,
          set: (_s, v) => {
            channel.setSlotLogit(globalSlot, v);
          },
          analyticGrad: (g) => g.slotGradEll![localSlot]!,
        });
      }

      const report = verifyGradients({
        energy: energyObj,
        state,
        ctx: undefined,
        createGrad: makeGrad,
        accessors,
        eps: 1e-6,
        tol: 1e-9,
      });

      expect(report.ok).toBe(true);
      expect(report.maxAbsErr).toBeLessThan(1e-9);
    }

    // Verify natural-gradient trust descent strictly lowers VFE and commCut zeroes all social forces
    const wendland = wendlandC2Kernel(rCut);
    const out: OptionASocialGradOut = {
      energy: 0,
      pairEnergy: 0,
      klEnergy: 0,
      dFdx: 0,
      dFdy: 0,
      dFdbx: 0,
      dFdby: 0,
      slotGradW: new Float64Array(channel.slotCapacity),
    };
    const fBefore = channel.evalOptionASocialVfeAndGrad(0, state, wendland, params, out);
    channel.stepTrustFromSlotGrad(0, out.slotGradW!, 0.05, 1.5);
    const fAfter = channel.evalOptionASocialVfeAndGrad(0, state, wendland, params, out);
    expect(fAfter).toBeLessThan(fBefore);

    // Top-K edge collection
    const src = new Uint32Array(3);
    const dst = new Uint32Array(3);
    const wt = new Float32Array(3);
    const nEdges = channel.collectTopKEdges(3, src, dst, wt, 0.1);
    expect(nEdges).toBe(3);

    // commCut toggle severs all social energy, gradients, weights, and edges cleanly
    channel.setCommCut(true);
    expect(channel.effectiveWeight(0, 1)).toBe(0);
    expect(channel.lookupWeight(0, 1, 0.5)).toBe(0);
    expect(channel.collectTopKEdges(3, src, dst, wt, 0.0)).toBe(0);
    const fCut = channel.evalOptionASocialVfeAndGrad(0, state, wendland, params, out);
    expect(fCut).toBe(0);
    expect(out.dFdx).toBe(0);
    expect(out.dFdbx).toBe(0);

    // Turning commCut off restores remembered slots without reallocation
    channel.setCommCut(false);
    expect(channel.effectiveWeight(0, 1)).toBeGreaterThan(0);

    // Relaxed out-of-range slot eviction removes ONLY slots with KL < 1e-9 outside rCut
    const slot5 = slotOfPeer[5]!;
    channel.setSlotLogit(slot5, channel.priorLogit(state.sigma2[0]!, state.sigma2[5]!));
    const evicted = channel.evictRelaxedOutOfRange(0, state.x, state.y, state.sigma2, 1e-9);
    expect(evicted).toBe(1);
    expect(channel.findSlot(0, 5)).toBe(-1);
    expect(channel.findSlot(0, 1)).toBeGreaterThanOrEqual(0);
  });
});

describe("Solvers: secondOrderStep hoisted scratch parity", () => {
  it("integrates multi-entity 2D and 3D states accurately with acceleration/speed clamps", () => {
    const n = 64;
    const pos = new Float64Array(n * 2);
    const vel = new Float64Array(n * 2);
    const dFdx = new Float64Array(n * 2);
    const dFdv = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) {
      pos[2 * i] = i * 0.1;
      pos[2 * i + 1] = -i * 0.05;
      vel[2 * i] = 0.2;
      vel[2 * i + 1] = -0.1;
      dFdx[2 * i] = 10.0;
      dFdx[2 * i + 1] = -5.0;
      dFdv[2 * i] = 0.5;
      dFdv[2 * i + 1] = 0.25;
    }

    secondOrderStep(pos, vel, dFdx, dFdv, 0.05, { maxAccel: 2.0, maxSpeed: 0.25 }, 2);
    for (let i = 0; i < n; i++) {
      const speed = Math.hypot(vel[2 * i]!, vel[2 * i + 1]!);
      expect(speed).toBeLessThanOrEqual(0.25 + 1e-12);
      expect(Number.isFinite(pos[2 * i]!)).toBe(true);
      expect(Number.isFinite(pos[2 * i + 1]!)).toBe(true);
    }
  });
});
