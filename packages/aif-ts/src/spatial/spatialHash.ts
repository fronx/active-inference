/**
 * Zero-allocation counting-sort uniform 2D spatial hash (`SpatialIndex2D`).
 *
 * Uses a flat uniform grid with clamped boundary cells: because clamping is 1-Lipschitz,
 * `forEachNeighbor(i, x, y, rCut, cb)` is mathematically guaranteed to visit EVERY peer `j !== i`
 * satisfying `(x[i] - x[j])^2 + (y[i] - y[j])^2 < rCut^2` with zero missed neighbors — even
 * if agents wander beyond `halfExtent` — while executing steady-state `rebuild()` in O(N)
 * with zero heap allocations.
 */

export interface SpatialIndex2DConfig {
  /** Uniform cell side length (typically `rCut`, or `rCut / 2`). */
  readonly cellSize: number;
  /** Optional initial agent capacity to pre-allocate typed arrays (default: `256`). */
  readonly initialCapacity?: number;
  /**
   * Optional fixed arena half-extent `[-halfExtent, +halfExtent]^2`.
   * When omitted, `rebuild()` centers the grid around the population bounding box automatically.
   */
  readonly halfExtent?: number;
  /** Optional explicit grid dimension per axis (overrides derived dimension when set). */
  readonly gridDim?: number;
  /** Maximum grid dimension per axis when auto-sizing (default: `128`). */
  readonly maxGridDim?: number;
}

export type NeighborVisitor = (j: number, dx: number, dy: number, d2: number) => void;

/**
 * Zero-allocation counting-sort uniform 2D spatial index with sorted-SoA gather helpers.
 */
export class SpatialIndex2D {
  public readonly cellSize: number;
  public readonly invCellSize: number;
  public readonly gridDim: number;
  public readonly numCells: number;

  /** Agent indices grouped contiguously by cell (`cellStart[c] .. cellStart[c + 1]`). */
  public sortedIds: Int32Array;
  /** Prefix-sum cell offsets of length `numCells + 1`. */
  public readonly cellStart: Int32Array;
  /** Per-agent cell index assigned during the most recent `rebuild()`. */
  public agentCell: Int32Array;

  private readonly cellCounts: Int32Array;
  private readonly cellWrite: Int32Array;
  private readonly fixedBounds: boolean;
  private originX: number;
  private originY: number;
  private count = 0;

  constructor(config: SpatialIndex2DConfig) {
    if (!Number.isFinite(config.cellSize) || config.cellSize <= 0) {
      throw new Error(`SpatialIndex2D requires finite cellSize > 0, got ${config.cellSize}.`);
    }
    this.cellSize = config.cellSize;
    this.invCellSize = 1.0 / config.cellSize;

    const maxDim = Math.max(1, Math.floor(config.maxGridDim ?? 128));
    let dim: number;
    if (config.gridDim !== undefined) {
      if (!Number.isInteger(config.gridDim) || config.gridDim < 1) {
        throw new Error(`SpatialIndex2D requires integer gridDim >= 1, got ${config.gridDim}.`);
      }
      dim = config.gridDim;
    } else if (config.halfExtent !== undefined && config.halfExtent > 0) {
      dim = Math.min(maxDim, Math.max(1, Math.ceil((2.0 * config.halfExtent) / this.cellSize)));
    } else {
      dim = Math.min(maxDim, 64);
    }

    this.gridDim = dim;
    this.numCells = dim * dim;
    this.fixedBounds = config.halfExtent !== undefined && config.halfExtent > 0;
    this.originX = -0.5 * dim * this.cellSize;
    this.originY = -0.5 * dim * this.cellSize;

    const cap = Math.max(1, Math.floor(config.initialCapacity ?? 256));
    this.sortedIds = new Int32Array(cap);
    this.agentCell = new Int32Array(cap);
    this.cellStart = new Int32Array(this.numCells + 1);
    this.cellCounts = new Int32Array(this.numCells);
    this.cellWrite = new Int32Array(this.numCells);
  }

  public get agentCount(): number {
    return this.count;
  }

  private ensureCapacity(n: number): void {
    if (n <= this.sortedIds.length) return;
    let nextCap = this.sortedIds.length;
    while (nextCap < n) nextCap *= 2;
    this.sortedIds = new Int32Array(nextCap);
    this.agentCell = new Int32Array(nextCap);
  }

  private cellCoord(v: number, origin: number): number {
    const raw = Math.floor((v - origin) * this.invCellSize);
    if (raw <= 0) return 0;
    const last = this.gridDim - 1;
    return raw >= last ? last : raw;
  }

  /**
   * Rebuild the counting-sort spatial index for `n` agents in O(N + G) with zero steady-state allocations.
   */
  public rebuild(x: ArrayLike<number>, y: ArrayLike<number>, n: number): void {
    if (!Number.isInteger(n) || n < 0) {
      throw new Error(`SpatialIndex2D.rebuild requires integer n >= 0, got ${n}.`);
    }
    this.count = n;
    this.ensureCapacity(n);

    const numCells = this.numCells;
    const cellCounts = this.cellCounts;
    const cellStart = this.cellStart;
    const cellWrite = this.cellWrite;
    const agentCell = this.agentCell;
    const sortedIds = this.sortedIds;
    const dim = this.gridDim;
    const last = dim - 1;
    const invCellSize = this.invCellSize;

    if (n === 0) {
      cellStart.fill(0);
      return;
    }

    if (!this.fixedBounds) {
      let minX = x[0]!;
      let maxX = minX;
      let minY = y[0]!;
      let maxY = minY;
      for (let i = 1; i < n; i++) {
        const xi = x[i]!;
        const yi = y[i]!;
        if (xi < minX) minX = xi;
        else if (xi > maxX) maxX = xi;
        if (yi < minY) minY = yi;
        else if (yi > maxY) maxY = yi;
      }
      const halfSpan = 0.5 * dim * this.cellSize;
      this.originX = 0.5 * (minX + maxX) - halfSpan;
      this.originY = 0.5 * (minY + maxY) - halfSpan;
    }

    const originX = this.originX;
    const originY = this.originY;

    // Pass 1: count agents per cell
    cellCounts.fill(0);
    for (let i = 0; i < n; i++) {
      let cx = Math.floor((x[i]! - originX) * invCellSize);
      if (cx < 0) cx = 0;
      else if (cx > last) cx = last;

      let cy = Math.floor((y[i]! - originY) * invCellSize);
      if (cy < 0) cy = 0;
      else if (cy > last) cy = last;

      const c = cy * dim + cx;
      agentCell[i] = c;
      cellCounts[c] = cellCounts[c]! + 1;
    }

    // Pass 2: exclusive prefix sum
    let acc = 0;
    for (let c = 0; c < numCells; c++) {
      cellStart[c] = acc;
      cellWrite[c] = acc;
      acc += cellCounts[c]!;
    }
    cellStart[numCells] = acc;

    // Pass 3: scatter agent IDs into cell-contiguous sortedIds
    for (let i = 0; i < n; i++) {
      const c = agentCell[i]!;
      const pos = cellWrite[c]!;
      sortedIds[pos] = i;
      cellWrite[c] = pos + 1;
    }
  }

  /**
   * Gather any per-agent `Float64Array` into spatially contiguous cell order
   * (`dst[p] = src[sortedIds[p]]`) to eliminate random L2 cache misses.
   */
  public gatherFloat64(src: Float64Array, dst: Float64Array, count = this.count): void {
    const sortedIds = this.sortedIds;
    for (let p = 0; p < count; p++) {
      dst[p] = src[sortedIds[p]!]!;
    }
  }

  /**
   * Gather any per-agent `Float32Array` into spatially contiguous cell order.
   */
  public gatherFloat32(src: Float32Array, dst: Float32Array, count = this.count): void {
    const sortedIds = this.sortedIds;
    for (let p = 0; p < count; p++) {
      dst[p] = src[sortedIds[p]!]!;
    }
  }

  /**
   * Visit every neighbor `j !== i` with Euclidean distance `< rCut`.
   * Passes `(j, dx = x[i] - x[j], dy = y[i] - y[j], d2 = dx*dx + dy*dy)` to `cb`.
   */
  public forEachNeighbor(
    i: number,
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    rCut: number,
    cb: NeighborVisitor,
  ): void {
    if (this.count <= 1 || rCut <= 0) return;
    this.forEachNeighborAt(x[i]!, y[i]!, i, x, y, rCut, cb);
  }

  /**
   * Visit every agent `j !== excludeId` within distance `< rCut` of arbitrary query point `(qx, qy)`.
   * Passes `(j, dx = qx - x[j], dy = qy - y[j], d2 = dx*dx + dy*dy)` to `cb`.
   */
  public forEachNeighborAt(
    qx: number,
    qy: number,
    excludeId: number,
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    rCut: number,
    cb: NeighborVisitor,
  ): void {
    if (this.count === 0 || rCut <= 0) return;

    const rCut2 = rCut * rCut;
    const dim = this.gridDim;
    const last = dim - 1;
    const span = Math.max(1, Math.ceil(rCut * this.invCellSize));

    const cx = this.cellCoord(qx, this.originX);
    const cy = this.cellCoord(qy, this.originY);

    const x0 = cx - span > 0 ? cx - span : 0;
    const x1 = cx + span < last ? cx + span : last;
    const y0 = cy - span > 0 ? cy - span : 0;
    const y1 = cy + span < last ? cy + span : last;

    const cellStart = this.cellStart;
    const sortedIds = this.sortedIds;

    for (let ny = y0; ny <= y1; ny++) {
      const rowBase = ny * dim;
      for (let nx = x0; nx <= x1; nx++) {
        const cell = rowBase + nx;
        const start = cellStart[cell]!;
        const end = cellStart[cell + 1]!;
        for (let p = start; p < end; p++) {
          const j = sortedIds[p]!;
          if (j === excludeId) continue;
          const dx = qx - x[j]!;
          const dy = qy - y[j]!;
          const d2 = dx * dx + dy * dy;
          if (d2 < rCut2) {
            cb(j, dx, dy, d2);
          }
        }
      }
    }
  }
}
