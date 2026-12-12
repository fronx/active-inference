/**
 * Compiled named-field <-> flat Float64Array state layout (zero-overhead replacement
 * for SPM12's recursive `spm_vec` / `spm_unvec`).
 *
 * Defaults to column-major (`order: "F"`) for exact compatibility with SPM12 Kronecker
 * products and action restriction matrices.
 */

import {
  type Matrix,
  type MatrixLike,
  type Tensor,
  asMatrix,
  isMatrix,
  isTensor,
  matZeros,
} from "../math/linalg.js";

export type LayoutOrder = "F" | "C";

export interface FieldSpec {
  readonly name: string;
  readonly shape: readonly number[];
  readonly default?: number;
}

export function fieldSize(spec: FieldSpec): number {
  let prod = 1;
  for (let i = 0; i < spec.shape.length; i++) {
    prod *= spec.shape[i];
  }
  return prod;
}

export interface RestrictionBlockSpec {
  readonly obs: string;
  readonly act: string;
  readonly block: MatrixLike;
}

export type PackableValue = number | ArrayLike<number> | Matrix | Tensor;
export type UnpackedValue = number | Float64Array | Tensor;

function flatIdxToCoords(flat: number, shape: readonly number[], order: LayoutOrder): number[] {
  const ndim = shape.length;
  const coords = new Array<number>(ndim);
  let rem = flat;
  if (order === "F") {
    for (let d = 0; d < ndim; d++) {
      coords[d] = rem % shape[d];
      rem = Math.floor(rem / shape[d]);
    }
  } else {
    for (let d = ndim - 1; d >= 0; d--) {
      coords[d] = rem % shape[d];
      rem = Math.floor(rem / shape[d]);
    }
  }
  return coords;
}

function coordsToFlatIdx(coords: readonly number[], shape: readonly number[], order: LayoutOrder): number {
  let idx = 0;
  if (order === "F") {
    let stride = 1;
    for (let d = 0; d < shape.length; d++) {
      idx += coords[d] * stride;
      stride *= shape[d];
    }
  } else {
    for (let d = 0; d < shape.length; d++) {
      idx = idx * shape[d] + coords[d];
    }
  }
  return idx;
}

export class StateLayout {
  public readonly order: LayoutOrder;
  public readonly fields: readonly FieldSpec[];
  public readonly size: number;
  public readonly names: readonly string[];

  private readonly byName = new Map<string, FieldSpec>();
  private readonly slices = new Map<string, readonly [number, number]>();

  constructor(fields: readonly FieldSpec[], options?: { readonly order?: LayoutOrder }) {
    this.order = options?.order ?? "F";
    this.fields = fields.map((f) => ({
      name: f.name,
      shape: [...f.shape],
      default: f.default ?? 0.0,
    }));

    let offset = 0;
    const names: string[] = [];
    for (const spec of this.fields) {
      if (this.byName.has(spec.name)) {
        throw new Error(`Duplicate field name in StateLayout: ${JSON.stringify(spec.name)}`);
      }
      const sz = fieldSize(spec);
      this.byName.set(spec.name, spec);
      this.slices.set(spec.name, [offset, offset + sz]);
      names.push(spec.name);
      offset += sz;
    }
    this.size = offset;
    this.names = names;
  }

  public static fromShapes(
    shapes: Record<string, number | readonly number[]>,
    options?: { readonly order?: LayoutOrder },
  ): StateLayout {
    const specs: FieldSpec[] = [];
    for (const [name, rawShape] of Object.entries(shapes)) {
      const shape =
        typeof rawShape === "number" ? (rawShape === 1 ? [] : [rawShape]) : [...rawShape];
      specs.push({ name, shape });
    }
    return new StateLayout(specs, options);
  }

  public static fromNames(
    names: readonly string[],
    options?: { readonly order?: LayoutOrder },
  ): StateLayout {
    return new StateLayout(
      names.map((name) => ({ name, shape: [] })),
      options,
    );
  }

  public static empty(options?: { readonly order?: LayoutOrder }): StateLayout {
    return new StateLayout([], options);
  }

  public has(name: string): boolean {
    return this.byName.has(name);
  }

  public sliceOf(name: string): readonly [number, number] {
    const sl = this.slices.get(name);
    if (!sl) throw new Error(`Unknown field ${JSON.stringify(name)} in StateLayout.`);
    return sl;
  }

  public offsetOf(name: string): number {
    return this.sliceOf(name)[0];
  }

  public shapeOf(name: string): readonly number[] {
    const spec = this.byName.get(name);
    if (!spec) throw new Error(`Unknown field ${JSON.stringify(name)} in StateLayout.`);
    return spec.shape;
  }

  public sizeOf(name: string): number {
    const [start, end] = this.sliceOf(name);
    return end - start;
  }

  public zeros(): Float64Array {
    return new Float64Array(this.size);
  }

  public defaults(): Float64Array {
    const out = new Float64Array(this.size);
    for (const spec of this.fields) {
      const defVal = spec.default ?? 0.0;
      if (defVal !== 0.0) {
        const [start, end] = this.sliceOf(spec.name);
        out.fill(defVal, start, end);
      }
    }
    return out;
  }

  /** Pack named scalar/vector/matrix/tensor fields into a flat 1D Float64Array. */
  public pack(values: Record<string, PackableValue>, out?: Float64Array): Float64Array {
    const res = out ?? new Float64Array(this.size);
    if (res.length !== this.size) {
      throw new Error(`Output buffer length ${res.length} does not match layout size ${this.size}.`);
    }
    for (const spec of this.fields) {
      if (!(spec.name in values)) {
        throw new Error(`Missing required field ${JSON.stringify(spec.name)} for StateLayout.`);
      }
      const val = values[spec.name];
      const [start, end] = this.sliceOf(spec.name);
      const sz = end - start;

      if (spec.shape.length === 0) {
        if (typeof val === "number") {
          res[start] = val;
        } else if (isTensor(val) && val.data.length === 1) {
          res[start] = val.data[0];
        } else if (isMatrix(val) && val.data.length === 1) {
          res[start] = val.data[0];
        } else if ("length" in val && val.length === 1) {
          res[start] = val[0];
        } else {
          throw new Error(`Field ${JSON.stringify(spec.name)} expects a scalar.`);
        }
        continue;
      }

      if (spec.shape.length === 1) {
        const arr = isTensor(val)
          ? val.data
          : isMatrix(val)
            ? val.data
            : typeof val === "number"
              ? null
              : val;
        if (arr === null || arr.length !== sz) {
          throw new Error(
            `Field ${JSON.stringify(spec.name)} expects length ${sz}, got ${arr === null ? "number" : arr.length}.`,
          );
        }
        for (let i = 0; i < sz; i++) res[start + i] = arr[i];
        continue;
      }

      // 2D or ND field: source Matrix/Tensor is stored in C-order; convert to layout order
      if (isMatrix(val)) {
        if (spec.shape.length !== 2 || val.rows !== spec.shape[0] || val.cols !== spec.shape[1]) {
          throw new Error(
            `Field ${JSON.stringify(spec.name)} has Matrix shape (${val.rows}, ${val.cols}), expected (${spec.shape.join(", ")}).`,
          );
        }
        if (this.order === "F") {
          let k = 0;
          for (let c = 0; c < val.cols; c++) {
            for (let r = 0; r < val.rows; r++) {
              res[start + k++] = val.data[r * val.cols + c];
            }
          }
        } else {
          res.set(val.data, start);
        }
      } else if (isTensor(val)) {
        if (
          val.shape.length !== spec.shape.length ||
          val.shape.some((d, idx) => d !== spec.shape[idx])
        ) {
          throw new Error(
            `Field ${JSON.stringify(spec.name)} has Tensor shape (${val.shape.join(", ")}), expected (${spec.shape.join(", ")}).`,
          );
        }
        if (this.order === "C") {
          res.set(val.data, start);
        } else {
          for (let cIdx = 0; cIdx < sz; cIdx++) {
            const coords = flatIdxToCoords(cIdx, spec.shape, "C");
            const fIdx = coordsToFlatIdx(coords, spec.shape, "F");
            res[start + fIdx] = val.data[cIdx];
          }
        }
      } else if (typeof val !== "number" && val.length === sz) {
        // Already flat in layout order
        for (let i = 0; i < sz; i++) res[start + i] = val[i];
      } else {
        throw new Error(
          `Field ${JSON.stringify(spec.name)} expects shape (${spec.shape.join(", ")}) (size ${sz}).`,
        );
      }
    }
    return res;
  }

  /** Unpack a flat 1D Float64Array into named scalars, 1D Float64Arrays, or C-order Tensors. */
  public unpack(vec: ArrayLike<number>): Record<string, UnpackedValue> {
    if (vec.length !== this.size) {
      throw new Error(`Expected vector of length ${this.size}, got ${vec.length}.`);
    }
    const out: Record<string, UnpackedValue> = {};
    for (const spec of this.fields) {
      const [start, end] = this.sliceOf(spec.name);
      const sz = end - start;
      if (spec.shape.length === 0) {
        out[spec.name] = vec[start];
      } else if (spec.shape.length === 1) {
        const chunk = new Float64Array(sz);
        for (let i = 0; i < sz; i++) chunk[i] = vec[start + i];
        out[spec.name] = chunk;
      } else {
        const data = new Float64Array(sz);
        if (this.order === "C") {
          for (let i = 0; i < sz; i++) data[i] = vec[start + i];
        } else {
          for (let fIdx = 0; fIdx < sz; fIdx++) {
            const coords = flatIdxToCoords(fIdx, spec.shape, "F");
            const cIdx = coordsToFlatIdx(coords, spec.shape, "C");
            data[cIdx] = vec[start + fIdx];
          }
        }
        out[spec.name] = { shape: [...spec.shape], data } as Tensor;
      }
    }
    return out;
  }

  /** Unpack a `(size, T)` trajectory Matrix into `{ name: Float64Array(T) | Tensor([...shape, T]) }`. */
  public unpackTrajectory(traj: Matrix): Record<string, Float64Array | Tensor> {
    if (traj.rows !== this.size) {
      throw new Error(`Expected trajectory with ${this.size} rows, got (${traj.rows}, ${traj.cols}).`);
    }
    const T = traj.cols;
    const out: Record<string, Float64Array | Tensor> = {};
    for (const spec of this.fields) {
      const [start, end] = this.sliceOf(spec.name);
      const sz = end - start;
      if (spec.shape.length === 0) {
        const series = new Float64Array(T);
        const rowOff = start * T;
        for (let t = 0; t < T; t++) series[t] = traj.data[rowOff + t];
        out[spec.name] = series;
      } else {
        const outShape = [...spec.shape, T];
        const data = new Float64Array(sz * T);
        for (let fIdx = 0; fIdx < sz; fIdx++) {
          const coords = flatIdxToCoords(fIdx, spec.shape, this.order);
          const cIdx = coordsToFlatIdx(coords, spec.shape, "C");
          const dstOff = cIdx * T;
          const srcOff = (start + fIdx) * T;
          for (let t = 0; t < T; t++) {
            data[dstOff + t] = traj.data[srcOff + t];
          }
        }
        out[spec.name] = { shape: outShape, data };
      }
    }
    return out;
  }

  /** Build an `(obs.size, act.size)` action restriction matrix from named `(obs, act)` blocks. */
  public buildRestriction(
    actionLayout: StateLayout,
    blocks: readonly RestrictionBlockSpec[],
  ): Matrix {
    const R = matZeros(this.size, actionLayout.size);
    for (const { obs, act, block } of blocks) {
      const [r0, r1] = this.sliceOf(obs);
      const [c0, c1] = actionLayout.sliceOf(act);
      const blk = asMatrix(block);
      const expR = r1 - r0;
      const expC = c1 - c0;
      if (blk.rows !== expR || blk.cols !== expC) {
        throw new Error(
          `Restriction block (${JSON.stringify(obs)}, ${JSON.stringify(act)}) has shape (${blk.rows}, ${blk.cols}), expected (${expR}, ${expC}).`,
        );
      }
      for (let r = 0; r < expR; r++) {
        for (let c = 0; c < expC; c++) {
          R.data[(r0 + r) * R.cols + (c0 + c)] = blk.data[r * expC + c];
        }
      }
    }
    return R;
  }
}
