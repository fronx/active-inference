import { describe, expect, it } from "vitest";
import {
  AutodiffBackend,
  FiniteDiffBackend,
  Tape,
  type Var,
  grad,
  jacobianAD,
  valueAndGrad,
} from "../src/math/diff.js";

function centralFD(fn: (x: Float64Array) => number, x: Float64Array, h = 1e-6): Float64Array {
  const g = new Float64Array(x.length);
  const xp = new Float64Array(x);
  for (let i = 0; i < x.length; i++) {
    const orig = xp[i];
    xp[i] = orig + h;
    const fp = fn(xp);
    xp[i] = orig - h;
    const fm = fn(xp);
    xp[i] = orig;
    g[i] = (fp - fm) / (2 * h);
  }
  return g;
}

describe("Reverse-Mode Autodiff Engine (Tape / Var)", () => {
  it("matches exact analytical derivatives (< 1e-12) and central FD (< 1e-8) across all scalar ops", () => {
    const adFn = (v: readonly Var[], tape: Tape): Var => {
      const [x, y, z, w] = v;
      // Combines arithmetic, trig, exp/log, pow, tanh, sigmoid, softplus, logCosh, hypot, welsch, bernoulliKL
      const t1 = x.sq().mul(y.sin()).add(z.neg().exp().mul(2.5));
      const t2 = x.add(1.7).log().mul(y.cos()).div(z.sq().add(1.3));
      const t3 = tape.hypot(x, y).add(z.tanh().mul(0.8)).add(x.mul(1.5).logCosh());
      const t4 = y.sigmoid().add(z.softplus()).add(x.sub(y).sq().mul(0.5).welsch());
      const t5 = tape.bernoulliKL(w, x.sub(y)).add(z.add(2.0).pow(1.7));
      return t1.add(t2).add(t3).add(t4).add(t5);
    };

    const x0 = Float64Array.from([0.65, -0.42, 0.31, 0.72]);
    const { value, grad: gAd } = valueAndGrad(adFn, x0);

    const evalNum = (x: Float64Array): number => {
      const tape = new Tape();
      const vars = tape.variables(x);
      return adFn(vars, tape).value;
    };

    expect(value).toBeCloseTo(evalNum(x0), 14);
    const gFd = centralFD(evalNum, x0, 1e-6);

    let maxErr = 0;
    for (let i = 0; i < x0.length; i++) {
      const err = Math.abs(gAd[i] - gFd[i]);
      if (err > maxErr) maxErr = err;
    }
    expect(maxErr).toBeLessThan(1e-8);
  });

  it("matches closed-form analytical gradient on a Spirit-Realm-like composite VFE (< 1e-12)", () => {
    // F(bx, by, sx, sy, x, y, w) =
    //   0.5*piW*((bx - yx)^2 + (by - yy)^2) + 0.5*piAuth*((sx - bx)^2 + (sy - by)^2)
    //   + K(x, y)*(w*(0.5*piBms*((bx - bsx)^2 + (by - bsy)^2) - c0) + (1-w)*eOut*welsch(errB))
    //   + bernoulliKL(w, ellPrior)
    const piW = 0.6;
    const yx = 0.4;
    const yy = -0.3;
    const piAuth = 1.2;
    const piBms = 3.5;
    const bsx = -0.5;
    const bsy = 0.7;
    const c0 = 0.55;
    const eOut = 0.85;
    const ellPrior = 0.25;
    const rs = 0.4;
    const inv2rs2 = 1 / (2 * rs * rs);

    const vfeAd = (v: readonly Var[], tape: Tape): Var => {
      const [bx, by, sx, sy, x, y, w] = v;
      const fWorld = bx.sub(yx).sq().add(by.sub(yy).sq()).mul(0.5 * piW);
      const fAuth = sx.sub(bx).sq().add(sy.sub(by).sq()).mul(0.5 * piAuth);
      const d2 = x.sq().add(y.sq());
      const K = d2.mul(-inv2rs2).exp();
      const errB = bx.sub(bsx).sq().add(by.sub(bsy).sq()).mul(0.5 * piBms);
      const psi = errB.welsch();
      const pair = w.mul(errB.sub(c0)).add(tape.sub(1, w).mul(eOut).mul(psi));
      const fSoc = K.mul(pair).add(tape.bernoulliKL(w, ellPrior));
      return fWorld.add(fAuth).add(fSoc);
    };

    const q = Float64Array.from([0.2, 0.3, 0.15, 0.4, 0.18, -0.12, 0.64]);
    const gAd = grad(vfeAd, q);

    // Exact analytical derivatives by hand
    const [bx, by, sx, sy, x, y, w] = q;
    const d2 = x * x + y * y;
    const K = Math.exp(-d2 * inv2rs2);
    const dbx = bx - bsx;
    const dby = by - bsy;
    const errB = 0.5 * piBms * (dbx * dbx + dby * dby);
    const expNegErr = Math.exp(-errB);
    const psi = 1 - expNegErr;
    const bWeight = w + (1 - w) * eOut * expNegErr;
    const pair = w * (errB - c0) + (1 - w) * eOut * psi;

    const gExact = [
      piW * (bx - yx) - piAuth * (sx - bx) + K * bWeight * piBms * dbx,
      piW * (by - yy) - piAuth * (sy - by) + K * bWeight * piBms * dby,
      piAuth * (sx - bx),
      piAuth * (sy - by),
      (-K * pair * x) / (rs * rs),
      (-K * pair * y) / (rs * rs),
      K * (errB - c0 - eOut * psi) + Math.log(w / (1 - w)) - ellPrior,
    ];

    for (let i = 0; i < gExact.length; i++) {
      expect(Math.abs(gAd[i] - gExact[i])).toBeLessThan(1e-12);
    }

    // Also verify against central FD (< 1e-8)
    const gFd = centralFD((qv) => {
      const tape = new Tape();
      return vfeAd(tape.variables(qv), tape).value;
    }, q);
    for (let i = 0; i < gExact.length; i++) {
      expect(Math.abs(gAd[i] - gFd[i])).toBeLessThan(1e-8);
    }
  });

  it("computes exact multi-output Jacobians via jacobianAD and AutodiffBackend", () => {
    const adVec = (x: readonly Var[], tape: Tape): readonly Var[] => {
      const sm = tape.softmax(x, 1.5);
      return [
        x[0].sq().add(x[1].sin()),
        x[0].mul(x[1]).sub(x[2].neg().exp()),
        sm[0].add(sm[2].mul(2.0)),
      ];
    };
    const numVec = (x: Float64Array): Float64Array => {
      const tape = new Tape();
      return Float64Array.from(adVec(tape.variables(x), tape), (v) => v.value);
    };

    const x0 = Float64Array.from([0.7, -0.4, 0.3]);
    const { J: jAd, value } = jacobianAD(adVec, x0);
    const central = new FiniteDiffBackend(1e-6, "central");
    const { J: jFd, f0 } = central.jacobian(numVec, x0);

    expect(value.length).toBe(3);
    for (let i = 0; i < 3; i++) expect(value[i]).toBeCloseTo(f0[i], 14);
    for (let i = 0; i < jAd.data.length; i++) {
      expect(Math.abs(jAd.data[i] - jFd.data[i])).toBeLessThan(1e-8);
    }

    const backend = new AutodiffBackend();
    const { J: jBackend } = backend.jacobian(numVec, x0, { adFn: adVec });
    for (let i = 0; i < jAd.data.length; i++) {
      expect(jBackend.data[i]).toBeCloseTo(jAd.data[i], 14);
    }
  });
});
