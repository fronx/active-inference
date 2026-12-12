# Scaling `aif-ts` & Spirit Realm to 1,000–10,000 Agents

**Status:** Benchmarked Scaling RFC & Stage-A Contract Addendum  
**Scope:** Real-time browser/Node execution of multi-agent Active Inference (`packages/aif-ts/` + `spirit-realm/`) from $N = 24$ to $N = 10{,}000$ agents while preserving exact `< 1e-6` central-FD gradient verification (`verifyGradients()`)  
**Companion Docs:** [aif-ts-architecture.md](aif-ts-architecture.md) · [ui-and-toolkit-boundary.md](ui-and-toolkit-boundary.md) · [formula-evolution.md](formula-evolution.md)

---

## Executive Summary

Today's multi-agent engines (`MutableWorldEngine`, `CouplingChannel`, `SpatialGridField`) scale as $O(N^2 + N G)$ in compute and $O(N^2)$ in memory. At $N = 1{,}000$, dense `Float64Array(N * N)` trust loops already drop to **8.2 FPS (122.6 ms/step)** in V8; at $N = 10{,}000$, just the three dense trust buffers (`W`, `ell`, `nEll`) require **2.4 GB** (+800 MB per step in `computeMetrics()`'s `KW` allocation), crashing browser tabs.

By moving to a **Struct-of-Arrays (SoA) `Float64Array` layout + counting-sort uniform spatial hash + local-stencil world PDE + sparse open-addressed trust table + $C^2$ compactly supported Wendland kernel**, real V8 benchmarks on this machine (Apple M3, Node `v22.21.1` / V8 `12.4.254.21`) demonstrate:

- **At $N = 1{,}000$ ($k = 32$ neighbors/agent):** **4.96 ms/step (201.5 FPS, 2.15 MB)** on **1 pure-TS thread** — a **24.7× speedup** and **10.8× memory reduction** over the dense baseline.
- **At $N = 5{,}000$ ($k = 12$ / $32$):** **10.33 ms (96.8 FPS)** / **24.07 ms (41.5 FPS)** on 1 pure-TS thread (~6–9 MB); fits comfortably under 16.6 ms (60 FPS) with a 2–4 Web Worker `SharedArrayBuffer` pool.
- **At $N = 10{,}000$ ($k = 12$ / $32$):** **23.85 ms (41.9 FPS)** / **47.79 ms (20.9 FPS)** on 1 pure-TS thread (~11–18 MB); reaches **60 FPS** via either **Tier 1 Multi-Worker + WebGL2 Instanced Rendering**, **Tier 2 Rust/WASM SIMD128** (`rustc 1.91.0-nightly` + `wasm32-unknown-unknown` is already installed locally), or **Tier 4 Local Binary-WebSocket Python Streaming** (`jax 0.12.1` is already installed in `python/.venv` for local 10k–100k+ `jax.grad` Lab Mode with zero-copy binary frames + static `.bin` replay export).
- **Zero Gradient Kinks at $r_{\text{cut}}$:** Real central-FD verification ($\epsilon = 10^{-6}$) proves that a **Wendland $C^2$ kernel paired with a fixed active slot-set KL sum** achieves **`maxErr = 2.40e-10`** across all 10 Level-1c coordinate groups right as a peer straddles $d = r_{\text{cut}} \pm 5\times 10^{-7}$ — while exposing two fatal traps (`naive hard cutoff`: `maxErr = 5,554.5`; `spatially-skipped non-zero KL`: `maxErr = 19,571.4`) and proving why `f32`-only compute (`maxErr = 5.82e-5`) cannot replace the `f64` CPU verification oracle.

**Key Stage-A Recommendation:** Land **minimal transport-agnostic, zero-copy SoA & spatial/sparse interfaces** in Stage A (`WorldFrameSoA`, `SpatialIndex2D`, `SparseCouplingChannel`, `CompactKernel2D`, `ComputeBackend`) on **Tier 1 Pure TS + WebGL2 Instanced Rendering** (`InBrowserWorkerSession`, `N <= 5,000` public/static out of the box), so **Tier 2 Rust/WASM SIMD128**, **Tier 3 WebGPU**, and **Tier 4 Local Binary-WS Python (`WebSocketPythonSession`)** all drop in later with **zero Layer-2 model or Layer-3 inspector rewrites**.

---

## 1. Current Contract & Bottleneck Audit

An audit of the live codebase and local toolchain establishes the exact starting baseline:

- **Local Machine & Toolchain Reality:** Apple M3 (`arm64`, `darwin`, 8 CPU cores, 25.8 GB RAM), Node `v22.21.1` (V8 `12.4.254.21-node.33`), `rustc 1.91.0-nightly` + `cargo 1.91.0-nightly` with `wasm32-unknown-unknown` target already installed (`wasm-pack` not installed; raw `cargo build --target wasm32-unknown-unknown --release` requires zero extra tooling), and `python/.venv` running Python `3.13.3` with `numpy`, `scipy`, and **`jax 0.12.1` (`cpu` backend)** installed (`numba`, `taichi`, `torch`, `websockets`, `fastapi` are not currently installed).

| File / Contract | Current Bottleneck | Scaling Impact at $N = 10{,}000$ |
|---|---|---|
| [`mutableWorldEngine.ts`](../../spirit-realm/src/engine/mutableWorldEngine.ts) | Dense `W`, `ell`, `nEll` (`Float64Array(N*N)`); AoS `MutableWorldAgent[]`; triple $O(N^2 + NG)$ loops per substep (`updateGeometryAndFieldState`, `computeAgentGradients`, `computeFreeEnergy`, trust update); `computeMetrics()` allocates `new Float64Array(N*N)` (`KW`) and runs $O(N^2)$ PageRank, Gini, and BFS every step. | **2.4 GB** persistent + **800 MB/step** GC spike; **~12.3 s/step** (0.08 FPS). |
| [`packages/aif-ts/src/dsl/blanket.ts`](../../packages/aif-ts/src/dsl/blanket.ts) | `CouplingChannel.weights = new Float64Array(nAgents * nAgents)`; `stepTrustFromGrad`, `inTrust`, `outTrust`, `mutualOthering` all scan $O(N^2)$. | **800 MB** per matrix; unusable past $N \sim 1{,}000$. |
| [`packages/aif-ts/src/dsl/field.ts`](../../packages/aif-ts/src/dsl/field.ts) | `SpatialGridField.step()` loops over all $G$ cells $\times$ all $N$ sources ($O(NG)$); `worldErrorAndGrad()` scans all $G$ cells per agent using infinite-support `Math.exp`. | For $128\times 128$ grid ($G = 16{,}384$), $1.6 \times 10^8$ `Math.exp` calls/step instead of $25 N$ local stencil ops (**650×** wasted work). |
| [`packages/aif-ts/src/solvers/variationalStepper.ts`](../../packages/aif-ts/src/solvers/variationalStepper.ts) | `secondOrderStep()` allocates `new Float64Array(dim)` **inside** the per-entity loop (`line 133`); `step()` calls `evalEnergyAndGrad` twice per step for post-step diagnostics. | 10,000 transient TypedArray allocations/substep; 2× unnecessary energy pass unless diagnostics requested. |
| [`ui-and-toolkit-boundary.md`](ui-and-toolkit-boundary.md) §4.3 | `WorldFrame` currently exposes AoS `agents: readonly WorldAgentNode[]` and `edges: readonly WorldEdge[]`. | Allocating 10k agent objects + ~160k edge objects at 60 Hz stalls GC and prevents direct WebGL2 `bufferSubData` uploads. |

### The Thermodynamic Scaling Law (Density Matters!)

Spatial hashing achieves $O(N k)$ complexity **only when mean neighbor count $k = \rho \pi r_{\text{cut}}^2$ stays $O(1)$** as $N$ grows. In an arena of radius $R_{\text{arena}}$, $k \approx N (r_{\text{cut}} / R_{\text{arena}})^2$:

- **Thermodynamic / Extensive Scaling (Required for 1k–10k):** Keep physical body radius $r_{\text{body}}$, sensing cutoff $r_{\text{cut}}$, and field radius $r_{w,\text{cut}}$ fixed while growing $R_{\text{arena}} = r_{\text{cut}} \sqrt{N / k}$ (constant spatial density $\rho$). Then $k \in \{12, 32, 64\}$ stays invariant as $N \to 10{,}000$.
- **Anti-Pattern (Fixed Arena):** Cramming $10{,}000$ agents into the default $N=24$ arena ($R_{\text{arena}} = 0.92$, $r_s = 0.36$) yields $k \sim 1{,}500+$ neighbors/agent, collapsing spatial hashing back toward $O(N^2)$ regardless of backend.

---

## 2. Real V8 Microbenchmarks ($N = 24 \dots 10{,}000$)

All timings below were measured directly on Apple M3 (single V8 thread, Node `v22.21.1`) executing the **full Level-1c MutableWorldEngine physics** (8-ray directional optical depth + derivatives, pairwise belief/speech/velocity VFE + Welsch $\psi$ + 2D Bayesian IG trust prior + natural-gradient trust update + `R_social` incoming-trust lookup + local `SpatialGridField` deposition, `worldErr`, `R_world`, empowerment deficit, and exponential-Euler field relaxation).

### 2.1 Dense $O(N^2)$ Baseline vs. Tier-1 Pure-TS SoA + Counting-Sort Spatial Hash

| Regime & Backend (`Float64`, 1 V8 Thread) | $N$ | Target $k$ (Actual $\bar{k}$) | ms / step | Effective FPS | TypedArray Mem (MB) | World Grid / Stencil |
|---|---:|---:|---:|---:|---:|---|
| **Baseline Dense $O(N^2)$** (AoS + dense $W, \ell, n\ell$, full grid) | 24 | — | 0.285 | 3,514.8 | 0.04 | $16^2$ / 256 |
| **Baseline Dense $O(N^2)$** | 250 | — | 8.761 | 114.1 | 1.53 | $16^2$ / 256 |
| **Baseline Dense $O(N^2)$** | 1,000 | — | **122.583** | **8.2** | **23.21** | $16^2$ / 256 |
| *Baseline Dense $O(N^2)$ (extrapolated)* | *5,000* | — | *~3,065* | *~0.3* | *~575+* | *OOM risk* |
| *Baseline Dense $O(N^2)$ (extrapolated)* | *10,000* | — | *~12,260* | *~0.08* | ***2,400+*** | *Tab crash* |
| **Tier 1 Two-Pass SoA + Hash** (Wendland $C^2$, `f64`, exact same-tick $P_{\text{bel}}, C_g$) | 24 | 12 (15.7) | 0.128 | 7,795.0 | 0.05 | $20^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 250 | 12 (12.6) | 1.030 | 970.7 | 0.54 | $63^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 1,000 | 12 (12.8) | 4.155 | 240.7 | 2.18 | $126^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 5,000 | 12 (12.7) | 17.310 | 57.8 | 6.08 | $128^2$ / 25 |
| Tier 1 Two-Pass SoA + Hash | 10,000 | 12 (12.7) | 35.056 | 28.5 | 10.91 | $128^2$ / 25 |
| Tier 1 Two-Pass SoA + Hash | 1,000 | 32 (32.7) | 7.495 | 133.4 | 2.15 | $77^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 5,000 | 32 (33.5) | 40.819 | 24.5 | 9.73 | $128^2$ / 49 |
| Tier 1 Two-Pass SoA + Hash | 10,000 | 32 (33.7) | 85.268 | 11.7 | 18.21 | $128^2$ / 25 |
| Tier 1 Two-Pass SoA + Hash | 1,000 | 64 (62.5) | 12.173 | 82.2 | 3.39 | $55^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 5,000 | 64 (65.8) | 83.739 | 11.9 | 16.93 | $122^2$ / 81 |
| Tier 1 Two-Pass SoA + Hash | 10,000 | 64 (66.8) | 187.986 | 5.3 | 32.85 | $128^2$ / 49 |
| **Tier 1 Optimized: Spatially-Sorted Single-Pass SoA** (Lag-1 $P_{\text{bel}}, C_g$, `f64`) | **1,000** | **12 / 32 / 64** | **2.49 / 4.96 / 8.47** | **400.9 / 201.5 / 118.0** | **2.2–3.4** | local stencil |
| **Tier 1 Optimized: Spatially-Sorted Single-Pass SoA** | **5,000** | **12 / 32** | **10.33 / 24.07** | **96.8 / 41.5** | **6.1–9.7** | local stencil |
| **Tier 1 Optimized: Spatially-Sorted Single-Pass SoA** | **10,000** | **12 / 32** | **23.85 / 47.79** | **41.9 / 20.9** | **10.9–18.2** | local stencil |

**Counting-Sort Spatial Hash Build Overhead (measured isolated, zero allocations):**
- $N = 1{,}000$: **0.0034 ms/step** | $N = 5{,}000$: **0.0342 ms/step** | $N = 10{,}000$: **0.0608 ms/step** (`< 0.15%` of total frame time).
- **Why Spatially-Sorted Single-Pass gives a ~1.8× speedup:** (1) Gathering neighbor fields (`x, y, vx, vy, sx, sy, sigma2, totPrec`) into cell-sorted SoA arrays turns random indirect reads into sequential L1/L2 cache-line fetches; (2) reusing the previous substep's quasistatic `totPrec` and `gridC` (at $dt = 0.016\text{ s}$) eliminates the redundant first $O(Nk)$ neighbor scan while keeping exact single-agent `computeFreeEnergy()`/`verifyGradients()` semantics intact.

### 2.2 Precision, Kernel & Fast-Exp Ablation ($k = 32$, Two-Pass Unsorted SoA)

| Variant ($k = 32$, 1 V8 Thread) | $N = 5{,}000$ ms/step (FPS) | $N = 5{,}000$ Mem | $N = 10{,}000$ ms/step (FPS) | $N = 10{,}000$ Mem |
|---|---:|---:|---:|---:|
| `Float64` + $C^2$ Tapered Gaussian + `Math.exp` | 71.88 (13.9) | 9.73 MB | 112.09 (8.9) | 18.21 MB |
| `Float64` + **Wendland $C^2$** + `Math.exp` | **44.63 (22.4)** | 9.73 MB | 110.62 (9.0) | 18.21 MB |
| `Float64` + Wendland $C^2$ + `fastExpNeg` (Padé-style) | 46.67 (21.4) | 9.73 MB | 99.46 (10.1) | 18.21 MB |
| `Float32` + Wendland $C^2$ + `Math.exp` | 50.38 (19.8) | **6.11 MB** | 103.17 (9.7) | **11.59 MB** |
| `Float32` + Wendland $C^2$ + `fastExpNeg` | 45.67 (21.9) | **6.11 MB** | 99.04 (10.1) | **11.59 MB** |

**Three concrete engineering conclusions from the ablation:**
1. **Wendland $C^2$ eliminates `Math.exp` from the hottest spatial kernel path**, yielding a **38% speedup** at $N=5\text{k}$ (before random-access cache misses in unsorted 18 MB trust tables dominate at $N=10\text{k}$ — which spatial sorting then fixes!).
2. **`Float32Array` does NOT accelerate scalar JavaScript/V8 arithmetic:** V8 promotes every loaded `f32` to IEEE-754 `f64` in registers and cannot auto-vectorize JS loops to SIMD128. `Float32Array` saves **36% memory** (and is essential for WebGL2 GPU vertex attributes), but **pure-TS compute should stay `Float64Array`** so scientific `verifyGradients()` passes natively. True `f32` throughput requires **WASM SIMD128 (`f32x4`)** or **WebGPU WGSL**.
3. **`fastExpNeg` buys only ~10%** in pure JS while introducing $\sim 4\times 10^{-4}$ approximation error (breaking `< 1e-6` FD checks). Keep exact `Math.exp` in Tier 1 TS.

---

## 3. Mathematical & Empirical Proof: Zero Boundary Kinks Under Spatial Hashing

A spatial hash visits only neighbors inside $d_{ij} < r_{\text{cut}}$. Replacing the infinite-support Gaussian $\exp(-d^2 / (2 r_s^2))$ with a **naive hard cutoff** (`if (d >= rCut) K = 0`) creates a jump discontinuity of $\approx e^{-4.5} \approx 0.011$ at $r_{\text{cut}} = 3 r_s$, destroying exact variational gradients.

### 3.1 Recommended Compact $C^2$ Kernels

1. **Wendland $C^2$ Kernel (Recommended Default — zero `Math.exp`, strictly positive definite in $\mathbb{R}^2$ & $\mathbb{R}^3$):**
   $$K_{\text{W2}}(d; r_{\text{cut}}) = \begin{cases} (1 - u)^4 (4u + 1), & u = \dfrac{d}{r_{\text{cut}}} \in [0, 1) \\ 0, & u \ge 1 \end{cases}$$
   Differentiating with respect to $\mathbf{x}_i - \mathbf{x}_j = (d_x, d_y)$ gives:
   $$\frac{d K_{\text{W2}}}{d u} = -20 u (1 - u)^3 \implies \nabla_{\mathbf{x}_i} K_{\text{W2}} = -\frac{20 (1 - u)^3}{r_{\text{cut}}^2} (\mathbf{x}_i - \mathbf{x}_j)$$
   Notice three ideal properties: (i) $u / d = 1 / r_{\text{cut}}$ **cancels the $1/d$ singularity at $d = 0$ identically**; (ii) $K(1^-) = K'(1^-) = K''(1^-) = 0$, guaranteeing global $C^2$ smoothness across $r_{\text{cut}}$; (iii) matching second-order curvature at $d = 0$ against a Gaussian with radius $r_s$ gives $r_{\text{cut}} = \sqrt{20}\, r_s \approx 4.47\, r_s$ (or $r_{\text{cut}} = 3 r_s$ for tighter support).

2. **$C^2$ Quintic-Tapered Gaussian (Exact Gaussian Parity Option for $d \le r_{\text{in}}$):**
   $$K_{\text{TG}}(d) = \exp\!\left(-\frac{d^2}{2 r_s^2}\right) \cdot S_2\!\left(\operatorname{clamp}\!\left(\frac{d - r_{\text{in}}}{r_{\text{cut}} - r_{\text{in}}}, 0, 1\right)\right), \quad S_2(t) = 1 - t^3(10 - 15t + 6t^2)$$
   Bitwise identical to the original Gaussian on $[0, r_{\text{in}}]$ (e.g., $r_{\text{in}} = 2 r_s, r_{\text{cut}} = 3 r_s$), with $S_2'(0) = S_2''(0) = S_2'(1) = S_2''(1) = 0$.

### 3.2 Critical Discovery: Boundary Discontinuity in Unweighted `KL(W_ij || pi_ij)`

During central-FD verification ($\epsilon = 10^{-6}$) of the **full 10-coordinate-group Level-1c agent VFE** with a peer placed straddling $d = r_{\text{cut}} - 5\times 10^{-7}$, we uncovered a subtle mathematical failure mode that any spatial-hashing implementation must respect:

- Even with a strictly $C^2$ kernel $K(d)$, **skipping the unweighted trust prior $\frac{1}{Z_0} \operatorname{KL}(W_{ij} \| \pi_{ij})$ inside `if (d2 >= rCut2) continue`** causes $\operatorname{KL} > 0$ to vanish discontinuously the instant $d_{ij}$ crosses $r_{\text{cut}}$, producing a **`maxErr = 19,571.4`** spike in $\partial F / \partial x$!
- **Two Exact Fixes (Both Verified `< 2.5e-10`):**
  - **Option A — Fixed Active Slot-Set KL (Recommended):** Sum $\frac{1}{Z_0}\operatorname{KL}(W_{ij} \| \pi_{ij})$ over agent $i$'s stored trust slot set $\mathcal{S}_i$ **independent of $d_{ij} < r_{\text{cut}}$**, and gate only spatial terms ($K \cdot E_{\text{pair}}$, 8-ray occlusion, $R_{\text{social}}$) by $K(d_{ij})$. Out-of-range peers in $\mathcal{S}_i$ have $K = 0, \nabla_x K = 0$ and either relax smoothly to $\pi_{ij}$ (until $\operatorname{KL} < 10^{-9}$, when the slot is safely evicted) or remain pinned in an LRU memory cache. **Preserves the exact Level-1c Hamiltonian.**
  - **Option B — $K$-Weighted KL:** Replace $\operatorname{KL}$ with $K(d_{ij})\operatorname{KL}(W_{ij} \| \pi_{ij})$ and add $\frac{1}{Z_0}\operatorname{KL}\nabla_x K$ to $\nabla_x F$. Requires zero out-of-range slot state, but introduces an extra epistemic-prior spatial force.

### 3.3 Measured Central-FD Verification Results (Straddling $d = r_{\text{cut}} \pm 5\times 10^{-7}$)

| Verification Case (Central FD, $\epsilon = 10^{-6}$ in `f64`; $\epsilon = 10^{-3}$ in `f32`) | Measured `maxAbsErr` | Passes `verifyGradients()` (`< 1e-6`)? |
|---|---:|:---:|
| Naive hard-cutoff Gaussian (`if (d >= rCut) K = 0`) | `5,554.54` | FAIL |
| Wendland $C^2$ + spatially-skipped unweighted `KL` (trap!) | `19,571.44` | FAIL |
| Isolated Wendland $C^2$ kernel (`f64`, 15 distances incl. $0, r_{\text{cut}} \pm 10^{-7}$) | **`2.72e-10`** | **PASS** |
| Isolated $C^2$ Quintic-Tapered Gaussian (`f64`, incl. $r_{\text{in}}, r_{\text{cut}}$) | **`6.95e-11`** | **PASS** |
| **Full 10-coord Level-1c VFE + Wendland $C^2$ + Option A (Fixed Slot-Set KL, `f64`)** | **`2.40e-10`** | **PASS** (`x`: `2.40e-10`, `W_cutoff`: `2.00e-11`, `W_outside`: `4.17e-12`) |
| **Full 10-coord Level-1c VFE + Wendland $C^2$ + Option B ($K$-Weighted KL, `f64`)** | **`1.62e-10`** | **PASS** (`x`: `1.62e-10`, `W_cutoff`: `6.02e-26`, `W_outside`: `0`) |
| Isolated Wendland $C^2$ kernel in **`f32`** (WebGPU precision) | `5.82e-5` | **FAIL** (proves `f64` CPU oracle is mandatory) |

---

## 4. Four-Tier Compute & Render Architecture (Browser Tiers 1–3 + Local Python Tier 4)

All four compute tiers sit behind **one transport-agnostic SoA contract** (`WorldFrameSoA` + `SimulationSession`), so Layer-2 models and Layer-3 UI (`WorldCanvas`, `SchemaSidebar`, `ProvenanceInspector`) never change when switching between in-browser compute (Tiers 1–3) and local Python streaming (Tier 4).

```mermaid
flowchart TB
    subgraph L2["Layer 2: Model Spec (aif-ts DSL + CompositeFreeEnergy, f64 CPU / jax.grad Oracle)"]
        SPEC["ModelSpec + EnergyTerms + verifyGradients() (< 1e-6)"]
        SOA["Zero-Copy SoA State Buffers (x, y, vx, vy, bx, by, sx, sy, sigma2, gate, SparseTrust)"]
        SPEC <-->|"Single-agent inspection & FD oracle"| SOA
    end

    subgraph COMPUTE["Pluggable ComputeBackend / Session Transport (identical WorldFrameSoA contract)"]
        T1["Tier 1: Pure-TS SoA + Spatial Hash (1 Thread <= 1k | 2-4 Web Workers + SAB <= 10k)"]
        T2["Tier 2: Rust -> wasm32 SIMD128 (f32x4 / f64x2 + optional Worker Atomics)"]
        T3["Tier 3: WebGPU WGSL Compute (GPU Prefix-Sum Hash, f32, 10k-100k+)"]
        T4["Tier 4: Local Binary-WS Python (JAX/Numba/Taichi, 10k-100k+ Lab Mode + .bin replay)"]
    end

    subgraph RENDER["Layer 3: Pure View & Adaptive Renderer"]
        C2D["Canvas 2D (N <= 300): Full trails, halos, force arrows"]
        WGL["WebGL2 Instanced (300 < N <= 100k): 1 draw call agents + RGBA16F field + Edge LOD"]
        WGPU_R["WebGPU Zero-Readback Render (Shares GPUBuffer directly with Tier 3)"]
        INSP["ProvenanceInspector + SchemaSidebar (f64 CPU oracle or WS jax.grad breakdown)"]
    end

    SOA --> T1
    SOA --> T2
    SOA --> T3
    SPEC -.->|"Equivalent Python/JAX model spec"| T4
    T1 -->|"InBrowserWorkerSession (WorldFrameSoA)"| C2D
    T1 -->|"InBrowserWorkerSession (WorldFrameSoA)"| WGL
    T2 -->|"WASM linear memory Float32 view"| WGL
    T3 -->|"Zero-copy GPUBuffer"| WGPU_R
    T4 -->|"WebSocketPythonSession (Binary ArrayBuffer -> Float32Array)"| WGL
    T4 -.->|"JSON control/inspect (jax.grad breakdown)"| INSP
    SPEC -->|"evalTermBreakdown(selectedId)"| INSP
```

### 4.1 Honest Evaluation of Tiers 1–4

#### Tier 1: Pure TS SoA + Spatial Hash + Web Workers + WebGL2 Instanced Rendering
- **Compute:** On 1 thread, already hits **201 FPS at $N=1\text{k}$ ($k=32$)** and **97 FPS at $N=5\text{k}$ ($k=12$)**. Moving stepping into a **Web Worker** (using `SharedArrayBuffer` ping-pong when COOP/COEP headers are present, or transferable `ArrayBuffer` swap on static hosts like GitHub Pages) frees the UI thread completely. Splitting the `for (let pI = 0; pI < N; pI++)` spatial loop across 4 workers on an 8-core machine (with a lightweight `Atomics.wait` barrier after hash build) brings **$N=5\text{k}$ ($k=32$) to ~7–9 ms (110+ FPS)** and **$N=10\text{k}$ ($k=32$) to ~14–17 ms (~60 FPS)**.
- **Rendering (Critical Bottleneck!):** Canvas 2D dies long before JS physics does — drawing 10,000 `arc()` calls + 160,000 trust-edge `lineTo()` calls takes **> 50–120 ms/frame**. Replacing Canvas 2D for $N > 300$ with **WebGL2 Instanced Rendering** solves rendering completely:
  - **Agents:** 1 instanced draw call (`gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N)`) uploading packed per-instance `Float32Array` attributes (`x, y, bx, by, sx, sy, sigma2, empowerment` = 32 B/agent = 320 KB/frame at $N=10\text{k}$, **< 0.4 ms GPU time**), rendering crisp SDF discs, belief hues, certainty rings, and mask halos in the fragment shader.
  - **World Grid (`SpatialGridField`):** Upload `zx, zy, lambda, alpha` as a single `128×128` `RGBA16F` texture (`128 KB`, **< 0.1 ms**) rendered by one fullscreen quad shader.
  - **Edges (Spatial LOD):** Never draw 160,000+ hairline edges at macro zoom (visually unreadable hairball). Use **3-level spatial LOD**: (1) **Macro zoom:** render aggregate trust-density / local-alignment heatmap from grid cells; (2) **Medium zoom:** draw only top-K strongest asymmetric edges inside the camera frustum; (3) **Inspect/Zoom:** draw exact outgoing/incoming trust edges and $-\nabla F_k$ force arrows for the selected agent (and its local cluster).
- **Pros:** Zero build complexity, `"dependencies": {}` preserved, native `f64` precision, 99%+ browser support (WebGL2).
- **Limits:** Single-threaded JS drops below 60 FPS past $N \approx 2{,}500$ ($k=32$); multi-worker `SharedArrayBuffer` requires COOP/COEP headers (though single-worker transferable ping-pong works everywhere).

#### Tier 2: Rust $\to$ `wasm32` + SIMD128 (+ Optional Worker Atomics)
- **Compute:** Same SoA buffers live in WASM linear memory (`WebAssembly.Memory`). `rustc 1.91.0-nightly` + `wasm32-unknown-unknown` is **already installed on this machine** and builds with `-C target-feature=+simd128` cleanly via `cargo build --target wasm32-unknown-unknown --release`.
- **Expected Gain:** Processing 4 neighbors simultaneously via `f32x4` SIMD128 (or 2 via `f64x2`), eliminating V8 array bounds checks and hidden-class deopts, and keeping the 8-ray accumulator in SIMD registers (`2 × f32x4`!) delivers a realistic **3×–5× single-thread speedup** over optimized V8 JS — bringing **$N = 10{,}000, k = 32$ to ~10–15 ms (65–100 FPS) on a SINGLE thread** (no COOP/COEP headers needed!) and **~3–5 ms** across 4 workers.
- **Pros:** Same `ComputeBackend` interface; zero-copy `Float32Array`/`Float64Array` views straight into WASM memory for WebGL2 upload; >96% browser support (Chrome 91+, Firefox 89+, Safari 16.4+); supports exact `f64` mode (`f64x2`) when scientific parity is needed.
- **Cons:** Introduces a second language (`rust` crate) for the hot kernel; Layer-2 custom user-defined JS `EnergyTerm`s must either run in TS or compose from built-in parametric WASM terms.

#### Tier 3: WebGPU Compute Shaders (WGSL) + Zero-Readback Instanced Rendering
- **Compute & Render:** Runs counting-sort / prefix-sum GPU spatial hashing + per-agent compute workgroups (`@workgroup_size(64)`) directly on GPU `storage` buffers, then binds the exact same `GPUBuffer` as the vertex-instance buffer for rendering (**zero CPU-GPU readback**). Scales effortlessly to **10,000–100,000+ agents at 60–120 FPS (< 2 ms/step)**.
- **Honest Tradeoffs & Hard Constraints:**
  1. **`f32`-Only Precision:** Core WebGPU WGSL lacks hardware `f64`. As proved in §3.3, `f32` fails `verifyGradients() < 1e-6` (`maxErr = 5.82e-5`) and suffers precision loss in tight logit clamps / small `dt` accumulations. Therefore, **Tier 3 MUST retain the CPU `f64` Layer-2 model as an on-demand verification & inspector oracle** (syncing only the selected agent + its $k$ neighbors back to CPU for `evalTermBreakdown()` and `verifyGradients()`).
  2. **Algorithmic Complexity:** Requires multi-pass GPU prefix sum (Blelloch scan), atomic cell counters, and fixed-cap GPU hash tables — 5× more code than Tier 1/2, plus duplicating VFE terms into WGSL.
  3. **Browser Portability:** Production-ready in Chromium/macOS/Windows, still maturing across Firefox/Linux/Safari WebGPU edge cases compared to universal WebGL2 + WASM.

#### Tier 4: Local Binary-WebSocket Python Streaming Backend (JAX / Numba / Taichi — Lab Mode)
- **Role & Local Toolchain Reality:** Complements in-browser Tiers 1–3 with a **local research Lab Mode** for $N = 10{,}000\text{--}100{,}000+$ experiments, workstation GPU/TPU acceleration, and instant `jax.grad` prototyping of new VFE terms without hand-deriving WGSL or Rust kernels. In this repo's `python/.venv`, **`jax 0.12.1` (CPU backend)** + `numpy`/`scipy` are already installed (only a lightweight WS server like `websockets` is needed to stream frames; `numba` or `taichi` can be added optionally).
- **Why Compiled Python (NOT Plain NumPy Loops) & Why the Same Algorithms Still Apply:**
  - Plain Python loops or naive NumPy $N\times N$ broadcasting hit the exact same $O(N^2)$ compute and memory wall (a dense $10\text{k} \times 10\text{k}$ `float64` matrix is still 800 MB in NumPy!).
  - Tier 4 **must** use compiled kernels paired with the **exact same §§2–3 algorithms** (thermodynamic arena scaling, spatial-hash neighbor lists, Wendland $C^2$ compact kernel, and Option-A fixed slot-set KL):
    - **JAX (`jax.jit` + `jax.vmap` + `jax-md`-style fixed-capacity neighbor lists):** Maintains a fixed-shape `(N, K_max)` neighbor index table padded with sentinel `N` so XLA sees static shapes, computes exact analytical gradients automatically via `jax.value_and_grad` (with `jax_enable_x64=True` passing `< 1e-10` central FD checks natively!), and compiles seamlessly to multi-core CPU, CUDA, or TPU.
    - **Numba (`@njit(parallel=True)`):** Compiles the exact counting-sort spatial hash + open-addressed sparse trust table directly to multicore LLVM (`prange`) with zero XLA trace/recompile latency and exact `float64`.
    - **Taichi:** Python-embedded kernels targeting Apple Metal, Vulkan, CUDA, and CPU with built-in spatial hash grids.
- **Exact Binary WebSocket Wire Bandwidth (Zero JSON Overhead):**
  - Instead of JSON (which would inflate 10k agents to >4 MB/frame and stall `JSON.parse`), stream a compact **packed binary SoA `ArrayBuffer`** (`ws.binaryType = "arraybuffer"`) with a 32-byte header (`magic, frameId, t, N, gridN, flags, edgeCount, reserved`) followed by contiguous typed-array slices sliced directly into `WorldFrameSoA` views (`new Float32Array(buf, byteOffset, N)` $\to$ `gl.bufferSubData`):

| Wire Payload Component | Full `Float32` (Default) | Quantized `Int16` / `Float16` (100k / Replay) |
|---|---:|---:|
| Per-agent SoA (12 fields: `x, y, vx, vy, bx, by, sx, sy, sigma2, emp, maskGap, gate`) | **48 B / agent** | **24 B / agent** |
| Agents at $N = 10{,}000$ | **480 KB / frame** | **240 KB / frame** |
| `SpatialGridField` (`64×64` × 4 `Float16` channels `zx, zy, lam, alpha`) | **32 KB / frame** *(24 KB if static `lam` omitted)* | **24 KB / frame** |
| **Total Frame Size ($N = 10{,}000$)** | **~512 KB / frame** | **~264 KB / frame** |
| **Localhost WS Throughput (30 Hz / 60 Hz)** | **15.4 MB/s / 30.7 MB/s** | **7.9 MB/s / 15.8 MB/s** |
| **Total Frame Size ($N = 100{,}000$)** | ~4.83 MB / frame (145 MB/s @ 30 Hz) | **~2.42 MB / frame (72.7 MB/s @ 30 Hz)** |

  - Localhost loopback WebSockets easily sustain **500–2,000 MB/s**, so 15–31 MB/s uses `< 5%` of loopback capacity with sub-millisecond serialization (`memoryview(arr).tobytes()`).
- **Control Plane & Static `.bin` Replay Export for Public Sharing:**
  - Parameter changes (`setParams`), term ablations (`setTermEnabled`), `commCut`, and selected-agent inspection (`getTermBreakdown(id)` / `verifyLiveGradients(id)` powered by `jax.grad`) travel as tiny JSON text messages on the same WebSocket (< 2 KB, only on user interaction or 4 Hz metric ticks).
  - Because every streamed binary frame is self-describing, recording the exact wire stream to a **static `.bin` (or `.bin.gz`) replay file** lets public static deployments (GitHub Pages, zero Python backend) play back 10k–100k workstation JAX runs at 60 FPS inside `WorldCanvas` via a read-only `BinaryReplaySession`!
- **Pros:** Instant `jax.grad` research iteration, scales to workstation CUDA/TPU (100k+ agents), exact `f64` verification, zero WebGL2 rewrite.
- **Cons:** Requires local Python runtime (not standalone public web — hence strictly additive **Lab Mode**, never replacing Tiers 1–3 for public sharing).

### 4.2 Solver Boundary: Why `solveAdem` Stays $O(D^3)$ While 1k–10k Runs Variational Flows

| Solver Paradigm | Complexity / Step | Practical Scale | Role in `aif-ts` + `spirit-realm` |
|---|---:|---|---|
| **`solveAdem`** (`solvers/adem.ts`) | $O(D^3)$, $D = n_{\text{embed}}(n_x + n_v)$ | Single agent, dyads, mesoscale ($N \lesssim 20\text{--}50$), or **coarse-grained Level-2 collective macro-states** | Exact SPM12 generalized-coordinates filtering (`spmInv`, `matExpm`, `localLinearize`, ReML M-step). With $n_{\text{embed}} = 4$ and 6 states/agent, $N=50 \implies D=1{,}200 \implies \sim 1.7\times 10^9$ ops/step. Never run coupled $N$-agent global matrix inversion at $N \ge 100$. |
| **`solveMdpVbX`** (`solvers/mdpVbX.ts`) | $O(T \cdot |\Pi| \cdot \prod |s_f|)$ | Discrete policy/epistemic planning per individual or collective | Exact POMDP variational message passing + EFE policy evaluation. |
| **Decentralized `VariationalStepper`** (`solvers/variationalStepper.ts`) | $O(N \cdot k + N \cdot S_{\text{grid}})$ | **$N = 24 \dots 10{,}000+$ real-time 60 FPS** | Each agent holds its own Markov blanket and descends local $F_i$ using local spatial neighbors ($k$) + local Laplace/Kalman precision ($\sigma_i^2$) + local world stencil ($S_{\text{grid}} \approx 25$ cells). |

---

## 5. Sparse Trust Semantics: An Active Inference Modeling Analysis

Dense $W_{ij}$ at $N = 10{,}000$ consumes **800 MB per matrix** (2.4 GB for `W, ell, nEll`). Replacing it is not merely a data-structure choice — it defines **epistemic memory semantics** across Markov blankets.

| Strategy | Memory at $N=10\text{k}$ (`f64` / `f32`) | Per-Step Time | Exact `< 1e-6` Gradients? | AIF & Emergent Phenomena Tradeoff |
|---|---:|---:|:---:|---|
| **Dense $N \times N$** (current `CouplingChannel`) | 2,400 MB / 1,200 MB *(3 matrices: `W, ell, nEll`)* | $O(N^2)$ (unusable) | Yes | Exact global memory, OOMs at $N \gtrsim 3\text{k}$. |
| **(a) Purely Spatial Sparse Slots** (re-init from exact `ellPrior` on entry; drop outside $r_{\text{cut}}$; no tick) | **6.4 MB / 3.8 MB** ($C=32$, 20/12 B/slot) | $O(N k)$ fastest | Yes (Option B $K$-weighted KL, or Option A after KL relaxation) | Preserves flocking, local consensus, hierarchy, PIMO masking, world crafting. **Loses cross-distance memory**: an excommunicated peer who leaves $r_{\text{cut}}$ and returns is forgiven back to `ellPrior`. |
| **(b) Hybrid Spatial + Fixed-Cap Persistent LRU Relational Cache** *(Recommended Default)* | **15.4 MB / 10.2 MB** ($C=64$, 24/16 B/slot); **30.7 MB / 20.5 MB** ($C=128$) | $O(N k)$, $O(1)$ open-addressed lookup (~1.2 probes) | **Yes — `maxErr = 2.40e-10`** (Option A: fixed slot-set KL; evict only oldest/relaxed entries) | **Preserves enduring bonds & remembered excommunication** across spatial separation! Agents remember up to $C$ peers (active neighbors + high-$|W_{ij}-\pi_{ij}|$ / LRU social ties) with bounded memory (**156× smaller than dense** at $C=64$!). |
| **(c) Field-Mediated / Mean-Field Social Coupling** (deposit $\bar{s}_g, \bar{\sigma}^2_g, \rho_g$ onto `SpatialGridField`) | **~2 MB** (grid only) | **$O(N + G)$** (scales to 100k+) | Yes (smooth grid stencil) | Preserves macro consensus, territorial niches, and world crafting. **Loses dyadic asymmetry** ($W_{ij} \ne W_{ji}$), directed authority trees, individual excommunication, and mutual othering between co-located tribes. |

**Recommendation:** Adopt **(b) Hybrid Spatial + Fixed-Cap Open-Addressed LRU Cache** (`slotCap = 64` for $k \le 32$, `128` for $k \le 64$) as the default `SparseCouplingChannel` in `packages/aif-ts/`, with **(c) Field-Mediated Coupling** offered as an explicit opt-in macro-regime term for $N > 10{,}000$ or dense $k > 100$ crowds.

---

## 6. Actionable Stage-A Interface Additions (`packages/aif-ts/` & `ui-and-toolkit-boundary.md`)

To keep Stage A lean while making Tier 1 $\to$ Tier 2 (WASM) $\to$ Tier 3 (WebGPU) $\to$ Tier 4 (Local Binary-WS Python) completely non-breaking, add four minimal, zero-dependency contracts to `packages/aif-ts/` and one zero-copy view to `WorldFrame`:

### 6.1 `packages/aif-ts/src/dsl/spatial.ts` (Compact $C^2$ Kernels & Zero-Alloc Spatial Hash)

```ts
export type CompactKernelKind = "wendland_c2" | "tapered_gaussian_c2" | "gaussian";

export interface KernelEvalOut {
  /** Scalar kernel weight K(d) in [0, 1] */
  k: number;
  /** Radial derivative factor such that dK/dx = dKFactor * dx (singularity-free at d = 0) */
  dKFactor: number;
}

export interface CompactKernel2D {
  readonly kind: CompactKernelKind;
  readonly cutoffRadius: number;
  evalAndGradFactor(d2: number, out: KernelEvalOut): void;
}

/** Zero-allocation counting-sort uniform 2D spatial hash grid with optional sorted-SoA permutation. */
export interface SpatialIndex2D {
  readonly cellSize: number;
  readonly gridDim: number;
  readonly sortedIds: Int32Array;
  readonly cellStart: Int32Array;
  readonly agentCell: Int32Array;
  rebuild(x: ArrayLike<number>, y: ArrayLike<number>, count: number): void;
  /** Gather any SoA array into spatially contiguous cell order to eliminate L2 cache misses. */
  gatherFloat64(src: Float64Array, dst: Float64Array, count: number): void;
  forEachNeighbor(
    i: number,
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    rCut2: number,
    visit: (j: number, dx: number, dy: number, d2: number) => void,
  ): void;
}
```

### 6.2 `packages/aif-ts/src/dsl/blanket.ts` (`SparseCouplingChannel` Interface Parity)

Keep dense `CouplingChannel` for $N \le 250$ and expose a shared `CouplingChannelLike` contract implemented by `SparseCouplingChannel` (open-addressed power-of-2 per-agent slots with `commCut`, exact `priorLogit`, Option-A slot-set KL, and LRU eviction):

```ts
export interface SparseCouplingConfig {
  readonly nAgents: number;
  /** Power-of-2 slots per agent (default: 64 for k <= 32, 128 for k <= 64) */
  readonly slotCapacity?: number;
  readonly cutoffRadius: number;
  readonly priorLogitBias?: number;
  readonly igWeight?: number;
  readonly sigmaSoc2?: number;
  readonly commCut?: boolean;
  /** Keep remembered ties across distance (LRU) vs evict once KL < 1e-9 outside rCut */
  readonly memoryMode?: "spatial_lru" | "spatial_only";
}

export interface SparseCouplingChannel {
  readonly nAgents: number;
  readonly slotCapacity: number;
  readonly commCut: boolean;
  /** Parallel flat SoA tables of length `nAgents * slotCapacity` (zero-copy WASM/Worker ready) */
  readonly slotPeer: Int32Array;
  readonly slotEll: Float64Array;
  readonly slotW: Float64Array;
  setCommCut(cut: boolean): void;
  priorLogit(sigma2I: number, sigma2J: number): number;
  /** O(1) lookup or insert (initializes from analytical ellPrior on first encounter) */
  getOrInsertSlot(i: number, j: number, ellPrior: number): number;
  /** O(1) read-only lookup for incoming trust W[j -> i] used by R_social */
  lookupWeight(j: number, i: number, fallbackPriorW: number): number;
}
```

### 6.3 `SpatialGridField` Local Stencil + `VariationalStepper` Zero-Alloc Hot Fix

1. **`SpatialGridField` (`packages/aif-ts/src/dsl/field.ts`):** Add optional `kernelKind?: CompactKernelKind` (default `"gaussian"` for backwards compatibility; `"wendland_c2"` for large grids) and `stepSoA(dt, x, y, sx, sy, couplingWeight, count)` using bounded `[gx0..gx1] × [gy0..gy1]` stencil loops (~25 cells instead of full $G$).
2. **`VariationalStepper` (`packages/aif-ts/src/solvers/variationalStepper.ts`):** Hoist `const acc = new Float64Array(dim)` out of the `for (let e = 0; e < nEntities; e++)` loop in `secondOrderStep()` (line 133), and add an optional `skipPostDiagnostics?: boolean` flag in `VariationalStepperConfig` to avoid double-evaluating `evalEnergyAndGrad` on every 60 FPS frame.

### 6.4 Additive Zero-Copy `WorldFrameSoA` View (for `ui-and-toolkit-boundary.md` §4.3)

Rather than breaking `WorldFrame` for small $N$, add an optional `soa?: WorldFrameSoA` field and `transport?: SessionTransportKind` capability flag (defined in §6.5) on `SimulationSession`:

```ts
/** Zero-copy typed-array view for WebGL2 Instanced Rendering, Workers & WS streaming (N = 24..100k). */
export interface WorldFrameSoA {
  readonly count: number;
  /** 12 packed Float32Array views (48 B/agent) uploaded directly via gl.bufferSubData */
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly vx: Float32Array;
  readonly vy: Float32Array;
  readonly bx: Float32Array;
  readonly by: Float32Array;
  readonly sx: Float32Array;
  readonly sy: Float32Array;
  readonly sigma2: Float32Array;
  readonly empowerment: Float32Array;
  readonly maskGap: Float32Array;
  readonly gate: Float32Array;
  /** Compact visible/LOD edge list: flat pairs [from0, to0, from1, to1, ...] + weights */
  readonly edgePairs?: Uint32Array;
  readonly edgeWeights?: Float32Array;
  readonly edgeCount?: number;
}
```

- When `frame.soa` is present and `count > 300`, `WorldCanvas` mounts the **WebGL2 Instanced** canvas path (`1 draw call`) while `ProvenanceInspector` still calls `session.getTermBreakdown(selectedAgentId)` and `session.verifyLiveGradients(selectedAgentId)` on the exact `f64` Layer-2 model.
- Note on `computeMetrics()` at $N \ge 1{,}000$: replace dense $O(N^2)$ PageRank/BFS/Gini with **sparse-slot PageRank** ($O(N \cdot C)$), **sorted Gini** ($O(N \log N)$), and **throttled ~4 Hz metric refreshes** (no need to recompute global PageRank 60 times/second).

### 6.5 Transport-Agnostic Session Switching (`InBrowserWorkerSession` vs. `WebSocketPythonSession`)

Because Layer 3 (`WorldCanvas`, `SchemaSidebar`, `ProvenanceInspector`) talks **only** to `SimulationSession<TParams, WorldFrame>` (consuming `frame.soa`), switching between public in-browser compute and local Python Lab Mode requires **zero UI changes**:

```ts
export type SessionTransportKind =
  | "in-browser-ts"      // Tier 1: Main thread or Web Worker (SAB / transferable ping-pong)
  | "in-browser-wasm"    // Tier 2: Rust/WASM SIMD128 in Web Worker
  | "in-browser-webgpu"  // Tier 3: WebGPU WGSL compute + zero-readback render
  | "ws-python-lab"      // Tier 4: Local binary WebSocket (JAX / Numba / Taichi)
  | "static-bin-replay"; // Read-only playback of recorded Tier-4 .bin trajectories

export interface TransportSessionOptions {
  readonly transport: SessionTransportKind;
  /** Required only for "ws-python-lab" (e.g. "ws://127.0.0.1:8765/sim") */
  readonly wsUrl?: string;
  /** Required only for "static-bin-replay" */
  readonly replayUrl?: string;
}
```

- **`InBrowserWorkerSession` (Default Public Mode):** `step(dt)` advances the local worker (`SAB` or ping-pong `ArrayBuffer`) and swaps the latest `WorldFrameSoA` buffer into `getFrame()`.
- **`WebSocketPythonSession` (Local Lab Mode):** Opens a binary WebSocket (`ws.binaryType = "arraybuffer"`). Incoming binary frames update a double-buffered `WorldFrameSoA` view in-place (zero allocations, zero `JSON.parse`); `step(dt)` is a non-blocking pull of the latest arrived frame so `requestAnimationFrame` never stalls on network jitter. Control calls (`setParams`, `setTermEnabled`, `setCommCut`, `getTermBreakdown(id)`) dispatch small JSON RPC frames to Python (where `jax.grad` computes exact per-term energies and force arrows for the selected agent!).
- **`BinaryReplaySession` (Public Showcase of 100k Runs):** Decodes the exact same binary frame format from a static `.bin` file with scrub/pause controls, letting anyone explore Tier-4 workstation runs in a static browser tab.

---

## 7. Engineering Decision Matrix: When to Stop vs. Escalate Tiers

| Target Scale & Density | Deployment Mode | Render Path | Compute Tier | Expected Perf (Apple M3) | Recommendation |
|---|---|---|---|---|---|
| **$N \le 300$** (classic Spirit Realm) | Public static web | Canvas 2D | **Tier 1 (Pure TS SoA, 1 thread)** | **600–7,000 FPS** (`< 1.5 ms`) | **Ship in Stage A.** Zero complexity, exact `f64` everywhere. |
| **$N = 300 \dots 2{,}500$** ($k \le 32$) | Public static web | **WebGL2 Instanced** | **Tier 1 (Pure TS Sorted SoA, 1 Web Worker)** | **100–400 FPS** (`2.5–10 ms`) | **Stop at Tier 1!** Transferable `ArrayBuffer` ping-pong works on static hosts with zero COOP/COEP headers and zero Rust build chain. |
| **$N = 2{,}500 \dots 10{,}000$** ($k \le 32$) | Public static web | **WebGL2 Instanced + Edge LOD** | **Tier 1 Multi-Worker (`SAB`, 4 workers)** *or* **Tier 2 Rust/WASM SIMD128 (1 thread)** | **60–110 FPS** (`~8–16 ms`) | **Choose Tier 2 Rust/WASM SIMD128** if deploying statically without COOP/COEP headers (or needing $k = 64$ at $N=10\text{k}$); choose **Tier 1 Multi-Worker** if staying 100% pure TS with COOP/COEP enabled. |
| **$N = 10{,}000 \dots 100{,}000+$** ($k \ge 32$) | Public static web | **WebGPU Zero-Readback** | **Tier 3 WebGPU WGSL Compute** (+ CPU `f64` inspector oracle) | **60–120 FPS** (`~1–4 ms`) | **Adopt Tier 3 ONLY if public browser >10k live interaction is required**, accepting `f32` simulation precision paired with CPU `f64` verification for selected-agent inspection. |
| **$N = 10{,}000 \dots 100{,}000+$** (`jax.grad` R&D) | **Local Lab Mode** (+ public `.bin` replay) | **WebGL2 Instanced** (exact same `WorldCanvas`!) | **Tier 4 Local Binary-WS Python** (JAX / Numba / Taichi) | **30–60 FPS wire-limited** (~15–31 MB/s @ 10k; GPU/multi-core compute) | **Use Tier 4 for rapid research prototyping** (`jax.grad` exact `f64` VFE terms, CUDA/TPU scaling) and export `.bin` replays for public static viewing — never replace Tiers 1–2 for default public web interactivity. |
