# Benchmark Report: V8 Multi-Agent Scaling (N = 24 to 10,000)

Date: 2026-12-12  
Companion RFC: [docs/research/scaling-10k-nodes.md](../docs/research/scaling-10k-nodes.md)

## Environment & Local Toolchain

- **Hardware & OS:** Apple M3 (`arm64`, `darwin`, 8 CPU cores, 25.8 GB RAM)
- **JavaScript Runtime:** Node `v22.21.1` (V8 `12.4.254.21-node.33`, single-thread V8 benchmarks unless noted)
- **Rust / WASM Toolchain:** `rustc 1.91.0-nightly` + `cargo 1.91.0-nightly` with `wasm32-unknown-unknown` target installed (`wasm-pack` not installed)
- **Python Environment (`python/.venv`):** Python `3.13.3` with `numpy 2.5.5`, `scipy 1.18.1`, and `jax 0.12.1` (`cpu` backend); `numba`, `taichi`, `torch`, `websockets`, and `fastapi` not installed

## Workload & Methodology

All physics timing benchmarks execute the full Level-1c `MutableWorldEngine` model dynamics:
- 8-ray directional optical depth + spatial derivatives
- Pairwise belief, speech, and velocity VFE + Welsch potential $\psi$ + 2D Bayesian Information Gain trust prior + natural-gradient trust update
- `R_social` incoming-trust squared-gain channel lookup
- Local `SpatialGridField` deposition, `worldErr`, `R_world`, empowerment deficit, and exponential-Euler field relaxation

To preserve physical neighbor density as $N$ grows, benchmarks apply extensive/thermodynamic scaling keeping mean neighbor count $k \in \{12, 32, 64\}$ invariant by scaling $R_{\text{arena}} = r_{\text{cut}} \sqrt{N / k}$. Central finite-difference (FD) checks use step $\epsilon = 10^{-6}$ in `Float64` (`\epsilon = 10^{-3}` in `Float32`) with a peer placed straddling the cutoff $d = r_{\text{cut}} \pm 5\times 10^{-7}$.

## 1. Dense $O(N^2)$ Baseline vs. Tier-1 Pure-TS SoA + Counting-Sort Spatial Hash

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

**Counting-Sort Spatial Hash Build Overhead (isolated, zero allocations):**
- $N = 1{,}000$: **0.0034 ms/step**
- $N = 5{,}000$: **0.0342 ms/step**
- $N = 10{,}000$: **0.0608 ms/step** (`< 0.15%` of step time)

## 2. Precision, Kernel & Fast-Exp Ablation ($k = 32$, Two-Pass Unsorted SoA)

| Variant ($k = 32$, 1 V8 Thread) | $N = 5{,}000$ ms/step (FPS) | $N = 5{,}000$ Mem | $N = 10{,}000$ ms/step (FPS) | $N = 10{,}000$ Mem |
|---|---:|---:|---:|---:|
| `Float64` + $C^2$ Tapered Gaussian + `Math.exp` | 71.88 (13.9) | 9.73 MB | 112.09 (8.9) | 18.21 MB |
| `Float64` + **Wendland $C^2$** + `Math.exp` | **44.63 (22.4)** | 9.73 MB | 110.62 (9.0) | 18.21 MB |
| `Float64` + Wendland $C^2$ + `fastExpNeg` (Padé-style) | 46.67 (21.4) | 9.73 MB | 99.46 (10.1) | 18.21 MB |
| `Float32` + Wendland $C^2$ + `Math.exp` | 50.38 (19.8) | **6.11 MB** | 103.17 (9.7) | **11.59 MB** |
| `Float32` + Wendland $C^2$ + `fastExpNeg` | 45.67 (21.9) | **6.11 MB** | 99.04 (10.1) | **11.59 MB** |

## 3. Central-FD Gradient Verification Across Cutoff Boundary ($d = r_{\text{cut}} \pm 5\times 10^{-7}$)

| Verification Case (Central FD, $\epsilon = 10^{-6}$ in `f64`; $\epsilon = 10^{-3}$ in `f32`) | Measured `maxAbsErr` | Passes `< 1e-6`? |
|---|---:|:---:|
| Naive hard-cutoff Gaussian (`if (d >= rCut) K = 0`) | `5,554.54` | FAIL |
| Wendland $C^2$ + spatially-skipped unweighted `KL` | `19,571.44` | FAIL |
| Isolated Wendland $C^2$ kernel (`f64`, 15 distances incl. $0, r_{\text{cut}} \pm 10^{-7}$) | **`2.72e-10`** | **PASS** |
| Isolated $C^2$ Quintic-Tapered Gaussian (`f64`, incl. $r_{\text{in}}, r_{\text{cut}}$) | **`6.95e-11`** | **PASS** |
| **Full 10-coord Level-1c VFE + Wendland $C^2$ + Option A (Fixed Slot-Set KL, `f64`)** | **`2.40e-10`** | **PASS** (`x`: `2.40e-10`, `W_cutoff`: `2.00e-11`, `W_outside`: `4.17e-12`) |
| **Full 10-coord Level-1c VFE + Wendland $C^2$ + Option B ($K$-Weighted KL, `f64`)** | **`1.62e-10`** | **PASS** (`x`: `1.62e-10`, `W_cutoff`: `6.02e-26`, `W_outside`: `0`) |
| Isolated Wendland $C^2$ kernel in **`f32`** (WebGPU precision) | `5.82e-5` | **FAIL** (`f64` CPU oracle required) |

## 4. Tier 4 Local Binary-WebSocket Python Wire Bandwidth (Analytical Model)

| Wire Payload Component | Full `Float32` (Default) | Quantized `Int16` / `Float16` (100k / Replay) |
|---|---:|---:|
| Per-agent SoA (12 fields: `x, y, vx, vy, bx, by, sx, sy, sigma2, emp, maskGap, gate`) | **48 B / agent** | **24 B / agent** |
| Agents at $N = 10{,}000$ | **480 KB / frame** | **240 KB / frame** |
| `SpatialGridField` (`64×64` × 4 `Float16` channels `zx, zy, lam, alpha`) | **32 KB / frame** *(24 KB if static `lam` omitted)* | **24 KB / frame** |
| **Total Frame Size ($N = 10{,}000$)** | **~512 KB / frame** | **~264 KB / frame** |
| **Localhost WS Throughput (30 Hz / 60 Hz)** | **15.4 MB/s / 30.7 MB/s** | **7.9 MB/s / 15.8 MB/s** |
| **Total Frame Size ($N = 100{,}000$)** | ~4.83 MB / frame (145 MB/s @ 30 Hz) | **~2.42 MB / frame (72.7 MB/s @ 30 Hz)** |

## Key Empirical Takeaways

1. **Spatial hashing + SoA transforms V8 scaling cleanly:** At $N = 1{,}000, k = 32$, spatially-sorted single-pass SoA achieves **4.96 ms/step (201.5 FPS)** using **2.15–3.4 MB**, a **24.7× speedup** over the dense $O(N^2)$ baseline (**122.583 ms / 8.2 FPS / 23.21 MB**), and scales to $N = 10{,}000$ in **10.9–18.2 MB** (**23.85 ms / 41.9 FPS** at $k=12$, **47.79 ms / 20.9 FPS** at $k=32$) instead of >2.4 GB dense OOM.
2. **Wendland $C^2$ + spatial sorting eliminates the hot `Math.exp` and cache bottlenecks:** Replacing the tapered Gaussian with polynomial Wendland $C^2$ cuts unsorted $N = 5{,}000$ step time by **38%** (`71.88 ms -> 44.63 ms`), and spatial gathering cuts sorted $k=32$ times a further **~1.8×** (`40.82 ms -> 24.07 ms` at $5\text{k}$, `85.27 ms -> 47.79 ms` at $10\text{k}$).
3. **Pure-TS compute must remain `Float64Array`:** Scalar `Float32Array` saves 36% memory for WebGL2/wire transfer (`18.21 MB -> 11.59 MB` at $N=10\text{k}$) but does not speed up V8 scalar loops and degrades FD gradient precision to `5.82e-5` (failing `< 1e-6`).
4. **Skipping unweighted `KL` outside $r_{\text{cut}}$ breaks variational gradients:** Holding an explicit active trust slot set (Option A, `2.40e-10` FD error) or $K$-weighting the KL term (Option B, `1.62e-10` FD error) is mandatory to avoid `19,571.44` gradient discontinuities at the hash cutoff boundary.
