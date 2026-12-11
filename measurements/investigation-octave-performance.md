# Investigation: Octave Backend Performance

Date: 2026-03-31

## Summary

A single simulation run (N=48 timesteps, healthy regime) takes **~26 seconds** in Octave. Over 80% of that time is spent in SPM12 utility functions (`spm_vec`, `spm_unvec`, `spm_length`) that convert between structs and flat vectors. This overhead is triggered by our psychology functions returning structs, which forces `spm_diff` (finite-difference Jacobian computation) to flatten and unflatten structs on every perturbation.

## Method

- GNU Octave, `profile on/off`, 3 timed runs + 1 profiled run
- Parameters: N=48, beliefPrior=[1.0; 0.5; 0.3], M2V=2, M1V=4
- Script: `profile_psychology.m`
- Raw data: `measurements/profile_20260331_160811.txt`

## How the solver calls our code

`spm_ADEM` runs one E-step (since we have no free parameters, `pC=0`). Within that E-step, it loops over 48 timesteps. Per timestep:

1. **Process evaluation** (`spm_ADEM_diff`): Computes Jacobians of `G(1).g` (= `psychology_observe`) and `G(1).f` (= `psychology_state_process_f`) via `spm_diff`, which uses finite differences. For each function, it perturbs w.r.t. x (4 dims), v (1 dim), and a (1 dim), yielding **9 calls per function per timestep**.

2. **Model evaluation** (`spm_DEM_eval` -> `spm_DEM_eval_diff`): Same for `M(1).g` (= `psychology_expect`) and `M(1).f` (= `psychology_state_model_f`), perturbing w.r.t. x (4 dims), v (3 dims), and p (0 dims), yielding **~10 calls per function per timestep**.

Total per simulation: roughly **1,900 calls** to our psychology functions, each involving struct construction and destruction.

## Profile results

```
Function                                      Calls    Time(s)  Time(%)
-----------------------------------------------------------------------
spm_unvec                                     89,898   4.83     69%
binary *                                     115,942   2.63     37%
spm_vec                                      108,026   2.45     35%
spm_length                                    86,072   1.08     15%
spm_DEM_eval_diff                                 48   0.59      8%
psychology_state_unpack                        2,792   0.40      6%
spm_cat                                        2,680   0.36      5%
psychology_defaults                              868   0.22      3%
psychology_opportunity                         2,792   0.18      3%
spm_diff                                         576   0.19      3%
```

Note: percentages are inclusive (parent includes children), so they sum to more than 100%.

## Bottleneck analysis

### 1. Struct serialization dominates (spm_vec/spm_unvec): ~7.3s

Our observation and prediction functions (`psychology_observe`, `psychology_expect`) return structs with named fields:

```matlab
g.energy     = ...;
g.feltEnergy = ...;
g.reward     = ...;
g.fatigue    = ...;
g.opportunity = ...;
```

`spm_diff` computes `(f(x+dx) - f(x)) / dx`. When `f` returns a struct, the subtraction path goes through `spm_vec` (flatten struct to vector), subtraction, then `spm_unvec` (rebuild struct). This is called for every perturbation dimension, every timestep:

- 5 observation fields x struct overhead x ~1,900 function calls = 90K+ vec/unvec calls

If the functions returned plain `[5x1]` numeric vectors, `spm_diff` would use direct vector subtraction -- no struct walking, no field enumeration, no recursive flattening.

### 2. Redundant psychology_defaults calls: 868 calls, ~0.22s

`psychology_observe` (line 5) and `psychology_state_process_f` (lines 5-8) call `psychology_defaults()` on every evaluation solely to obtain the action template `struct('energy', 0)`. Each call:

- Computes `psychology_regime_bias`
- Constructs 40+ parameter fields
- Calls `inv_softplus` 6 times (5,208 total calls to `inv_softplus`)

This is pure waste -- the action template is always the same struct.

### 3. Scalar loop in psychology_opportunity: 2,792 calls, ~0.18s

```matlab
for i = 1:numel(P.opportunityCenters)   % loops 5 times
    d = (tau - P.opportunityCenters(i)) / P.opportunityWidth;
    pulseMass = pulseMass + exp(-0.5 * d.^2);
end
```

Could be one vectorized line: `pulseMass = sum(exp(-0.5 * ((tau - P.opportunityCenters) / P.opportunityWidth).^2))`.

### 4. Redundant state_unpack calls: 2,792 calls, ~0.40s

- `psychology_state_process_f` unpacks twice (once without action, once with action shift)
- `psychology_observe` unpacks twice for the same reason
- `psychology_state_unpack` calls `psychology_opportunity` every time, even when the result would be the same within a timestep

## Optimization plan

Ranked by expected impact, with model-accuracy risk:

| # | Change | Expected savings | Accuracy risk |
|---|--------|-----------------|---------------|
| 1 | Return numeric vectors instead of structs from g/f functions | ~7s (biggest win) | None -- same values, different container |
| 2 | Remove `psychology_defaults()` calls from observe/process_f | ~0.2s + cascading | None -- action template is constant |
| 3 | Vectorize `psychology_opportunity` | ~0.1s | None -- identical computation |
| 4 | Reduce redundant `psychology_state_unpack` calls | ~0.2s | None -- same inputs, same outputs |

**Item 1 is the critical change.** It eliminates the root cause of 90K+ spm_vec/spm_unvec calls. Items 2-4 are smaller but straightforward and zero-risk.

### What we should NOT change

- `spm_ADEM` itself: it's the reference SPM12 solver and modifying it would compromise reproducibility against the literature
- The model structure (state dimensions, precision settings, dynamics equations): these define the science
- `spm_diff` finite differencing: we could provide analytical Jacobians, but this is a larger effort with higher risk of introducing bugs; save for later

## Implementing item 1: struct-to-vector conversion

The observation/prediction functions need a defined field order:

```
index 1: energy
index 2: feltEnergy
index 3: reward
index 4: fatigue
index 5: opportunity
```

Files to change:
- `psychology_observe.m` -- return `[5x1]` vector
- `psychology_expect.m` -- return `[5x1]` vector
- `psychology_state_unpack.m` -- build observation as vector instead of struct
- `psychology_extract.m` -- read from DEM output using indices
- `dem_psychology_core.m` -- initial `y0` becomes a vector; `G(1).v` = vector

Files unaffected:
- `psychology_state_model_f.m` -- already returns `dx` as a `[4x1]` vector
- `psychology_state_process_f.m` -- already returns `dx` as a `[4x1]` vector
- `spm_ADEM.m`, `spm_diff.m` -- untouched
