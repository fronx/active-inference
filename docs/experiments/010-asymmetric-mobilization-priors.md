# Experiment 010: Asymmetric Mobilization Priors

Status: completed

Date: 2026-03-31

## Belief

Experiment 009 showed that the model becomes more legible when all regimes share the same body and differ mainly in mobilization policy.

The remaining problem is that depressed mobilization is still too permissive. The cleanest next step is not to complicate the body or the observation layer, but to make the activation policy explicitly asymmetric:

- depression should inhibit mobilization strongly
- mania should excite mobilization, but less extremely than depression inhibits it

## Action

Retune only the generative model terms that shape `targetActivation`.

Current intervention:

- make depressed `activationBaseline` lower than the manic boost is high
- weaken opportunity and reward drive more strongly for depression
- strengthen fatigue and reserve drag more strongly for depression
- lower depressed initial expected activation

The process body remains shared across regimes.

## Expected

If this is the right change:

- depressed should finally fall below healthy on both felt energy and actual output
- healthy should remain the middle pacing regime
- manic should keep the clearest early mobilization without requiring body hacks

## Observed

The asymmetric policy shift helped readability but still did not produce strong depressed under-mobilization.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.716`, `energy_peak ~= 0.259`, `capacity 1.000 -> 0.900`
- depressed: `felt_peak ~= 0.868`, `energy_peak ~= 0.251`, `capacity 1.000 -> 0.695`
- manic: `felt_peak ~= 0.907`, `energy_peak ~= 0.274`, `capacity 1.000 -> 0.935`

What improved:

- the model remains simple and interpretable
- manic still leads healthy on reward and subjective vitality
- depressed shows stronger long-run capacity erosion than healthy

What still fails:

- depressed actual output remains too close to healthy
- manic output advantage is modest rather than clearly elevated
- policy asymmetry alone is not yet strong enough from the current prior mapping

## Figure

![Experiment 010 figure](assets/010-asymmetric-mobilization-priors.png)

## Update

This pass confirms the right modeling location (upstream policy), but the current mapping from priors to regime intensity is too weak. The next clean step is to strengthen that mapping, not to add more observation-side machinery.

## Next

1. Strengthen prior-to-regime bias so depressed inhibition and manic excitation are both more pronounced.
2. Recheck whether depressed finally separates from healthy on output.
3. Keep the observation layer simple unless this stronger policy mapping still fails.
