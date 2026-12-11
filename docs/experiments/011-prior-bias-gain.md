# Experiment 011: Prior-Bias Gain

Status: completed

Date: 2026-03-31

## Belief

Experiment 010 confirmed that we are changing the right part of the model (mobilization policy), but not strongly enough.

The next clean step is to increase how strongly the same prior template maps into a regime bias scalar, instead of adding new latent states or additional observation-side terms.

## Action

Increase the gain in the prior-to-regime mapping.

Current intervention:

- keep the same bias formula inputs (`expected_energy`, `expected_reward`, `expected_fatigue`)
- apply asymmetric gain to the resulting bias:
- stronger gain for depressed-like negative bias
- moderate gain for manic-like positive bias
- keep the rest of the model structure unchanged

## Expected

If this works:

- depressed should separate from healthy on output and felt energy from the same starting body
- manic should pull further above healthy in short-run mobilization and reward
- downstream capacity divergence should become clearer without adding structural complexity

## Observed

The gain increase did not improve separation. It backfired for depression.

Current 48-step summaries:

- healthy: `felt_peak ~= 0.716`, `energy_peak ~= 0.259`, `capacity 1.000 -> 0.900`
- depressed: `felt_peak ~= 1.017`, `energy_peak ~= 0.316`, `capacity 1.000 -> 0.728`
- manic: `felt_peak ~= 0.947`, `energy_peak ~= 0.342`, `capacity 1.000 -> 1.007`

What failed:

- depressed became even more mobilized instead of less
- depressed output exceeded healthy, opposite of the target
- mania improved only modestly while depressed moved in the wrong direction

Interpretation:

- globally amplifying prior-to-bias mapping is too blunt
- we need a direct depressed brake in activation policy, not just stronger bias magnitude

## Figure

![Experiment 011 figure](assets/011-prior-bias-gain.png)

## Update

Negative result. The experiment clarified what not to do.

The next step should revert this global gain and apply targeted depression-side inhibition in policy parameters.

## Next

1. Revert global bias gain.
2. Add stronger direct depressed inhibition in activation policy terms.
