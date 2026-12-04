# Single-factor latent-input experiment v1

Status at the 2026-11-30 completion review: **complete for seed 7, validation
only**. Both runs reached 10,000 optimizer steps; this is a development
diagnostic, not a final model comparison. The original plan below was
predeclared.

## Question

The JEPA structured head currently receives `[latent, action, structured_state]`.
The matched MLP receives only `[structured_state, action, dt]` and predicts the
next structured state more accurately. Is the latent input helping, or is it a
bottleneck/noise source for structured prediction?

## Fixed comparison

| Item | Value |
|---|---|
| Development seed | 7 |
| Training budget | 10,000 steps (promoted budget) |
| Data | `~/.openra-rl/datasets/jepa-vehicle-v3` |
| Baseline | `jepa-v3-budget10k-{action,noaction}-s7` |
| Ablation | Same runs with `--no-aux-use-latent` |
| Endpoint | Validation only; test is not inspected |
| Other settings | Identical to the budget experiment |

The ablation removes only the latent vector from the structured aux head. The
spatial encoder, VICReg objective, latent predictor, direct head and action
encoder remain. This tests whether the latent representation is useful for the
structured prediction objective; it does not remove the JEPA world model.

Audit qualification: this also changes head parameterization and gradient flow.
A single-seed result can motivate a design hypothesis, but cannot prove that a
latent bottleneck is the cause of the gap or that latent learning is useless.
Keep the decision rules below as development heuristics, not causal conclusions.

## Readout and decision

Report absolute open-loop MSE and action A/B gain at h1-h4, direct-head metrics,
per-episode gains, and target groups. Compare against the 10,000-step baseline.

- If the no-latent aux head lowers absolute h4 error without collapsing the A/B
  gain, the latent bottleneck is limiting structured prediction. The next design
  should use a hybrid/structured path and report that the JEPA latent is not the
  source of the gain.
- If it does not improve, latent input is not the main bottleneck. Test
  direct-head loss interference next by setting `--direct-weight 0`.
- Do not select a design from test outcomes. Promote only to seed 17/27 after a
  val improvement.

## Result (seed 7, val only)

The comparison passed the architecture check: both action/no-action pairs used
10,000 actual optimizer steps, one normalization/content fingerprint, and run
arguments differing only in `aux_use_latent: True -> False`. The forward
evaluator sources also match.

Absolute open-loop val MSE, baseline (latent input) -> no-latent ablation:

| Horizon | Action change | No-action change | A/B gain, baseline -> ablation |
|---|---:|---:|---:|
| h1 | +0.88% | +0.36% | +3.73 -> +3.24 pp |
| h2 | +2.11% | +0.65% | +11.17 -> +9.88 pp |
| h3 | +2.61% | +0.93% | +11.91 -> +10.44 pp |
| h4 | +3.27% | +1.44% | +11.16 -> +9.55 pp |

Positive MSE changes mean the no-latent model is worse. The h4 open-loop A/B
gain falls 1.60 percentage points, and the overall per-episode open-loop gain
change is -0.90 pp (2/10 episode means positive; descriptive bootstrap
[-2.06, +0.11] pp). Per-episode absolute open-loop error is worse for action
(+2.08% mean, 2/10 improved) and no-action (+1.05%, 2/10 improved). The direct
head is mixed and essentially flat at h4 (action -0.10%, no-action +0.65%;
A/B gain +0.72 pp), so it does not rescue the structured open-loop result.

Target groups are not uniformly worse, but the largest degradations are in
production (+8.51% absolute action error, A/B gain -3.31 pp) and own buildings
(+4.47%, gain -11.91 pp); enemy units improve slightly. There is no group-wide
pattern supporting latent removal as a general fix.

**Conclusion:** this seed/val experiment does **not** show that removing the
latent input from the structured aux head improves structured prediction. The
latent is not the main bottleneck under this comparison. This is single-seed
evidence, not proof that the latent is causally useless; the flag also changes
head parameterization and gradient flow. Do not promote the ablation to seeds
17/27. The predeclared next single-factor candidate is direct-head loss
interference (`--direct-weight 0`), but that is a separate experiment and is
not authorized by this result alone.


- Training: `~/.openra-rl/runs/jepa-v3-nolatent10k-{action,noaction}-s7`
- Baseline validation: `~/.openra-rl/runs/v3b-budget10k-s7-val-eval.json`
- Ablation validation: `~/.openra-rl/runs/v3b-nolatent10k-s7-val-eval.json`
- Comparison: `~/.openra-rl/runs/v3b-nolatent-vs-baseline-s7-val.json`
- Comparator: `scripts/compare_jepa_ablations.py`, which verifies equal actual
  optimizer steps and that the action/no-action run arguments differ only in
  `aux_use_latent`.
