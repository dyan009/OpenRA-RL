# JEPA budget experiment v1

Status at the 2026-11-30 completion review: **training and three-seed validation
analysis complete**. This experiment diagnoses whether the vehicle-v3 direct
model is under-trained at the current 2,500-step cap. It uses train/validation
only; the inspected v3 test split is not an endpoint.

## Fixed comparison

| Item | Value |
|---|---|
| Development seed | 7 |
| Data | `~/.openra-rl/datasets/jepa-vehicle-v3` |
| Short run | Existing `jepa-v3-direct-{action,noaction}-s7` at 2,500 steps |
| Long run | New `jepa-v3-budget10k-{action,noaction}-s7` at 10,000 steps |
| Architecture/loss | Unchanged direct head, aux weight 1, direct weight 1, online target |
| Sequence / image | 4 / 96 |
| Batch size | 32 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.05, warmup 500 |
| Schedule | Cosine over the configured `--max-steps` budget |
| Grounding | `initial`, open-loop probability 0.25 |
| Normalization | Fixed `--normalization-seed 0` |
| Probe | Disabled (`--no-probe`) to avoid touching the test split |
| Validation | `val` only |

The requested warmup is 500 in both runs, but the trainer clamps its effective
value to 250 for 2,500 steps and 500 for 10,000 steps. Interpret this as a
budget/schedule experiment, not a pure duration-only comparison.

The long run changes only the optimization budget/schedule horizon. It is not a
resume of the old run: the 2,500-step cosine schedule already ended at LR zero.
No data, architecture, loss weight, augmentation or normalization change is
allowed in this comparison.

The historical `jepa-v3-direct-*` pair is preserved. Because follow-up reporting
work changed `reporting.py`, a matched `jepa-v3-budget2.5k-*` pair was rerun
under the same source inventory as the 10,000-step pair. The rebuilt action run
reproduced the historical validation losses exactly; the budget comparison uses
the rebuilt pair so that only the step budget/schedule differs.

## Exact long-run command

```bash
COMMON="--data ~/.openra-rl/datasets/jepa-vehicle-v3 --epochs 8 \
  --batch-size 32 --seq-len 4 --image-size 96 --frame-stride 1 \
  --visibility-mode conservative --require-commands \
  --min-command-transitions 0 --action-context-mode initial \
  --open-loop-prob 0.25 --direct-weight 1.0 --aux-weight 1.0 \
  --target-mode online --lr 1e-4 --weight-decay 0.05 --warmup-steps 500 \
  --embed-dim 128 --width 32 --var-weight 0.1 --cov-weight 0.004 \
  --max-steps 10000 --normalization-seed 0 --seed 7 --no-probe"
python scripts/train_jepa.py $COMMON \
  --output ~/.openra-rl/runs/jepa-v3-budget10k-action-s7
python scripts/train_jepa.py $COMMON --zero-actions \
  --output ~/.openra-rl/runs/jepa-v3-budget10k-noaction-s7
```

These arguments are equivalent to the v3 direct runs except for `--max-steps`
and the output paths. The training code and data fingerprints must be recorded;
if they differ from the short runs, the comparison is invalid.

## Predeclared readout

Evaluate both pairs on `val` only with the current evaluator, initial grounding,
commands required, `seq_len=4`, `image_size=96`, conservative visibility,
`frame_stride=1`, and the same shuffle seed.

Primary readout:

- absolute structured open-loop MSE at h1-h4 for action and no-action models;
- initial-state persistence MSE;
- action-vs-independent-noaction gain at each horizon;
- per-episode gain distribution and crossed seed/episode bootstrap (one seed
  here, so the interval is episode-only and descriptive).

Secondary readout:

- direct-head absolute MSE and A/B gain;
- production/economy versus combat target groups;
- shuffled-command open-loop/direct diagnostics with dt fixed.

## Decision rule

Promote the 10,000-step budget to seeds 17/27 only if:

1. absolute open-loop validation MSE improves at h4 for **both** action and
   no-action models, not merely the A/B ratio;
2. the action A/B gain does not collapse at h1-h4;
3. the improvement is visible in per-episode medians, not only a few large
   episodes.

If absolute error does not improve, more steps are not the main bottleneck.
The next single-factor test should target representation/loss interference (for
example direct-head competition or aux latent input), not another budget
increase. A negative result is preserved and reported.

No result from this experiment is a final generalization or planning claim.

## Result (three seeds, val only)

All twelve training runs reached their configured optimizer steps (2,500 or
10,000), share one six-file source inventory and one normalization signature,
and the rebuilt 2,500-step runs reproduce the historical validation losses.
The comparison below uses `v3b-budget-*-val-v2` reports and corrected helpers
that verify actual optimizer steps, seed identity and exact episode/sample
cells.

Absolute open-loop MSE, mean and sample SD across seeds 7/17/27:

| Horizon | Action MSE change | No-action MSE change | A/B gain, short -> long | Seeds with A/B increase |
|---|---:|---:|---:|---:|
| h1 | -25.04% ± 1.82% | -25.74% ± 2.61% | +4.91 -> +3.99 pp | 1/3 |
| h2 | -16.08% ± 1.49% | -11.95% ± 2.58% | +7.19 -> +11.53 pp | 3/3 |
| h3 | -14.33% ± 1.12% | -8.45% ± 1.95% | +6.27 -> +12.29 pp | 3/3 |
| h4 | -13.47% ± 1.12% | -8.03% ± 1.56% | +5.86 -> +11.43 pp | 3/3 |

All MSE changes are negative (lower error) for every seed at every horizon.
The h1 A/B change is -0.91 ± 1.09 percentage points and only 1/3 seeds improve
the ratio, because the no-action model improves slightly more there. It remains
positive in absolute terms, so this is a ratio decline, not a collapse of action
conditioning.

Overall per-episode structured gain change is **+5.27 percentage points**,
with 10/10 episode means positive and a crossed seed/episode descriptive
bootstrap interval of [+2.67, +7.59] pp. Per-episode absolute structured error
falls for both models: action -20.67% mean (10/10 improved) and no-action
-15.82% (10/10 improved). These are overall episode statistics, not
horizon-specific values.

The predeclared promotion rule is satisfied for the long budget:

1. h4 absolute error improves for both action and no-action models in 3/3 seeds;
2. h2-h4 A/B gains rise in 3/3 seeds, while h1's ratio declines but stays
   positive;
3. per-episode absolute error improves in all ten episodes for both models.

Corrected artifacts: `v3b-budget-comparison-s{7,17,27}-val-v2.json` and
`v3b-budget-multiseed-val-v2.json`. The historical comparison JSONs are retained
and are not the basis of this table.

This is development-validation evidence, not a final holdout result. It also
changes the effective warmup schedule (250 at 2.5k versus 500 at 10k), not only
the number of optimizer steps.

Audit correction, 2026-11-30: the previously reported +22.18 percentage points,
10/10 positive overall open-loop delta was computed from latent losses
mislabeled as structured open-loop losses. It is not valid evidence for this
endpoint. The corrected value is +2.90 pp for seed 7 (8/10 positive) and +5.27
pp across three seeds. Historical JSONs are preserved; corrected helpers and
regression tests now enforce the structured metric and input alignment. See
[the follow-up review](jepa-optimization-review-20261130.md).

