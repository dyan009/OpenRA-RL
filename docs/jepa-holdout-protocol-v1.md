# JEPA final holdout protocol v1

Status: **predeclared, not collected**. This document fixes the final-evaluation
plan before any holdout game is run. It does not authorize training on the
holdout or tuning from holdout outcomes.

## Purpose

The existing `jepa-vehicle-v3` test split has been inspected repeatedly during
development. It is a development reference, not a blind final test. This
protocol defines one untouched batch for a final, pre-specified evaluation of a
frozen model family and analysis pipeline.

## Data reservation

| Item | Predeclared value |
|---|---|
| Output directory | `~/.openra-rl/datasets/jepa-holdout-v1` |
| Collection seed | `20261224` |
| Episodes | 100 |
| Maps | `singles.oramap`, `ore-gardens.oramap`, `sudden-death.oramap` |
| Opponents | 80% `rush`, 20% `beginner` |
| Policies | vehicle_push 35%, balanced 20%, defensive 15%, exploration 15%, infantry_rush 15% |
| Tick / transition cap | 40,000 ticks / 1,600 transitions per episode |
| Retry limit | 2 |
| Workers | 3 |
| Coverage profile | `vehicle-v2` (unchanged) |

The seed is disjoint from the v3 seed (`20261211`) and from inspected pilots.
The task manifest must be written before execution and hashed. Do not replace
individual tasks after seeing model results. Technical retries follow the
existing task-status semantics; completed episodes are not filtered by outcome.

Disk headroom must be checked before collection. The v3 batch occupies about
21 GiB; a 100-episode holdout is expected to need comparable space. Collection
must stop before crossing the configured free-space reserve.

## Acceptance is fixed before modeling

The batch is eligible for final evaluation only if:

- integrity errors are zero and the validation report is training-ready against
  the declared `vehicle-v2` profile;
- 100 episodes, at least 20 vehicle episodes, at least 30 war-factory episodes,
  at least 100 observed vehicle spawns, and at least 30 natural-terminal
  episodes are present;
- the task manifest and complete episode-content fingerprint are recorded.

These are the existing formal gates, not holdout-specific relaxations. If the
batch fails coverage, preserve it as a failed batch, publish the failure, and
collect a replacement batch with a **new predeclared seed** without running any
model on the failed batch. Do not lower a gate or append only favorable games.

## Split and blinding rules

- All 100 holdout episodes are evaluation-only. They are not added to training,
  validation, normalization fitting, early stopping, baseline fitting, or model
  selection.
- Do not inspect holdout model outcomes until the checkpoint set, baseline
  configuration, primary metrics, and analysis code are frozen.
- Before unblinding, record SHA-256 hashes of the checkpoints, normalization
  arrays, split/holdout manifests, evaluator, baseline, comparator, summarizer
  and this protocol. A changed analysis script requires a documented amendment
  before unblinding.
- Evaluate all predeclared training seeds. Do not select the best seed on v3 or
  holdout results; report every seed and the seed-level distribution.
- Architecture/loss/hyperparameter choices must be made on train/validation
  data only. The holdout is opened once for the selected model family.

## Primary analysis

The primary endpoint is **absolute structured prediction error** on the common
normalized target vector, because action-vs-no-action gain alone can make a
worse predictor look better. Report both absolute error and action gain.

Predeclared comparisons at horizons h1-h4:

1. JEPA open-loop action model versus its independent no-action control;
2. JEPA direct action model versus its independent no-action control;
3. JEPA open-loop and direct absolute error versus matched ridge and MLP
   baselines;
4. initial-state persistence and step-wise persistence as information
   references, clearly separated.

For each comparison report:

- sample-weighted mean squared error over all holdout windows;
- episode-equal mean and sample-weighted mean of per-episode gains, labelled
  separately;
- crossed episode/seed bootstrap interval with explicit seed IDs;
- seed-level mean, sample standard deviation and Student-t interval;
- target-group results, especially production/economy versus combat.

The crossed bootstrap is descriptive. One hundred episodes are still one
dataset, not a guarantee of external validity across maps, opponents or engine
versions. Do not describe an interval as a population confidence guarantee.

## Baselines and compute matching

Ridge and MLP receive the same initial structured state, command sequence,
normalization, sequence length, image size, visibility mode, frame stride and
command threshold as JEPA. Their training subset must be exact, deterministic,
episode-stratified across the full training split, and recorded by digest. If
compute or representation differs, state that explicitly; do not call the
comparison architecture-only or equal-budget.

## Decision rule

The final report may claim an action-conditioned predictive advantage only if:

- the action model beats its independent no-action control on the predeclared
  primary endpoint with the uncertainty method reported;
- the direction is consistent across all predeclared seeds;
- the result is not explained solely by target groups with no action relevance;
- absolute error and baseline comparisons are reported, including cases where
  JEPA is worse.

No holdout result authorizes planning, snapshot/restore branching, or policy
deployment by itself. Counterfactual action ranking requires a separate
same-state branch test.

## Amendment log

| Date | Change | Reason |
|---|---|---|
| 2026-11-29 | Initial predeclaration | Separate final evidence from the inspected v3 test |
