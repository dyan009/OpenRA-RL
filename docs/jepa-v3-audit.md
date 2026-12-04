# Vehicle-v3 completion review

> Follow-up audit, 2026-11-30: see
> [jepa-optimization-review-20261130.md](jepa-optimization-review-20261130.md).
> Budget training, the corrected three-seed paired analysis and the seed-7
> no-latent ablation are complete. The metric/validation bugs found during
> review were fixed with regression tests; final-holdout and planning evidence
> remain pending.

Reviewed on 2026-11-29 against local artifacts, current source, saved source
copies and fresh tests. No new collection, training, uploads, service changes,
checkpoint replacement or authoritative dataset changes were performed.

## Verdict

The configured vehicle-v3 data/training/offline-evaluation milestone is
substantially complete. Acceptance is conditional at the research-evidence
level: positive within-dataset action-conditioned prediction is supported;
superiority over simple baselines, causal action effects, convergence,
independent reproducibility and planning readiness are not established.

| Deliverable | Status | Evidence / limitation |
|---|---|---|
| Formal v3 collection | Complete | 100 episodes, 104,794 transitions; acceptance passes without override |
| Data integrity today | Pass | Full episode-content fingerprint rechecked; no training-validation errors |
| Split manifests | Pass | 80/10/10 episode IDs, no overlaps; not a claim of independent maps/policies |
| Six JEPA training runs | Budget complete | All reach 2,500 steps; 2 metric records, approximately 1.75 epochs, not eight |
| Saved source agreement | Pass, limited scope | All 36 saved source files match their recorded hashes; six-file inventories agree |
| Three-seed evaluation | Complete | 4,272 val and 5,673 test windows per seed; all ten episodes and counts align |
| Ridge and three MLP runs | Remeasured | New `v3b-*` reports use one exact 20,000-window view over all 80 training episodes |
| Consolidated comparison | Complete | `v3b-direct-comparison-v2.json` uses 3 JEPA + 3 MLP seeds with no protocol mismatch |
| MLP multiseed summary | Complete | `v3b-baselines-multiseed-v2.json` records content/source/view fingerprints and crossed episode/seed inference |
| Budget / no-latent diagnostics | Complete for declared scope | Three-seed 10k budget and one-seed no-latent val comparisons pass actual-step, seed, content and cell checks; no-latent is not promoted |
| Focused regressions | Pass | 51 JEPA + 29 collection/recording tests |
| Full openra regression | Fails | Fresh result: 683 passed, 12 failed, 2 skipped; failures show the FastMCP/MCP 2.x import incompatibility |
| Untouched final holdout | Missing | v3 test has already been examined |
| Counterfactual / closed-loop validation | Missing | No validated snapshot/restore branching or planner evaluation |

## What the numbers establish

- Test open-loop action-vs-independent-noaction gain is +6.17% mean across
  three seeds (sample SD 0.97 percentage points). This is not +8.63% with an
  alternative confidence interval: +8.63% is the episode-equal mean of gains.
- The episode-equal test open-loop mean has a descriptive crossed episode/seed
  bootstrap interval [+6.04%, +12.06%]; 10/10 episode means are positive after
  averaging across seeds. Ten episodes do not become thirty independent games.
- Direct val has a seed-level Student-t interval crossing zero, but its
  episode-equal crossed-bootstrap interval is positive. Specify the estimand
  and interval method rather than saying simply "the interval includes zero."
- Action gains are relative to each model family's own no-action control. A
  larger gain alone does not establish better absolute prediction. Here the
  absolute errors also favor ridge/MLP on the common normalized targets:

| Test h4 | Action-conditioned structured MSE |
|---|---:|
| JEPA open-loop, mean of seeds 7/17/27 | 0.04306 |
| JEPA direct, mean of seeds 7/17/27 | 0.04674 |
| Ridge | 0.03842 |
| MLP, mean of seeds 0/1/2 | 0.02830 |

The corrected three-seed MLP is stronger than JEPA in absolute test h4 error
(0.02830 versus 0.04306 open-loop), but its h4 action gain is not uniform across
episodes: seed-level +15.94% ±1.01%, episode-equal +8.41%, crossed-bootstrap
[-0.86%, +16.63%]. A large seed-level gain is therefore not by itself evidence
of a per-game benefit.

Production has the clearest group-level predictive gain; combat does not show
a meaningful positive group result. Recorded future commands were not
randomized interventions, and observed spawns are not verified production
completions. h1-h4 are variable-dt recorded transitions, not demonstrated
long-term strategic forecasting.

## Follow-up v3b measurement

The `v3b` reports rebuild the comparison with exact 20,000-window baseline
selection over all 80 training episodes, complete content fingerprints,
evaluator/baseline source hashes and environment snapshots. The three JEPA and
three MLP reports share the evaluation protocol; the summaries pass
`source_frozen=true`, evaluator consistency and environment consistency.

Test action gain by horizon:

| Model | h1 | h2 | h3 | h4 | Test h4 MSE |
|---|---:|---:|---:|---:|---:|
| JEPA open-loop | +5.24% | +7.16% | +6.33% | +5.78% | 0.04306 |
| JEPA direct | +3.60% | +5.62% | +1.62% | +0.68% | 0.04674 |
| Ridge dt-matched | +2.85% | +10.22% | +12.83% | +12.93% | 0.03842 |
| MLP dt-matched, 3 seeds | +4.09% | +13.02% | +14.78% | +15.94% | 0.02830 |

The MLP h4 seed-level gain is +15.94% ±1.01%, but the episode-equal mean is
+8.41% with a crossed-bootstrap interval of [-0.86%, +16.63%]. All seeds are
positive at the seed level; the per-episode uncertainty is wider.

### Budget diagnosis

All twelve rebuilt runs reached their configured optimizer steps under one
source inventory and one normalization signature. Three-seed validation results
(mean ± sample SD; A/B changes are percentage points):

| Horizon | Action MSE change | No-action MSE change | A/B gain, short -> long |
|---|---:|---:|---:|
| h1 | -25.04% ± 1.82% | -25.74% ± 2.61% | +4.91 -> +3.99 pp |
| h2 | -16.08% ± 1.49% | -11.95% ± 2.58% | +7.19 -> +11.53 pp |
| h3 | -14.33% ± 1.12% | -8.45% ± 1.95% | +6.27 -> +12.29 pp |
| h4 | -13.47% ± 1.12% | -8.03% ± 1.56% | +5.86 -> +11.43 pp |

h1 A/B declines because the no-action model improves slightly more; it remains
positive. Overall per-episode structured gain rises +5.27 pp (10/10 episode
means positive; descriptive bootstrap [+2.67, +7.59] pp). Per-episode absolute
error falls for action (-20.67% mean, 10/10 improved) and no-action (-15.82%,
10/10). This satisfies the predeclared promotion rule, with the caveat that the
effective warmup also changes (250 versus 500). See
`jepa-budget-experiment-v1.md` for the full result and the corrected metric bug.

### No-latent diagnostic

Seed 7, val only: removing latent input from the aux head did not improve
structured prediction. h4 open-loop action error rose 3.27% and no-action 1.44%;
the A/B gain fell 1.60 pp. Overall per-episode open-loop gain changed -0.90 pp
(2/10 episode means positive; descriptive bootstrap [-2.06, +0.11] pp), and
per-episode absolute error worsened for both models. The direct head was mixed
and flat at h4. This does not support a latent bottleneck hypothesis; do not
promote the ablation to other seeds. Corrected comparison:
`v3b-nolatent-vs-baseline-s7-val.json`.


## Follow-up improvements and remaining caveats

- JEPA, ridge and MLP reports now record the complete episode-content SHA-256,
  not only five manifest hashes.
- Baseline selection is deterministic, exact-cap, episode/phase-stratified
  across all 80 training episodes, and recorded by index digest. The old
  35/80 prefix view is historical.
- `min_command_transitions` is passed from the checkpoint to baseline datasets
  and can be overridden explicitly; a regression test covers both paths.
- The evaluator records evaluator/baseline source hashes plus Python, torch,
  CUDA, git commit/dirty state and a code-only diff hash.
- Per-episode rows carry explicit seed IDs. The A/B, baseline, budget and
  JEPA/baseline comparison helpers now reject missing or duplicate seeds and
  mismatched episode/sample cells; the budget path also verifies actual
  optimizer steps from checkpoint state, not configured `max_steps` alone.
- Shuffled-action diagnostics now cover teacher, open-loop and direct outputs
  with `dt` held fixed.
- Per-episode metrics are accumulated in one full-split forward pass; the old
  per-episode re-evaluation was removed.

## Remaining audit gaps

1. `source_frozen=true` still means agreement of six recorded source files, not
   an immutable execution environment. The environment snapshot is provenance,
   not a lockfile. A dependency/build manifest for the engine and Python stack
   is still missing.
2. The reports attest current content and source hashes, but cannot prove that
   no file changed during a historical run. Preserve run directories and avoid
   rewriting old evidence.
3. Baseline source hashes and exact training views are now recorded, but ridge
   and MLP still differ from JEPA in compute, representation and checkpoint
   selection. Do not call the comparison architecture-only or equal-budget.
4. The final holdout is predeclared but not collected or opened.
5. Counterfactual same-state branching and planning validation remain absent.
6. The known MCP 2.x test failures are separate from the JEPA result.

## Recommended next sequence

### P0: Reporting and provenance — complete

The baseline, A/B, budget and ablation helpers now validate explicit seed
identity, normalization, content fingerprint, training view, episode/sample
cells and actual optimizer steps where applicable. Regression tests cover the
malformed-input probes. Historical JSONs remain preserved. The full repository
suite is still red only because of the separate MCP 2.x import incompatibility.

### P1: Optimization diagnosis — complete for the predeclared factors

The 2,500 versus 10,000-step experiment improved absolute val error for both
action and no-action models across all three seeds; h2-h4 A/B gains rose. The
seed-7 no-latent ablation did not improve the structured head and is not
promoted. These are development-validation results, not a new architecture.

The next single-factor candidate is direct-head loss interference
(`--direct-weight 0`). Do not launch it automatically: predeclare the endpoint
and promotion rule first, and use absolute structured error against the matched
MLP/ridge, not A/B gain alone. Do not repeatedly consult the inspected test
split to choose a model.

### P2: Reserve final evidence; develop counterfactual infrastructure separately

The fresh holdout protocol is predeclared in `jepa-holdout-protocol-v1.md` but
not collected or opened. Open it only after model and analysis choices are
frozen. Snapshot/restore is counterfactual-test infrastructure and need not wait
for the holdout; a small determinism/branching prototype does not justify a
large closed-loop planner experiment. Test action ranking on same-state branches
before claiming planning value.

## Evidence location

- Run artifacts: `/home/aaron/.openra-rl/runs/v3b-*` and preserved historical
  `/home/aaron/.openra-rl/runs/v3-*`.
- Follow-up evidence: `/home/aaron/.openra-rl/audits/20261130/`, including
  corrected budget/no-latent JSONs, logs and `sha256.json`.
- Earlier review: `/home/aaron/.openra-rl/audits/v3-completion-review-20261129T151528Z/`.
- Main audit record: `checks.json` in that directory. Existing dated audit
  summaries and all datasets/checkpoints remain preserved.
