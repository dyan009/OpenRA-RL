# JEPA optimization completion review — 2026-11-30

## Verdict and scope

The data/baseline rebuild, configured budget training, three-seed **paired budget
analysis and the seed-7 no-latent diagnostic are complete** after the follow-up
fixes below. The report helpers now enforce seed identity, normalization
equality, exact episode/sample cells and actual optimizer steps. The no-latent
ablation did not improve structured prediction. Final holdout and planning
evidence remain absent; do not expand experiments without a new predeclared
hypothesis.

This review inspected source, saved reports, all twelve budget checkpoints and
their optimizer states, and 72 saved source files. It ran tests and in-memory
malformed-report probes, but did not launch training, collection or new model
evaluation, change executable code/dependencies, or stop existing jobs/services.
Existing datasets, checkpoints and historical JSON reports were not rewritten.
The running-job status below is a review snapshot, not a completion guarantee.

## Deliverables

| Deliverable | Reviewed status |
|---|---|
| Formal vehicle-v3 data | Saved acceptance passes `vehicle-v2` without override: 100 episodes, 104,794 transitions, 54 vehicle episodes, 85 factory episodes, 488 observed vehicle spawns, 50 natural terminals. Split IDs remain disjoint, 80/10/10. |
| Corrected baselines | Ridge and MLP seeds 0/1/2 share the exact 20,000-window, 80-episode training view, index digest `40e561846f10529101b46dc31e9b63b1aea92d6019927a716afefe0ad72452cf`. Baseline episode/sample cells align on val/test. |
| Original three-seed JEPA comparison | Reports and comparison exist. The positive structured A/B result and the absolute-error advantage of the MLP remain development evidence, not final generalization or planning evidence. |
| Rebuilt 2.5k and 10k training | All 12 optimizer states reach the expected 2,500/10,000 steps. All 72 saved source files match their recorded hashes, with one common six-file inventory and normalization signature. |
| Budget evaluation | All six val reports (2.5k/10k × seeds 7/17/27) exist, with one normalization, content digest, evaluator inventory, environment and 4,272 windows/10 episodes. |
| Paired budget summary | Complete after the metric fix: `v3b-budget-multiseed-val-v2.json`, three unique seeds, actual steps 2,500/10,000, and a fresh recomputation matched to each supplied per-seed comparison. |
| No-latent diagnostic | Complete for seed 7/val: both runs reached 10,000 actual steps; the comparison verifies only `aux_use_latent` changed. The ablation is worse at h4 open-loop action (+3.27%) and no-action (+1.44%); A/B gain -1.60 pp. |
| Final holdout | Protocol exists; `~/.openra-rl/datasets/jepa-holdout-v1` does not exist. No collection was started by this review. |
| Counterfactual/planning evidence | Still absent. |

The dataset acceptance and report content digest agree at
`3e69450d44f6c8ab6bd21da27d948775b7a542fdfd92ae93ce8b34b25b7dc813`.
This review did not rehash all episode payloads; agreement of saved fingerprints
is not a fresh integrity scan. The existing 20261130 archive manifest was
verified: 28 entries, no hash mismatches.

## Blocking reporting findings

### P0 — latent losses mislabeled as structured open-loop gains

`scripts/eval_jepa_ab.py:1050-1065` stores per-episode `action` and `noaction`
as **latent** losses, and stores the structured gain separately as
`aux_open_loop_gain`. However:

- `scripts/compare_jepa_budgets.py:145-151` derives its overall `open_loop`
  episode delta from those latent losses.
- `scripts/summarize_jepa_budgets.py:45-51` repeats the same error.

Moving this statistic out of the horizon rows did not fix its meaning. The
previous seed-7 claim of +22.18 percentage points, 10/10 positive, and its
bootstrap interval must not be cited as structured open-loop evidence. Raw
latent losses from independently trained models are not a common target scale.
The h1-h4 structured MSE calculations are separate and are not affected by this
particular bug.

Recalculation from `aux_open_loop_gain`, using the existing descriptive
2,000-iteration episode bootstrap (seed 0, one trained seed per comparison):

| Seed | Episode-equal gain change | Median paired change | Positive episodes | Descriptive 95% interval |
|---|---:|---:|---:|---:|
| 7 | +2.904 pp | +2.574 pp | 8/10 | [+0.768, +4.989] pp |
| 17 | +6.364 pp | +6.840 pp | 10/10 | [+4.675, +8.002] pp |

For seed 7, the median relative change in per-episode **absolute structured
open-loop error**, averaged over horizons, is -18.98% for action and -12.10%
for no-action, with 10/10 episodes improving for each model. These are distinct
from changes in A/B gains and are not h4-specific episode statistics.

### P0 — input validation does not support the claimed strictness

These were the findings at the review snapshot. In-memory probes using copies
of real reports reproduced all of the following; no authoritative report was
edited:

| Probe | Current behavior |
|---|---|
| Budget comparator: different normalization hashes | Accepts |
| Budget comparator: different seed IDs | Accepts |
| Budget comparator: different per-episode sample counts | Accepts |
| Budget aggregator: comparison inputs reversed relative to evaluation inputs | Accepts |
| Baseline summary: all content digests, training views and source inventories removed | Accepts |
| Baseline summary: different per-episode sample counts | Accepts |
| A/B summary: missing seed followed by a present seed | `AttributeError` from appending to `None` |
| A/B summary: duplicate seed or different per-episode sample counts | Accepts |

The budget comparator reads configured `max_steps` from live metadata, not a
frozen proof of actual optimizer steps. The aggregator trusts supplied
comparisons instead of proving that they match the supplied evaluations.
Required fixes include unique non-null seed identities, matching action and
no-action seeds, exact split/episode/sample/horizon cells, mandatory complete
provenance, normalization equality, verified actual steps, and explicit
comparison-to-input identity. Validate all cells before constructing the
episode-by-seed matrix. Never silently drop missing cells or infer seed identity
solely from list order.

Actual inspected baseline cells and completed 10k reports align. These probes
showed missing safeguards, not that every existing numerical result was wrong.

Resolution (later on 2026-11-30): the budget comparator now reads structured
`aux_open_loop_gain`, verifies normalization, seed identity, episode/sample
cells, horizon counts and actual optimizer steps, and the aggregator recomputes
each supplied comparison before aggregation. The baseline and A/B summaries now
require content/view/source provenance and aligned cells. Regression tests cover
the malformed-input probes, and the focused JEPA suite reports **51 passed**.

## Quantitative conclusions that survive the audit

For 10k, validation only, mean and sample SD across seeds 7/17/27:

| Horizon | Action structured MSE | Action/no-action gain |
|---|---:|---:|
| h1 | 0.015447 ± 0.000018 | +3.993% ± 0.280 pp |
| h2 | 0.024289 ± 0.000072 | +11.526% ± 0.346 pp |
| h3 | 0.032436 ± 0.000185 | +12.290% ± 0.354 pp |
| h4 | 0.039828 ± 0.000326 | +11.430% ± 0.236 pp |

Overall structured A/B gain is +10.751% ± 0.296 pp. This is an average of
seed-level global loss-ratio gains, not the episode-equal gain.

Val h4 action MSE: 10k JEPA 0.039828, ridge 0.040778, MLP 0.027161. JEPA is
about 2.33% lower than ridge but 46.64% higher than MLP. These are matched
evaluation targets, not equal-compute or architecture-only comparisons. The
optimization budget matters, but superiority over the simple MLP remains
unestablished.

Corrected three-seed budget result (`v3b-budget-multiseed-val-v2.json`):
absolute open-loop error falls at every horizon for both models in all seeds,
with h4 action -13.47% ± 1.12% and no-action -8.03% ± 1.56%. The h4 A/B gain
rises +5.86 -> +11.43 percentage points. Overall per-episode structured gain
delta is +5.27 pp (10/10 episode means positive; descriptive bootstrap
[+2.67, +7.59] pp), and per-episode absolute error improves 10/10 for both
models. h1's A/B ratio falls -0.91 pp while remaining positive; this is a
ratio/absolute-error distinction, not a collapsed action effect.

No-latent ablation (seed 7, val only) did not improve the structured aux head.
h4 open-loop error rose 3.27% for action and 1.44% for no-action; the A/B gain
fell 1.60 pp. Overall per-episode open-loop gain changed -0.90 pp (2/10
positive; descriptive bootstrap [-2.06, +0.11] pp), and per-episode absolute
error worsened for both models. The direct head was mixed and flat at h4. This
does not support a latent-bottleneck hypothesis and should not be promoted to
more seeds. See `jepa-single-factor-latent-v1.md`.

Both budgets request warmup 500, but the trainer clamps effective warmup to
250 at 2.5k and 500 at 10k. The experiment changes budget **and effective
schedule**, not just training duration. The runs reach approximately 1.75 and
7 epochs, respectively; `--epochs 8` is a configured upper bound.

## Fresh regression results

- `openrarl`: JEPA training/evaluation/report tests — **51 passed**.
- `openra`: collection/recording tests — **29 passed**.
- `openra`: full suite — **683 passed, 12 failed, 2 skipped**, exit 1. All 12
  failures show the existing `mcp.server.fastmcp` / MCP 2.x import incompatibility.

Passing the focused suite covers the malformed-input probes; the full
repository suite remains red only because of the MCP 2.x import incompatibility.
No dependency change or service restart is part of closing the JEPA audit.

## Bounded next sequence

1. **Reporting — complete.** The structured metric and shared validation were
   fixed, malformed-input regression tests were added, and superseded reports
   were preserved. Keep executable source frozen while existing jobs run.
2. **Budget experiment — complete.** Seed-27 finished with exit 0; versioned
   `v3b-*-v2` per-seed comparisons and the three-seed paired summary were
   generated. Historical JSONs are retained. Percentage changes and
   percentage-point gain changes are labelled separately.
3. **No-latent diagnostic — complete.** Both runs reached 10,000 actual steps
   and the dedicated comparator verified that only `aux_use_latent` changed.
   The ablation was worse on the primary open-loop endpoint, so it is not
   promoted. Do not overinterpret one seed: the flag also changes head
   parameterization and gradient flow.
4. **No further experiment launched.** The predeclared next candidate is
   direct-head loss interference (`--direct-weight 0`), but it is a separate
   hypothesis and needs its own predeclared analysis. Keep final evidence
   untouched: no new collection or planning run now.
5. **Freeze model and tested analysis choices before the 100-game holdout.**
   Snapshot/restore determinism and same-state action-ranking tests remain a
   separate infrastructure milestone, not evidence supplied by offline MSE.
