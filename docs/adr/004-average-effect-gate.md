# ADR 004: Use the average effect to set expectations and to decide when no model is found, not as a hard stop

**Status:** Accepted

## Context

A common rule of thumb says heterogeneity is a second-order signal: if a campaign's average effect (ATE) can't be told apart from zero, segment-level effects can't be either, so modelling should stop. That rule would be cheap and easy to explain. It needs testing, though, because email effects are often *concentrated*: a small persuadable segment responds and everyone else doesn't. A strong effect on 15% of customers can average out to something no test detects.

A test that finds nothing also needs to turn into an action. "The CIs include 0" isn't an action. Send to everyone, to no one, or rerun the test differently are actions.

## Decision

1. **Report the ATE, its z score and the minimum detectable effect** (two-sided 5%, 80% power) per campaign and outcome (`gate.assess`).
2. **Don't stop on a weak ATE.** The backtest below found usable uplift models in 5 of 25 runs with a real effect but z < 1. A hard stop at z < 1.96 would have thrown away 14 real detections. Whether there is signal is decided by the adjusted evaluation in ADR 003, which produced 1 false winner in the backtest's 30 no-effect runs.
3. **z ≥ `Z_STRONG` = 4 means a model is expected.** Every backtest run at or above it had signal (19 of 19). If the evaluation then finds nothing, the decision is still `send_all` (the effect is real), and the explanation adds that segments were expected, so the features are worth checking. The effect may also simply be uniform: the `mixed_sign` scenario has z above 4 and no segments at all, which is why this is a note and not a separate decision.
4. **Decide from the ATE when no model is found** (`gate.decide`):
   - significantly positive → `send_all`
   - significantly negative → `send_none`
   - otherwise → `inconclusive`, with the MDE and concrete next steps (longer outcome window, more frequent outcome, larger test)
5. **Flag campaigns whose significant effects have opposite signs** (`inconsistent`): decide per campaign and don't pool them (ADR 005).

## Consequences

- **The gate saves no compute.** Evaluation always runs. What the gate adds is an expectation to check the evaluation against, plus an action when nothing is found.
- **`Z_STRONG` = 4 is an assumption backed by a small backtest:** 19 runs, one synthetic effect shape. The precision estimate is "19 of 19", not a measured 100%. A dataset whose effect is spread evenly, rather than concentrated, would change the picture.
- **Signal found at low z is weaker but real.** Mean true top-decile capture when signal was found: 0.55–0.57 for z < 1.96, 0.71–0.89 for z ≥ 1.96.
- **The MDE explains "inconclusive" in the marketer's units:** "this test detects 0.4 pp or more".

## Evidence

`scripts/backtest_gate.py` (`just backtest`): single synthetic campaigns of 5k, 10k, 20k, 40k and 80k customers × effect scale 0, 0.5, 1 and 2 × 3 seeds × 2 outcomes = 120 runs. "Signal found" uses the ADR 003 verdict with S and causal forest, out of fold, with the adjusted treatment-permutation signal test.

| z_bin       |   runs |   no_effect_runs |   signal_found |   true_capture_when_found |
|:------------|-------:|-----------------:|---------------:|--------------------------:|
| [-inf, 1.0) |  51.00 |            26.00 |           0.12 |                      0.55 |
| [1.0, 1.96) |  24.00 |             4.00 |           0.38 |                      0.57 |
| [1.96, 3.0) |  13.00 |             0.00 |           0.69 |                      0.71 |
| [3.0, 4.0)  |  13.00 |             0.00 |           0.85 |                      0.77 |
| [4.0, 5.0)  |   3.00 |             0.00 |           1.00 |                      0.76 |
| [5.0, inf)  |  16.00 |             0.00 |           1.00 |                      0.89 |

The z < 1 bin includes 26 no-effect runs, with 1 false winner among the 30 no-effect runs overall.

| threshold as a hard stop | runs passed | precision | runs blocked that had signal |
|---|---|---|---|
| 1.96 | 45 | 0.87 | 15 |
| 3.0 | 32 | 0.94 | 24 |
| 4.0 | 19 | 1.00 | 35 |
| 5.0 | 16 | 1.00 | 38 |

Tests:
- `test_a_hard_stop_on_the_average_effect_would_discard_a_concentrated_effect`: reproduces one backtest run (40k customers, effect scale 0.5). Its ATE z is below 1.96, yet evaluation finds signal and the chosen learner captures more than 0.3 of the achievable effect at the top decile.
- `test_decision_rules`: every decision branch.
- `test_an_effect_equal_to_the_mde_is_detected_about_80_percent_of_the_time`: MDE calibration by simulation.
- `test_null_experiment_never_looks_strong`, `test_opposite_significant_effects_across_campaigns_are_inconsistent`, `test_ate_hand_case`, `test_mde_formula`, `test_explanations_name_the_action`.
