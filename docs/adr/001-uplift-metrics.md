# ADR 001: Implement uplift metrics from their definitions, with tie blocks and a per-customer Qini

**Status:** Accepted

## Context

You can't score an uplift model the way you score a classifier, because no customer has both an "emailed" and a "not emailed" outcome. The usual metrics compare treated and control customers within the top of a ranking. Small definitional choices change the numbers:

- **Ties.** Many scores tie (shallow trees, or a learner that has collapsed to a constant). If ties are broken by row order, the same model gets a different Qini each time the data is shuffled.
- **Empty arms.** The first few prefixes of a ranking often contain only treated customers. If the control rate is taken as 0/0, the result is NaN, and libraries handle that differently.
- **Scale.** A raw Qini coefficient is measured in conversions, so it grows with the number of customers. Comparing raw Qini across campaigns of different sizes compares their sizes, not their models.
- **Random baseline.** The baseline has to run from (0, 0) to the curve's own end point, (1, Q(1)). Any other line adds the average effect into the score.

## Decision

1. **Write the metrics from the definitions** (Radcliffe's Qini, the uplift curve, AUUC and a decile table) in `email_uplift.metrics`, with no library dependency, so every convention is visible and tested.
2. **Evaluate curves only at tie-block boundaries.** Customers with equal scores enter the curve together. A constant score then gets a Qini of exactly 0, and results don't depend on row order.
3. **A prefix with no control customers contributes `Y_t(k)`** to the Qini curve (`Y_c(k) = 0`). The uplift curve is NaN until both arms are present, and AUUC integrates only where the curve is defined.
4. **Report Qini per customer** (`normalize=True`: area / N) whenever results are compared across datasets or sample sizes. Raw Qini is kept for single-dataset curves.
5. **Use oracle metrics on synthetic data.** `pehe` (RMSE of the CATE estimate) and `captured_share` (true effect captured by the top k, relative to a perfect ranking) score models against the true effect, which real data can't do.

## Consequences

- Qini values are small numbers, in incremental conversions per customer. They are comparable across campaigns, but they aren't on the "AUC-like" 0–1 scale people expect.
- Equal-size deciles split ties at a bin edge by rank order. The curves themselves never do.
- AUUC ignores the start of the ranking where one arm is missing. With very small top segments it can rest on a handful of customers, so the bootstrap intervals in ADR 003 matter more than the point value.

## Evidence

Per-customer Qini on the synthetic `heterogeneous` experiment (seed 0, 80,000 customers), from ranking by the true effect versus 30 random rankings:

| outcome | oracle (true effect) | random, mean ± sd of 30 |
|---|---|---|
| visit | 0.00123 | +0.00003 ± 0.00021 |
| purchase | 0.00048 | +0.00000 ± 0.00007 |

Even a perfect ranking gets a Qini only about 6–7 random-ranking standard deviations above zero: on sparse outcomes, the evaluation noise is large compared with the signal.

- `test_qini_curve_hand_case`, `test_qini_coefficient_hand_case`, `test_auuc_hand_case`: hand-worked values, including a prefix with no control customers.
- `test_ties_are_evaluated_as_one_block`: a constant score gets Qini 0.
- `test_result_does_not_depend_on_row_order_when_scores_tie`: shuffling rows doesn't change Qini or AUUC.
- `test_oracle_ranking_beats_random`: the true-effect ranking beats all 30 random rankings, which are centred on 0.
- `test_raw_qini_grows_with_sample_size_for_the_same_model`: duplicating the population doubles raw Qini and leaves per-customer Qini unchanged.
