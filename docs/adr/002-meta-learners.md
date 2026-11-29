# ADR 002: Offer five meta-learners plus a causal forest, judge them by ranking, and treat effect sizes as noisy

**Status:** Accepted

## Context

The CATE of an email is a small difference between two small probabilities, estimated on sparse binary outcomes. Each meta-learner handles this differently:

- **S** fits one model with treatment as a feature. Trees can ignore a feature with a weak effect, so estimates get shrunk toward zero.
- **T** subtracts two independently fitted models. Each arm's noise ends up in the difference.
- **X** imputes individual effects with the other arm's model and regresses them, which inherits T's noise in the imputations.
- **DR** and **R** regress pseudo-outcomes that divide by the propensity, or by (t − e). These are unbiased only if the nuisance models never see the customer they predict.

The synthetic experiments ([`synth.py`](../../src/email_uplift/synth.py)) carry the true effect, so each learner can be scored on how well it estimates the effect (PEHE) and on how much of the true effect its top 10% captures (`captured_share`).

## Decision

1. **Offer S, T, X, DR and R on LightGBM behind one signature**, plus an optional causal forest (`CF`, econml, `forest` extra). Which learner to use is an evaluation question (ADR 003), not something fixed in code.
2. **Cross-fit the DR and R nuisances** (5 folds). Out-of-fold nuisances are what make the DR pseudo-outcome unbiased. With in-sample nuisances, flexible arm models memorize the outcome, the residual term `y − mu` shrinks, and DR silently turns into a difference of two overfit models.
3. **Take the propensity from the design.** The experiment is randomized, so `e` is the treatment share of the training data, not a fitted model. This also guarantees that `t − e` is never 0 in the R-learner.
4. **Use heavily regularized boosting defaults** (7 leaves, 500 customers per leaf, 150 trees, L2 = 5). Default-sized trees produced effect estimates 2–3× more spread out than the true effect.
5. **Rank customers by the estimated effect, but don't read the estimate as an effect size.** For T, DR and R, predicting the average effect for everyone has a lower PEHE than their per-customer estimates, even though their rankings are far better than random. Targeting uses ranks; anything that needs "how many extra conversions" uses observed uplift in a segment (ADR 003, ADR 005).

## Consequences

- The S-learner and the causal forest come out best on this data: they shrink the most. That depends on the regime here (small effects, sparse outcomes). With a large effect, S-learner shrinkage would hurt.
- The defaults were chosen on synthetic data with an assumed effect size. On real data the evaluation in ADR 003 has to confirm them.
- Training size dominates: with 20,000 customers per campaign, T and X were *worse than random* at the top decile on some draws (capture / random = 0.80). Whether a dataset is big enough to model at all is the job of the gate in ADR 004.
- The causal forest can't take NaN or categories, so "never happened" recencies are encoded as −1 and the device is one-hot encoded.

## Evidence

The table below comes from 12 synthetic experiments (seeds 20–31), each scored on fresh customers from the same population. It shows the top-10% captured share as a multiple of random ranking (> 1 is better), and PEHE as a multiple of predicting the average effect for everyone (< 1 is better).

Train on one full campaign (≈ 40,000 customers):

| learner | outcome | capture / random, min | median | PEHE / constant, median | max |
|---|---|---|---|---|---|
| S | visit | 4.07 | 4.76 | 0.71 | 0.85 |
| S | purchase | 2.91 | 4.21 | 0.75 | 0.86 |
| T | visit | 2.48 | 3.50 | 1.28 | 1.41 |
| T | purchase | 2.97 | 3.69 | 1.07 | 1.22 |
| X | visit | 2.60 | 3.87 | 0.96 | 1.14 |
| X | purchase | 3.27 | 4.03 | 0.91 | 1.06 |
| DR | visit | 2.25 | 3.15 | 1.27 | 1.45 |
| DR | purchase | 2.85 | 3.50 | 1.20 | 1.41 |
| R | visit | 2.31 | 3.17 | 1.27 | 1.43 |
| R | purchase | 2.85 | 3.47 | 1.19 | 1.40 |
| CF | visit | 3.11 | 4.43 | 0.83 | 0.91 |
| CF | purchase | 3.04 | 4.24 | 0.78 | 0.85 |

Train on half a campaign (≈ 20,000 customers), visit only:

| learner | capture / random, min | median |
|---|---|---|
| S | 1.57 | 4.29 |
| T | 0.80 | 2.35 |
| X | 0.85 | 2.91 |
| DR | 1.05 | 1.93 |
| R | 1.05 | 1.78 |
| CF | 1.22 | 2.95 |

Across the same 12 full-campaign runs, the S-learner's estimates had at most 0.70× the true effect's standard deviation, and the T-learner's at least 1.15×.

- `test_every_learner_ranks_far_better_than_random`: every learner captures more than 2× random at the top 10%.
- `test_shrinking_learners_beat_a_constant_effect_on_pehe`: S and CF beat predicting the average effect for everyone.
- `test_s_learner_shrinks_the_effect_and_t_learner_inflates_it`: estimated vs true spread.
- `test_flexible_t_learner_overstates_how_different_customers_are`: T ranks well but has a worse PEHE than a constant.
- `test_in_sample_nuisances_erase_the_dr_correction_term`: with flexible arm models, in-sample residuals are about 0.19× the out-of-fold ones.
- `test_dr_pseudo_outcome_is_unbiased_for_the_effect`: with exact nuisances, the pseudo-outcome averages to the true effect.
- `test_propensity_is_the_randomization_share`.
