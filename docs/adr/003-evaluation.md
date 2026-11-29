# ADR 003: Evaluate out of fold with paired, Bonferroni-adjusted bootstrap intervals, and use them to decide *whether* there is signal, not *which* learner is best

**Status:** Accepted

## Context

On a sparse outcome, the Qini of even a perfect ranking is only a few standard errors above zero (ADR 001). So when learners are compared:

- **One random hold-out** gives each learner a single noisy number. Whichever is highest "wins", and the winner changes when the same customers are split again. On data where the email does nothing, the winner usually still has a positive Qini and looks convincing.
- **Unpaired intervals** ignore that all learners are scored on the same customers. Their Qini values move together, so the difference between two learners is much less noisy than either value alone.
- **Many comparisons.** With several learners and configurations, at least one unadjusted 95% interval will exclude zero by luck.

## Decision

1. **Score out of fold.** Use 5-fold cross-validation, stratified on treatment × outcome so every fold has positives in both arms. Every customer is scored by a model that never saw them (`evaluation.oof_scores`).
2. **Paired bootstrap.** Use one set of resample indices for every learner, report per-customer Qini with percentile intervals, and give the difference from a reference learner on the same resamples (`evaluation.compare`).
3. **Bonferroni-adjust every interval** for the number of learners compared. More candidates means wider intervals, which makes it costly to add configurations without a reason.
4. **The verdict is about signal** (`evaluation.winner`):
   - It returns None unless some learner's adjusted Qini interval excludes 0.
   - A learner replaces the reference only when its paired difference interval also excludes 0.
5. **Keep the candidate set small and chosen in advance** (ADR 002: regularized S, X and the causal forest), rather than searching a grid by observed Qini. The grid below shows why.

## Consequences

- **Observed Qini cannot rank configurations that are close.** In the heterogeneous grid below, the configuration that observed Qini picks for purchase (`R/library/none`) captures 0.36 of the achievable true effect at the top decile. `S/regularized/none` captures 0.72, but its adjusted interval includes 0. On real data there is no oracle column, so this is invisible. The defence is a small candidate set chosen in advance, not a bigger search.
- **The paired difference interval rarely excludes 0.** In 12 heterogeneous runs with four learners, the identity of the "best" learner changed from seed to seed (S, CF, T, X). The procedure reliably answers "is there a usable model?" and rarely "which one?".
- **`class_weight="balanced"` damages DR and R.** It distorts the outcome probabilities their pseudo-outcomes are built from: true top-decile capture drops from about 0.5 to about 0.2. LightGBM's own defaults (deeper trees, small leaves) lower every learner's true capture compared with the regularized defaults. Observed Qini shows neither effect clearly.
- **Bootstrap intervals only cover evaluation noise.** Resampling customers with fixed scores ignores the variability of retraining the models. Scores from five fold models are also pooled into one ranking, though each fold's model has a slightly different scale. Both effects make the intervals somewhat optimistic.
- **The family-wise false-winner rate is controlled, not zero.** One-sided, it is about α/2 by construction. A single null dataset can still produce a winner; seed 50 did during development. That is the expected 1-in-20, not a bug. Measured over 30 null datasets with fitted learners, it happened once.

## Evidence

**False winners on data with no effect.**

| setting | null datasets | false winners |
|---|---|---|
| 3 random scores, adjusted (winback campaign) | 40 | 2 |
| 3 random scores, unadjusted | 40 | 3 |
| T and X fitted out of fold, adjusted (spring_sale, visit) | 30 | 1 |
| S, T, X, CF fitted out of fold, adjusted (spring_sale, visit + purchase) | 12 | 1 |
| same, unadjusted | 12 | 3 |

Over the 30 fitted null runs, mean per-customer Qini was −0.00008 (SE 0.00005), so there's no systematic bias.

**Detection on heterogeneous data.** S, T, X and CF fitted out of fold with adjusted intervals found a winner in 12 of 12 runs (6 seeds × 2 outcomes). The winner was S, CF, T or X depending on the seed.

**The grid.** `scripts/compare_learners.py`, heterogeneous scenario, spring_sale campaign (n = 40,000), 21 configurations, CI level 0.9976 (Bonferroni over 21). The reference is `S/regularized/none`. `true capture` is the oracle top-10% captured share, which isn't available on real data.

Visit (winner: `CF/regularized/none`):

| learner | qini | qini_lo | qini_hi | true capture |
|:--|--:|--:|--:|--:|
| S/regularized/none | 0.00084 | -0.00009 | 0.00164 | 0.77 |
| S/regularized/balanced | 0.00095 | -0.00011 | 0.00184 | 0.74 |
| S/library/none | 0.00086 | 0.00009 | 0.00169 | 0.52 |
| T/regularized/none | 0.00046 | -0.00044 | 0.00150 | 0.57 |
| T/regularized/balanced | 0.00072 | -0.00003 | 0.00148 | 0.75 |
| T/library/none | 0.00064 | -0.00037 | 0.00154 | 0.27 |
| X/regularized/none | 0.00057 | -0.00026 | 0.00148 | 0.63 |
| X/regularized/balanced | 0.00084 | 0.00006 | 0.00161 | 0.80 |
| X/library/none | 0.00011 | -0.00072 | 0.00111 | 0.32 |
| DR/regularized/none | 0.00045 | -0.00033 | 0.00150 | 0.47 |
| DR/regularized/balanced | -0.00007 | -0.00108 | 0.00077 | 0.22 |
| DR/library/none | 0.00049 | -0.00040 | 0.00156 | 0.26 |
| R/regularized/none | 0.00041 | -0.00042 | 0.00148 | 0.48 |
| R/regularized/balanced | 0.00008 | -0.00089 | 0.00093 | 0.22 |
| R/library/none | 0.00041 | -0.00060 | 0.00155 | 0.26 |
| CF/regularized/none | 0.00096 | 0.00010 | 0.00187 | 0.74 |

Purchase (winner: `R/library/none`):

| learner | qini | qini_lo | qini_hi | true capture |
|:--|--:|--:|--:|--:|
| S/regularized/none | 0.00022 | -0.00005 | 0.00061 | 0.72 |
| S/library/none | 0.00018 | -0.00017 | 0.00055 | 0.41 |
| T/regularized/none | 0.00019 | -0.00018 | 0.00052 | 0.58 |
| T/library/none | 0.00027 | -0.00003 | 0.00060 | 0.29 |
| X/regularized/balanced | 0.00022 | -0.00008 | 0.00052 | 0.72 |
| X/library/none | 0.00033 | -0.00001 | 0.00067 | 0.37 |
| DR/regularized/none | 0.00023 | -0.00015 | 0.00060 | 0.54 |
| DR/regularized/balanced | -0.00004 | -0.00040 | 0.00032 | 0.20 |
| R/regularized/none | 0.00018 | -0.00018 | 0.00056 | 0.56 |
| R/regularized/balanced | -0.00009 | -0.00044 | 0.00028 | 0.23 |
| R/library/none | 0.00044 | 0.00004 | 0.00082 | 0.36 |
| CF/regularized/none | 0.00018 | -0.00011 | 0.00046 | 0.68 |

(The purchase table leaves out 9 of the 21 rows; the full output comes from `just compare`.) In the same grid on the null scenario, no configuration had an adjusted interval above 0 for either outcome.

**Tests.**
- `test_every_customer_is_scored_once_by_a_model_that_never_saw_them`, `test_folds_keep_positives_in_both_arms`.
- `test_identical_scores_have_exactly_zero_paired_difference`: the pairing.
- `test_intervals_contain_the_estimate_and_widen_with_more_learners`: the adjustment.
- `test_adjusted_intervals_keep_false_winners_rare_on_null_data`, `test_real_heterogeneity_is_found`.
- `test_single_split_crowns_a_different_winner_each_time_when_there_is_nothing_to_find`: the naive approach.
- `test_winner_rules`.
