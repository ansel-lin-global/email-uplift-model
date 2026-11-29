# ADR 003: Evaluate out of fold, test for signal by permuting treatment, adjust for every decision made together, and use it to decide *whether* there is signal, not *which* learner is best

**Status:** Accepted

## Context

On a sparse outcome, the Qini of even a perfect ranking is only a few standard errors above zero (ADR 001). So when learners are compared:

- **One random hold-out** gives each learner a single noisy number. Whichever is highest "wins", and the winner changes when the same customers are split again. On data where the email does nothing, the winner usually still has a positive Qini and looks convincing.
- **Unpaired intervals** ignore that all learners are scored on the same customers. Their Qini values move together, so the difference between two learners is much less noisy than either value alone.
- **Many comparisons.** Several learners, campaigns and outcomes mean that at least one unadjusted 95% test will pass by luck.
- **The reference distribution matters.** Percentile bootstrap intervals for Qini under-cover when positives are rare. Permuting the *scores* (a "random ranking" null) breaks the link between fitted scores and each customer's baseline risk, which understates the null variance.

## Decision

1. **Score out of fold.** Use 5-fold cross-validation, stratified on treatment × outcome so every fold has positives in both arms. Every customer is scored by a model that never saw them (`evaluation.oof_scores`).
2. **Test for signal by permuting treatment** (`p_signal`). Scores stay fixed and treatment labels are permuted (200 times). A normal approximation to the permuted Qini values gives a one-sided p value for "the email does nothing". Keeping the scores fixed keeps their relation to baseline risk.
3. **Adjust for every test made together.** Bonferroni over the learners compared times `family_size`, the number of campaign × outcome decisions made in one run. The demo uses 6.
4. **Use a paired bootstrap for intervals and differences.** One set of resample indices for every learner gives per-customer Qini intervals, and differences from a reference learner on the same resamples. These are shown, but not used to decide whether there is signal.
5. **The verdict is about signal** (`evaluation.winner`):
   - It returns None unless some learner passes the adjusted signal test.
   - A learner replaces the reference only when its paired difference interval also excludes 0.
6. **Keep the candidate set small and chosen in advance** (ADR 002: regularized S and X in the demo, and the causal forest), rather than searching a grid by observed Qini. The grid below shows why.

## Consequences

- **Observed Qini cannot rank configurations that are close.** In the purchase grid below, the configuration with the best observed Qini and the smallest p value, `R/library/none`, captures 0.36 of the achievable true effect at the top decile. It misses the adjusted threshold by a hair. The truly best configurations (`S/regularized/none`, `X/regularized/balanced`, 0.72) have p ≈ 0.02–0.03 and wouldn't come close in a search. On real data there is no oracle column, so this is invisible. The defence is a small candidate set chosen in advance, not a bigger search.
- **The paired difference interval rarely excludes 0.** The identity of the "best" learner changes from seed to seed. The procedure reliably answers "is there a usable model?" and rarely "which one?".
- **`class_weight="balanced"` damages DR and R.** It distorts the outcome probabilities their pseudo-outcomes are built from: true top-decile capture drops from about 0.5 to about 0.2. LightGBM's own defaults (deeper trees, small leaves) lower every learner's true capture compared with the regularized defaults. Observed Qini shows neither effect clearly.
- **Fold models still share customers.** Each score depends on other folds' outcomes, so even the treatment-permutation test is not exact. Measured with fitted learners on null data, it gave 3 false winners in 60 against roughly 1.5 expected; that's within noise, but not proof of exactness.
- **Bootstrap intervals only cover evaluation noise.** They ignore the variability of retraining the models, so they are somewhat optimistic. They are reported, not used for the verdict.
- **Adjusting for 6 decisions costs power.** In the demo, heterogeneous visit campaigns with a real effect end up as "send to all" rather than targeted.

## Evidence

**Which reference distribution.** False winners on null data (no effect for anyone):

| setting | datasets | bootstrap lower bound > 0 | permute scores | permute treatment |
|---|---|---|---|---|
| T and X fitted out of fold, spring_sale visit, adjusted for 2 | 60 | 4 | 8 | **3** |
| one random score, new_launch purchase (≈ 100 positives), one-sided 2.5% | 60 | 5 | 2 | 2 |

The bootstrap under-covers on the sparse outcome. Permuting scores is fine for random scores but lets fitted learners through. Permuting treatment is calibrated in both cases.

**Adjustment.** Three random scores, winback visit, 40 null datasets: 2 false winners adjusted, 4 unadjusted.

**The grid.** `scripts/compare_learners.py` (`just compare`), heterogeneous scenario, spring_sale campaign (n = 40,000), 21 configurations. The signal level is 0.05 / 21 / 2 = 0.0012 and the reference is `S/regularized/none`. `true capture` is the oracle top-10% captured share, which isn't available on real data.

Visit (winner: `CF/regularized/none`):

| learner | qini | p_signal | true capture |
|:--|--:|--:|--:|
| S/regularized/none | 0.00084 | 0.00128 | 0.77 |
| S/regularized/balanced | 0.00095 | 0.00057 | 0.74 |
| S/library/none | 0.00086 | 0.00167 | 0.52 |
| T/regularized/none | 0.00046 | 0.06076 | 0.57 |
| T/regularized/balanced | 0.00072 | 0.00509 | 0.75 |
| T/library/none | 0.00064 | 0.03117 | 0.27 |
| X/regularized/none | 0.00057 | 0.04922 | 0.63 |
| X/regularized/balanced | 0.00084 | 0.00176 | 0.80 |
| X/library/none | 0.00011 | 0.42311 | 0.32 |
| DR/regularized/none | 0.00045 | 0.08588 | 0.47 |
| DR/regularized/balanced | -0.00007 | 0.61250 | 0.22 |
| DR/library/none | 0.00049 | 0.06841 | 0.26 |
| R/regularized/none | 0.00041 | 0.07731 | 0.48 |
| R/regularized/balanced | 0.00008 | 0.40726 | 0.22 |
| R/library/none | 0.00041 | 0.08739 | 0.26 |
| CF/regularized/none | 0.00096 | 0.00077 | 0.74 |

Purchase (winner: none):

| learner | qini | p_signal | true capture |
|:--|--:|--:|--:|
| S/regularized/none | 0.00022 | 0.02820 | 0.72 |
| S/library/none | 0.00018 | 0.05723 | 0.41 |
| T/regularized/none | 0.00019 | 0.06701 | 0.58 |
| T/library/none | 0.00027 | 0.01173 | 0.29 |
| X/regularized/balanced | 0.00022 | 0.02288 | 0.72 |
| X/library/none | 0.00033 | 0.00397 | 0.37 |
| DR/regularized/none | 0.00023 | 0.02538 | 0.54 |
| DR/regularized/balanced | -0.00004 | 0.60305 | 0.20 |
| R/regularized/none | 0.00018 | 0.06870 | 0.56 |
| R/regularized/balanced | -0.00009 | 0.74318 | 0.23 |
| R/library/none | 0.00044 | 0.00121 | 0.36 |
| CF/regularized/none | 0.00018 | 0.04662 | 0.68 |

(Each table leaves out some of the 21 rows; the full output comes from `just compare`.) In the same grid on the null scenario, no configuration passed for either outcome.

**Tests.**
- `test_every_customer_is_scored_once_by_a_model_that_never_saw_them`, `test_folds_keep_positives_in_both_arms`.
- `test_permutation_signal_test_is_calibrated_on_sparse_outcomes`.
- `test_family_size_tightens_the_signal_level`, `test_intervals_contain_the_estimate_and_widen_with_more_learners`.
- `test_identical_scores_have_exactly_zero_paired_difference`.
- `test_adjusted_intervals_keep_false_winners_rare_on_null_data`, `test_real_heterogeneity_is_found`.
- `test_single_split_crowns_a_different_winner_each_time_when_there_is_nothing_to_find`: the naive approach.
- `test_winner_rules`.
