# ADR 005: Choose the send share on one half and confirm it on the other, and pool campaigns unless their effects flip sign

**Status:** Accepted

## Context

A ranking is not a decision: someone still has to decide how many customers get the email. Two traps sit between a ranking and a send list.

- **Winner's curse.** The natural approach is to estimate incremental conversions for each share (top 5%, 10%, …, 100%), pick the best, and report its gain. But that reports the maximum of a noisy curve on the same customers it was chosen on, so the gain is overstated. On data where the email does nothing, the "best share" still shows a reliably positive gain.
- **Signal is not value.** A ranking can beat random (ADR 003) and still not pay for itself: the effect it isolates may be negative, or smaller than the cost of sending.

Campaigns add a third question: train one model per campaign, or one model on all of them? Pooling gives every model more data. But base rates differ, and a campaign whose customers respond differently can be blurred. Evaluating pooled scores with one Qini across campaigns is also misleading: it rewards ranking *campaigns* (a constant per campaign gets a good pooled Qini while ranking nobody), not customers.

## Decision

1. **Choose on one half, estimate on the other** (`policy.choose_and_estimate`). The send share is picked on a random half of the campaign's customers. Incremental conversions at that share are then estimated on the other half, with a standard error, and scaled to the whole campaign.
2. **Send-to-all and send-to-none are always on the menu** (shares 1 and 0), and each email costs `COST_PER_SEND` = 0.001 conversions. That cost is an assumption: unsubscribes, fatigue and sending cost, expressed against the value of a conversion.
3. **Target only when the held-out gain clearly pays** (`policy.worth_targeting`): estimate − 1.96 SE − cost > 0. If a ranking beats random but fails this check, the decision falls back to the average effect (ADR 004).
4. **Pool by default and switch to per-campaign models when campaigns disagree.** Campaigns are pooled unless the average effects of some campaigns are significantly positive and others significantly negative (ADR 004 `inconsistent`). The pooled model adds the campaign as a feature.
5. **Always evaluate inside each campaign** (`pooling.compare_per_campaign`), never with one Qini across campaigns.
6. **Make every campaign × outcome decision in a run share the error budget** (`evaluation.compare(family_size=...)`, ADR 003).

## Consequences

- **Halving the data for confirmation costs power.** In the demo, heterogeneous spring_sale / visit has a ranking that beats random, but its held-out gain isn't clearly positive, so the campaign gets the average-effect decision instead.
- **The held-out estimate is unbiased but noisy.** In the demo it says +74 ± 35, against a true gain of +41.7. The interval is what goes to the marketer, not the point estimate.
- **Pooled models captured more of the true effect in 22 of 24 campaign comparisons**, and no observed paired-difference interval detected it (0 of 24). Pooling is a decision made from the synthetic evidence and from domain structure (campaigns share customers and mechanisms), not from what the observed data can prove.
- **The sign-flip rule is coarse.** Campaigns that differ in *who* responds, without the average effect changing sign, would still be pooled.

## Evidence

**Demo** (`just demo`, seed 0), the decisions that target. "True" is the oracle incremental conversions of the send list:

| scenario | campaign / outcome | send | held-out estimate | true | random list, same size |
|---|---|---|---|---|---|
| heterogeneous | new_launch / purchase | top 30% (7,500) | +74 ± 35 | +41.7 | +15.3 |

In the `null` and `mixed_sign` scenarios, no campaign was targeted.

**Pooled vs per-campaign.** Heterogeneous scenario, seeds 0–1 × visit/purchase × S/X learners × 3 campaigns = 24 comparisons on identical folds. The table shows the oracle top-10% captured share:

| campaign | pooled | per-campaign |
|---|---|---|
| spring_sale (40,000) | 0.83 | 0.68 |
| new_launch (25,000) | 0.82 | 0.58 |
| winback (15,000) | 0.82 | 0.62 |

Pooled was better in 22 of 24 comparisons. The observed paired difference interval excluded 0 in none of them.

**Tests.**
- `test_reporting_the_gain_where_the_share_was_chosen_overstates_it`: on null data with random scores (20 draws), the in-sample "best share" gain is reliably positive, while the held-out estimate is centred on 0.
- `test_one_qini_across_campaigns_rewards_ranking_campaigns_not_customers`: a per-campaign constant has a pooled Qini above 0.001 and a Qini of exactly 0 inside every campaign.
- `test_chosen_send_list_beats_a_random_list_of_the_same_size`: with a cost where targeting matters.
- `test_worth_targeting_needs_a_clear_net_gain`, `test_choose_share_respects_cost`, `test_targeting_curve_hand_case`, `test_true_incremental_oracle`.
- `test_pooled_and_separate_use_the_same_folds_and_separate_stays_in_campaign`, `test_compare_per_campaign_reports_every_campaign`.
