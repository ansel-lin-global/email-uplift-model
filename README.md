# email-uplift-model

Uplift modeling for email campaigns. It finds the customers who buy *because of* an email, tests that finding against what chance could produce, and turns it into a send list — or, when the data cannot support targeting, into send-to-all, send-to-none, or "this test cannot tell; here is what it could detect".

**Input:** a randomized email experiment (customers × features × treatment × outcome, one or more campaigns).
**Output:** a decision per campaign and outcome, for example:

```text
new_launch / purchase: ATE +0.30 pp (z = +3.3) -> uplift model found persuadable customers; target them
    learner X: email top 30% (7,500); held-out estimate +74 ± 35 conversions; true +41.7 vs +15.3 for a random list of the same size
spring_sale / purchase: ATE -0.10 pp (z = -1.5) -> no detectable effect; this test detects 0.20 pp or more. Use a longer window, a more frequent outcome, or a larger test
```

**Stack:** Python 3.12, LightGBM, scikit-learn, econml (optional causal forest), pandas, uv, ruff, pytest, just, GitHub Actions. Everything runs locally on synthetic data; no cloud credentials.

## Highlights

- **A signal test that holds on sparse outcomes.** With purchase rates under 1%, the usual percentile-bootstrap interval for Qini under-covers (5 false positives in 60 null datasets at a nominal 2.5%), and permuting scores lets fitted learners through (8 in 60). Testing against "the email does nothing" by permuting *treatment* with scores held fixed is calibrated (3 in 60), and every decision made in one run shares a Bonferroni budget. → [ADR 003](docs/adr/003-evaluation.md)
- **Every claim scored against the truth.** The synthetic experiments carry each customer's true effect, so models are judged by PEHE and by how much true effect their top decile captures — not only by noisy observed Qini. That exposed that observed Qini cannot rank close configurations: in a 21-configuration grid the best-looking one captured 0.36 of the achievable effect while the truly best captured 0.72, which is why candidates are few and fixed in advance. → [ADR 001](docs/adr/001-uplift-metrics.md), [ADR 003](docs/adr/003-evaluation.md)
- **Five meta-learners and a causal forest, with ranking kept apart from effect size.** S, T, X, DR and R on regularized LightGBM (cross-fitted nuisances for DR and R) plus econml's causal forest. Across 12 synthetic experiments every learner ranked more than 2× better than random at the top decile, yet T, DR and R had a higher median PEHE than simply predicting the average effect for everyone, so per-customer estimates drive ranking only. → [ADR 002](docs/adr/002-meta-learners.md)
- **The average effect sets expectations instead of blocking.** A 120-run backtest showed a concentrated effect can hide inside an undetectable average: stopping whenever the ATE is not significant would have discarded 14 real detections. Instead, an ATE with z ≥ 4 means a model is expected (19 of 19 backtest runs had one), and when no model is found the ATE and its minimum detectable effect decide what to do. → [ADR 004](docs/adr/004-average-effect-gate.md)
- **Send lists confirmed on customers they were not chosen on.** The send share is picked on one half and its gain estimated on the other; reporting the gain where it was chosen shows a reliably positive gain even when the email does nothing. Campaigns are pooled unless their effects flip sign — pooled models captured more of the true effect in 22 of 24 comparisons. → [ADR 005](docs/adr/005-targeting-policy.md)

Every design decision, with its evidence tables, is in [`docs/adr/`](docs/adr/).

## Architecture

```mermaid
flowchart LR
    D[synth / data<br>randomized experiment] --> G[gate<br>ATE, z, MDE,<br>campaign consistency]
    G -->|pool unless signs flip| L[learners<br>S T X DR R CF<br>out of fold]
    L --> E[evaluation<br>treatment-permutation<br>signal test, adjusted]
    E -->|signal| P[policy<br>share on one half,<br>gain on the other]
    E -->|no signal| F[gate.decide<br>send all / none /<br>inconclusive + MDE]
    P -->|gain clears cost| T[target]
    P -->|does not| F
```

| module | responsibility |
|---|---|
| `synth` | seeded randomized experiments with a known per-customer effect: `heterogeneous`, `null`, `mixed_sign` |
| `data` | parquet stand-in under `data/` |
| `metrics` | Qini, AUUC, decile table, oracle PEHE and captured share; tie blocks make results row-order independent |
| `learners` | S, T, X, DR, R (LightGBM) and causal forest behind one signature |
| `evaluation` | stratified out-of-fold scores, treatment-permutation signal test, paired bootstrap, `winner` |
| `gate` | ATE, z, MDE, sign consistency, and the decision when no model is used |
| `policy` | targeting curve, cost-aware share, held-out gain, `worth_targeting` |
| `pooling` | pooled vs per-campaign models on identical folds, compared inside each campaign |
| `demo` | the whole flow for every scenario |

## Quick start

```bash
uv sync --extra forest   # or: just sync
just demo                # ~1.5 minutes: every scenario end to end
just check               # ruff, format check, pytest
just compare             # learner grid behind ADR 003 (several minutes)
just backtest            # gate backtest behind ADR 004 (~30 minutes)
```

## Demo

`just demo` (seed 0). Excerpt; `tests/test_readme.py` checks that each block below appears verbatim in a fresh run.

<!-- demo:start -->
```text
=== scenario: heterogeneous (80,000 customers, seed 0) ===
...
--- outcome: purchase (pooled models) ---
spring_sale / purchase: ATE +0.17 pp (z = +2.1) -> real effect but no segment stands out; send to all
new_launch / purchase: ATE +0.30 pp (z = +3.3) -> uplift model found persuadable customers; target them
    learner X: email top 30% (7,500); held-out estimate +74 ± 35 conversions; true +41.7 vs +15.3 for a random list of the same size
winback / purchase: ATE +0.50 pp (z = +3.0) -> real effect but no segment stands out; send to all
...
=== scenario: null (80,000 customers, seed 0) ===

--- outcome: visit (pooled models) ---
spring_sale / visit: ATE -0.19 pp (z = -1.0) -> no detectable effect; this test detects 0.55 pp or more. Use a longer window, a more frequent outcome, or a larger test
...
=== scenario: mixed_sign (80,000 customers, seed 0) ===

--- outcome: visit (per-campaign models) ---
spring_sale / visit: ATE +0.96 pp (z = +4.6) -> real effect but no segment stands out; send to all (segments usually show at this strength: check the features, or the effect is uniform); effects flip sign across campaigns, do not pool
new_launch / visit: ATE -0.64 pp (z = -3.3) -> the email hurts and no segment stands out; send to none; effects flip sign across campaigns, do not pool
winback / visit: ATE +1.37 pp (z = +3.3) -> real effect but no segment stands out; send to all; effects flip sign across campaigns, do not pool
```
<!-- demo:end -->

Reading it: in the heterogeneous experiment one campaign gets a send list whose true gain (+41.7) is well above a random list of the same size (+15.3), and its held-out interval covers the truth; on data where the email does nothing, nothing is targeted; where effects flip sign across campaigns, each campaign gets its own send-all or send-none and the campaigns are not pooled.

## Engineering

- **Reproducible.** Everything is seeded; `uv.lock` pins dependencies; `.python-version` fixes Python. The demo output above is identical on macOS (arm64) and in CI (Linux x86-64).
- **Tests at three levels.** Hand-worked unit cases (Qini, AUUC, ATE, MDE); statistical properties checked over many datasets rather than one lucky seed (false-winner rates, MDE power, learner ranking); and `tests/test_failure_modes.py`, where each naive approach — single-split model selection, in-sample DR nuisances, one Qini across campaigns, reporting the gain where the share was chosen, a hard stop on a weak ATE — is shown failing.
- **CI.** Lint, format check, tests (with the forest extra), data generation, and the full demo, which fails the build if anything reaches stderr.

## Project layout

```text
src/email_uplift/   synth, data, metrics, learners, evaluation, gate, policy, pooling, demo
scripts/            compare_learners.py (ADR 003 grid), backtest_gate.py (ADR 004)
tests/              unit, property and failure-mode tests; test_readme.py
docs/adr/           001–005 design decisions with evidence
```

## Scope

Not included: connectors to real data warehouses or email platforms, uplift trees, multiple treatments, revenue or other continuous outcomes, online serving, and retraining variability in the intervals (the bootstrap resamples customers with fixed scores). The thresholds — `Z_STRONG` = 4 and a sending cost of 0.001 conversions per email — are assumptions backed by synthetic data with one effect shape, a persuadable segment; an evenly spread effect would need its own backtest.
