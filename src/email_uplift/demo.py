"""End-to-end demo on the synthetic experiments, no cloud credentials needed.

    uv run python -m email_uplift.demo [--scenario heterogeneous]

Per outcome:

1. the average effect per campaign and whether campaigns agree (ADR 004);
2. out-of-fold scores from a small, fixed candidate set (ADR 002), pooled across
   campaigns unless their effects flip sign (ADR 005);
3. per campaign, the adjusted signal test (ADR 003), then a send share chosen on
   one half and confirmed on the other (ADR 005);
4. the decision.

Because the data is synthetic, the true incremental conversions of each send
list are printed next to what a random list of the same size would get.
"""

from __future__ import annotations

import argparse

import numpy as np

from email_uplift import data, evaluation, gate, policy, synth

CANDIDATES = ["S", "X"]
N_BOOT = 200


def _scores(df, outcome, pooled: bool, seed: int):
    if pooled:
        feats = synth.FEATURES + ["campaign"]
        return {k: evaluation.oof_scores(df, k, feats, outcome, seed=seed) for k in CANDIDATES}
    out = {k: np.zeros(len(df)) for k in CANDIDATES}
    for _, part in df.groupby("campaign", observed=True):
        idx = part.index.to_numpy()
        for k in CANDIDATES:
            out[k][idx] = evaluation.oof_scores(
                part.reset_index(drop=True), k, synth.FEATURES, outcome, seed=seed
            )
    return out


def run(scenario: str, seed: int = data.DEFAULT_SEED) -> None:
    df = synth.make_experiment(scenario, seed=seed)
    print(f"\n=== scenario: {scenario} ({len(df):,} customers, seed {seed}) ===")
    family = df["campaign"].nunique() * len(synth.OUTCOMES)  # decisions made in this run
    for outcome in synth.OUTCOMES:
        table = gate.assess(df, outcome)
        pooled = not table["inconsistent"].any()
        print(f"\n--- outcome: {outcome} ({'pooled' if pooled else 'per-campaign'} models) ---")
        scores = _scores(df, outcome, pooled, seed)
        for _, row in table.iterrows():
            mask = (df["campaign"] == row["campaign"]).to_numpy()
            part = df[mask]
            camp_scores = {k: v[mask] for k, v in scores.items()}
            comparison = evaluation.compare(
                part[outcome],
                part["treatment"],
                camp_scores,
                reference="S",
                n_boot=N_BOOT,
                seed=seed,
                family_size=family,
            )
            chosen = evaluation.winner(comparison)
            plan = None
            if chosen is not None:
                share, est, se = policy.choose_and_estimate(
                    part[outcome], part["treatment"], camp_scores[chosen], seed=seed
                )
                n_sent = round(share * len(part))
                if policy.worth_targeting(est, se, n_sent):
                    plan = (chosen, share, n_sent, est, se)
            decision = gate.decide(row, has_signal=plan is not None)
            print(gate.explain(row, decision))
            if chosen is not None and plan is None:
                print(f"    ({chosen} ranks better than random, but the held-out gain is not")
                print("     clearly positive net of sending cost, so the ranking is not used)")
            if plan is None:
                continue
            chosen, share, n_sent, est, se = plan
            tau = part[synth.true_tau_col(outcome)].to_numpy()
            true_inc = policy.true_incremental(tau, camp_scores[chosen], share)
            print(
                f"    learner {chosen}: email top {share:.0%} ({n_sent:,}); held-out estimate "
                f"{est:+.0f} ± {1.96 * se:.0f} conversions; true {true_inc:+.1f} vs "
                f"{share * tau.sum():+.1f} for a random list of the same size"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=synth.SCENARIOS, action="append")
    args = parser.parse_args()
    for scenario in args.scenario or synth.SCENARIOS:
        run(scenario)


if __name__ == "__main__":
    main()
