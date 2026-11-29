"""Backtest behind ADR 004: does the gate's z score predict whether evaluation finds signal?

    uv run --extra forest python scripts/backtest_gate.py

Single synthetic campaigns over a grid of sizes and effect scales. For each, the
gate's z on the whole campaign is compared with the ADR 003 verdict (S and
causal forest, out of fold, adjusted paired bootstrap). Takes ~30 minutes.
"""

import numpy as np
import pandas as pd

from email_uplift import evaluation, gate, metrics, synth

SIZES = [5_000, 10_000, 20_000, 40_000, 80_000]
SCALES = [0.0, 0.5, 1.0, 2.0]
SEEDS = [0, 1, 2]
LEARNERS = ["S", "CF"]
Z_BINS = [-np.inf, 1.0, 1.96, 3.0, 4.0, 5.0, np.inf]

rows = []
for n in SIZES:
    for scale in SCALES:
        for seed in SEEDS:
            camp = (synth.Campaign("backtest", n, visit_rate=0.04, purchase_rate=0.005),)
            df = synth.make_experiment(
                "heterogeneous", seed=seed, campaigns=camp, effect_scale=scale
            )
            for outcome in synth.OUTCOMES:
                z = gate.ate(df[outcome], df["treatment"])["z"]
                scores = {
                    k: evaluation.oof_scores(df, k, synth.FEATURES, outcome, seed=seed)
                    for k in LEARNERS
                }
                tab = evaluation.compare(
                    df[outcome], df["treatment"], scores, reference="S", n_boot=200, seed=seed
                )
                win = evaluation.winner(tab)
                capture = (
                    metrics.captured_share(df[synth.true_tau_col(outcome)], scores[win], 0.1)
                    if win and scale > 0
                    else np.nan
                )
                rows.append(
                    {
                        "n": n,
                        "scale": scale,
                        "seed": seed,
                        "outcome": outcome,
                        "z": z,
                        "signal": win is not None,
                        "capture": capture,
                    }
                )
                print(rows[-1], flush=True)

res = pd.DataFrame(rows)
res["z_bin"] = pd.cut(res["z"], Z_BINS, right=False)
summary = res.groupby("z_bin", observed=True).agg(
    runs=("signal", "size"),
    no_effect_runs=("scale", lambda s: int((s == 0).sum())),
    signal_found=("signal", "mean"),
    true_capture_when_found=("capture", "mean"),
)
print("\n## Signal found, by gate z\n")
print(summary.to_markdown(floatfmt=".2f"))
for zm in [1.96, 3.0, 4.0, 5.0]:
    passed = res[res["z"] >= zm]
    blocked = res[res["z"] < zm]
    print(
        f"\nz_model={zm}: passes {len(passed)} runs, precision "
        f"{passed['signal'].mean():.2f}; blocks {len(blocked)} runs, of which "
        f"{int(blocked['signal'].sum())} had signal"
    )
