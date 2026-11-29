"""Learner x model size x class weight grid, out-of-fold, paired bootstrap vs a reference.

    uv run --extra forest python scripts/compare_learners.py [--scenario heterogeneous]

Prints one markdown table per outcome (pasted into ADR 003). Takes several minutes.
"""

import argparse

from email_uplift import evaluation, learners, metrics, synth

SIZES = {
    # the regularized defaults from ADR 002
    "regularized": learners.DEFAULT_PARAMS,
    # LightGBM's own defaults: deeper trees, small leaves
    "library": {"verbosity": -1},
}
WEIGHTS = {"none": None, "balanced": "balanced"}
REFERENCE = "S/regularized/none"

parser = argparse.ArgumentParser()
parser.add_argument("--scenario", default="heterogeneous", choices=synth.SCENARIOS)
parser.add_argument("--campaign", default="spring_sale")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

df = synth.make_experiment(args.scenario, seed=args.seed)
df = df[df["campaign"] == args.campaign].reset_index(drop=True)
names = learners.BOOSTED + ["CF"]

for outcome in synth.OUTCOMES:
    scores = {}
    for name in names:
        for size, params in SIZES.items():
            for wname, weight in WEIGHTS.items():
                if name == "CF" and (size, wname) != ("regularized", "none"):
                    continue  # the forest has its own settings
                p = {**params, "class_weight": weight} if weight else params
                key = f"{name}/{size}/{wname}"
                scores[key] = evaluation.oof_scores(
                    df, name, synth.FEATURES, outcome, params=p, seed=args.seed
                )
    tab = evaluation.compare(df[outcome], df["treatment"], scores, reference=REFERENCE)
    tab["true_capture_top10"] = [
        metrics.captured_share(df[synth.true_tau_col(outcome)], scores[k], 0.1)
        for k in tab["learner"]
    ]
    print(
        f"\n### {args.scenario}, {args.campaign}, {outcome} (n={len(df):,}, "
        f"CI level {tab.attrs['ci_level']:.4f}, winner: {evaluation.winner(tab)})\n"
    )
    cols = ["learner", "qini", "p_signal", "qini_lo", "qini_hi", "diff_lo", "true_capture_top10"]
    print(tab[cols].to_markdown(index=False, floatfmt=".5f"))
