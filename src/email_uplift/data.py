"""Local data stand-in: synthetic experiments stored as parquet under ``data/``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from email_uplift import synth

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_SEED = 0


def write_scenarios(data_dir: Path = DATA_DIR, seed: int = DEFAULT_SEED) -> list[Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for scenario in synth.SCENARIOS:
        path = data_dir / f"{scenario}.parquet"
        synth.make_experiment(scenario, seed=seed).to_parquet(path, index=False)
        paths.append(path)
    return paths


def load(scenario: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    path = data_dir / f"{scenario}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `just data` to generate it")
    return pd.read_parquet(path)


if __name__ == "__main__":
    for p in write_scenarios():
        df = pd.read_parquet(p)
        print(f"{p.name}: {len(df):,} rows, {df['campaign'].nunique()} campaigns")
