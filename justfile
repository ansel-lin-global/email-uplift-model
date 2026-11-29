# Task runner — run `just --list` to see all recipes.

default:
    @just --list

sync:
    uv sync --extra forest

lint:
    uv run ruff check .

fmt:
    uv run ruff format .

fmt-check:
    uv run ruff format --check .

test:
    uv run pytest

# Full pre-push gate
check: lint fmt-check test

hooks:
    uv run pre-commit install

# Write the synthetic experiments to data/ (one parquet file per scenario)
data:
    uv run python -m email_uplift.data
