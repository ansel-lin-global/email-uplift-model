"""Demo output quoted in the README must match a fresh demo run."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from email_uplift import demo, synth

README = (Path(__file__).resolve().parents[1] / "README.md").read_text()


@pytest.fixture(scope="module")
def demo_lines() -> list[str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for scenario in synth.SCENARIOS:
            demo.run(scenario)
    return [line for line in out.getvalue().splitlines() if line.strip()]


def _blocks(fenced: str) -> list[list[str]]:
    """Split a quoted excerpt on '...' lines into blocks of consecutive lines."""
    blocks, current = [], []
    for line in fenced.splitlines():
        if line.strip() == "...":
            blocks.append(current)
            current = []
        elif line.strip():
            current.append(line)
    return [b for b in [*blocks, current] if b]


def _contains(haystack: list[str], block: list[str]) -> bool:
    n = len(block)
    return any(haystack[i : i + n] == block for i in range(len(haystack) - n + 1))


def test_demo_section_appears_verbatim(demo_lines):
    body = re.search(r"<!-- demo:start -->\n```text\n(.*?)```\n<!-- demo:end -->", README, re.S)
    assert body, "demo excerpt markers not found"
    for block in _blocks(body.group(1)):
        assert _contains(demo_lines, block), f"not in demo output:\n{block[0]}"


def test_output_example_lines_come_from_the_demo(demo_lines):
    example = re.search(r"\*\*Output:\*\*.*?```text\n(.*?)```", README, re.S)
    assert example, "output example not found"
    for line in example.group(1).splitlines():
        if line.strip():
            assert line in demo_lines, f"not in demo output:\n{line}"
