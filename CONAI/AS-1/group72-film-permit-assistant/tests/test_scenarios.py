"""Scenario tests (use cases, multi-turn and negative/edge cases) driven by scenarios_data.py."""
import pytest

from harness import run_scenario
from scenarios_data import SCENARIOS


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s.id for s in SCENARIOS])
def test_scenario(sc, tmp_path):
    result = run_scenario(sc, str(tmp_path / "s.db"))
    problems = []
    for i, t in enumerate(result.turns, 1):
        if t.missing:
            problems.append(f"turn {i} ({t.user!r}) missing {t.missing}\n--- reply ---\n{t.reply}")
        if t.unexpected:
            problems.append(f"turn {i} ({t.user!r}) forbidden {t.unexpected}\n--- reply ---\n{t.reply}")
    if result.check_error:
        problems.append(f"post-condition failed: {result.check_error}")
    assert not problems, "\n\n".join(problems)
