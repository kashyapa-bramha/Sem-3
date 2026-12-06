"""Runs a Scenario against a fresh database and records expected-vs-actual results."""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from film_assistant.app import Services, build_services  # noqa: E402
from film_assistant.config import Settings  # noqa: E402

from scenarios_data import Scenario  # noqa: E402


def make_services(db_path: str, today: str = "2026-12-06", admin_token: str | None = None) -> Services:
    settings = Settings(db_path=db_path, log_path=str(Path(db_path).with_suffix(".log")), today_override=today,
                        admin_token=admin_token)
    svc = build_services(settings, log_to_file=False)
    svc.db.reset()
    return svc


@dataclass
class TurnResult:
    user: str
    reply: str
    intent: str
    statuses: list[str]
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def passed(self) -> bool:
        return not self.missing and not self.unexpected


@dataclass
class ScenarioResult:
    scenario: Scenario
    turns: list[TurnResult]
    check_error: str | None

    @property
    def passed(self) -> bool:
        return all(t.passed for t in self.turns) and self.check_error is None


def run_scenario(sc: Scenario, db_path: str) -> ScenarioResult:
    svc = make_services(db_path, sc.today)
    if sc.setup:
        sc.setup(svc)
    session = f"test-{sc.id.lower()}"
    results: list[TurnResult] = []
    for turn in sc.turns:
        if turn.before:
            turn.before(svc)
        reply = svc.dialogue.handle(session, turn.say)
        low = reply.text.lower()
        results.append(TurnResult(
            turn.say, reply.text, reply.intent, reply.statuses,
            [e for e in turn.expect if e.lower() not in low],
            [f for f in turn.forbid if f.lower() in low],
            reply.latency_ms,
        ))
    err = sc.check(svc) if sc.check else None
    return ScenarioResult(sc, results, err)
