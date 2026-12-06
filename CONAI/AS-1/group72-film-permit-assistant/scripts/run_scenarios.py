"""Executes every scenario and writes transcripts + a results table to evidence/.

Usage: python scripts/run_scenarios.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))

from harness import run_scenario  # noqa: E402
from scenarios_data import SCENARIOS  # noqa: E402


def main() -> None:
    out_dir = ROOT / "evidence" / "transcripts"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        for sc in SCENARIOS:
            res = run_scenario(sc, str(Path(tmp) / f"{sc.id}.db"))
            lines = [f"# {sc.id}: {sc.title}", "",
                     f"- Category: {sc.category}", f"- Objective: {sc.objective}",
                     f"- Reference date (today): {sc.today}", f"- Expected outcome: {sc.expected_outcome}",
                     f"- Result: **{'PASS' if res.passed else 'FAIL'}**", "", "```"]
            for t in res.turns:
                shown = t.user if len(t.user) < 120 else t.user[:117] + "..."
                lines.append(f"user> {shown}")
                lines.append(f"bot > " + t.reply.replace("\n", "\n      "))
                tags = ",".join(t.statuses) or "-"
                lines.append(f"      [intent={t.intent}; statuses={tags}]")
                lines.append("")
            lines.append("```")
            if res.check_error:
                lines.append(f"\nPost-condition FAILED: {res.check_error}")
            elif sc.check:
                lines.append("\nPost-condition (database state) verified.")
            (out_dir / f"{sc.id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
            summary.append({
                "id": sc.id, "title": sc.title, "category": sc.category, "expected": sc.expected_outcome,
                "passed": res.passed, "check_error": res.check_error, "has_check": sc.check is not None,
                "turns": [{"user": t.user, "reply": t.reply, "intent": t.intent, "statuses": t.statuses,
                           "missing": t.missing, "unexpected": t.unexpected} for t in res.turns],
            })
    (ROOT / "evidence" / "scenario_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    passed = sum(s["passed"] for s in summary)
    print(f"{passed}/{len(summary)} scenarios passed; transcripts in {out_dir}")
    if passed != len(summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
