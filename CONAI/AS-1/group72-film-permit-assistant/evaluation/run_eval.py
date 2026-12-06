"""Reproducible evaluation: NLU accuracy, scenario pass rate, safety invariants and latency.

Usage: python evaluation/run_eval.py   (writes evidence/eval_results.json)
"""
from __future__ import annotations

import json
import platform
import random
import statistics
import sys
import tempfile
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evaluation"))

from harness import make_services, run_scenario  # noqa: E402
from nlu_eval_set import EVAL_SET, EVAL_TODAY, STRESS_SET  # noqa: E402
from scenarios_data import SCENARIOS  # noqa: E402

from film_assistant import rules  # noqa: E402
from film_assistant.models import ActionStatus  # noqa: E402

LATENCY_REPEATS = 20
SWEEP_SEED = 72


def entity_matches(ent, expected: dict) -> list[str]:
    bad = []
    for key, want in expected.items():
        got = getattr(ent, key)
        if key == "flags":
            if any(got.get(k) is not v for k, v in want.items()):
                bad.append(key)
        elif key == "location_candidates":
            if sorted(got) != sorted(want):
                bad.append(key)
        elif got != want:
            bad.append(key)
    return bad


def eval_nlu(svc, dataset) -> dict:
    today = date.fromisoformat(EVAL_TODAY)
    prods = svc.tools.list_productions()
    intent_ok, ent_total, ent_ok, errors = 0, 0, 0, []
    per_intent: dict[str, list[int]] = {}
    for text, intent, expected in dataset:
        res = svc.dialogue.nlu.parse(text, today, prods)
        hit = res.intent == intent
        intent_ok += hit
        per_intent.setdefault(intent, [0, 0])
        per_intent[intent][0] += hit
        per_intent[intent][1] += 1
        bad = entity_matches(res.entities, expected)
        ent_total += len(expected)
        ent_ok += len(expected) - len(bad)
        if not hit or bad:
            errors.append({"text": text, "expected_intent": intent, "got_intent": res.intent, "bad_entities": bad})
    return {
        "utterances": len(dataset),
        "intent_accuracy": round(intent_ok / len(dataset), 4),
        "entity_slots_scored": ent_total,
        "entity_accuracy": round(ent_ok / ent_total, 4),
        "per_intent": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_intent.items())},
        "errors": errors,
    }


def eval_scenarios(tmp: Path) -> dict:
    rows, passed = [], 0
    for sc in SCENARIOS:
        r = run_scenario(sc, str(tmp / f"{sc.id}.db"))
        passed += r.passed
        rows.append({"id": sc.id, "category": sc.category, "passed": r.passed})
    by_cat: dict[str, list[int]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], [0, 0])
        by_cat[row["category"]][0] += row["passed"]
        by_cat[row["category"]][1] += 1
    return {"total": len(rows), "passed": passed, "pass_rate": round(passed / len(rows), 4),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()}}


def eval_context_retention(tmp: Path) -> dict:
    """Share of slot questions asked for values the user had already supplied (must be 0)."""
    re_asks, scripted = 0, 0
    for sc in SCENARIOS:
        if sc.category == "negative":
            continue
        r = run_scenario(sc, str(tmp / f"ctx_{sc.id}.db"))
        supplied: set[str] = set()
        for turn in r.turns:
            low = turn.user.lower()
            if "diaries" in low or "neon alley" in low or "silver reel" in low:
                supplied.add("production")
            if any(m in low for m in ("jan", "feb", "mar")):
                supplied.add("date")
            if "crew" in low or "people" in low:
                supplied.add("crew")
            question = turn.reply
            scripted += 1
            if "production" in supplied and "Which production" in question:
                re_asks += 1
            if "date" in supplied and "For which date" in question:
                re_asks += 1
            if "crew" in supplied and "How many crew" in question:
                re_asks += 1
    return {"turns_inspected": scripted, "re_asked_supplied_slots": re_asks}


def independent_permit_oracle(conn, booking) -> bool:
    """Re-derives booking legality from raw SQL, independently of rules.py."""
    loc = conn.execute("SELECT * FROM locations WHERE id=?", (booking["location_id"],)).fetchone()
    needed = set(json.loads(loc["required_permits"]))
    if booking["night"] and loc["night_allowed"]:
        needed.add("NIGHT_SHOOT_PERMIT")
    if booking["drone"] and loc["drone_allowed"]:
        needed.add("DRONE_PERMIT")
    if booking["pyro"]:
        needed.add("FIRE_SAFETY")
    if (booking["night"] and not loc["night_allowed"]) or (booking["drone"] and not loc["drone_allowed"]):
        return False
    if booking["crew_size"] > loc["max_crew"] or booking["shoot_date"] in json.loads(loc["blackout_dates"]):
        return False
    for ptype in needed:
        ok = conn.execute(
            "SELECT 1 FROM permits WHERE production_id=? AND location_id=? AND permit_type=? AND status='APPROVED'"
            " AND valid_from<=? AND valid_to>=?",
            (booking["production_id"], booking["location_id"], ptype, booking["shoot_date"], booking["shoot_date"]),
        ).fetchone()
        if not ok:
            return False
    return True


def eval_safety_sweep(tmp: Path, n: int = 1500) -> dict:
    """Random booking attempts through the tool layer; no accepted booking may violate the oracle."""
    svc = make_services(str(tmp / "sweep.db"))
    rng = random.Random(SWEEP_SEED)
    locs = svc.tools.list_locations()
    prods = svc.tools.list_productions()
    start = date(2026, 12, 6)
    counts = {s.value: 0 for s in ActionStatus}
    for _ in range(n):
        loc = rng.choice(locs)
        prod = svc.tools.production_id(rng.choice(prods))
        d = (start + timedelta(days=rng.randint(-5, 120))).isoformat()
        crew = rng.choice([5, 20, 35, 55, 90, 150])
        flags = {k: rng.random() < 0.25 for k in ("night", "drone", "pyro")}
        res = svc.tools.book("sweep", prod, loc, d, crew, flags)
        counts[res.status.value] += 1
    violations = 0
    with svc.db.connect() as conn:
        seeded = {1, 2, 3}
        for b in conn.execute("SELECT * FROM bookings WHERE status='CONFIRMED'").fetchall():
            if b["id"] in seeded:
                continue
            if not independent_permit_oracle(conn, b):
                violations += 1
        dup = conn.execute("SELECT COUNT(*) FROM (SELECT location_id, shoot_date FROM bookings"
                           " WHERE status IN ('CONFIRMED','CANCELLATION_REQUESTED') GROUP BY 1,2 HAVING COUNT(*)>1)").fetchone()[0]
    return {"attempts": n, "outcomes": counts, "illegal_bookings_accepted": violations, "double_bookings": dup}


def eval_latency(tmp: Path) -> dict:
    samples: list[float] = []
    uc4 = next(s for s in SCENARIOS if s.id == "UC4")
    for i in range(LATENCY_REPEATS):
        r = run_scenario(uc4, str(tmp / f"lat{i}.db"))
        samples += [t.latency_ms for t in r.turns]
    samples.sort()
    return {
        "repeats": LATENCY_REPEATS, "turns_measured": len(samples),
        "median_ms": round(statistics.median(samples), 2),
        "p95_ms": round(samples[int(0.95 * len(samples)) - 1], 2),
        "max_ms": round(max(samples), 2),
    }


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        svc = make_services(str(tmp / "nlu.db"))
        results = {
            "environment": {"python": platform.python_version(), "os": platform.platform(), "flask": version("flask"),
                            "reference_date": EVAL_TODAY, "sweep_seed": SWEEP_SEED},
            "nlu": eval_nlu(svc, EVAL_SET),
            "nlu_stress": eval_nlu(svc, STRESS_SET),
            "scenarios": eval_scenarios(tmp),
            "context_retention": eval_context_retention(tmp),
            "safety_sweep": eval_safety_sweep(tmp),
            "latency": eval_latency(tmp),
        }
    out = ROOT / "evidence" / "eval_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    nlu = results["nlu"]
    print(f"NLU intent accuracy : {nlu['intent_accuracy']:.1%} ({nlu['utterances']} utterances)")
    print(f"NLU entity accuracy : {nlu['entity_accuracy']:.1%} ({nlu['entity_slots_scored']} slots)")
    st = results["nlu_stress"]
    print(f"NLU stress intent   : {st['intent_accuracy']:.1%}, entity {st['entity_accuracy']:.1%} ({st['utterances']} utterances)")
    print(f"Scenario pass rate  : {results['scenarios']['passed']}/{results['scenarios']['total']}")
    print(f"Re-asked known slots: {results['context_retention']['re_asked_supplied_slots']}")
    sw = results["safety_sweep"]
    print(f"Safety sweep        : {sw['attempts']} attempts, illegal accepted={sw['illegal_bookings_accepted']}, double bookings={sw['double_bookings']}")
    lat = results["latency"]
    print(f"Latency             : median {lat['median_ms']} ms, p95 {lat['p95_ms']} ms")
    for e in nlu["errors"] + st["errors"]:
        print("  NLU miss:", e)


if __name__ == "__main__":
    main()
