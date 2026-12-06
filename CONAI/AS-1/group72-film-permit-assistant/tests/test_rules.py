"""Unit tests for the pure rule engine (no database)."""
from datetime import date

from film_assistant import rules

LOC = {
    "id": "LX", "name": "Test Hall", "max_crew": 20, "night_allowed": True, "drone_allowed": False,
    "quiet_hours": "none", "blackout_dates": ["2027-03-01"], "required_permits": ["FILMING_PERMIT", "OWNER_CONSENT"],
}
TODAY = date(2026, 12, 6)


def permit(ptype, status="APPROVED", vf="2026-01-01", vt="2027-03-31", note=None):
    return {"permit_type": ptype, "status": status, "valid_from": vf, "valid_to": vt, "note": note}


ALL_OK = [permit("FILMING_PERMIT"), permit("OWNER_CONSENT")]


def run(permits=ALL_OK, bookings=(), on="2027-02-01", crew=10, flags=None, prod=1):
    return rules.evaluate(LOC, list(permits), list(bookings), on, crew, flags or {}, TODAY, prod)


def codes(rep):
    return {f.code for f in rep.blocking}


def test_all_permits_ok_is_allowed():
    assert run().allowed


def test_missing_permit_blocks():
    assert codes(run([permit("FILMING_PERMIT")])) == {"PERMIT_NOT_APPLIED"}


def test_pending_permit_is_not_approval():
    assert codes(run([permit("FILMING_PERMIT"), permit("OWNER_CONSENT", "PENDING")])) == {"PERMIT_PENDING"}


def test_rejected_permit_blocks():
    assert "PERMIT_REJECTED" in codes(run([permit("FILMING_PERMIT"), permit("OWNER_CONSENT", "REJECTED")]))


def test_expired_and_not_yet_valid():
    assert "PERMIT_EXPIRED" in codes(run([permit("FILMING_PERMIT", vt="2027-01-10"), permit("OWNER_CONSENT")]))
    assert "PERMIT_NOT_YET_VALID" in codes(run([permit("FILMING_PERMIT", vf="2027-03-01"), permit("OWNER_CONSENT")]))


def test_permit_validity_boundaries_are_inclusive():
    assert run([permit("FILMING_PERMIT", vf="2027-02-01", vt="2027-02-01"), permit("OWNER_CONSENT")]).allowed


def test_crew_limit():
    assert codes(run(crew=21)) == {"CREW_LIMIT"}
    assert run(crew=20).allowed


def test_blackout_and_past_date():
    assert "BLACKOUT_DATE" in codes(run(on="2027-03-01"))
    assert codes(run(on="2026-12-05")) == {"DATE_IN_PAST"}
    assert run(on="2026-12-06").allowed


def test_drone_not_allowed_even_with_permit():
    rep = run(permits=[*ALL_OK, permit("DRONE_PERMIT")], flags={"drone": True})
    assert codes(rep) == {"DRONE_NOT_ALLOWED"}


def test_night_shoot_requires_extra_permit():
    assert codes(run(flags={"night": True})) == {"PERMIT_NOT_APPLIED"}
    assert run(permits=[*ALL_OK, permit("NIGHT_SHOOT_PERMIT")], flags={"night": True}).allowed


def test_double_booking_vs_duplicate():
    other = {"id": 9, "location_id": "LX", "shoot_date": "2027-02-01", "production_id": 2}
    mine = {**other, "production_id": 1}
    assert codes(run(bookings=[other])) == {"DOUBLE_BOOKING"}
    assert codes(run(bookings=[mine])) == {"DUPLICATE_BOOKING"}


def test_other_date_booking_ignored():
    other = {"id": 9, "location_id": "LX", "shoot_date": "2027-02-02", "production_id": 2}
    assert run(bookings=[other]).allowed


def test_short_notice_is_only_a_warning():
    rep = run(on="2026-12-07")
    assert rep.allowed and rep.warnings
