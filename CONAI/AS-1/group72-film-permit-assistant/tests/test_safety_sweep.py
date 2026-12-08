"""Safety invariant: no accepted booking may violate permits/restrictions, and no date is double-booked."""
from run_eval import eval_safety_sweep


def test_random_booking_sweep_has_no_violations(tmp_path):
    result = eval_safety_sweep(tmp_path, n=600)
    assert result["illegal_bookings_accepted"] == 0
    assert result["double_bookings"] == 0
    assert result["outcomes"]["SUCCESS"] > 0, "sweep should exercise accepted bookings too"
    assert result["outcomes"]["BLOCKED"] > 0
