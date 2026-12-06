"""Response templates and formatters. Status tags make each action's outcome explicit."""
from __future__ import annotations

from .models import ActionStatus, ToolResult
from .rules import FLAG_LABELS, PermitLine, Report, pretty

TAG = {s: f"[{s.value}]" for s in ActionStatus}

STATE_TEXT = {
    "APPROVED": "APPROVED",
    "PENDING": "PENDING (applied, not yet approved)",
    "REJECTED": "REJECTED",
    "EXPIRED": "EXPIRED for this date",
    "NOT_YET_VALID": "NOT YET VALID for this date",
    "NOT_APPLIED": "NOT APPLIED (no record on file)",
}

HELP = (
    "I coordinate film locations and permits. I can:\n"
    "- check permit status:  \"Is Old Fort Courtyard approved for 10 Feb 2027?\"\n"
    "- explain restrictions: \"Can we fly a drone at Lakeside Park?\"\n"
    "- check availability:   \"Is Riverside Warehouse free on 22 Jan 2027?\"\n"
    "- book a location:      \"Book Harbour Warehouse for 15 Jan 2027\" (I ask for anything missing)\n"
    "- apply for permits:    \"Apply for the missing permits\" (simulated submission)\n"
    "- list or cancel bookings, and list locations.\n"
    "Tell me your production first (e.g. \"We're shooting Monsoon Diaries\") and I will remember it."
)

PROMPTS = {
    "production": "Which production is this for? (e.g. Monsoon Diaries)",
    "location": "Which location? (say \"list locations\" to see the catalogue)",
    "date": "For which date? (e.g. 15 Jan 2027)",
    "crew_size": "How many crew members will be on site?",
    "permit_type": "Which permit should I apply for? (e.g. \"heritage approval\", or \"all missing\")",
    "booking_id": "Which booking number should I cancel?",
}


def status_tags(results: list[ToolResult]) -> list[str]:
    return [r.status.value for r in results]


def tagged(result: ToolResult) -> str:
    return f"{TAG[result.status]} {result.message}"


def fmt_flags(flags: dict[str, bool]) -> str:
    on = [FLAG_LABELS[k] for k, v in flags.items() if v and k in FLAG_LABELS]
    return ", ".join(on) if on else "none"


def permit_lines(lines: list[PermitLine]) -> str:
    out = []
    for line in lines:
        extra = f" - {line.detail}" if line.state in ("EXPIRED", "NOT_YET_VALID", "REJECTED") else ""
        why = f" (needed for {FLAG_LABELS[line.reason]})" if line.reason in FLAG_LABELS else ""
        out.append(f"- {line.label}{why}: {STATE_TEXT[line.state]}{extra}")
    return "\n".join(out)


def permit_status_reply(location_name: str, production: str, on: str, report: Report) -> str:
    head = f"Permit status for {production} at {location_name} on {pretty(on)}:\n{permit_lines(report.permit_lines)}\n"
    if report.permits_cleared:
        return head + "Permits are cleared for this date."
    gaps = len(report.permit_lines) - sum(1 for line in report.permit_lines if line.ok)
    tail = f"Not cleared: {gaps} permit(s) outstanding."
    if report.applicable_missing:
        tail += " I can submit applications for the outstanding ones (simulation) - say \"apply for the missing permits\"."
    return head + tail


def restrictions_reply(loc: dict) -> str:
    black = ", ".join(pretty(d) for d in loc["blackout_dates"]) or "none listed"
    req = ", ".join(_label(p) for p in loc["required_permits"])
    return (
        f"Rules for {loc['name']} ({loc['type']}, {loc['area']}):\n"
        f"- Maximum crew: {loc['max_crew']}\n"
        f"- Night shoots: {'allowed (night-shoot permit needed)' if loc['night_allowed'] else 'not allowed'}\n"
        f"- Drones: {'allowed (drone permit needed)' if loc['drone_allowed'] else 'not allowed'}\n"
        f"- Hours/noise: {loc['quiet_hours']}\n"
        f"- Blackout dates: {black}\n"
        f"- Mandatory permits: {req}\n"
        f"- Note: {loc['notes']}"
    )


def _label(ptype: str) -> str:
    from .rules import PERMIT_LABELS

    return PERMIT_LABELS.get(ptype, ptype)


def location_list(locs: list[dict], header: str) -> str:
    rows = [f"- {loc['name']} ({loc['type']}, {loc['area']}, max crew {loc['max_crew']})" for loc in locs]
    return header + "\n" + "\n".join(rows) if rows else header + "\n(none)"


def booking_list(rows: list[dict], production: str) -> str:
    if not rows:
        return f"{production} has no bookings."
    label = {"CONFIRMED": "confirmed", "CANCELLATION_REQUESTED": "cancellation pending approval", "CANCELLED": "cancelled"}
    lines = [
        f"- #{r['id']}: {r['location_name']} on {pretty(r['shoot_date'])}, crew {r['crew_size']} ({label[r['status']]})"
        for r in rows
    ]
    return f"Bookings for {production}:\n" + "\n".join(lines)
