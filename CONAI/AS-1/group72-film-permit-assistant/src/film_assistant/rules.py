"""Pure business rules (no I/O): permit classification and booking validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

PERMIT_LABELS = {
    "FILMING_PERMIT": "Filming permit",
    "OWNER_CONSENT": "Owner consent",
    "HERITAGE_APPROVAL": "Heritage approval",
    "ROAD_CLOSURE": "Road closure permit",
    "POLICE_NOC": "Police NOC",
    "PARKS_DEPT_CONSENT": "Parks department consent",
    "COASTAL_CLEARANCE": "Coastal clearance",
    "RAILWAY_NOC": "Railway NOC",
    "FIRE_SAFETY": "Fire safety clearance",
    "DRONE_PERMIT": "Drone permit",
    "NIGHT_SHOOT_PERMIT": "Night-shoot permit",
}
FLAG_PERMITS = {"night": "NIGHT_SHOOT_PERMIT", "drone": "DRONE_PERMIT", "pyro": "FIRE_SAFETY"}
FLAG_LABELS = {"night": "night shoot", "drone": "drone use", "pyro": "pyrotechnics/open flame"}

APPLICABLE_STATES = {"NOT_APPLIED", "REJECTED", "EXPIRED", "NOT_YET_VALID"}


@dataclass
class PermitLine:
    permit_type: str
    state: str  # APPROVED | PENDING | REJECTED | EXPIRED | NOT_YET_VALID | NOT_APPLIED
    detail: str
    reason: str  # why it is required: "location" or the flag name

    @property
    def label(self) -> str:
        return PERMIT_LABELS.get(self.permit_type, self.permit_type)

    @property
    def ok(self) -> bool:
        return self.state == "APPROVED"


@dataclass
class Finding:
    code: str
    message: str
    severity: str = "block"  # "block" or "warn"


@dataclass
class Report:
    permit_lines: list[PermitLine] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocking(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "block"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warn"]

    @property
    def allowed(self) -> bool:
        return not self.blocking

    @property
    def permits_cleared(self) -> bool:
        return all(line.ok for line in self.permit_lines)

    @property
    def applicable_missing(self) -> list[PermitLine]:
        return [line for line in self.permit_lines if line.state in APPLICABLE_STATES]


def pretty(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%b %Y')}"


def classify_permit(rows: list[dict], on: str) -> tuple[str, str]:
    """Return (state, detail) for one permit type on a given ISO date."""
    for r in rows:
        if r["status"] == "APPROVED" and r["valid_from"] <= on <= r["valid_to"]:
            return "APPROVED", f"valid {pretty(r['valid_from'])} to {pretty(r['valid_to'])}"
    for r in rows:
        if r["status"] == "PENDING" and r["valid_from"] <= on <= r["valid_to"]:
            return "PENDING", "applied, awaiting the authority's decision"
    for r in rows:
        if r["status"] == "REJECTED" and r["valid_from"] <= on <= r["valid_to"]:
            note = f" ({r['note']})" if r.get("note") else ""
            return "REJECTED", f"application was rejected{note}"
    approved = [r for r in rows if r["status"] == "APPROVED"]
    if approved:
        r = min(approved, key=lambda x: min(abs((date.fromisoformat(on) - date.fromisoformat(x["valid_from"])).days),
                                            abs((date.fromisoformat(on) - date.fromisoformat(x["valid_to"])).days)))
        span = f"valid only {pretty(r['valid_from'])} to {pretty(r['valid_to'])}"
        return ("EXPIRED" if r["valid_to"] < on else "NOT_YET_VALID"), span
    return "NOT_APPLIED", "no application on file for this date"


def required_permit_types(location: dict, flags: dict[str, bool]) -> list[tuple[str, str]]:
    """Permits needed for this location plus extras triggered by requested activities."""
    needed = [(p, "location") for p in location["required_permits"]]
    for flag, ptype in FLAG_PERMITS.items():
        if not flags.get(flag):
            continue
        if flag == "night" and not location["night_allowed"]:
            continue
        if flag == "drone" and not location["drone_allowed"]:
            continue
        if all(p != ptype for p, _ in needed):
            needed.append((ptype, flag))
    return needed


def evaluate(
    location: dict,
    permit_rows: list[dict],
    active_bookings: list[dict],
    on: str,
    crew: int | None,
    flags: dict[str, bool],
    today: date,
    production_id: int | None,
) -> Report:
    """Validate a proposed shoot. Every block-severity finding must be resolved before booking."""
    rep = Report()
    name = location["name"]
    d = pretty(on)

    if date.fromisoformat(on) < today:
        rep.findings.append(Finding("DATE_IN_PAST", f"{d} is in the past (today is {pretty(today.isoformat())})."))
        return rep
    if on in location["blackout_dates"]:
        rep.findings.append(Finding("BLACKOUT_DATE", f"{name} is closed to filming on {d} (blackout date)."))
    if crew is not None and crew > location["max_crew"]:
        rep.findings.append(Finding("CREW_LIMIT", f"A crew of {crew} exceeds the {name} limit of {location['max_crew']}."))
    if flags.get("night") and not location["night_allowed"]:
        rep.findings.append(Finding("NIGHT_NOT_ALLOWED", f"Night shoots are not allowed at {name} ({location['quiet_hours']})."))
    if flags.get("drone") and not location["drone_allowed"]:
        rep.findings.append(Finding("DRONE_NOT_ALLOWED", f"Drone use is not allowed at {name}."))

    by_type: dict[str, list[dict]] = {}
    for row in permit_rows:
        by_type.setdefault(row["permit_type"], []).append(row)
    for ptype, reason in required_permit_types(location, flags):
        state, detail = classify_permit(by_type.get(ptype, []), on)
        line = PermitLine(ptype, state, detail, reason)
        rep.permit_lines.append(line)
        if state != "APPROVED":
            rep.findings.append(Finding(f"PERMIT_{state}", _permit_message(line, on)))

    for b in active_bookings:
        if b["location_id"] != location["id"] or b["shoot_date"] != on:
            continue
        if production_id is not None and b["production_id"] == production_id:
            rep.findings.append(Finding("DUPLICATE_BOOKING", f"Your production already holds booking #{b['id']} at {name} on {d}."))
        else:
            rep.findings.append(Finding("DOUBLE_BOOKING", f"{name} is already reserved by another production on {d}."))

    if 0 <= (date.fromisoformat(on) - today).days < 3 and rep.allowed:
        rep.findings.append(Finding("SHORT_NOTICE", "The shoot is less than 3 days away; confirm crew logistics now.", "warn"))
    return rep


def _permit_message(line: PermitLine, on: str) -> str:
    lbl = line.label
    if line.state == "PENDING":
        return f"{lbl} is still PENDING (not yet approved)."
    if line.state == "REJECTED":
        return f"{lbl} was REJECTED ({line.detail.replace('application was rejected', '').strip(' ()') or 'no reason recorded'})."
    if line.state in ("EXPIRED", "NOT_YET_VALID"):
        return f"{lbl} does not cover {pretty(on)}: {line.detail}."
    return f"{lbl} has no application on file for {pretty(on)}."


def check_date_only(location: dict, on: str, today: date) -> list[Finding]:
    out: list[Finding] = []
    if date.fromisoformat(on) < today:
        out.append(Finding("DATE_IN_PAST", f"{pretty(on)} is in the past."))
    if on in location["blackout_dates"]:
        out.append(Finding("BLACKOUT_DATE", f"{location['name']} is closed to filming on {pretty(on)} (blackout date)."))
    return out
