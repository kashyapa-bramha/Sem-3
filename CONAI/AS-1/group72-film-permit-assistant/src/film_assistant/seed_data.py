"""Synthetic seed data (no real people, permits or locations)."""
from __future__ import annotations

import json
import sqlite3

from .db import now_iso

LOCATIONS = [
    dict(id="L1", name="Harbour Warehouse", aliases=["harbor warehouse", "harbour wh", "harbour"],
         type="warehouse", area="Harbour District", max_crew=60, night=1, drone=0,
         quiet_hours="none (industrial zone)", notes="Port security pass required at the gate.",
         required=["OWNER_CONSENT", "FILMING_PERMIT", "FIRE_SAFETY"], blackout=["2027-02-14"]),
    dict(id="L2", name="Riverside Warehouse", aliases=["river warehouse", "riverside wh", "riverside"],
         type="warehouse", area="Riverside", max_crew=40, night=1, drone=1,
         quiet_hours="22:00-06:00", notes="Loading bay shared with a cold-storage tenant.",
         required=["OWNER_CONSENT", "FILMING_PERMIT"], blackout=[]),
    dict(id="L3", name="Old Fort Courtyard", aliases=["old fort", "fort courtyard", "fort"],
         type="heritage", area="Old Town", max_crew=30, night=0, drone=0,
         quiet_hours="shoots must finish by 18:00", notes="Protected monument: no rigging on walls.",
         required=["HERITAGE_APPROVAL", "FILMING_PERMIT", "OWNER_CONSENT"], blackout=["2027-01-26"]),
    dict(id="L4", name="City Market Street", aliases=["market street", "city market", "the market"],
         type="street", area="Old Town", max_crew=50, night=1, drone=1,
         quiet_hours="22:00-06:00", notes="Traffic diversion needs police coordination.",
         required=["FILMING_PERMIT", "ROAD_CLOSURE", "POLICE_NOC"], blackout=[]),
    dict(id="L5", name="Lakeside Park", aliases=["lake park", "lakeside", "the park"],
         type="park", area="Lakeside", max_crew=80, night=0, drone=1,
         quiet_hours="park closes at dusk", notes="No vehicles on the lawn.",
         required=["FILMING_PERMIT", "PARKS_DEPT_CONSENT"], blackout=[]),
    dict(id="L6", name="Sunrise Beach", aliases=["sunrise bay", "the beach", "beach"],
         type="beach", area="Coast", max_crew=100, night=1, drone=1,
         quiet_hours="23:00-05:00", notes="Turtle-nesting zone is out of bounds.",
         required=["FILMING_PERMIT", "COASTAL_CLEARANCE"], blackout=["2027-03-05"]),
    dict(id="L7", name="Central Railway Platform 3", aliases=["railway platform", "platform 3", "railway station"],
         type="transit", area="Midtown", max_crew=25, night=0, drone=0,
         quiet_hours="shoots only between 10:00 and 15:00", notes="Station staff escort required.",
         required=["FILMING_PERMIT", "RAILWAY_NOC"], blackout=[]),
    dict(id="L8", name="Grand Hotel Ballroom", aliases=["hotel ballroom", "grand ballroom", "ballroom"],
         type="interior", area="Midtown", max_crew=70, night=1, drone=0,
         quiet_hours="none (indoor)", notes="Hotel guests must not be filmed without consent.",
         required=["OWNER_CONSENT", "FILMING_PERMIT", "FIRE_SAFETY"], blackout=[]),
]

PRODUCTIONS = ["Monsoon Diaries", "Neon Alley", "Silver Reel"]

# (production, location, type, status, valid_from, valid_to, note)
PERMITS = [
    ("Monsoon Diaries", "L1", "OWNER_CONSENT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Monsoon Diaries", "L1", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Monsoon Diaries", "L1", "FIRE_SAFETY", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Monsoon Diaries", "L2", "OWNER_CONSENT", "APPROVED", "2027-01-01", "2027-01-31", None),
    ("Monsoon Diaries", "L2", "FILMING_PERMIT", "APPROVED", "2026-11-01", "2026-12-31", "issued for the 2026 schedule"),
    ("Monsoon Diaries", "L3", "FILMING_PERMIT", "APPROVED", "2027-02-01", "2027-02-28", None),
    ("Monsoon Diaries", "L3", "OWNER_CONSENT", "APPROVED", "2027-02-01", "2027-02-28", None),
    ("Monsoon Diaries", "L3", "HERITAGE_APPROVAL", "PENDING", "2027-02-01", "2027-02-28", "awaiting heritage board"),
    ("Monsoon Diaries", "L4", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Monsoon Diaries", "L4", "ROAD_CLOSURE", "REJECTED", "2027-02-20", "2027-02-20", "clashes with a market festival"),
    ("Neon Alley", "L4", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Neon Alley", "L4", "ROAD_CLOSURE", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Neon Alley", "L4", "POLICE_NOC", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Neon Alley", "L4", "NIGHT_SHOOT_PERMIT", "APPROVED", "2027-02-01", "2027-02-28", None),
    ("Neon Alley", "L8", "OWNER_CONSENT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Neon Alley", "L8", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Neon Alley", "L8", "FIRE_SAFETY", "PENDING", "2027-03-01", "2027-03-31", "inspection scheduled"),
    ("Silver Reel", "L5", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-06-30", None),
    ("Silver Reel", "L5", "PARKS_DEPT_CONSENT", "APPROVED", "2027-01-01", "2027-06-30", None),
    ("Silver Reel", "L6", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-06-30", None),
    ("Silver Reel", "L1", "OWNER_CONSENT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Silver Reel", "L1", "FILMING_PERMIT", "APPROVED", "2027-01-01", "2027-03-31", None),
    ("Silver Reel", "L1", "FIRE_SAFETY", "APPROVED", "2027-01-01", "2027-03-31", None),
]

# (production, location, date, crew, night, drone, pyro)
BOOKINGS = [
    ("Neon Alley", "L4", "2027-02-12", 35, 0, 0, 0),
    ("Silver Reel", "L5", "2027-01-20", 40, 0, 0, 0),
    ("Silver Reel", "L1", "2027-01-22", 30, 0, 0, 0),
]


def seed_database(conn: sqlite3.Connection) -> None:
    ts = now_iso()
    for loc in LOCATIONS:
        conn.execute(
            "INSERT INTO locations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (loc["id"], loc["name"], json.dumps(loc["aliases"]), loc["type"], loc["area"],
             loc["max_crew"], loc["night"], loc["drone"], loc["quiet_hours"], loc["notes"],
             json.dumps(loc["required"]), json.dumps(loc["blackout"])),
        )
    for title in PRODUCTIONS:
        conn.execute("INSERT INTO productions(title) VALUES (?)", (title,))
    pid = {r["title"]: r["id"] for r in conn.execute("SELECT id, title FROM productions")}
    for prod, loc, ptype, status, vf, vt, note in PERMITS:
        conn.execute(
            "INSERT INTO permits(production_id, location_id, permit_type, status, valid_from, valid_to,"
            " reference_no, note, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (pid[prod], loc, ptype, status, vf, vt, f"SEED-{ptype[:3]}-{loc}", note, ts),
        )
    for prod, loc, d, crew, night, drone, pyro in BOOKINGS:
        conn.execute(
            "INSERT INTO bookings(production_id, location_id, shoot_date, crew_size, night, drone, pyro,"
            " status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,'CONFIRMED',?,?)",
            (pid[prod], loc, d, crew, night, drone, pyro, ts, ts),
        )
