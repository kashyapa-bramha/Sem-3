"""SQLite access layer: schema, connection helper and first-run seeding."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS locations (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    aliases TEXT NOT NULL DEFAULT '[]',
    type TEXT NOT NULL,
    area TEXT NOT NULL,
    max_crew INTEGER NOT NULL,
    night_allowed INTEGER NOT NULL,
    drone_allowed INTEGER NOT NULL,
    quiet_hours TEXT,
    notes TEXT,
    required_permits TEXT NOT NULL,
    blackout_dates TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS productions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL UNIQUE COLLATE NOCASE
);
CREATE TABLE IF NOT EXISTS permits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    production_id INTEGER NOT NULL REFERENCES productions(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    permit_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('APPROVED','PENDING','REJECTED')),
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    reference_no TEXT,
    note TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    production_id INTEGER NOT NULL REFERENCES productions(id),
    location_id TEXT NOT NULL REFERENCES locations(id),
    shoot_date TEXT NOT NULL,
    crew_size INTEGER NOT NULL,
    night INTEGER NOT NULL DEFAULT 0,
    drone INTEGER NOT NULL DEFAULT 0,
    pyro INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('CONFIRMED','CANCELLATION_REQUESTED','CANCELLED')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_booking
    ON bookings(location_id, shoot_date)
    WHERE status IN ('CONFIRMED','CANCELLATION_REQUESTED');
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT,
    action TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT
);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init(self, seed: bool = True) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            empty = conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0] == 0
            if seed and empty:
                from .seed_data import seed_database

                seed_database(conn)

    def reset(self) -> None:
        """Drop everything and re-seed (used by tests and --reset-db)."""
        with self.connect() as conn:
            for table in ("audit_log", "sessions", "bookings", "permits", "productions", "locations"):
                conn.execute(f"DROP TABLE IF EXISTS {table}")
        self.init(seed=True)


def row_to_location(row: sqlite3.Row) -> dict:
    loc = dict(row)
    loc["aliases"] = json.loads(loc["aliases"])
    loc["required_permits"] = json.loads(loc["required_permits"])
    loc["blackout_dates"] = json.loads(loc["blackout_dates"])
    loc["night_allowed"] = bool(loc["night_allowed"])
    loc["drone_allowed"] = bool(loc["drone_allowed"])
    return loc
