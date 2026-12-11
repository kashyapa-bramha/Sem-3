
# database.py

import sqlite3
import csv
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Database file location
DB_PATH = PROJECT_ROOT / "film_production.db"

# Sample location dataset
CSV_PATH = BASE_DIR / "data" / "sample_locations.csv"


# -----------------------------------------
# 1. Database connection
# -----------------------------------------

def get_connection():
    """Create and return a SQLite database connection."""

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


# -----------------------------------------
# 2. Create database tables
# -----------------------------------------

def create_tables():

    conn = get_connection()
    cursor = conn.cursor()

    # Locations table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS locations (
            location_id TEXT PRIMARY KEY,
            location_name TEXT NOT NULL,
            city TEXT NOT NULL,
            location_type TEXT,
            restrictions TEXT
        )
    """)

    # Permits table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS permits (
            permit_id TEXT PRIMARY KEY,
            location_id TEXT NOT NULL,
            permit_status TEXT NOT NULL,
            valid_from TEXT,
            valid_to TEXT,
            FOREIGN KEY(location_id)
                REFERENCES locations(location_id)
        )
    """)

    # Bookings table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            booking_id TEXT PRIMARY KEY,
            location_id TEXT NOT NULL,
            shoot_date TEXT NOT NULL,
            booking_status TEXT NOT NULL,
            FOREIGN KEY(location_id)
                REFERENCES locations(location_id),
            UNIQUE(location_id, shoot_date)
        )
    """)

    conn.commit()
    conn.close()

    print("Database tables created successfully!")


# -----------------------------------------
# 3. Load locations from CSV
# -----------------------------------------

def load_locations():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Location dataset not found: {CSV_PATH}"
        )

    conn = get_connection()
    cursor = conn.cursor()

    with open(CSV_PATH, "r", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            cursor.execute("""
                INSERT OR IGNORE INTO locations
                (location_id, location_name, city,
                 location_type, restrictions)
                VALUES (?, ?, ?, ?, ?)
            """, (
                row["location_id"],
                row["location_name"],
                row["city"],
                row["location_type"],
                row["restrictions"]
            ))

    conn.commit()
    conn.close()

    print("Location data loaded successfully!")


# -----------------------------------------
# 4. Insert demonstration permit records
# -----------------------------------------

def seed_permits():

    permits = [
        ("P001", "L001", "Approved", "2027-01-01", "2027-12-31"),
        ("P002", "L002", "Pending", "2027-01-01", "2027-12-31"),
        ("P003", "L003", "Approved", "2027-01-01", "2027-12-31"),
        ("P004", "L004", "Rejected", "2027-01-01", "2027-12-31"),
        ("P005", "L005", "Approved", "2027-01-01", "2027-12-31")
    ]

    conn = get_connection()

    conn.executemany("""
        INSERT OR IGNORE INTO permits
        (permit_id, location_id, permit_status,
         valid_from, valid_to)
        VALUES (?, ?, ?, ?, ?)
    """, permits)

    conn.commit()
    conn.close()

    print("Demonstration permit records inserted!")


# -----------------------------------------
# 5. Insert demonstration bookings
# -----------------------------------------

def seed_bookings():

    bookings = [
        ("B001", "L001", "2027-01-15", "Confirmed"),
        ("B002", "L003", "2027-01-20", "Confirmed"),
        ("B003", "L005", "2027-01-15", "Confirmed")
    ]

    conn = get_connection()

    conn.executemany("""
        INSERT OR IGNORE INTO bookings
        (booking_id, location_id, shoot_date, booking_status)
        VALUES (?, ?, ?, ?)
    """, bookings)

    conn.commit()
    conn.close()

    print("Demonstration booking records inserted!")


# -----------------------------------------
# 6. Initialize complete database
# -----------------------------------------

def initialize_database():

    create_tables()
    load_locations()
    seed_permits()
    seed_bookings()

    print("Database initialization completed!")


# -----------------------------------------
# 7. Retrieve all locations
# -----------------------------------------

def get_all_locations():

    conn = get_connection()

    rows = conn.execute("""
        SELECT * FROM locations
        ORDER BY location_id
    """).fetchall()

    conn.close()

    return [dict(row) for row in rows]


# -----------------------------------------
# 8. Retrieve individual location
# -----------------------------------------

def get_location(location_id):

    conn = get_connection()

    row = conn.execute("""
        SELECT * FROM locations
        WHERE location_id = ?
    """, (location_id,)).fetchone()

    conn.close()

    return dict(row) if row else None


# -----------------------------------------
# 9. Retrieve permit status
# -----------------------------------------

def get_permit_status(location_id):

    conn = get_connection()

    row = conn.execute("""
        SELECT
            l.location_name,
            p.permit_status,
            p.valid_from,
            p.valid_to
        FROM locations l
        LEFT JOIN permits p
        ON l.location_id = p.location_id
        WHERE l.location_id = ?
        ORDER BY p.valid_from DESC
        LIMIT 1
    """, (location_id,)).fetchone()

    conn.close()

    return dict(row) if row else None


# -----------------------------------------
# 10. Display database summary
# -----------------------------------------

def database_summary():

    conn = get_connection()

    summary = {}

    for table in ["locations", "permits", "bookings"]:

        count = conn.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        summary[table] = count

    conn.close()

    return summary


# Run initialization when executed directly
if __name__ == "__main__":

    initialize_database()

    print("\nDatabase Summary:")
    print(database_summary())

