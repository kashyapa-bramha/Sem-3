
# backend.py

from src import database
from datetime import datetime, date
import uuid


# -----------------------------------------
# 1. Validate date format
# -----------------------------------------

def validate_date(shoot_date):
    """
    Check whether the supplied date is valid.
    Expected format: YYYY-MM-DD
    """

    try:
        parsed_date = datetime.strptime(
            shoot_date, "%Y-%m-%d"
        ).date()

        return parsed_date

    except (ValueError, TypeError):
        raise ValueError(
            "Invalid date. Please use YYYY-MM-DD format."
        )


# -----------------------------------------
# 2. Check location availability
# -----------------------------------------

def check_availability(location_id, shoot_date):
    """
    Check whether a location is already booked
    on the requested filming date.
    """

    try:
        validate_date(shoot_date)

        location = database.get_location(location_id)

        if not location:
            return {
                "success": False,
                "message": "Location ID not found."
            }

        conn = database.get_connection()

        booking = conn.execute("""
            SELECT booking_id, booking_status
            FROM bookings
            WHERE location_id = ?
            AND shoot_date = ?
        """, (location_id, shoot_date)).fetchone()

        conn.close()

        if booking:
            return {
                "success": False,
                "message": "Location is already booked on this date."
            }

        return {
            "success": True,
            "message": "Location is available."
        }

    except ValueError as error:
        return {
            "success": False,
            "message": str(error)
        }


# -----------------------------------------
# 3. Validate filming permit
# -----------------------------------------

def validate_permit(location_id, shoot_date):
    """
    Check permit approval and validity
    for the requested filming date.
    """

    try:
        requested_date = validate_date(shoot_date)

        location = database.get_location(location_id)

        if not location:
            return {
                "success": False,
                "message": "Location ID not found."
            }

        conn = database.get_connection()

        permit = conn.execute("""
            SELECT permit_status, valid_from, valid_to
            FROM permits
            WHERE location_id = ?
            ORDER BY valid_from DESC
            LIMIT 1
        """, (location_id,)).fetchone()

        conn.close()

        if not permit:
            return {
                "success": False,
                "message": "No permit record found."
            }

        if permit["permit_status"] != "Approved":
            return {
                "success": False,
                "message": (
                    "Booking blocked. Permit status is "
                    + permit["permit_status"] + "."
                )
            }

        valid_from = datetime.strptime(
            permit["valid_from"], "%Y-%m-%d"
        ).date()

        valid_to = datetime.strptime(
            permit["valid_to"], "%Y-%m-%d"
        ).date()

        if not valid_from <= requested_date <= valid_to:
            return {
                "success": False,
                "message": "Permit is not valid for the requested date."
            }

        return {
            "success": True,
            "message": "Permit is approved and valid."
        }

    except ValueError as error:
        return {
            "success": False,
            "message": str(error)
        }


# -----------------------------------------
# 4. Check location restrictions
# -----------------------------------------

def check_restrictions(location_id):
    """
    Retrieve restrictions for a filming location.
    """

    location = database.get_location(location_id)

    if not location:
        return {
            "success": False,
            "message": "Location ID not found."
        }

    return {
        "success": True,
        "location": location["location_name"],
        "restrictions": location["restrictions"]
    }


# -----------------------------------------
# 5. Create filming booking
# -----------------------------------------

def create_booking(location_id, shoot_date):
    """
    Create a booking only if:
    1. Location exists.
    2. Date is valid and not in the past.
    3. Location is available.
    4. Permit is approved and valid.
    """

    try:
        requested_date = validate_date(shoot_date)

        if requested_date < date.today():
            return {
                "success": False,
                "message": "Cannot book a date in the past."
            }

        availability = check_availability(
            location_id, shoot_date
        )

        if not availability["success"]:
            return availability

        permit = validate_permit(
            location_id, shoot_date
        )

        if not permit["success"]:
            return permit

        booking_id = "B" + uuid.uuid4().hex[:8].upper()

        conn = database.get_connection()

        try:
            conn.execute("""
                INSERT INTO bookings
                (booking_id, location_id, shoot_date, booking_status)
                VALUES (?, ?, ?, ?)
            """, (
                booking_id,
                location_id,
                shoot_date,
                "Confirmed"
            ))

            conn.commit()

        finally:
            conn.close()

        return {
            "success": True,
            "booking_id": booking_id,
            "message": "Booking created successfully."
        }

    except ValueError as error:
        return {
            "success": False,
            "message": str(error)
        }

    except Exception as error:
        return {
            "success": False,
            "message": "Booking failed: " + str(error)
        }


# -----------------------------------------
# 6. Retrieve booking history
# -----------------------------------------

def get_booking_history(location_id=None):
    """
    Retrieve all bookings or bookings
    for a specific location.
    """

    conn = database.get_connection()

    if location_id:

        rows = conn.execute("""
            SELECT
                b.booking_id,
                l.location_name,
                b.location_id,
                b.shoot_date,
                b.booking_status
            FROM bookings b
            JOIN locations l
            ON b.location_id = l.location_id
            WHERE b.location_id = ?
            ORDER BY b.shoot_date
        """, (location_id,)).fetchall()

    else:

        rows = conn.execute("""
            SELECT
                b.booking_id,
                l.location_name,
                b.location_id,
                b.shoot_date,
                b.booking_status
            FROM bookings b
            JOIN locations l
            ON b.location_id = l.location_id
            ORDER BY b.shoot_date
        """).fetchall()

    conn.close()

    return [dict(row) for row in rows]

