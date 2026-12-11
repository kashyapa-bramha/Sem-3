
# nlp_engine.py
# Group 72 - Conversational AI
# Natural Language Understanding and Intent Recognition

import re
from src import database, backend, memory
from datetime import datetime


# =========================================
# 1. INTENT DEFINITIONS
# =========================================

INTENTS = {
    "VIEW_LOCATIONS": [
        "show locations",
        "list locations",
        "available locations",
        "show all locations",
        "filming locations"
    ],

    "CHECK_PERMIT": [
        "check permit",
        "permit status",
        "permit approval",
        "permit for"
    ],

    "CHECK_AVAILABILITY": [
        "check availability",
        "is available",
        "is free",
        "available on",
        "free on"
    ],

    "CHECK_RESTRICTIONS": [
        "restrictions",
        "rules for",
        "restrictions for",
        "rules at"
    ],

    "CREATE_BOOKING": [
        "book location",
        "create booking",
        "make a booking",
        "reserve location",
        "reserve"
    ],

    "BOOKING_HISTORY": [
        "booking history",
        "show bookings",
        "list bookings",
        "my bookings"
    ]
}


# =========================================
# 2. INTENT RECOGNITION
# =========================================

def detect_intent(message):

    text = message.lower().strip()

    # Booking intent takes priority over availability
    # because booking requests may also contain "available".

    if any(word in text for word in [
        "book", "booking", "reserve", "reservation"
    ]):
        if any(word in text for word in [
            "history", "previous", "past", "show bookings"
        ]):
            return "BOOKING_HISTORY"

        return "CREATE_BOOKING"

    if any(word in text for word in [
        "permit", "approval"
    ]):
        return "CHECK_PERMIT"

    if any(word in text for word in [
        "restriction", "restrictions", "rules"
    ]):
        return "CHECK_RESTRICTIONS"

    if any(word in text for word in [
        "available", "availability", "free", "booked"
    ]):
        return "CHECK_AVAILABILITY"

    if any(word in text for word in [
        "show", "list", "locations", "location"
    ]):
        return "VIEW_LOCATIONS"

    return "UNKNOWN"


# =========================================
# 3. EXTRACT LOCATION ID
# =========================================

def extract_location_id(message):

    if not isinstance(message, str) or not message.strip():
        return None

    match = re.search(
        r"\bL\d{3}\b",
        message.upper()
    )

    if match:
        return match.group()

    return None



# =========================================
# 4. EXTRACT CITY
# =========================================

def extract_city(message):

    cities = [
        "Bangalore",
        "Mysore",
        "Coorg"
    ]

    text = message.lower()

    for city in cities:

        if city.lower() in text:
            return city

    return None


# =========================================
# 5. EXTRACT LOCATION TYPE
# =========================================

def extract_location_type(message):

    location_types = [
        "Outdoor",
        "Indoor",
        "Historical",
        "Studio",
        "Industrial",
        "Garden"
    ]

    text = message.lower()

    for location_type in location_types:

        if location_type.lower() in text:
            return location_type

    return None


# =========================================
# 6. EXTRACT LOCATION NAME
# =========================================

def extract_location_name(message):

    locations = database.get_all_locations()

    text = message.lower()

    for location in locations:

        name = location["location_name"]

        if name.lower() in text:
            return location["location_id"]

    return None


# =========================================
# 7. EXTRACT DATE
# =========================================

def extract_date(message):

    text = message.strip()

    # ISO format: 2027-01-20

    iso_match = re.search(
        r"\b\d{4}-\d{2}-\d{2}\b",
        text
    )

    if iso_match:

        try:
            parsed = datetime.strptime(
                iso_match.group(),
                "%Y-%m-%d"
            )

            return parsed.strftime("%Y-%m-%d")

        except ValueError:
            return None

    # Formats: 20 January 2027, January 20 2027,
    # 20 Jan 2027, Jan 20, 2027

    formats = [
        "%d %B %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%b %d %Y",
        "%b %d, %Y",
        "%d %B, %Y"
    ]

    for fmt in formats:

        try:

            parsed = datetime.strptime(
                text,
                fmt
            )

            return parsed.strftime("%Y-%m-%d")

        except ValueError:
            continue

    # Search for a date inside a longer sentence

    date_pattern = (
        r"\b\d{1,2}\s+"
        r"(?:January|February|March|April|May|June|"
        r"July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
        r"\s*,?\s+\d{4}\b"
    )

    match = re.search(
        date_pattern,
        text,
        re.IGNORECASE
    )

    if match:

        for fmt in formats:

            try:

                parsed = datetime.strptime(
                    match.group(),
                    fmt
                )

                return parsed.strftime("%Y-%m-%d")

            except ValueError:
                continue

    return None


# =========================================
# 8. EXTRACT ALL ENTITIES
# =========================================

def extract_entities(message):

    if not isinstance(message, str) or not message.strip():
        return {
            "location_id": None,
            "city": None,
            "location_type": None,
            "shoot_date": None
        }

    return {
        "location_id": (
            extract_location_id(message)
            or extract_location_name(message)
        ),
        "city": extract_city(message),
        "location_type": extract_location_type(message),
        "shoot_date": extract_date(message)
    }



# =========================================
# 9. FIND LOCATIONS USING FILTERS
# =========================================

def find_locations(entities):

    locations = database.get_all_locations()

    filtered = []

    for location in locations:

        if (
            entities["city"]
            and location["city"].lower()
            != entities["city"].lower()
        ):
            continue

        if (
            entities["location_type"]
            and location["location_type"].lower()
            != entities["location_type"].lower()
        ):
            continue

        filtered.append(location)

    return filtered


# =========================================
# 10. PROCESS USER MESSAGE
# =========================================

def process_message(message, conversation_memory=None):
    
    if not isinstance(message, str) or not message.strip():
        return {
            "intent": "UNKNOWN",
            "response": "Please enter a valid message.",
            "data": None
        }
        

    # Check for confirmation or cancellation of a pending booking
    if conversation_memory is not None:
    
        pending_booking = conversation_memory.get("pending_booking")
    
        if pending_booking:
    
            reply = message.lower().strip().rstrip(".!?")
    
            # User confirms the booking
            if reply in [
                "yes",
                "yes please",
                "yes confirm",
                "confirm",
                "confirm booking",
                "please confirm",
                "proceed",
                "proceed with booking"
            ]:
    
                result = backend.create_booking(
                    pending_booking["location_id"],
                    pending_booking["shoot_date"]
                )
    
                # Clear pending booking after processing
                conversation_memory["pending_booking"] = None
    
                return {
                    "intent": "CONFIRM_BOOKING",
                    "response": result["message"],
                    "data": result
                }
    
            # User cancels the booking
            if reply in [
                "no",
                "no thanks",
                "cancel",
                "cancel booking",
                "don't book",
                "do not book"
            ]:
    
                conversation_memory["pending_booking"] = None
    
                return {
                    "intent": "CANCEL_BOOKING",
                    "response": "Booking request cancelled. No booking was created.",
                    "data": None
                }
    
    intent = detect_intent(message)
    entities = extract_entities(message)

    # Retrieve context from previous conversation
    if conversation_memory is not None:

        previous_context = memory.resolve_context(
            message,
            conversation_memory
        )

        for key, value in previous_context.items():

            if value and not entities.get(key):
                entities[key] = value

    # -------------------------------------
    # View locations
    # -------------------------------------

    if intent == "VIEW_LOCATIONS":

        locations = find_locations(entities)

        if not locations:
            return {
                "intent": intent,
                "response": "No matching filming locations found.",
                "data": []
            }

        response = "Here are the matching filming locations:"

        return {
            "intent": intent,
            "response": response,
            "data": locations
        }


    # -------------------------------------
    # Check permit - supports multiple locations
    # -------------------------------------

    if intent == "CHECK_PERMIT":

        location_ids = entities.get("location_ids", [])

        # Also support a single location
        if not location_ids and entities.get("location_id"):
            location_ids = [entities["location_id"]]

        if not location_ids:
            return {
                "intent": intent,
                "response": (
                    "Please provide a location ID or name."
                ),
                "data": None
            }

        permit_results = []

        for location_id in location_ids:

            result = database.get_permit_status(
                location_id
            )

            if result:

                permit_results.append({
                    "location_id": location_id,
                    "location_name": result["location_name"],
                    "permit_status": (
                        result["permit_status"]
                        or "No permit record"
                    )
                })

        if not permit_results:
            return {
                "intent": intent,
                "response": "No matching permit records found.",
                "data": None
            }

        approved = [
            item for item in permit_results
            if item["permit_status"] == "Approved"
        ]

        names = ", ".join(
            item["location_name"] for item in approved
        )

        if approved:
            response = (
                f"{len(approved)} location(s) have approved "
                f"permits: {names}."
            )
        else:
            response = "None of the selected locations have approved permits."

        return {
            "intent": intent,
            "response": response,
            "data": permit_results
        }


    # -------------------------------------
    # Check restrictions - multiple locations
    # -------------------------------------

    if intent == "CHECK_RESTRICTIONS":

        location_ids = entities.get("location_ids", [])

        # Support a single location too
        if not location_ids and entities.get("location_id"):
            location_ids = [entities["location_id"]]

        if not location_ids:
            return {
                "intent": intent,
                "response": (
                    "Please specify a location ID or name."
                ),
                "data": None
            }

        restriction_results = []

        for location_id in location_ids:

            result = backend.check_restrictions(
                location_id
            )

            if result["success"]:

                restriction_results.append({
                    "location_id": location_id,
                    "location_name": result["location"],
                    "restrictions": result["restrictions"]
                })

        if not restriction_results:
            return {
                "intent": intent,
                "response": "No matching location records found.",
                "data": None
            }

        response = "Here are the location restrictions:"

        return {
            "intent": intent,
            "response": response,
            "data": restriction_results
        }



    # -------------------------------------
    # Check availability - multiple locations
    # -------------------------------------

    if intent == "CHECK_AVAILABILITY":

        # Get locations from conversation memory
        location_ids = entities.get("location_ids", [])

        # Support a single location ID
        if not location_ids and entities.get("location_id"):
            location_ids = [entities["location_id"]]

        # Get filming date
        shoot_date = entities.get("shoot_date")

        if not location_ids or not shoot_date:

            return {
                "intent": intent,
                "response": (
                    "Please provide a location and filming date. "
                    "Example: Which locations are available "
                    "on 25 January 2027?"
                ),
                "data": None
            }

        availability_results = []

        # Check every location
        for location_id in location_ids:

            result = backend.check_availability(
                location_id,
                shoot_date
            )

            availability_results.append({
                "location_id": location_id,
                **result
            })

        # Prepare combined response
        response_lines = []

        for item in availability_results:

            response_lines.append(
                f"{item['location_id']}: {item['message']}"
            )

        response = (
            f"Availability results for {shoot_date}:\n"
            + "\n".join(response_lines)
        )

        return {
            "intent": intent,
            "response": response,
            "data": availability_results
        }


    # -------------------------------------
    # Create booking - requires confirmation
    # -------------------------------------

    if intent == "CREATE_BOOKING":
    
        location_id = entities["location_id"]
        shoot_date = entities["shoot_date"]
    
        if not location_id or not shoot_date:
    
            return {
                "intent": intent,
                "response": (
                    "To create a booking, please provide "
                    "a location ID or name and a filming date. "
                    "Example: Book L001 on 20 January 2027."
                ),
                "data": None
            }
    
        # Check location availability
        availability = backend.check_availability(
            location_id,
            shoot_date
        )
    
        if not availability["success"]:
    
            return {
                "intent": intent,
                "response": availability["message"],
                "data": availability
            }
    
        # Check permit approval
        permit = backend.validate_permit(
            location_id,
            shoot_date
        )
    
        if not permit["success"]:
    
            return {
                "intent": intent,
                "response": permit["message"],
                "data": permit
            }
    
        # Store booking request without creating booking
        if conversation_memory is not None:
    
            conversation_memory["pending_booking"] = {
                "location_id": location_id,
                "shoot_date": shoot_date
            }
    
        return {
            "intent": intent,
            "response": (
                f"Location {location_id} is available and its permit "
                f"is valid for {shoot_date}. "
                "Would you like me to confirm this booking? "
                "Please reply Yes or No."
            ),
            "data": {
                "location_id": location_id,
                "shoot_date": shoot_date,
                "status": "Awaiting confirmation"
            }
        }


    # -------------------------------------
    # Booking history
    # -------------------------------------

    if intent == "BOOKING_HISTORY":

        location_id = entities["location_id"]

        history = backend.get_booking_history(
            location_id
        )

        return {
            "intent": intent,
            "response": "Here is the booking history.",
            "data": history
        }

    # -------------------------------------
    # Unknown intent
    # -------------------------------------

    return {
        "intent": "UNKNOWN",
        "response": (
            "Sorry, I could not understand your request. "
            "You can ask about filming locations, permits, "
            "availability, restrictions or bookings."
        ),
        "data": None
    }

