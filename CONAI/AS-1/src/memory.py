
# memory.py
# Group 72 - Conversational AI
# Multi-turn Conversation Memory Management


# =========================================
# 1. INITIALIZE CONVERSATION MEMORY
# =========================================

def initialize_memory():

    return {
        "city": None,
        "location_type": None,
        "shoot_date": None,
        "location_id": None,
        "location_ids": [],
        "last_intent": None,
        "last_locations": [],
        "pending_booking": None,
        "conversation_turns": 0
    }


# =========================================
# 2. UPDATE CONVERSATION MEMORY
# =========================================

def update_memory(memory, entities, intent=None, result=None):
    """
    Update stored context using the latest user request.
    """

    if entities.get("city"):
        memory["city"] = entities["city"]

    if entities.get("location_type"):
        memory["location_type"] = entities["location_type"]

    if entities.get("shoot_date"):
        memory["shoot_date"] = entities["shoot_date"]

    if entities.get("location_id"):
        memory["location_id"] = entities["location_id"]

        memory["location_ids"] = [
            entities["location_id"]
        ]

    if intent:
        memory["last_intent"] = intent

    # Store locations returned by location searches
    if result and isinstance(result.get("data"), list):

        if result["data"]:

            memory["last_locations"] = [
                item["location_id"]
                for item in result["data"]
                if "location_id" in item
            ]

            memory["location_ids"] = (
                memory["last_locations"].copy()
            )
            
    # Preserve pending booking unless explicitly changed
    if "pending_booking" not in memory:
        memory["pending_booking"] = None

    memory["conversation_turns"] += 1
    return memory


# =========================================
# 3. RETRIEVE CONVERSATION CONTEXT
# =========================================

def get_memory(memory):

    return {
        "city": memory.get("city"),
        "location_type": memory.get("location_type"),
        "shoot_date": memory.get("shoot_date"),
        "location_id": memory.get("location_id"),
        "location_ids": memory.get("location_ids", []),
        "last_intent": memory.get("last_intent"),
        "last_locations": memory.get("last_locations", []),
        "pending_booking": memory.get("pending_booking"),
        "conversation_turns": memory.get("conversation_turns", 0)
    }


# =========================================
# 4. RESOLVE FOLLOW-UP REFERENCES
# =========================================

def resolve_context(message, memory):
    """
    Resolve references to previously discussed locations.
    Supports different natural-language expressions.
    """

    text = message.lower().strip()

    context = get_memory(memory)

    entities = {
        "city": None,
        "location_type": None,
        "shoot_date": None,
        "location_id": None,
        "location_ids": []
    }

    # Expressions referring to previous locations
    location_references = [
        "these",
        "them",
        "their",
        "those",
        "which have",
        "which are",
        "which of",
        "what about",
        "all of them",
        "both locations",
        "both of them",
        "previous locations",
        "same locations"
    ]

    # Detect whether user refers to previous locations
    refers_to_previous = any(
        phrase in text
        for phrase in location_references
    )

    if refers_to_previous:

        entities["city"] = context["city"]

        entities["location_type"] = (
            context["location_type"]
        )

        entities["location_ids"] = (
            context["last_locations"].copy()
        )

        entities["location_id"] = (
            context["location_id"]
        )

    # Reuse previously selected date
    if any(word in text for word in [
        "same date",
        "that date",
        "that day"
    ]):

        entities["shoot_date"] = context["shoot_date"]

    # Reuse previously selected location
    if any(word in text for word in [
        "same location",
        "that location"
    ]):

        entities["location_id"] = context["location_id"]

    return entities


# =========================================
# 5. RESET CONVERSATION MEMORY
# =========================================

def clear_memory():

    return initialize_memory()


# =========================================
# 6. DISPLAY MEMORY SUMMARY
# =========================================

def memory_summary(memory):

    context = get_memory(memory)

    return {
        "Selected City": context["city"] or "Not selected",
        "Location Type": (
            context["location_type"] or "Not selected"
        ),
        "Filming Date": (
            context["shoot_date"] or "Not selected"
        ),
        "Last Location": (
            context["location_id"] or "Not selected"
        ),
        "Previous Locations": (
            context["location_ids"]
        ),
        "Conversation Turns": context["conversation_turns"]
    }

