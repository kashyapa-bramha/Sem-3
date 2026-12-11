
# app.py
# Group 72 - Conversational AI
# Film-Production Location and Permit Coordination Assistant

import streamlit as st
import pandas as pd
from src import database, backend, nlp_engine, memory

from datetime import date, timedelta


# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Film Production Assistant",
    page_icon="🎬",
    layout="wide"
)


# =========================================
# 2. INITIALIZE DATABASE
# =========================================

@st.cache_resource
def initialize_app_database():
    database.initialize_database()
    return True


initialize_app_database()


# =========================================
# 3. APPLICATION HEADER
# =========================================

st.title("🎬 Film-Production Location Assistant")

st.write(
    "A Conversational AI assistant for managing "
    "filming locations, permits and bookings."
)

st.divider()


# =========================================
# 4. SIDEBAR NAVIGATION
# =========================================

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Choose a section",
    [
        "Home",
        "View Locations",
        "Check Permits",
        "Check Availability",
        "Create Booking",
        "Booking History",
        "AI Chatbot",
        "Testing & Administration"
    ]
)

# =========================================
# SAMPLE QUESTIONS IN SIDEBAR
# =========================================

st.sidebar.divider()

st.sidebar.markdown("### 💬 Sample AI Questions")

st.sidebar.markdown("""
**Location Discovery**
- Show me locations in Bangalore

**Permit Checking**
- Which locations have approved permits?

**Restrictions**
- What are the restrictions for L001?

**Availability**
- Is location L003 available on 25 January 2027?

**Booking**
- Book location L003 on 25 January 2027
""")

# =========================================
# 5. HOME DASHBOARD
# =========================================

if menu == "Home":

    st.header("Welcome to Group 72 Assistant")

    st.write(
        "Manage filming locations, permits and "
        "production bookings through one application."
    )

    summary = database.database_summary()

    col1, col2, col3 = st.columns(3)

    col1.metric("Locations", summary["locations"])
    col2.metric("Permits", summary["permits"])
    col3.metric("Bookings", summary["bookings"])

    st.info(
        "Use the navigation menu to explore locations "
        "and manage filming bookings."
    )


# =========================================
# 6. VIEW LOCATIONS
# =========================================

elif menu == "View Locations":

    st.header("Filming Location Records")

    locations = database.get_all_locations()

    if locations:

        df = pd.DataFrame(locations)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total location records: {len(locations)}"
        )

    else:
        st.warning("No locations found.")


# =========================================
# 7. CHECK PERMITS
# =========================================

elif menu == "Check Permits":

    st.header("Permit Status Checker")

    location_id = st.text_input(
        "Enter Location ID",
        placeholder="Example: L001"
    )

    if st.button("Check Permit", type="primary"):

        if location_id.strip():

            result = database.get_permit_status(
                location_id.strip().upper()
            )

            if result:

                st.subheader(result["location_name"])

                status = result["permit_status"]

                if status == "Approved":
                    st.success("Permit Approved")

                elif status == "Pending":
                    st.warning("Permit Pending")

                elif status == "Rejected":
                    st.error("Permit Rejected")

                else:
                    st.info("No permit record available.")

                st.write(
                    "Valid from:",
                    result["valid_from"]
                )

                st.write(
                    "Valid until:",
                    result["valid_to"]
                )

            else:
                st.error("Location ID not found.")

        else:
            st.warning("Please enter a Location ID.")


# =========================================
# 8. CHECK AVAILABILITY
# =========================================

elif menu == "Check Availability":

    st.header("Filming Location Availability")

    location_id = st.text_input(
        "Location ID",
        placeholder="Example: L001",
        key="availability_location"
    )

    shoot_date = st.date_input(
        "Select filming date",
        value=date.today() + timedelta(days=7),
        min_value=date.today(),
        key="availability_date"
    )

    if st.button("Check Availability", type="primary"):

        result = backend.check_availability(
            location_id.strip().upper(),
            shoot_date.isoformat()
        )

        if result["success"]:
            st.success(result["message"])
        else:
            st.error(result["message"])


# =========================================
# 9. CREATE BOOKING
# =========================================

elif menu == "Create Booking":

    st.header("Create Filming Booking")

    st.write(
        "A booking will only be created if the location "
        "is available and its filming permit is approved."
    )

    with st.form("booking_form"):

        location_id = st.text_input(
            "Location ID",
            placeholder="Example: L001"
        )

        shoot_date = st.date_input(
            "Filming date",
            value=date.today() + timedelta(days=7),
            min_value=date.today()
        )

        submit = st.form_submit_button(
            "Validate and Create Booking",
            type="primary"
        )

    if submit:

        if not location_id.strip():

            st.warning("Please enter a Location ID.")

        else:

            location_id = location_id.strip().upper()

            # Validate location restrictions
            restriction = backend.check_restrictions(
                location_id
            )

            if not restriction["success"]:

                st.error(restriction["message"])

            else:

                # Check permit
                permit = backend.validate_permit(
                    location_id,
                    shoot_date.isoformat()
                )

                # Check availability
                availability = backend.check_availability(
                    location_id,
                    shoot_date.isoformat()
                )

                if not permit["success"]:

                    st.error(permit["message"])

                elif not availability["success"]:

                    st.error(availability["message"])

                else:

                    st.info(
                        "Location: "
                        + restriction["location"]
                    )

                    st.write(
                        "Restrictions: "
                        + restriction["restrictions"]
                    )

                    result = backend.create_booking(
                        location_id,
                        shoot_date.isoformat()
                    )

                    if result["success"]:

                        st.success(result["message"])

                        st.write(
                            "Booking ID:",
                            result["booking_id"]
                        )

                    else:
                        st.error(result["message"])


# =========================================
# 10. BOOKING HISTORY
# =========================================

elif menu == "Booking History":

    st.header("Filming Booking History")

    location_filter = st.text_input(
        "Filter by Location ID (optional)",
        placeholder="Leave blank to show all bookings"
    )

    if location_filter.strip():

        bookings = backend.get_booking_history(
            location_filter.strip().upper()
        )

    else:

        bookings = backend.get_booking_history()

    if bookings:

        df = pd.DataFrame(bookings)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Total bookings: {len(bookings)}"
        )

    else:

        st.info("No bookings found.")



# =========================================
# 11. AI CHATBOT WITH CONVERSATION MEMORY
# =========================================

elif menu == "AI Chatbot":

    st.header("💬 Film Production AI Chatbot")

    st.write(
        "Ask questions about filming locations, "
        "permits, availability, restrictions and bookings."
    )

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Initialize conversation memory
    if "conversation_memory" not in st.session_state:
        st.session_state.conversation_memory = (
            memory.initialize_memory()
        )

    # Clear conversation
    if st.button("Clear Conversation"):

        st.session_state.chat_history = []

        st.session_state.conversation_memory = (
            memory.clear_memory()
        )

        st.rerun()

    # Display conversation memory for debugging
    
    with st.expander("🧠 View Conversation Memory"):
    
        st.json(
            memory.memory_summary(
                st.session_state.conversation_memory
            )
        )

    st.divider()

    # Display previous messages
    for msg in st.session_state.chat_history:

        with st.chat_message(msg["role"]):

            st.write(msg["content"])

            data = msg.get("data")

            if isinstance(data, list) and data:

                st.dataframe(
                    pd.DataFrame(data),
                    use_container_width=True,
                    hide_index=True
                )

            elif isinstance(data, dict) and data:

                st.json(data)

    # Chat input
    user_input = st.chat_input(
        "Ask about locations, permits or bookings..."
    )

    # IMPORTANT:
    # Process messages ONLY when a new valid message is submitted.

    if user_input is not None and user_input.strip():

        user_input = user_input.strip()

        # Save user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input,
            "data": None
        })

        try:

            # Extract current entities
            entities = nlp_engine.extract_entities(
                user_input
            )

            # Process using previous conversation context
            result = nlp_engine.process_message(
                user_input,
                st.session_state.conversation_memory
            )

            # Update conversation memory
            st.session_state.conversation_memory = (
                memory.update_memory(
                    st.session_state.conversation_memory,
                    entities,
                    result["intent"],
                    result
                )
            )

            # Prepare response
            response = result["response"]

            response += (
                f"\n\nDetected intent: {result['intent']}"
            )

            # Save assistant response
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response,
                "data": result.get("data")
            })

        except Exception as error:

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": (
                    "Sorry, something went wrong while "
                    "processing your request. Please try again."
                ),
                "data": None
            })

            # Show diagnostic details for development
            st.error(f"Development error: {error}")

        # Rerun ONLY after processing a new message
        st.rerun()

# =========================================
# 12. TESTING AND ADMINISTRATION
# =========================================

elif menu == "Testing & Administration":

    st.header("System Testing Dashboard")

    st.write(
        "Execute predefined functional tests to verify "
        "the database and backend operations."
    )

    if st.button("Run All Functional Tests", type="primary"):

        test_results = []

        # Test 1: Valid location
        result = database.get_location("L001")

        test_results.append({
            "Test": "Valid location lookup",
            "Expected": "Location found",
            "Actual": "Location found" if result else "Not found",
            "Status": "PASS" if result else "FAIL"
        })

        # Test 2: Invalid location
        result = database.get_location("L999")

        test_results.append({
            "Test": "Invalid location lookup",
            "Expected": "Not found",
            "Actual": "Not found" if result is None else "Found",
            "Status": "PASS" if result is None else "FAIL"
        })

        # Test 3: Approved permit
        result = backend.validate_permit(
            "L001", "2027-01-16"
        )

        test_results.append({
            "Test": "Approved permit validation",
            "Expected": "Approved",
            "Actual": result["message"],
            "Status": "PASS" if result["success"] else "FAIL"
        })

        # Test 4: Pending permit
        result = backend.validate_permit(
            "L002", "2027-01-16"
        )

        test_results.append({
            "Test": "Pending permit rejection",
            "Expected": "Booking blocked",
            "Actual": result["message"],
            "Status": "PASS" if not result["success"] else "FAIL"
        })

        # Test 5: Rejected permit
        result = backend.validate_permit(
            "L004", "2027-01-16"
        )

        test_results.append({
            "Test": "Rejected permit validation",
            "Expected": "Booking blocked",
            "Actual": result["message"],
            "Status": "PASS" if not result["success"] else "FAIL"
        })

        # Test 6: Already booked date
        result = backend.check_availability(
            "L001", "2027-01-15"
        )

        test_results.append({
            "Test": "Duplicate date availability",
            "Expected": "Unavailable",
            "Actual": result["message"],
            "Status": "PASS" if not result["success"] else "FAIL"
        })

        # Test 7: Invalid date
        result = backend.check_availability(
            "L001", "invalid-date"
        )

        test_results.append({
            "Test": "Invalid date handling",
            "Expected": "Graceful error",
            "Actual": result["message"],
            "Status": "PASS" if not result["success"] else "FAIL"
        })

        # Display results
        df = pd.DataFrame(test_results)

        st.subheader("Functional Test Results")

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        passed = sum(
            1 for test in test_results
            if test["Status"] == "PASS"
        )

        failed = len(test_results) - passed

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Tests", len(test_results))
        col2.metric("Passed", passed)
        col3.metric("Failed", failed)

        if failed == 0:
            st.success("All functional tests passed!")

        else:
            st.error(
                "Some tests failed. Review the results above."
            )

    st.divider()

    st.subheader("Database Information")

    st.json(database.database_summary())


# =========================================
# 12. FOOTER
# =========================================

st.divider()

st.caption(
    "BITS Pilani WILP | AIMLCZG521 | Group 72"
)
