"""Hand-written labelled utterances for NLU evaluation (reference date 2026-12-06).

Each row: (utterance, expected_intent, expected_entities). Only listed entity keys are scored.
"""

EVAL_TODAY = "2026-12-06"

EVAL_SET = [
    # CHECK_PERMITS
    ("Is the Harbour Warehouse approved for 15 Jan 2027?", "CHECK_PERMITS", {"location_id": "L1", "date": "2027-01-15"}),
    ("Which permits are missing for Old Fort Courtyard on 10 Feb 2027?", "CHECK_PERMITS", {"location_id": "L3", "date": "2027-02-10"}),
    ("Check permit status for Lakeside Park on 2027-01-20", "CHECK_PERMITS", {"location_id": "L5", "date": "2027-01-20"}),
    ("do we have all clearances for sunrise beach on 3 March 2027", "CHECK_PERMITS", {"location_id": "L6", "date": "2027-03-03"}),
    ("Are our permits valid for Riverside Warehouse on 12 Jan 2027?", "CHECK_PERMITS", {"location_id": "L2", "date": "2027-01-12"}),
    ("Is the filming permit approved for City Market Street on 20 Feb 2027", "CHECK_PERMITS", {"location_id": "L4", "permit_type": "FILMING_PERMIT"}),
    ("what's the permit situation at the grand hotel ballroom on 5 Mar 2027", "CHECK_PERMITS", {"location_id": "L8", "date": "2027-03-05"}),
    ("Has the heritage approval come through for the old fort on 10 Feb 2027?", "CHECK_PERMITS", {"location_id": "L3", "permit_type": "HERITAGE_APPROVAL"}),
    # RESTRICTIONS
    ("What are the restrictions at Old Fort Courtyard?", "RESTRICTIONS", {"location_id": "L3"}),
    ("Can we fly a drone at Lakeside Park?", "RESTRICTIONS", {"location_id": "L5", "flags": {"drone": True}}),
    ("Is night shooting allowed at Sunrise Beach?", "RESTRICTIONS", {"location_id": "L6", "flags": {"night": True}}),
    ("What's the maximum crew size at Harbour Warehouse?", "RESTRICTIONS", {"location_id": "L1"}),
    ("Are there any quiet hours at City Market Street?", "RESTRICTIONS", {"location_id": "L4"}),
    ("tell me the rules for Central Railway Platform 3", "RESTRICTIONS", {"location_id": "L7"}),
    ("Can we use pyrotechnics at Riverside Warehouse?", "RESTRICTIONS", {"location_id": "L2", "flags": {"pyro": True}}),
    ("What is the crew limit at Grand Hotel Ballroom?", "RESTRICTIONS", {"location_id": "L8"}),
    # AVAILABILITY
    ("Is Riverside Warehouse free on 22 Jan 2027?", "AVAILABILITY", {"location_id": "L2", "date": "2027-01-22"}),
    ("Is Lakeside Park available on 20 January 2027?", "AVAILABILITY", {"location_id": "L5", "date": "2027-01-20"}),
    ("Can we shoot at Sunrise Beach on 10 Mar 2027?", "AVAILABILITY", {"location_id": "L6", "date": "2027-03-10"}),
    ("Is Old Fort Courtyard booked on 26 Jan 2027", "AVAILABILITY", {"location_id": "L3", "date": "2027-01-26"}),
    ("check availability of the warehouse on 22 Jan 2027", "AVAILABILITY", {"location_candidates": ["L1", "L2"], "date": "2027-01-22"}),
    ("Is Harbour Warehouse free tomorrow?", "AVAILABILITY", {"location_id": "L1", "date": "2026-12-07"}),
    # BOOK
    ("Book Harbour Warehouse for 15 Jan 2027", "BOOK", {"location_id": "L1", "date": "2027-01-15"}),
    ("Please reserve City Market Street on 25 Feb 2027 for 30 crew", "BOOK", {"location_id": "L4", "date": "2027-02-25", "crew_size": 30}),
    ("I want to shoot at Lakeside Park on 18 Jan 2027", "BOOK", {"location_id": "L5", "date": "2027-01-18"}),
    ("schedule a shoot at Sunrise Beach on 2027-03-10 with 40 people", "BOOK", {"location_id": "L6", "date": "2027-03-10", "crew_size": 40}),
    ("Book Old Fort Courtyard on 10 Feb 2027 for a night shoot with 20 crew", "BOOK", {"location_id": "L3", "crew_size": 20, "flags": {"night": True}}),
    ("book it", "BOOK", {}),
    ("We're shooting at Riverside Warehouse on 12 Jan 2027", "BOOK", {"location_id": "L2", "date": "2027-01-12"}),
    ("Reserve the beach for 12 March 2027 without a drone", "BOOK", {"location_id": "L6", "date": "2027-03-12", "flags": {"drone": False}}),
    # APPLY_PERMIT
    ("Apply for the missing permits", "APPLY_PERMIT", {"permit_type": "ALL"}),
    ("Please submit an application for heritage approval", "APPLY_PERMIT", {"permit_type": "HERITAGE_APPROVAL"}),
    ("Request a road closure permit for City Market Street on 20 Feb 2027", "APPLY_PERMIT", {"location_id": "L4", "permit_type": "ROAD_CLOSURE", "date": "2027-02-20"}),
    ("apply for police NOC", "APPLY_PERMIT", {"permit_type": "POLICE_NOC"}),
    ("file the fire safety clearance for Harbour Warehouse", "APPLY_PERMIT", {"location_id": "L1", "permit_type": "FIRE_SAFETY"}),
    # CANCEL_BOOKING / LIST_BOOKINGS
    ("Cancel booking 2", "CANCEL_BOOKING", {"booking_id": 2}),
    ("please cancel reservation #3", "CANCEL_BOOKING", {"booking_id": 3}),
    ("withdraw my booking number 1", "CANCEL_BOOKING", {"booking_id": 1}),
    ("show my bookings", "LIST_BOOKINGS", {}),
    ("What have we booked so far?", "LIST_BOOKINGS", {}),
    ("list all bookings", "LIST_BOOKINGS", {}),
    # LIST_LOCATIONS
    ("Which locations are free on 20 Jan 2027?", "LIST_LOCATIONS", {"date": "2027-01-20"}),
    ("list locations", "LIST_LOCATIONS", {}),
    ("show me the warehouses", "LIST_LOCATIONS", {"loc_type": "warehouse"}),
    ("what heritage locations do you have?", "LIST_LOCATIONS", {"loc_type": "heritage"}),
    # SET_PRODUCTION
    ("We're shooting Monsoon Diaries", "SET_PRODUCTION", {"production_title": "Monsoon Diaries"}),
    ("I'm with Neon Alley", "SET_PRODUCTION", {"production_title": "Neon Alley"}),
    ("Our production is Silver Reel", "SET_PRODUCTION", {"production_title": "Silver Reel"}),
    # dialogue acts
    ("yes", "CONFIRM", {}),
    ("yes, go ahead", "CONFIRM", {}),
    ("sure", "CONFIRM", {}),
    ("no", "DENY", {}),
    ("never mind", "DENY", {}),
    ("nope", "DENY", {}),
    ("hello", "GREET", {}),
    ("good morning", "GREET", {}),
    ("help", "HELP", {}),
    ("what can you do?", "HELP", {}),
    ("start over", "RESET", {}),
    # out of scope / unknown
    ("what's the weather tomorrow", "OUT_OF_SCOPE", {}),
    ("book me a flight to Mumbai", "OUT_OF_SCOPE", {}),
    ("can you arrange catering for the crew", "OUT_OF_SCOPE", {}),
    ("asdf qwerty", "UNKNOWN", {}),
    ("hmm", "UNKNOWN", {}),
    # slot answers
    ("25 people", "PROVIDE_INFO", {"crew_size": 25}),
    ("15 Jan 2027", "PROVIDE_INFO", {"date": "2027-01-15"}),
    ("Riverside Warehouse", "PROVIDE_INFO", {"location_id": "L2"}),
    ("the second one", "PROVIDE_INFO", {"choice_index": 1}),
    ("Harbor Warehouse", "PROVIDE_INFO", {"location_id": "L1"}),
]


# Harder paraphrases, typos and unusual phrasings written after the main set; scored separately
# so the headline number is not read as out-of-sample accuracy.
STRESS_SET = [
    ("can u book riverside warehouse for 12 jan 2027", "BOOK", {"location_id": "L2", "date": "2027-01-12"}),
    ("do i need any permits for lakeside park on 20 jan 2027", "CHECK_PERMITS", {"location_id": "L5", "date": "2027-01-20"}),
    ("what paperwork is left for the old fort on 10 feb 2027", "CHECK_PERMITS", {"location_id": "L3", "date": "2027-02-10"}),
    ("Is the harbor warehouse taken on 22 Jan 2027", "AVAILABILITY", {"location_id": "L1", "date": "2027-01-22"}),
    ("Any drone rules at sunrise beach?", "RESTRICTIONS", {"location_id": "L6", "flags": {"drone": True}}),
    ("how many people can fit at the old fort", "RESTRICTIONS", {"location_id": "L3"}),
    ("put us down for the ballroom on 5 Mar 2027", "BOOK", {"location_id": "L8", "date": "2027-03-05"}),
    ("get rid of booking 3", "CANCEL_BOOKING", {"booking_id": 3}),
    ("I'd like to hold Harbour Warehouse on 15 Jan 2027", "BOOK", {"location_id": "L1", "date": "2027-01-15"}),
    ("Is City Market Street open on 25 Feb 2027?", "AVAILABILITY", {"location_id": "L4", "date": "2027-02-25"}),
    ("Book Harbour Warehouse next friday", "BOOK", {"location_id": "L1", "date": "2026-12-11"}),
    ("reserve riverside warehouse on the 12th of january 2027", "BOOK", {"location_id": "L2", "date": "2027-01-12"}),
    ("book lakeside park on 20/01/2027", "BOOK", {"location_id": "L5", "date": "2027-01-20"}),
    ("shoot at beach on march 10, 2027, book it", "BOOK", {"location_id": "L6", "date": "2027-03-10"}),
    ("Cancel my booking #2 please", "CANCEL_BOOKING", {"booking_id": 2}),
    ("what bookings do we have", "LIST_BOOKINGS", {}),
    ("Book the warehouse for 22 Jan 2027", "BOOK", {"location_candidates": ["L1", "L2"], "date": "2027-01-22"}),
    ("is night shooting ok at the old fort", "RESTRICTIONS", {"location_id": "L3", "flags": {"night": True}}),
    ("I need the heritage approval applied for", "APPLY_PERMIT", {"permit_type": "HERITAGE_APPROVAL"}),
    ("no drone, book beach 12 March 2027 with 40 crew", "BOOK", {"location_id": "L6", "crew_size": 40, "flags": {"drone": False}}),
    ("Reserve Lakeside Park for 20 Jan 2027, 40 crew", "BOOK", {"location_id": "L5", "crew_size": 40}),
    ("Harbour Warehouse 15 Jan 2027", "PROVIDE_INFO", {"location_id": "L1", "date": "2027-01-15"}),
    ("Whats the weather at old fort", "OUT_OF_SCOPE", {}),
    ("book the harbour warehose for 15 jan 2027", "BOOK", {"location_id": "L1", "date": "2027-01-15"}),
    ("is the market street road closure approved for 20 feb 2027", "CHECK_PERMITS", {"location_id": "L4", "permit_type": "ROAD_CLOSURE"}),
]
