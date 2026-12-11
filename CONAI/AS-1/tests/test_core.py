import unittest

from src import memory, nlp_engine


class IntentDetectionTests(unittest.TestCase):
    def test_booking_intent(self):
        self.assertEqual(nlp_engine.detect_intent("Book L001 on 20 January 2027"), "CREATE_BOOKING")

    def test_booking_history_intent(self):
        self.assertEqual(nlp_engine.detect_intent("Show booking history"), "BOOKING_HISTORY")

    def test_permit_intent(self):
        self.assertEqual(nlp_engine.detect_intent("Check permit for L001"), "CHECK_PERMIT")

    def test_restrictions_intent(self):
        self.assertEqual(nlp_engine.detect_intent("What are the restrictions for L001?"), "CHECK_RESTRICTIONS")

    def test_availability_intent(self):
        self.assertEqual(nlp_engine.detect_intent("Is L001 available on 20 January 2027?"), "CHECK_AVAILABILITY")

    def test_unknown_intent(self):
        self.assertEqual(nlp_engine.detect_intent("Hello there"), "UNKNOWN")

    def test_location_id_extraction(self):
        self.assertEqual(nlp_engine.extract_location_id("Please check l001"), "L001")

    def test_invalid_location_id_extraction(self):
        self.assertIsNone(nlp_engine.extract_location_id("Please check location 12"))


class ConversationMemoryTests(unittest.TestCase):
    def test_memory_initializes_pending_booking(self):
        state = memory.initialize_memory()
        self.assertIsNone(state["pending_booking"])
        self.assertEqual(state["conversation_turns"], 0)

    def test_update_memory_preserves_pending_booking(self):
        state = memory.initialize_memory()
        pending = {"location_id": "L001", "shoot_date": "2027-01-20"}
        state["pending_booking"] = pending
        memory.update_memory(state, {"city": "Bangalore"}, intent="CHECK_PERMIT")
        self.assertEqual(state["pending_booking"], pending)
        self.assertEqual(state["conversation_turns"], 1)

    def test_same_date_context_resolution(self):
        state = memory.initialize_memory()
        state["shoot_date"] = "2027-01-20"
        resolved = memory.resolve_context("Check the same date", state)
        self.assertEqual(resolved["shoot_date"], "2027-01-20")


if __name__ == "__main__":
    unittest.main()
