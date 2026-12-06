"""Dialogue manager: multi-turn state, slot filling, clarification, confirmation and tool orchestration."""
from __future__ import annotations

import logging
import re
import time

from . import responses as R
from . import rules
from .config import Settings
from .models import ActionStatus, BotReply, Entities, NLUResult
from .nlu import NLU, normalise
from .state import DialogueState, StateStore
from .tools import ToolBox

log = logging.getLogger("film_assistant.dialogue")

SLOT_PLAN: dict[str, list[str]] = {
    "BOOK": ["production", "location", "date", "crew_size"],
    "CHECK_PERMITS": ["production", "location", "date"],
    "APPLY_PERMIT": ["production", "location", "date", "permit_type"],
    "RESTRICTIONS": ["location"],
    "AVAILABILITY": ["location", "date"],
    "CANCEL_BOOKING": ["production", "booking_id"],
    "LIST_BOOKINGS": ["production"],
}
QUERY_INTENTS = {"CHECK_PERMITS", "AVAILABILITY", "RESTRICTIONS"}
LOCATION_INTENTS = {"BOOK", "CHECK_PERMITS", "APPLY_PERMIT", "RESTRICTIONS", "AVAILABILITY"}
PRODUCTION_INTENTS = {"BOOK", "CHECK_PERMITS", "APPLY_PERMIT", "CANCEL_BOOKING", "LIST_BOOKINGS", "SET_PRODUCTION"}
FLAG_PERSIST_INTENTS = {"BOOK", "CHECK_PERMITS", "APPLY_PERMIT", "PROVIDE_INFO"}
CONTEXT_PHRASE = re.compile(r"\b(that|last|latest|this|just made|it)\b", re.I)
_TITLE_LEAD = re.compile(r"^(?:it'?s|it is|the (?:film|movie|production|series)(?: is)?|production is|called|named)\s+", re.I)


class InputError(ValueError):
    """Message rejected before it reaches NLU (empty or too long)."""


class DialogueManager:
    def __init__(self, tools: ToolBox, store: StateStore, settings: Settings):
        self.tools = tools
        self.store = store
        self.settings = settings
        self.locations = {loc["id"]: loc for loc in tools.list_locations()}
        self.nlu = NLU(list(self.locations.values()))
        self.handlers = {
            "BOOK": self._h_book,
            "CHECK_PERMITS": self._h_check_permits,
            "APPLY_PERMIT": self._h_apply_permit,
            "RESTRICTIONS": self._h_restrictions,
            "AVAILABILITY": self._h_availability,
            "CANCEL_BOOKING": self._h_cancel,
            "LIST_BOOKINGS": self._h_list_bookings,
            "LIST_LOCATIONS": self._h_list_locations,
            "SET_PRODUCTION": self._h_set_production,
        }

    # ------------------------------------------------------------------ entry
    def handle(self, session_id: str, message: str) -> BotReply:
        start = time.perf_counter()
        try:
            text = self._validate(message)
        except InputError as exc:
            return BotReply(str(exc), "INVALID_INPUT", latency_ms=(time.perf_counter() - start) * 1000)

        state = self.store.load(session_id)
        state.turn += 1
        state.add_history("user", text)
        try:
            reply = self._dispatch(state, text)
        except Exception:
            log.exception("unhandled error in session %s turn %s", session_id, state.turn)
            state.clear_task()
            reply = BotReply(
                f"{R.TAG[ActionStatus.FAILED]} Something went wrong on my side while handling that. "
                "Nothing was changed. Please try again or rephrase.",
                "ERROR", [ActionStatus.FAILED.value],
            )
        state.add_history("bot", reply.text)
        reply.awaiting = state.awaiting
        self.store.save(state)
        reply.latency_ms = (time.perf_counter() - start) * 1000
        log.info("session=%s turn=%s intent=%s statuses=%s awaiting=%s %.1fms", session_id, state.turn,
                 reply.intent, reply.statuses, reply.awaiting, reply.latency_ms)
        return reply

    def _validate(self, message: object) -> str:
        if not isinstance(message, str):
            raise InputError("Your message must be text.")
        if len(message) > self.settings.max_message_chars:
            raise InputError(f"That message is too long ({len(message)} characters). "
                             f"Please keep it under {self.settings.max_message_chars}.")
        text = normalise(message)
        if not text:
            raise InputError("Your message was empty. Tell me what you need, or say \"help\".")
        return text

    # --------------------------------------------------------------- dispatch
    def _dispatch(self, state: DialogueState, text: str) -> BotReply:
        today = self.settings.today()
        nlu = self.nlu.parse(text, today, self.tools.list_productions())
        ent, intent = nlu.entities, nlu.intent
        prefix = ""

        if intent == "RESET":
            fresh = DialogueState(session_id=state.session_id, turn=state.turn, history=state.history)
            state.__dict__.update(fresh.__dict__)
            return self._reply(state, "RESET", "Conversation reset. I've cleared the production, location and date I was remembering.")

        if state.awaiting == "confirmation":
            if intent == "CONFIRM":
                return self._execute(state)
            if intent == "DENY":
                state.clear_task()
                return self._reply(state, "DENY", "Okay, I've cancelled that request. Nothing was changed.")
            if intent == "UNKNOWN":
                summary = (state.pending_action or {}).get("summary", "")
                return self._reply(state, "CONFIRM_PENDING", f"{summary}\nI'm waiting for a yes or no. Reply \"yes\" to go ahead or \"no\" to cancel.", keep=True)
            if intent == "PROVIDE_INFO":
                resumed = (state.pending_action or {}).get("intent") or state.pending_intent
                state.pending_action = None
                state.awaiting = None
                intent = resumed or "PROVIDE_INFO"
                prefix = "Got it - updating the details and re-checking.\n"
            else:
                state.clear_task()
                prefix = "(I dropped the earlier pending request. Nothing was changed.)\n"
        elif state.awaiting:
            if state.awaiting == "production" and intent == "SET_PRODUCTION" and state.pending_intent:
                intent = state.pending_intent
            elif intent in ("PROVIDE_INFO", "UNKNOWN", "CONFIRM") and state.pending_intent:
                intent = state.pending_intent
            elif intent == "DENY":
                state.clear_task()
                return self._reply(state, "DENY", "Okay, I've dropped that request.")
            elif intent not in ("HELP", "GREET", "OUT_OF_SCOPE"):
                state.clear_task()
        else:
            if intent == "CONFIRM":
                return self._reply(state, "CONFIRM", "There is nothing waiting for confirmation right now.")
            if intent == "DENY":
                return self._reply(state, "DENY", "Okay. Nothing is pending.")
            if intent == "PROVIDE_INFO" and state.last_intent in QUERY_INTENTS:
                intent = state.last_intent  # "And Harbour Warehouse?" repeats the previous question

        if intent in SLOT_PLAN or intent in ("PROVIDE_INFO", "SET_PRODUCTION"):
            issues = self._apply(state, ent, intent, nlu)
            prefix += (" ".join(issues) + "\n") if issues else ""

        if state.pending_registration and intent in PRODUCTION_INTENTS:
            return self._confirm_registration(state, intent, prefix)

        if intent in self.handlers:
            reply = self.handlers[intent](state, ent, prefix)
        elif intent == "PROVIDE_INFO":
            reply = self._h_provide_info(state, prefix)
        elif intent == "HELP":
            reply = self._reply(state, "HELP", R.HELP, keep=True)
        elif intent == "GREET":
            who = f" I'm set up for {state.production_title}." if state.production_title else ""
            reply = self._reply(state, "GREET", "Hello! I coordinate film locations and permits." + who +
                                " Say \"help\" to see what I can do.", keep=True)
        elif intent == "OUT_OF_SCOPE":
            reply = self._reply(state, "OUT_OF_SCOPE", "That is outside what I can help with. I only handle film "
                                "locations, permits and bookings. Say \"help\" for examples.", keep=True)
        else:
            reply = self._reply(state, "UNKNOWN", prefix + "I didn't understand that. I can check permits, explain "
                                "location rules, check availability, book locations and apply for permits. Say \"help\" for examples.", keep=True)
        reply.entities = ent.to_dict()
        return reply

    # ------------------------------------------------------------ slot filling
    @staticmethod
    def _needs(intent: str, slot: str) -> bool:
        return intent == "PROVIDE_INFO" or slot in SLOT_PLAN.get(intent, [])

    def _apply(self, state: DialogueState, ent: Entities, intent: str, nlu: NLUResult) -> list[str]:
        issues: list[str] = []
        awaiting = state.awaiting

        if ent.production_title:
            state.production_id = self.tools.production_id(ent.production_title)
            state.production_title = ent.production_title
        elif intent in PRODUCTION_INTENTS or intent == "PROVIDE_INFO":
            title = ent.new_production_title
            if not title and awaiting == "production" and nlu.intent in ("UNKNOWN", "PROVIDE_INFO"):
                title = self._plausible_title(nlu.text)
            if title and (intent in PRODUCTION_INTENTS):
                state.pending_registration = title

        if ent.location_id:
            state.location_id, state.candidates = ent.location_id, []
        elif awaiting == "location_choice" and state.candidates and not ent.location_candidates:
            idx = ent.choice_index if ent.choice_index is not None else (
                ent.bare_number - 1 if ent.bare_number is not None else None)
            try:
                if idx is None:
                    raise IndexError
                state.location_id, state.candidates = state.candidates[idx], []
            except IndexError:
                issues.append("Please choose one of the listed options (for example \"the first one\" or \"2\").")
        elif ent.location_candidates and (intent in LOCATION_INTENTS or intent == "PROVIDE_INFO"):
            state.location_id, state.candidates = None, ent.location_candidates
        elif ent.unknown_location and (intent in LOCATION_INTENTS):
            issues.append(f"I don't have a location called \"{ent.unknown_location}\" in my catalogue.")
            state.location_id, state.candidates = None, []

        if ent.date:
            state.date = ent.date
        elif ent.invalid_date and self._needs(intent, "date"):
            issues.append(f"\"{ent.invalid_date}\" is not a valid calendar date.")
            state.date = None

        crew = ent.crew_size if ent.crew_size is not None else (ent.bare_number if awaiting == "crew_size" else None)
        if crew is not None and self._needs(intent, "crew_size"):
            if 1 <= crew <= 5000:
                state.crew_size = crew
            else:
                issues.append(f"A crew size of {crew} is not valid; please give a positive whole number.")
                state.crew_size = None

        if intent in FLAG_PERSIST_INTENTS:
            state.flags.update(ent.flags)

        if intent == "APPLY_PERMIT" or state.pending_intent == "APPLY_PERMIT":
            if ent.permit_type:
                state.permit_type = ent.permit_type

        if intent == "CANCEL_BOOKING":
            if ent.booking_id is not None:
                state.booking_id = ent.booking_id
            elif awaiting == "booking_id" and ent.bare_number is not None:
                state.booking_id = ent.bare_number
            elif state.last_booking_id and CONTEXT_PHRASE.search(nlu.text):
                state.booking_id = state.last_booking_id

        if not issues and awaiting in ("date", "crew_size", "location", "permit_type", "booking_id", "production"):
            filled = {"date": state.date, "crew_size": state.crew_size, "location": state.location_id,
                      "permit_type": state.permit_type, "booking_id": state.booking_id,
                      "production": state.production_id or state.pending_registration}
            if filled[awaiting] is None:
                issues.append("Sorry, I couldn't read that.")
        return issues

    @staticmethod
    def _plausible_title(text: str) -> str | None:
        title = _TITLE_LEAD.sub("", text.strip()).strip(" .\"'")
        if 2 <= len(title) <= 60 and re.fullmatch(r"[\w][\w \-'&.:!]*", title):
            return title
        return None

    def _missing_slot(self, state: DialogueState, intent: str) -> str | None:
        for slot in SLOT_PLAN[intent]:
            if slot == "location":
                if state.candidates:
                    return "location_choice"
                if state.location_id is None:
                    return "location"
            elif slot == "production" and state.production_id is None:
                return "production"
            elif slot == "date" and state.date is None:
                return "date"
            elif slot == "crew_size" and state.crew_size is None:
                return "crew_size"
            elif slot == "permit_type" and state.permit_type is None:
                return "permit_type"
            elif slot == "booking_id" and state.booking_id is None:
                return "booking_id"
        return None

    def _ask(self, state: DialogueState, intent: str, slot: str, pre: str) -> BotReply:
        state.pending_intent, state.awaiting = intent, slot
        if slot == "location_choice":
            opts = "  ".join(f"{i}) {self.locations[c]['name']}" for i, c in enumerate(state.candidates, 1))
            body = f"More than one location matches: {opts}. Which one do you mean?"
        else:
            body = R.PROMPTS[slot]
        return self._reply(state, intent, pre + body, keep=True)

    def _reply(self, state: DialogueState, intent: str, text: str, statuses: list[str] | None = None,
               keep: bool = False) -> BotReply:
        if intent in QUERY_INTENTS or intent in SLOT_PLAN:
            state.last_intent = intent
        if not keep:
            state.clear_task()
        return BotReply(text, intent, statuses or [], state.awaiting)

    def _carry_note(self, state: DialogueState, ent: Entities, slots: tuple[str, ...]) -> str:
        parts = []
        if "location" in slots and not ent.location_id and state.location_id:
            parts.append(self.locations[state.location_id]["name"])
        if "date" in slots and not ent.date and state.date:
            parts.append(rules.pretty(state.date))
        return f"(Using {' and '.join(parts)} from earlier in our conversation.)\n" if parts else ""

    def _loc(self, state: DialogueState) -> dict:
        return self.locations[state.location_id]

    def _failed(self, state: DialogueState, intent: str, message: str, pre: str = "") -> BotReply:
        return self._reply(state, intent, f"{pre}{R.TAG[ActionStatus.FAILED]} {message}", [ActionStatus.FAILED.value])

    # --------------------------------------------------------------- handlers
    def _h_provide_info(self, state: DialogueState, pre: str) -> BotReply:
        if state.candidates:
            return self._ask(state, "PROVIDE_INFO", "location_choice", pre)
        bits = []
        if state.production_title:
            bits.append(f"production {state.production_title}")
        if state.location_id:
            bits.append(f"location {self._loc(state)['name']}")
        if state.date:
            bits.append(f"date {rules.pretty(state.date)}")
        if state.crew_size:
            bits.append(f"crew {state.crew_size}")
        noted = "Noted: " + ", ".join(bits) + "." if bits else "Noted."
        return self._reply(state, "PROVIDE_INFO", f"{pre}{noted} What would you like me to do - check permits, "
                           "show restrictions, check availability or book?", keep=True)

    def _h_set_production(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        if state.production_title and not state.pending_registration:
            return self._reply(state, "SET_PRODUCTION", f"{pre}Noted: you are working on {state.production_title}. "
                               "I'll use it for permit checks and bookings.")
        return self._ask(state, "SET_PRODUCTION", "production", pre)

    def _confirm_registration(self, state: DialogueState, intent: str, pre: str) -> BotReply:
        title, state.pending_registration = state.pending_registration, None
        summary = (f"I don't have a production called \"{title}\". Register it as a new production? "
                   "(This only creates a record in the local database.)")
        state.pending_action = {"type": "REGISTER_PRODUCTION", "title": title, "summary": summary,
                                "intent": "SET_PRODUCTION", "resume": None if intent == "SET_PRODUCTION" else intent}
        state.awaiting = "confirmation"
        return self._reply(state, intent, f"{pre}{summary} Reply \"yes\" or \"no\".", keep=True)

    def _h_check_permits(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "CHECK_PERMITS")
        if slot:
            return self._ask(state, "CHECK_PERMITS", slot, pre)
        loc = self._loc(state)
        ev = self.tools.evaluate_booking(state.production_id, loc, state.date, None, state.flags)
        if ev.status is ActionStatus.FAILED:
            return self._failed(state, "CHECK_PERMITS", ev.message + " I have not assumed anything about the permit status.", pre)
        rep: rules.Report = ev.data["report"]
        note = self._carry_note(state, ent, ("location", "date"))
        if not rep.permit_lines:
            msgs = "\n".join(f"- {f.message}" for f in rep.blocking)
            return self._reply(state, "CHECK_PERMITS", f"{pre}{note}I can't check permits for that date:\n{msgs}")
        body = R.permit_status_reply(loc["name"], state.production_title or "your production", state.date, rep)
        other = [f for f in rep.blocking if not f.code.startswith("PERMIT_")]
        if other:
            body += "\nOther issues for that date:\n" + "\n".join(f"- {f.message}" for f in other)
        elif rep.permits_cleared:
            body += " Say \"book it\" to continue."
        return self._reply(state, "CHECK_PERMITS", pre + note + body)

    def _h_restrictions(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "RESTRICTIONS")
        if slot:
            return self._ask(state, "RESTRICTIONS", slot, pre)
        loc = self._loc(state)
        direct = []
        if "drone" in ent.flags:
            direct.append(f"Drones are {'allowed at ' + loc['name'] + ', with a drone permit' if loc['drone_allowed'] else 'NOT allowed at ' + loc['name']}.")
        if "night" in ent.flags:
            direct.append(f"Night shoots are {'allowed at ' + loc['name'] + ', with a night-shoot permit' if loc['night_allowed'] else 'NOT allowed at ' + loc['name']}.")
        if ent.crew_size is not None:
            ok = ent.crew_size <= loc["max_crew"]
            direct.append(f"A crew of {ent.crew_size} is {'within' if ok else 'over'} the {loc['name']} limit of {loc['max_crew']}.")
        elif ent.asks_crew_limit:
            direct.append(f"The crew limit at {loc['name']} is {loc['max_crew']} people.")
        note = self._carry_note(state, ent, ("location",))
        head = ("\n".join(direct) + "\n\n") if direct else ""
        return self._reply(state, "RESTRICTIONS", pre + note + head + R.restrictions_reply(loc))

    def _h_availability(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "AVAILABILITY")
        if slot:
            return self._ask(state, "AVAILABILITY", slot, pre)
        loc = self._loc(state)
        res = self.tools.check_availability(loc, state.date)
        note = self._carry_note(state, ent, ("location", "date"))
        d = rules.pretty(state.date)
        if res.data["findings"]:
            why = "\n".join(f"- {f.message}" for f in res.data["findings"])
            return self._reply(state, "AVAILABILITY", f"{pre}{note}{loc['name']} is NOT available on {d}:\n{why}")
        return self._reply(state, "AVAILABILITY", f"{pre}{note}{loc['name']} is available on {d}: no existing reservation or blackout. "
                           "Availability does not mean permits are cleared - ask me to check permits or book.")

    def _h_list_locations(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        if ent.date:
            locs = self.tools.free_locations(ent.date)
            header = f"Locations free on {rules.pretty(ent.date)}:"
        else:
            locs, header = list(self.locations.values()), "Locations in the catalogue:"
        if ent.loc_type:
            locs = [loc for loc in locs if loc["type"] == ent.loc_type]
        return self._reply(state, "LIST_LOCATIONS", pre + R.location_list(locs, header), keep=True)

    def _h_list_bookings(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "LIST_BOOKINGS")
        if slot:
            return self._ask(state, "LIST_BOOKINGS", slot, pre)
        rows = self.tools.list_bookings(state.production_id)
        return self._reply(state, "LIST_BOOKINGS", pre + R.booking_list(rows, state.production_title))

    def _h_book(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "BOOK")
        if slot:
            return self._ask(state, "BOOK", slot, pre)
        loc = self._loc(state)
        ev = self.tools.evaluate_booking(state.production_id, loc, state.date, state.crew_size, state.flags)
        if ev.status is ActionStatus.FAILED:
            return self._failed(state, "BOOK", ev.message + " No booking was created.", pre)
        rep: rules.Report = ev.data["report"]
        d = rules.pretty(state.date)
        if not rep.allowed:
            reasons = "\n".join(f"- {f.message}" for f in rep.blocking)
            text = (f"{pre}{R.TAG[ActionStatus.BLOCKED]} I can't book {loc['name']} on {d} for {state.production_title}. "
                    f"Nothing was booked.\n{reasons}")
            if rep.applicable_missing:
                text += "\nI can submit applications for the outstanding permits (simulation) - say \"apply for the missing permits\"."
            return self._reply(state, "BOOK", text, [ActionStatus.BLOCKED.value])
        approved = sum(1 for line in rep.permit_lines if line.ok)
        warn = "".join(f"\nNote: {w.message}" for w in rep.warnings)
        summary = (
            "Please confirm this booking:\n"
            f"- Production: {state.production_title}\n- Location: {loc['name']}\n- Date: {d}\n"
            f"- Crew: {state.crew_size}\n- Special activities: {R.fmt_flags(state.flags)}\n"
            f"Permit check: {approved} of {len(rep.permit_lines)} required permits approved for this date.{warn}"
        )
        state.pending_action = {
            "type": "BOOK", "intent": "BOOK", "production_id": state.production_id, "location_id": loc["id"],
            "date": state.date, "crew": state.crew_size, "flags": dict(state.flags), "summary": summary,
        }
        state.awaiting = "confirmation"
        return self._reply(state, "BOOK", f"{pre}{summary}\nReply \"yes\" to book or \"no\" to cancel. "
                           "(This writes a booking record to the local database; the owner notification is simulated.)", keep=True)

    def _h_apply_permit(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "APPLY_PERMIT")
        if slot:
            return self._ask(state, "APPLY_PERMIT", slot, pre)
        loc = self._loc(state)
        ev = self.tools.evaluate_booking(state.production_id, loc, state.date, None, state.flags)
        if ev.status is ActionStatus.FAILED:
            return self._failed(state, "APPLY_PERMIT", ev.message + " No application was submitted.", pre)
        rep: rules.Report = ev.data["report"]
        note = self._carry_note(state, ent, ("location", "date"))
        d = rules.pretty(state.date)
        if not rep.permit_lines:
            msgs = " ".join(f.message for f in rep.blocking)
            return self._reply(state, "APPLY_PERMIT", f"{pre}{note}{R.TAG[ActionStatus.BLOCKED]} I can't apply for that date. {msgs}", [ActionStatus.BLOCKED.value])
        if state.permit_type == "ALL":
            targets = [line.permit_type for line in rep.applicable_missing]
            if not targets:
                return self._reply(state, "APPLY_PERMIT", f"{pre}{note}Nothing to apply for: every required permit at {loc['name']} on {d} "
                                   "is already approved or pending.")
        else:
            line = next((x for x in rep.permit_lines if x.permit_type == state.permit_type), None)
            label = rules.PERMIT_LABELS.get(state.permit_type, state.permit_type)
            if line is None:
                return self._reply(state, "APPLY_PERMIT", f"{pre}{note}{R.TAG[ActionStatus.BLOCKED]} {label} is not required for {loc['name']} "
                                   "with the activities I know about, so I submitted nothing.", [ActionStatus.BLOCKED.value])
            if line.state == "APPROVED":
                return self._reply(state, "APPLY_PERMIT", f"{pre}{note}{label} is already approved for {d}; nothing to submit.")
            if line.state == "PENDING":
                return self._reply(state, "APPLY_PERMIT", f"{pre}{note}{label} already has a pending application for {d}; nothing new submitted.")
            targets = [state.permit_type]
        names = "\n".join(f"- {rules.PERMIT_LABELS.get(t, t)}" for t in targets)
        summary = (f"I will submit these permit applications for {state.production_title} at {loc['name']} on {d}:\n{names}\n"
                   "This is a SIMULATION: no real authority is contacted, and the applications will show as PENDING.")
        state.pending_action = {"type": "APPLY", "intent": "APPLY_PERMIT", "production_id": state.production_id,
                                "location_id": loc["id"], "date": state.date, "types": targets, "summary": summary}
        state.awaiting = "confirmation"
        return self._reply(state, "APPLY_PERMIT", f"{pre}{note}{summary}\nReply \"yes\" to submit or \"no\" to cancel.", keep=True)

    def _h_cancel(self, state: DialogueState, ent: Entities, pre: str) -> BotReply:
        slot = self._missing_slot(state, "CANCEL_BOOKING")
        if slot:
            return self._ask(state, "CANCEL_BOOKING", slot, pre)
        row = next((r for r in self.tools.list_bookings(state.production_id) if r["id"] == state.booking_id), None)
        if row is None:
            return self._reply(state, "CANCEL_BOOKING", f"{pre}{R.TAG[ActionStatus.BLOCKED]} I can't find booking #{state.booking_id} "
                               f"for {state.production_title}, so nothing was changed.", [ActionStatus.BLOCKED.value])
        summary = (f"Cancel booking #{row['id']}: {row['location_name']} on {rules.pretty(row['shoot_date'])} "
                   f"for {state.production_title}?")
        state.pending_action = {"type": "CANCEL", "intent": "CANCEL_BOOKING", "production_id": state.production_id,
                                "booking_id": row["id"], "summary": summary}
        state.awaiting = "confirmation"
        return self._reply(state, "CANCEL_BOOKING", f"{pre}{summary} Reply \"yes\" or \"no\".", keep=True)

    # -------------------------------------------------------------- execution
    def _execute(self, state: DialogueState) -> BotReply:
        action = state.pending_action or {}
        kind = action.get("type")
        sid = state.session_id
        state.pending_action, state.awaiting, state.pending_intent = None, None, None

        if kind == "REGISTER_PRODUCTION":
            res = self.tools.register_production(sid, action["title"])
            if res.status is ActionStatus.SUCCESS:
                state.production_id = self.tools.production_id(action["title"])
                state.production_title = action["title"]
            text = R.tagged(res)
            if res.status is ActionStatus.SUCCESS:
                text += " It has no permits on file yet."
            statuses = [res.status.value]
            resume = action.get("resume")
            if res.status is ActionStatus.SUCCESS and resume in self.handlers:
                follow = self.handlers[resume](state, Entities(), "")
                return BotReply(text + "\n" + follow.text, follow.intent, statuses + follow.statuses, state.awaiting)
            return self._reply(state, "SET_PRODUCTION", text, statuses)

        if kind == "BOOK":
            loc = self.locations[action["location_id"]]
            res = self.tools.book(sid, action["production_id"], loc, action["date"], action["crew"], action["flags"])
            lines = [R.tagged(res)] if res.status is not ActionStatus.SUCCESS else []
            if res.status is ActionStatus.SUCCESS:
                state.last_booking_id = res.data["booking_id"]
                lines = [f"{R.TAG[ActionStatus.SUCCESS]} Booking #{res.data['booking_id']} recorded in the booking database: "
                         f"{state.production_title} at {loc['name']} on {rules.pretty(action['date'])}, crew {action['crew']}."]
                lines += [R.tagged(x) for x in res.extras]
                state.crew_size, state.flags = None, {}
            elif res.status is ActionStatus.BLOCKED and "report" in res.data:
                lines += [f"- {f.message}" for f in res.data["report"].blocking]
            return self._reply(state, "BOOK", "\n".join(lines), [r.status.value for r in res.all()])

        if kind == "APPLY":
            loc = self.locations[action["location_id"]]
            results = self.tools.apply_permits(sid, action["production_id"], loc, action["date"], action["types"])
            lines, statuses = [], []
            for r in results:
                for part in r.all():
                    lines.append(R.tagged(part))
                    statuses.append(part.status.value)
            return self._reply(state, "APPLY_PERMIT", "\n".join(lines), statuses)

        if kind == "CANCEL":
            res = self.tools.cancel_booking(sid, action["production_id"], action["booking_id"])
            return self._reply(state, "CANCEL_BOOKING", R.tagged(res), [res.status.value])

        return self._reply(state, "CONFIRM", "There is nothing waiting for confirmation right now.")
