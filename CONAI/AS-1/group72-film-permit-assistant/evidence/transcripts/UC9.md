# UC9: Night-shoot booking confirmed then declined

- Category: use-case
- Objective: A booking that needs a night-shoot permit passes validation; the user declines at confirmation.
- Reference date (today): 2026-12-06
- Expected outcome: No booking row is created after the user says no.
- Result: **PASS**

```
user> I'm with Neon Alley
bot > Noted: you are working on Neon Alley. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> Book City Market Street for 25 Feb 2027 with 20 crew, night shoot
bot > Please confirm this booking:
      - Production: Neon Alley
      - Location: City Market Street
      - Date: 25 Feb 2027
      - Crew: 20
      - Special activities: night shoot
      Permit check: 4 of 4 required permits approved for this date.
      Reply "yes" to book or "no" to cancel. (This writes a booking record to the local database; the owner notification is simulated.)
      [intent=BOOK; statuses=-]

user> no
bot > Okay, I've cancelled that request. Nothing was changed.
      [intent=DENY; statuses=-]

```

Post-condition (database state) verified.
