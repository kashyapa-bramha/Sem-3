# UC4: Booking with confirmation (success + simulated notification)

- Category: use-case
- Objective: Multi-turn booking: production remembered, crew size requested, explicit confirmation, success and simulated owner notice.
- Reference date (today): 2026-12-06
- Expected outcome: One confirmed booking row exists; reply tags SUCCESS for the DB write and SIMULATED for the owner notice.
- Result: **PASS**

```
user> Hi
bot > Hello! I coordinate film locations and permits. Say "help" to see what I can do.
      [intent=GREET; statuses=-]

user> I'm with Monsoon Diaries
bot > Noted: you are working on Monsoon Diaries. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> Book Harbour Warehouse for 15 Jan 2027
bot > How many crew members will be on site?
      [intent=BOOK; statuses=-]

user> 25 people
bot > Please confirm this booking:
      - Production: Monsoon Diaries
      - Location: Harbour Warehouse
      - Date: 15 Jan 2027
      - Crew: 25
      - Special activities: none
      Permit check: 3 of 3 required permits approved for this date.
      Reply "yes" to book or "no" to cancel. (This writes a booking record to the local database; the owner notification is simulated.)
      [intent=BOOK; statuses=-]

user> yes
bot > [SUCCESS] Booking #4 recorded in the booking database: Monsoon Diaries at Harbour Warehouse on 15 Jan 2027, crew 25.
      [SIMULATED] Notification to the Harbour Warehouse owner: simulated only; no email or message was sent.
      [intent=BOOK; statuses=SUCCESS,SIMULATED]

```

Post-condition (database state) verified.
