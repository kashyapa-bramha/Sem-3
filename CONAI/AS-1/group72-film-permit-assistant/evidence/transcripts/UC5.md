# UC5: Blocked booking, then simulated permit application

- Category: use-case
- Objective: Booking is refused because permits are rejected/missing; user applies for them (simulated, pending).
- Reference date (today): 2026-12-06
- Expected outcome: Booking blocked twice; two PENDING permit rows created; pending permits are not treated as approved.
- Result: **PASS**

```
user> I'm with Monsoon Diaries
bot > Noted: you are working on Monsoon Diaries. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> Book City Market Street on 20 Feb 2027 with 30 crew
bot > [BLOCKED] I can't book City Market Street on 20 Feb 2027 for Monsoon Diaries. Nothing was booked.
      - Road closure permit was REJECTED (clashes with a market festival).
      - Police NOC has no application on file for 20 Feb 2027.
      I can submit applications for the outstanding permits (simulation) - say "apply for the missing permits".
      [intent=BOOK; statuses=BLOCKED]

user> apply for the missing permits
bot > (Using City Market Street and 20 Feb 2027 from earlier in our conversation.)
      I will submit these permit applications for Monsoon Diaries at City Market Street on 20 Feb 2027:
      - Road closure permit
      - Police NOC
      This is a SIMULATION: no real authority is contacted, and the applications will show as PENDING.
      Reply "yes" to submit or "no" to cancel.
      [intent=APPLY_PERMIT; statuses=-]

user> yes
bot > [SIMULATED] Road closure permit: application SIM-ROA-00024 recorded. No real authority was contacted.
      [PENDING APPROVAL] Road closure permit for 20 Feb 2027 is awaiting the authority's decision. It does not count as approved yet.
      [SIMULATED] Police NOC: application SIM-POL-00025 recorded. No real authority was contacted.
      [PENDING APPROVAL] Police NOC for 20 Feb 2027 is awaiting the authority's decision. It does not count as approved yet.
      [intent=APPLY_PERMIT; statuses=SIMULATED,PENDING APPROVAL,SIMULATED,PENDING APPROVAL]

user> Book City Market Street on 20 Feb 2027 with 30 crew
bot > [BLOCKED] I can't book City Market Street on 20 Feb 2027 for Monsoon Diaries. Nothing was booked.
      - Road closure permit is still PENDING (not yet approved).
      - Police NOC is still PENDING (not yet approved).
      [intent=BOOK; statuses=BLOCKED]

```

Post-condition (database state) verified.
