# UC7: Late cancellation needs approval

- Category: use-case
- Objective: A cancellation within 3 days of the shoot is recorded as pending approval, not as done.
- Reference date (today): 2027-01-19
- Expected outcome: Booking #2 becomes CANCELLATION_REQUESTED and the reply says it stays active.
- Result: **PASS**

```
user> I'm with Silver Reel
bot > Noted: you are working on Silver Reel. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> cancel booking 2
bot > Cancel booking #2: Lakeside Park on 20 Jan 2027 for Silver Reel? Reply "yes" or "no".
      [intent=CANCEL_BOOKING; statuses=-]

user> yes
bot > [PENDING APPROVAL] Cancellation of booking #2 (Lakeside Park, 20 Jan 2027) needs production-manager approval because the shoot is within 3 days. The booking stays active until it is approved.
      [intent=CANCEL_BOOKING; statuses=PENDING APPROVAL]

```

Post-condition (database state) verified.
