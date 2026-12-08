# UC6: List and cancel a booking

- Category: use-case
- Objective: Bookings are listed and a far-future booking is cancelled after confirmation.
- Reference date (today): 2026-12-06
- Expected outcome: Booking #2 status becomes CANCELLED.
- Result: **PASS**

```
user> I'm with Silver Reel
bot > Noted: you are working on Silver Reel. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> show my bookings
bot > Bookings for Silver Reel:
      - #2: Lakeside Park on 20 Jan 2027, crew 40 (confirmed)
      - #3: Harbour Warehouse on 22 Jan 2027, crew 30 (confirmed)
      [intent=LIST_BOOKINGS; statuses=-]

user> cancel booking 2
bot > Cancel booking #2: Lakeside Park on 20 Jan 2027 for Silver Reel? Reply "yes" or "no".
      [intent=CANCEL_BOOKING; statuses=-]

user> yes
bot > [SUCCESS] Booking #2 (Lakeside Park, 20 Jan 2027) is cancelled in the booking database.
      [intent=CANCEL_BOOKING; statuses=SUCCESS]

```

Post-condition (database state) verified.
