# UC1: Permit status check with follow-up

- Category: use-case
- Objective: User checks whether a location's permits are cleared; a follow-up reuses the remembered date.
- Reference date (today): 2026-12-06
- Expected outcome: Old Fort shows Heritage approval PENDING and is not cleared; Harbour Warehouse is cleared; the date is reused without asking.
- Result: **PASS**

```
user> We're shooting Monsoon Diaries
bot > Noted: you are working on Monsoon Diaries. I'll use it for permit checks and bookings.
      [intent=SET_PRODUCTION; statuses=-]

user> Is Old Fort Courtyard approved for 10 Feb 2027?
bot > Permit status for Monsoon Diaries at Old Fort Courtyard on 10 Feb 2027:
      - Heritage approval: PENDING (applied, not yet approved)
      - Filming permit: APPROVED
      - Owner consent: APPROVED
      Not cleared: 1 permit(s) outstanding.
      [intent=CHECK_PERMITS; statuses=-]

user> What about Harbour Warehouse?
bot > (Using 10 Feb 2027 from earlier in our conversation.)
      Permit status for Monsoon Diaries at Harbour Warehouse on 10 Feb 2027:
      - Owner consent: APPROVED
      - Filming permit: APPROVED
      - Fire safety clearance: APPROVED
      Permits are cleared for this date. Say "book it" to continue.
      [intent=CHECK_PERMITS; statuses=-]

```
