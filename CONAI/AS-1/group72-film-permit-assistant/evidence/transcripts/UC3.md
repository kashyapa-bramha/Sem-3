# UC3: Availability check with ambiguity clarification

- Category: use-case
- Objective: An ambiguous location name triggers a clarification question; later turns reuse the date.
- Reference date (today): 2026-12-06
- Expected outcome: Bot asks which warehouse, answers for Riverside, then reports Harbour as reserved without naming the other production.
- Result: **PASS**

```
user> Is the warehouse free on 22 Jan 2027?
bot > More than one location matches: 1) Harbour Warehouse  2) Riverside Warehouse. Which one do you mean?
      [intent=AVAILABILITY; statuses=-]

user> the second one
bot > (Using Riverside Warehouse and 22 Jan 2027 from earlier in our conversation.)
      Riverside Warehouse is available on 22 Jan 2027: no existing reservation or blackout. Availability does not mean permits are cleared - ask me to check permits or book.
      [intent=AVAILABILITY; statuses=-]

user> And Harbour Warehouse?
bot > (Using 22 Jan 2027 from earlier in our conversation.)
      Harbour Warehouse is NOT available on 22 Jan 2027:
      - Harbour Warehouse is already reserved on 22 Jan 2027.
      [intent=AVAILABILITY; statuses=-]

```
