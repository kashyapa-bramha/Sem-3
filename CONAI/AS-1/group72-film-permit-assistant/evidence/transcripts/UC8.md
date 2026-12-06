# UC8: Free locations on a date

- Category: use-case
- Objective: User asks which locations are free; reserved ones are excluded.
- Reference date (today): 2026-12-06
- Expected outcome: Lakeside Park (reserved on 20 Jan) is not listed.
- Result: **PASS**

```
user> Which locations are free on 20 Jan 2027?
bot > Locations free on 20 Jan 2027:
      - Harbour Warehouse (warehouse, Harbour District, max crew 60)
      - Riverside Warehouse (warehouse, Riverside, max crew 40)
      - Old Fort Courtyard (heritage, Old Town, max crew 30)
      - City Market Street (street, Old Town, max crew 50)
      - Sunrise Beach (beach, Coast, max crew 100)
      - Central Railway Platform 3 (transit, Midtown, max crew 25)
      - Grand Hotel Ballroom (interior, Midtown, max crew 70)
      [intent=LIST_LOCATIONS; statuses=-]

```
