# UC2: Location restrictions with context carry-over

- Category: use-case
- Objective: User asks about drones, then crew limit and night shooting without repeating the location.
- Reference date (today): 2026-12-06
- Expected outcome: All three answers refer to Old Fort Courtyard; the location is asked only once (never).
- Result: **PASS**

```
user> Can we fly a drone at Old Fort Courtyard?
bot > Drones are NOT allowed at Old Fort Courtyard.
      
      Rules for Old Fort Courtyard (heritage, Old Town):
      - Maximum crew: 30
      - Night shoots: not allowed
      - Drones: not allowed
      - Hours/noise: shoots must finish by 18:00
      - Blackout dates: 26 Jan 2027
      - Mandatory permits: Heritage approval, Filming permit, Owner consent
      - Note: Protected monument: no rigging on walls.
      [intent=RESTRICTIONS; statuses=-]

user> And what's the crew limit there?
bot > (Using Old Fort Courtyard from earlier in our conversation.)
      The crew limit at Old Fort Courtyard is 30 people.
      
      Rules for Old Fort Courtyard (heritage, Old Town):
      - Maximum crew: 30
      - Night shoots: not allowed
      - Drones: not allowed
      - Hours/noise: shoots must finish by 18:00
      - Blackout dates: 26 Jan 2027
      - Mandatory permits: Heritage approval, Filming permit, Owner consent
      - Note: Protected monument: no rigging on walls.
      [intent=RESTRICTIONS; statuses=-]

user> What about night shooting?
bot > (Using Old Fort Courtyard from earlier in our conversation.)
      Night shoots are NOT allowed at Old Fort Courtyard.
      
      Rules for Old Fort Courtyard (heritage, Old Town):
      - Maximum crew: 30
      - Night shoots: not allowed
      - Drones: not allowed
      - Hours/noise: shoots must finish by 18:00
      - Blackout dates: 26 Jan 2027
      - Mandatory permits: Heritage approval, Filming permit, Owner consent
      - Note: Protected monument: no rigging on walls.
      [intent=RESTRICTIONS; statuses=-]

```
