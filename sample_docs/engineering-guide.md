# Engineering Guide

## Code review
Every change needs approval from 2 engineers, one of whom must own the affected code. Reviewers should respond within 1 working day. Keep changes under 400 lines where possible.

## Releases
We release to production every Tuesday and Thursday at 11:00 IST. There are no releases on Fridays or during the last week of December. Each release goes to 5% of users first, and to everyone after 2 hours without new errors.

## Rolling back
If the error rate doubles after a release, roll back first and investigate later. Run `nimbusctl rollback` with the previous version number. Anyone on call may do this without asking for permission.

## On-call duty
On-call shifts last one week and start on Monday at 10:00 IST. Engineers receive ₹8,000 for each week on call, and a day off if they are woken at night. An alert must be acknowledged within 10 minutes.

## Incident reports
Write a report within 5 working days of any incident that affected customers. Reports describe causes and never blame individuals.
