# Missed Clinic Appointments — 5-Minute Presentation
**Nidhi Patel · Phase 2 Capstone** · speaker notes in italics, ~60 s per slide

---

## Slide 1 — The problem (minute 1)
- About 1 in 5 booked appointments at public clinics in Vitória is missed.
- Each miss is an empty slot while other patients wait.
- **User:** clinic schedulers. **Decision:** 2–3 days ahead, who do we remind or re-offer the slot to?

*No ML words yet. Say who uses it and what they do differently.*

---

## Slide 2 — What I built, and what I compared it to (minute 2)
- 110,521 real bookings; train on 29 Apr–31 May, test on the *next* week (1–8 Jun).
- Final: a tuned, class-balanced random forest on 9 booking-time facts.
- Compared against: "flag everyone" (F1 0.31) and **a one-line rule: flag any booking made at least a day ahead (F1 0.41)**.

*Say why the comparison matters: the first draft compared against a model that scores 0.04, which flatters any result.*

---

## Slide 3 — The honest result (minute 3)

| | F1 | ROC-AUC |
|---|:-:|:-:|
| Flag everyone | 0.312 | – |
| **One-line lead-time rule** | **0.406** | 0.691 |
| **Final random forest** | **0.418** | **0.726** |
| Target | 0.500 | |

- Gap to target: **0.082, not reached.**
- Gain over the rule: **+0.012**, smaller than the 0.029 noise between data splits → not demonstrated.
- The model *ranks* better (AUC), but at one operating point it is barely better than the rule.

*Say the unflattering number out loud.*

---

## Slide 4 — The most interesting finding (minute 4)
**Error is a function of the calendar, not the patient.**
- Same-day bookings: **4.0 % wrong** (9,104 rows).
- Booked 8–30 days ahead: **65.5 % wrong** (7,275 rows), **16× worse**.
- Not a data shortage (22,121 training rows in that band): the columns just can't tell reliable from unreliable long-lead patients; the model flags 90 % of them while only 28 % truly miss.
- The 20 worst individual errors: all same-day no-shows aged 46–80, rated 8–13 % risk.

*One chart: error rate by lead-time band.*

---

## Slide 5 — Next, and what I could not establish (minute 5)
- **Next:** each patient's prior attendance rate (strictly before booking), appointment time/specialty, and a threshold set by reminder capacity.
- **Not established:** whether reminders change attendance (needs a randomised pilot); anything about seasons or other cities.
- **What breaks first in production:** a change in booking policy shifts lead time and invalidates the flagging threshold.

*Q&A answers ready: least confident decision = F1 as the metric (it weights both errors equally); on Monday I would measure the rule baseline on Day 1.*
