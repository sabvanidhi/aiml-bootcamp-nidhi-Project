# Predicting Missed Clinic Appointments — Capstone Report

**Nidhi Patel · CodeTrade AI/ML Internship, Phase 2 Capstone**

## 1. The problem
Public clinics in Vitória, Brazil lose roughly one appointment in five to patients who do not attend. Schedulers need to know which bookings to chase two to three days ahead, by SMS or phone, or to re-offer to waiting patients. **Short answer: the project only partly worked.** The final model reaches F1 = 0.418 on a held-out future week against a target of 0.50, and it beats a one-line rule ("flag every booking made at least a day ahead", F1 0.406) by +0.012, which is smaller than the noise between data splits (0.029). Nearly all usable signal is booking lead time.

## 2. What was built
110,521 real appointments (Kaggle, 29 Apr–8 Jun 2016; 5 impossible-lead-time rows and 1 negative-age row removed). Nine booking-time features (age, gender, neighbourhood, four chronic-condition/welfare flags, handicap, lead time) go through a scikit-learn pipeline (scaling, one-hot encoding) into a tuned, class-balanced random forest. Train: appointments before 1 Jun; test: 1–8 Jun (26,450 rows, 4,882 no-shows). `train.py` reproduces everything; `predict.py` scores new CSVs.

## 3. Results
| Model | F1 (no-show) | Recall | ROC-AUC |
|---|:-:|:-:|:-:|
| Predict everyone attends | 0.000 | 0.00 | – |
| Predict everyone no-show | 0.312 | 1.00 | – |
| Balanced logistic regression | 0.378 | 0.56 | 0.654 |
| **Strong baseline: rule "lead time ≥ 1 day"** | **0.406** | 0.92 | 0.691 |
| Random forest, untuned | 0.260 | 0.22 | 0.682 |
| **Final: tuned balanced random forest** | **0.418** | 0.82 | **0.726** |
| Day 1 target | 0.500 | | |

Gap to target: **0.082 (not reached)**. Gain over the strong baseline: **+0.012**. Across three chronological folds the final configuration beat the rule by +0.003 to +0.011, always positive but below the 0.029 split-to-split spread, so an F1 improvement is **not demonstrated**. Tuning plus class weighting lifted the untuned forest by +0.158, but that is mostly the model learning to flag more bookings, which the rule already does; all 20 tuning configurations scored within ~0.005 CV-F1 of each other. The forest's real advantage is ranking (AUC 0.726 vs 0.691).

## 4. What it gets wrong
Error depends overwhelmingly on lead time: **4.0% on same-day bookings (9,104 rows) against 65.5% on 8–30-day bookings (7,275 rows), a 16× difference.** Same-day patients almost always attend (4% no-show), so the model is nearly right there. For advance bookings the true no-show rate is only 22–32%, yet the balanced model flags 65–94% of them, so most flags are false alarms. This is not under-representation (the 8–30-day band has 22,121 training rows, the second largest); the columns simply cannot separate reliable from unreliable patients. It matters because advance bookings are exactly where reminders are worth sending. Reading the 20 worst errors individually, all are same-day no-shows by adults aged 46–80 rated at only 8–13% risk: the unavoidable exceptions.

## 5. Decisions (with the alternative rejected)
1. **Baseline: a one-line lead-time rule, not default logistic regression.** The default model scores 0.041 only because it never flags at a 0.5 threshold; against it the forest looked +0.377 better, against the rule it is +0.012. *Gave up:* an impressive-looking headline.
2. **Metric: F1 on the no-show class, not accuracy.** At 80/20 balance, "everyone attends" scores 81.5% accuracy while helping nobody. *Gave up:* a familiar number; F1 treats a missed no-show and a wasted reminder as equally costly, which is only an approximation of the clinic's real costs.
3. **Chronological split, not random.** The model must predict next week from past weeks. *Gave up:* the higher scores a random split would give.
4. **Dropped `SMS_received` and IDs.** No same-day booking has an SMS and its send time is unknown, so it may encode clinic process, not patient behaviour. *Gave up:* possibly some real signal; the size of that loss was not measured.
5. **Kept 9 base features; all 8 engineered candidates discarded** (6 worse, 2 inconclusive, none beat the 0.029 spread when measured one at a time). *Gave up:* a larger, more impressive feature set.
6. **Final model: tuned balanced random forest over the rule.** Chosen for best F1 and best ranking (useful if only the top-risk slice is chased). *Rejected:* the lead-time rule, which is nearly as good on F1 at this operating point and far simpler; if the clinic will only ever send blanket reminders to advance bookings, the rule is the better engineering choice.

## 6. Limitations and next steps
Six weeks, one city, 2016; no specialty, appointment time or patient attendance history; observational data cannot show that reminders change attendance; 54% of test rows are for patients also in the training period. Next: (1) add each patient's prior attendance rate, computed strictly before the booking date, which is the most likely route to separating long-lead bookings; (2) choose the flag threshold from the clinic's reminder capacity rather than F1; (3) a randomised reminder pilot to measure whether flagged patients actually attend more when contacted.
