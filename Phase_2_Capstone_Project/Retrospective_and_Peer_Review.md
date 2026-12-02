# Peer Review Questions & Project Retrospective (Day 5)

---

## Part E — Peer Review Questions

When reviewing a peer's capstone repository on tabular healthcare classification, these three targeted technical questions evaluate data hygiene, evaluation validity, and operational grounding:

1. **On Target Leakage & Feature Timing:**  
   *"In your feature preprocessing pipeline, how did you verify that every engineered feature (such as reminder flags, attendance histories, or aggregated clinic statistics) represents information strictly knowable at the exact moment the clinic needs to make an intervention decision, rather than data populated retroactively after the appointment concluded?"*

2. **On Metric Grounding & Error Asymmetry:**  
   *"Given that approximately 80% of patients show up to their appointments, what specific cost asymmetry between a false positive (sending an automated reminder to someone who would have attended) and a false negative (failing to contact someone who misses an appointment) guided your decision threshold, and why did you select your primary reporting metric?"*

3. **On Noise Spread vs. Claimed Improvements:**  
   *"Did you measure the score variance across multiple chronological splits or cross-validation folds before tuning or feature engineering? If so, is your final model's performance improvement larger than the baseline's split-to-split noise spread?"*

---

## Part F — Personal Retrospective

### 1. What was the single biggest time sink this week, and was it worth it?
The single biggest time sink was systematically building and evaluating all eight candidate features individually across three chronological cross-validation folds on Day 3. Because every feature had to be fitted strictly inside the training folds without data leakage, it required writing extensive custom cross-validation evaluation loops and fitting 24 separate fold models.  
**Was it worth it?** Absolutely. If we had added all eight features at once, a slight score drift might have misled us into believing feature engineering was working, permanently locking unhelpful and noisy features into the pipeline. Systematically measuring each one proved that none surpassed our `0.0294` noise floor, allowing us to keep the final model lean, fast, and robust.

### 2. Which day's decision most shaped the final result?
The decision on **Day 4 to tune class weighting (`class_weight='balanced_subsample'`)** within `RandomizedSearchCV` had the most dramatic positive impact on the model. On Day 2, the untuned Random Forest achieved only 22% recall on missed appointments—rendering it practically useless for clinic reminder operations despite decent accuracy. Adjusting class weighting boosted test recall from **0.22 to 0.8156** and increased test F1 from **0.2603 to 0.4179** (+0.1576 gain).

### 3. What did you believe on Day 1 that turned out to be wrong?
Two things. First, that chronic conditions (hypertension, diabetes) would predict attendance; they carry almost no signal, and booking lead time dominates. Second, and more important, I believed my "strong baseline" was strong. A pre-submission audit showed that default logistic regression scores F1 0.04 only because it never flags anyone at a 0.5 threshold, while a one-line rule on lead time scores 0.406, within 0.012 of my final model. I had made the Day 2 mistake (comparing against a weak baseline) on a project whose own brief warned about it.

### 4. What will you do differently in the Phase 3 capstone?
On Day 1, write down the best non-model rule a person could follow, score it, and treat *that* as the baseline for every later table; also measure the split-to-split noise on Day 1. I would also generate every reported number from one script, so notebooks, README and report cannot drift apart, and I would commit at the end of every session rather than packaging the repo at the end.
