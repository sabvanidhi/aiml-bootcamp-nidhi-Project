# Feature Engineering Experiment Log (Day 3)

## 1. Methodology & Validation Setup

- **Baseline Pipeline:** Untuned `RandomForestClassifier(random_state=42)` in a scikit-learn `Pipeline` using the 9 base features (`Gender`, `Age`, `Neighbourhood`, `Scholarship`, `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap`, `Lead_time`).
- **Validation Strategy:** 3-fold chronological `TimeSeriesSplit` grouped by unique appointment dates inside the training window (`2016-04-29` to `2016-05-31`, 84,071 rows):
  - **Fold 1:** 6 train dates (24,184 rows) -> 5 val dates (21,682 rows) | F1: `0.2505`
  - **Fold 2:** 11 train dates (45,866 rows) -> 5 val dates (17,666 rows) | F1: `0.2488`
  - **Fold 3:** 16 train dates (63,532 rows) -> 5 val dates (20,539 rows) | F1: `0.2782`
- **Baseline Average CV F1:** **`0.2592`**
- **Fold-to-Fold Noise Spread:** **`0.0294`** (`0.2782 - 0.2488`)

**The Ground Rule for Acceptance:**  
To be retained, a candidate feature must produce an average CV F1 gain exceeding the split-to-split noise spread (`0.0294`). Gains smaller than `0.0294` cannot be distinguished from data-splitting noise.

---

## 2. Retained Feature (From Day 2 Scoping)

| Feature | Category | Definition | Status | Impact / Notes |
| :--- | :--- | :--- | :---: | :--- |
| `Lead_time` | Time Decomposition | `(AppointmentDay - ScheduledDay.dt.normalize()).dt.days` | **KEPT** | Essential logistics feature. Same-day appointments have 4.65% no-show vs 28.52% for multi-day appointments. |

---

## 3. Day 3 Candidate Feature Experiments

Eight candidate features were generated across 4 distinct categories (Time Decompositions, Aggregations, Domain Binning, and Interactions) and tested strictly one at a time:

| # | Feature | Category | Hypothesis | Fold 1 | Fold 2 | Fold 3 | Mean CV F1 | Delta vs. Baseline (`0.2592`) | Verdict |
| :- | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| 1 | `appointment_weekday` | Time Decomposition | Appointment day of week captures weekend/Monday attendance spikes. | 0.2287 | 0.2296 | 0.2747 | 0.2443 | -0.0149 | **Discarded** (worse across all 3 folds) |
| 2 | `scheduled_weekday` | Time Decomposition | Booking day of week reflects patient urgency or impulse scheduling. | 0.2263 | 0.2164 | 0.2683 | 0.2370 | -0.0222 | **Discarded** (worse across all 3 folds) |
| 3 | `waiting_time_category` | Domain Binning | Non-linear discretization of lead time (`Same Day`, `Short`, `Medium`, `Long`) helps tree splits. | 0.2498 | 0.2448 | 0.2699 | 0.2548 | -0.0044 | **Discarded** (continuous lead time already optimal) |
| 4 | `is_weekend_appointment` | Time Decomposition | Weekend visits have distinct attendance patterns compared to workdays. | 0.2527 | 0.2486 | 0.2744 | 0.2586 | -0.0006 | **Discarded** (extremely sparse weekend data) |
| 5 | `age_group` | Domain Binning | Categorical life stages (`Child`, `Teen`, `Young Adult`, `Adult`, `Senior`) capture health literacy. | 0.2451 | 0.2490 | 0.2759 | 0.2567 | -0.0025 | **Discarded** (continuous Age provides better granularity) |
| 6 | `age_lead_interaction` | Interaction | Interaction `Age * Lead_time` captures compounded effect of elderly patients forgetting long-delayed visits. | 0.2321 | 0.2226 | 0.2557 | 0.2368 | -0.0224 | **Discarded** (adds collinearity; trees already find interaction) |
| 7 | `neighbourhood_appointment_volume` | Aggregation | Clinic volume per neighbourhood (calculated strictly within train folds) captures clinic congestion. | 0.2595 | 0.2559 | 0.2826 | 0.2660 | +0.0068 | **Inconclusive** (gain of +0.0068 is inside the 0.0294 noise spread; discarded to avoid complexity) |
| 8 | `appointment_month` | Time Decomposition | Monthly calendar transitions capture seasonal attendance shifts. | 0.2544 | 0.2495 | 0.2747 | 0.2595 | +0.0003 | **Inconclusive** (negligible change vs 0.0294 spread; discarded) |

---

## 4. Summary & Engineering Takeaways

1. **Failure is Informative:** 6 out of 8 candidate features actively degraded CV F1 performance, while the remaining 2 produced marginal gains (+0.0068 and +0.0003) far smaller than the natural fold-to-fold variation (`0.0294`).
2. **Parsimonious Pipeline:** Rather than padding the model with unproven engineered features that increase dimensionality and risk overfitting, all 8 experimental features were discarded. The pipeline moved into Day 4 tuning using the lean, robust set of 9 base features.
3. **Response to Part F Requirement Change:** see `Decision_Log.md` (section "Day 3 Part F"); the requirement itself still has to be written in by the author.


*Note (Day 5 audit):* these CV numbers are from the research journal's untuned random forest (baseline mean F1 0.2592). The 0.0294 spread was reproduced by `train.py` (0.2505 / 0.2488 / 0.2782).
