# Medical Appointment No-Show — Phase 2 Capstone

Which clinic bookings will the patient miss? A chronological, leakage-aware classifier for outpatient appointments in Vitória, Brazil (Kaggle "Medical Appointment No Shows", 2016), built for the CodeTrade AI/ML Phase 2 Capstone (Days 1–5).

**Headline (read this first):** the final model reaches **F1 = 0.418** on a held-out future week, against a GOOD-ENOUGH target of 0.50 (**target not reached, gap 0.082**). A one-line rule — "flag every booking made at least one day ahead" — already scores **0.406**, so the model's F1 gain over a sensible simple baseline is only **+0.012**, smaller than the 0.029 split-to-split noise. The model does rank patients better than lead time alone (ROC-AUC 0.726 vs 0.691). Almost all the signal is booking lead time.

---

## 1. Framing template (Day 1)

| Field | Answer |
| :-- | :-- |
| **PROBLEM** | Clinics lose appointment slots to patients who do not turn up, and staff cannot tell which bookings to chase. |
| **DECISION** | Two to three days before each clinic day, staff send reminders (SMS or a phone call) to the bookings flagged as likely to be missed, and may offer those slots to waiting patients. |
| **USER** | Clinic schedulers / front-desk coordinators. |
| **TARGET** | `No-show == "Yes"` (patient did not attend the booked appointment), recorded by the clinic. |
| **UNIT** | One booked appointment (one row = one appointment; patients can appear in several rows). |
| **METRIC** | F1 on the `Yes` class: accuracy is useless at 80/20 balance; F1 balances missing a no-show (empty slot) against a wasted reminder. ROC-AUC reported as a threshold-free check. |
| **BASELINES** | Trivial: predict everyone attends (F1 0.000) or everyone no-show (F1 0.312). **Strong baseline: one rule, `Lead_time ≥ 1 day` → flag (F1 0.406).** |
| **GOOD ENOUGH** | F1 ≥ 0.50 on a future-week holdout. |
| **FAILURE** | No model beats the one-line lead-time rule by more than the split-to-split noise (0.029), or a high score depends on information only known after the appointment. **By the first criterion, this project partly fails: see results.** |

*What changed after seeing the data:* the original draft used a default logistic regression (F1 0.04) as the "strong baseline"; that is a threshold artefact, not a real competitor, and was replaced by the lead-time rule (see `Decision_Log.md`).

## 2. Dataset checks (Day 1) — summary (full answers in `notebooks/Capstone_Analysis.ipynb`)

| Check | Result |
| :-- | :-- |
| 1. Target present & defined | Pass: `No-show`, 22,314 Yes / 88,207 No |
| 2. Enough data | Pass: 110,521 usable rows, 20.2 % positive |
| 3. Leakage | Pass with exclusions: IDs dropped; `SMS_received` excluded (timing unknown; never present for same-day bookings) |
| 4. Time dimension | Yes → chronological split: train 29 Apr–31 May (84,071 rows), test 1–8 Jun (26,450 rows); 54 % of test rows are for patients also seen in train |
| 5. Could a person do it? | Weakly: lead time is the obvious cue; 6 of 10 hand-guessed rows right |

Cleaning: 5 rows with negative lead time and 1 row with age −1 dropped. No missing values, no duplicate appointment IDs.

## 3. Results (all from `metrics.json`, produced by `train.py`)

Test = 26,450 appointments, 1–8 Jun 2016, 4,882 no-shows.

| Model | F1 (Yes) | Precision | Recall | ROC-AUC | F1 vs strong baseline |
| :-- | :--: | :--: | :--: | :--: | :--: |
| Trivial: everyone attends | 0.000 | 0.000 | 0.000 | – | −0.406 |
| Trivial: everyone no-show | 0.312 | 0.185 | 1.000 | – | −0.094 |
| Default logistic regression | 0.041 | 0.441 | 0.021 | 0.649 | −0.365 |
| Balanced logistic regression | 0.378 | 0.284 | 0.563 | 0.654 | −0.028 |
| **Strong baseline: rule `Lead_time ≥ 1`** | **0.406** | 0.260 | 0.924 | 0.691 | — |
| Random forest, untuned | 0.260 | 0.322 | 0.218 | 0.682 | −0.145 |
| **Final: tuned, class-balanced random forest** | **0.418** | 0.281 | 0.816 | **0.726** | **+0.012** |
| GOOD ENOUGH target | 0.500 | | | | +0.094 |

**Gap to target:** 0.500 − 0.418 = **0.082**. The target was not reached and is not realistic with these columns.

**Noise check** (3 expanding-window chronological folds inside the training period):
- Untuned random forest F1 across folds: 0.2505 / 0.2488 / 0.2782 → spread **0.029**.
- Final-configuration forest minus the lead-time rule, per fold: **+0.003 / +0.008 / +0.011** (mean +0.007): positive in all three folds but smaller than the 0.029 spread, so the F1 improvement over the rule is **not demonstrated**.
- Tuning + class-weighting gain over the untuned forest: +0.158 — large, but nearly all of it is class weighting moving the operating point, which the lead-time rule already does. The 20 tuning configurations scored within ~0.005 CV-F1 of one another; the problem is not hyper-parameter-limited.

**Where it fails:** same-day bookings error 4.0 % (9,104 rows) vs 8–30-day bookings 65.5 % (7,275 rows), a 16× difference. See the notebook (§7) and `Final_Project_Report.md`.

## 4. Repository layout

```
.
├── README.md                       this file
├── Final_Project_Report.md         two-page report
├── Presentation_Slides.md          5-slide deck
├── Decision_Log.md                 every decision, with what was given up
├── Feature_Engineering_Log.md      Day 3: 8 candidate features, all measured
├── Retrospective_and_Peer_Review.md
├── train.py                        reproduces model, metrics.json, error_slices.csv
├── predict.py                      CLI: saved model + CSV -> predictions
├── requirements.txt                pinned versions (tested on Python 3.13)
├── notebooks/
│   ├── Capstone_Analysis.ipynb     clean, executed notebook (use this one)
│   └── Research_Journal_ARCHIVE.ipynb  original day-by-day journal; read-only record
├── tests/test_predict.py           8 pytest tests
├── sample_input.csv / predictions.csv   example input and output of predict.py
├── metrics.json / error_slices.csv generated by train.py
└── data/                           put KaggleV2-May-2016.csv here (not in git)
```

`data/KaggleV2-May-2016.csv` and `final_model.joblib` are git-ignored in the repository's `.gitignore` because the dataset is externally sourced and the model is regenerable. **This submission ZIP includes both files** for convenience. A fresh Git clone will not contain them: download the Kaggle CSV into `data/` and run `python train.py` to regenerate the model.

## 5. How to run (from a fresh clone)

```bash
pip install -r requirements.txt
# download the Kaggle "Medical Appointment No Shows" CSV into data/KaggleV2-May-2016.csv
python train.py                                   # ~3 min; writes final_model.joblib, metrics.json, error_slices.csv
python predict.py sample_input.csv -o predictions.csv
pytest -q tests
jupyter nbconvert --to notebook --execute --inplace notebooks/Capstone_Analysis.ipynb   # optional
```

`predict.py` takes raw columns (`ScheduledDay`, `AppointmentDay`, demographics), derives `Lead_time`, validates the input (missing columns/values, negative age or lead time) and returns the label plus the no-show probability. Preprocessing lives inside the saved scikit-learn `Pipeline`, so it is identical to training.

## 6. What would break first in production
`Lead_time` drives the model: a change in booking policy (e.g. everyone booked same-day) would shift the base rate and make the class-balanced threshold (flags ~54 % of bookings) wrong. Neighbourhood categories not seen in training are ignored (`handle_unknown="ignore"`), and six weeks of 2016 data say nothing about seasonality or drift.


## Submission note — remaining evidence

The ZIP has been cleaned and supporting handover artifacts have been added. A few items require facts only you can provide and have therefore not been fabricated: the exact Day 3 instructor requirement change, your real opening/closing standup entries, and an actual peer repository review. See `SUBMISSION_REMAINING_ITEMS.md` and `Daily_Standup_and_Peer_Review_Evidence.md`.

## Day 5 – Repository Setup and Prediction Script

### Saved Model
The tuned Random Forest pipeline was saved as `final_model.joblib`.

### Prediction Script
Created `predict.py` to generate predictions using the saved model.

The script loads the model, validates input data, calculates Lead_time if missing, generates predictions and probabilities, and saves the results to a CSV file.

### Prediction Script Testing
Tested using a sample CSV containing 100 appointment records.
- Total records: 100
- Predicted Yes: 57
- Predicted No: 43
- Missing predictions: 0
- Missing probabilities: 0

Note: The sample records came from the existing test dataset. This verifies script functionality, not performance on completely unseen data.

### Installation
Install the required packages:

```bash
pip install -r requirements.txt
```

### Run Prediction
Execute from the project directory:

```bash
python predict.py sample_input.csv -o predictions.csv
```

### Project Files
- `Capstone_Project.ipynb` – Main project notebook.
- `KaggleV2-May-2016.csv` – Original dataset.
- `final_model.joblib` – Saved tuned model.
- `predict.py` – Prediction script.
- `requirements.txt` – Pinned package versions.
- `sample_input.csv` – Sample input file.
- `predictions.csv` – Generated predictions.
- `Day3_Feature_Engineering_Log.md` – Feature engineering log.
- `Day4_Decision_Log.md` – Model decision log.
## Day 5 – Repository Setup and Prediction Script

### Saved Model
The tuned Random Forest pipeline was saved as `final_model.joblib`.

### Prediction Script
Created `predict.py` to generate predictions using the saved model.

The script loads the model, validates input data, calculates Lead_time if missing, generates predictions and probabilities, and saves the results to a CSV file.

### Prediction Script Testing
Tested using a sample CSV containing 100 appointment records.
- Total records: 100
- Predicted Yes: 57
- Predicted No: 43
- Missing predictions: 0
- Missing probabilities: 0

Note: The sample records came from the existing test dataset. This verifies script functionality, not performance on completely unseen data.

### Installation
Install the required packages:

```bash
pip install -r requirements.txt
```

### Run Prediction
Execute from the project directory:

```bash
python predict.py sample_input.csv -o predictions.csv
```

### Project Files
- `Capstone_Project.ipynb` – Main project notebook.
- `KaggleV2-May-2016.csv` – Original dataset.
- `final_model.joblib` – Saved tuned model.
- `predict.py` – Prediction script.
- `requirements.txt` – Pinned package versions.
- `sample_input.csv` – Sample input file.
- `predictions.csv` – Generated predictions.
- `Day3_Feature_Engineering_Log.md` – Feature engineering log.
- `Day4_Decision_Log.md` – Model decision log.