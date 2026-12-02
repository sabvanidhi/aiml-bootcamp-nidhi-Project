"""Reproduce every number and the final model for the no-show capstone.

Usage (from the repo root):
    python train.py            # writes final_model.joblib, metrics.json, error_slices.csv

All reported scores in README / report / slides come from metrics.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "KaggleV2-May-2016.csv"
MODEL_PATH = ROOT / "final_model.joblib"
METRICS_PATH = ROOT / "metrics.json"
SLICES_PATH = ROOT / "error_slices.csv"

SEED = 42
CUTOFF = pd.Timestamp("2016-06-01")
NUM = ["Age", "Lead_time"]
CAT = ["Gender", "Neighbourhood"]
BIN = ["Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap"]
FEATURES = ["Gender", "Age", "Neighbourhood", "Scholarship", "Hipertension",
            "Diabetes", "Alcoholism", "Handcap", "Lead_time"]

# Best configuration from the Day 4 RandomizedSearchCV (20 configs x 3 chronological folds);
# the search itself is recorded in notebooks/Research_Journal_ARCHIVE.ipynb.
BEST_RF_PARAMS = dict(
    n_estimators=330, max_depth=20, min_samples_split=11, min_samples_leaf=5,
    class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
)


def load_clean(path=DATA_PATH):
    """Load the Kaggle file, derive Lead_time and drop impossible rows."""
    df = pd.read_csv(path)
    sched = pd.to_datetime(df["ScheduledDay"], utc=True).dt.tz_convert(None).dt.normalize()
    appt = pd.to_datetime(df["AppointmentDay"], utc=True).dt.tz_convert(None).dt.normalize()
    df["AppointmentDate"] = appt
    df["Lead_time"] = (appt - sched).dt.days
    raw_rows = len(df)
    n_neg_lead = int((df["Lead_time"] < 0).sum())
    n_neg_age = int((df["Age"] < 0).sum())
    df = df[(df["Lead_time"] >= 0) & (df["Age"] >= 0)].reset_index(drop=True)
    df["y"] = (df["No-show"] == "Yes").astype(int)
    info = dict(raw_rows=raw_rows, dropped_negative_lead=n_neg_lead,
                dropped_negative_age=n_neg_age, clean_rows=len(df))
    return df, info


def chrono_split(df):
    train = df[df["AppointmentDate"] < CUTOFF].reset_index(drop=True)
    test = df[df["AppointmentDate"] >= CUTOFF].reset_index(drop=True)
    return train, test


def chrono_folds(train, n_splits=3, val_dates=5):
    """Expanding-window folds over distinct appointment dates (same scheme as Day 2-4)."""
    from sklearn.model_selection import TimeSeriesSplit
    dates = np.sort(train["AppointmentDate"].unique())
    folds = []
    for tr_i, va_i in TimeSeriesSplit(n_splits=n_splits).split(dates):
        tr = np.flatnonzero(train["AppointmentDate"].isin(dates[tr_i]).to_numpy())
        va = np.flatnonzero(train["AppointmentDate"].isin(dates[va_i]).to_numpy())
        folds.append((tr, va))
    return folds


def make_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("bin", "passthrough", BIN),
    ])
    return Pipeline([("preprocessing", pre), ("model", model)])


def prf(y, pred):
    return dict(f1=float(f1_score(y, pred, zero_division=0)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)))


def error_table(test, proba, pred):
    et = test[FEATURES].copy()
    et["Actual"] = test["y"].to_numpy()
    et["Predicted"] = pred
    et["P_noshow"] = proba
    et["Wrong"] = et["Actual"] != et["Predicted"]
    # severity = how confidently the model was wrong
    et["Confidence_in_wrong_class"] = np.where(et["Predicted"] == 1, et["P_noshow"], 1 - et["P_noshow"])
    return et


def slice_table(et, col, min_rows=100):
    g = et.groupby(col, observed=True).agg(
        Rows=("Wrong", "size"), Errors=("Wrong", "sum"),
        Actual_noshow_rate=("Actual", "mean"), Predicted_yes_rate=("Predicted", "mean"))
    g["Error_rate"] = g["Errors"] / g["Rows"]
    g = g[g["Rows"] >= min_rows].reset_index().rename(columns={col: "Slice"})
    g.insert(0, "Feature", col)
    g["Slice"] = g["Slice"].astype(str)
    return g


def add_bands(et):
    et = et.copy()
    et["Lead_band"] = pd.cut(et["Lead_time"], [-1, 0, 3, 7, 30, np.inf],
                             labels=["same day", "1-3 d", "4-7 d", "8-30 d", ">30 d"])
    et["Age_band"] = pd.cut(et["Age"], [-1, 17, 30, 45, 60, np.inf],
                            labels=["0-17", "18-30", "31-45", "46-60", "60+"])
    return et


def main():
    df, info = load_clean()
    train, test = chrono_split(df)
    Xtr, ytr, Xte, yte = train[FEATURES], train["y"], test[FEATURES], test["y"]
    m = dict(data=info, train_rows=len(train), test_rows=len(test),
             test_positives=int(yte.sum()), test_positive_rate=float(yte.mean()),
             train_dates=[str(train["AppointmentDate"].min().date()), str(train["AppointmentDate"].max().date())],
             test_dates=[str(test["AppointmentDate"].min().date()), str(test["AppointmentDate"].max().date())])

    # ---- baselines (no tuning) -------------------------------------------------
    scores = {}
    scores["trivial_majority_no"] = prf(yte, DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte))
    scores["all_yes"] = prf(yte, np.ones(len(yte), int))
    # one-rule baseline: threshold on Lead_time chosen on TRAIN only
    thr = max(range(0, 60), key=lambda t: f1_score(ytr, (train["Lead_time"] >= t).astype(int)))
    scores["rule_lead_time"] = prf(yte, (test["Lead_time"] >= thr).astype(int))
    scores["rule_lead_time"]["threshold_days"] = int(thr)
    scores["rule_lead_time"]["roc_auc"] = float(roc_auc_score(yte, test["Lead_time"]))
    lr = make_pipeline(LogisticRegression(max_iter=2000, random_state=SEED)).fit(Xtr, ytr)
    scores["logreg_default"] = prf(yte, lr.predict(Xte))
    scores["logreg_default"]["roc_auc"] = float(roc_auc_score(yte, lr.predict_proba(Xte)[:, 1]))
    lrb = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)).fit(Xtr, ytr)
    scores["logreg_balanced"] = prf(yte, lrb.predict(Xte))
    scores["logreg_balanced"]["roc_auc"] = float(roc_auc_score(yte, lrb.predict_proba(Xte)[:, 1]))
    rf0 = make_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1)).fit(Xtr, ytr)
    scores["rf_untuned"] = prf(yte, rf0.predict(Xte))
    scores["rf_untuned"]["roc_auc"] = float(roc_auc_score(yte, rf0.predict_proba(Xte)[:, 1]))

    # ---- final model -----------------------------------------------------------
    # saved model uses the original "Yes"/"No" labels so predict.py can use it on raw data
    final = make_pipeline(RandomForestClassifier(**BEST_RF_PARAMS)).fit(Xtr, train["No-show"])
    proba = final.predict_proba(Xte)[:, list(final.classes_).index("Yes")]
    pred = (final.predict(Xte) == "Yes").astype(int)
    scores["rf_final"] = prf(yte, pred)
    scores["rf_final"]["roc_auc"] = float(roc_auc_score(yte, proba))
    scores["rf_final"]["flagged_share"] = float(pred.mean())
    scores["rf_final"]["caught"] = int(((pred == 1) & (yte == 1)).sum())
    m["test_scores"] = scores

    # ---- noise: paired chronological CV, final-config RF vs lead-time rule ----------
    folds = chrono_folds(train)
    fold_rows = []
    for k, (tr, va) in enumerate(folds, 1):
        a, b = train.iloc[tr], train.iloc[va]
        rf_f = make_pipeline(RandomForestClassifier(**BEST_RF_PARAMS)).fit(a[FEATURES], a["y"])
        rf_u = make_pipeline(RandomForestClassifier(random_state=SEED, n_jobs=-1)).fit(a[FEATURES], a["y"])
        fold_rows.append(dict(
            fold=k, train_rows=len(tr), val_rows=len(va),
            f1_rule=float(f1_score(b["y"], (b["Lead_time"] >= thr).astype(int))),
            f1_rf_untuned=float(f1_score(b["y"], rf_u.predict(b[FEATURES]))),
            f1_rf_final_config=float(f1_score(b["y"], rf_f.predict(b[FEATURES])))))
    cv = pd.DataFrame(fold_rows)
    cv["diff_final_minus_rule"] = cv["f1_rf_final_config"] - cv["f1_rule"]
    m["cv_folds"] = cv.round(4).to_dict("records")
    m["cv_summary"] = dict(
        untuned_rf_spread=float(cv["f1_rf_untuned"].max() - cv["f1_rf_untuned"].min()),
        final_minus_rule_mean=float(cv["diff_final_minus_rule"].mean()),
        final_minus_rule_min=float(cv["diff_final_minus_rule"].min()),
        final_minus_rule_max=float(cv["diff_final_minus_rule"].max()))

    # ---- error analysis ------------------------------------------------------------
    et = add_bands(error_table(test, proba, pred))
    slices = pd.concat([slice_table(et, c, 100) for c in ["Lead_band", "Age_band", "Gender"]] +
                       [slice_table(et, "Neighbourhood", 300)], ignore_index=True)
    slices.round(4).to_csv(SLICES_PATH, index=False)
    m["overall_error_rate"] = float(et["Wrong"].mean())
    m["train_lead_band_rows"] = {k: int(v) for k, v in
                                 add_bands(train.assign(Actual=0, Predicted=0, P_noshow=0, Wrong=False))["Lead_band"]
                                 .value_counts().items()}

    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m["test_scores"].items()}, indent=1))
    print("CV summary:", m["cv_summary"])
    print("Saved", MODEL_PATH.name, METRICS_PATH.name, SLICES_PATH.name)


if __name__ == "__main__":
    main()
