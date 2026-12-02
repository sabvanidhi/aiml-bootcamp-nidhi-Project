import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from predict import FEATURE_COLUMNS, generate_predictions  # noqa: E402


def _make_valid_row(**overrides):
    row = {
        "PatientId": 123456789.0,
        "AppointmentID": 9999999,
        "Gender": "F",
        "ScheduledDay": "2016-06-01T08:00:00Z",
        "AppointmentDay": "2016-06-03T00:00:00Z",
        "Age": 35,
        "Neighbourhood": "JARDIM DA PENHA",
        "Scholarship": 0,
        "Hipertension": 0,
        "Diabetes": 0,
        "Alcoholism": 0,
        "Handcap": 0,
        "SMS_received": 1,
    }
    row.update(overrides)
    return row


def test_sample_input_predictions(tmp_path):
    output_csv = tmp_path / "out.csv"
    result = generate_predictions(
        PROJECT_DIR / "sample_input.csv",
        output_csv,
    )
    assert output_csv.exists()
    assert len(result) == 100
    assert "Lead_time" in result.columns
    assert "Predicted_No_show" in result.columns
    assert "Probability_No_show_Yes" in result.columns
    assert set(result["Predicted_No_show"].unique()).issubset({"Yes", "No"})
    assert result["Probability_No_show_Yes"].between(0.0, 1.0).all()
    assert result[["Predicted_No_show", "Probability_No_show_Yes"]].isna().sum().sum() == 0


def test_accepts_precomputed_lead_time(tmp_path):
    df = pd.DataFrame([_make_valid_row(Lead_time=4)])
    in_csv = tmp_path / "with_lead.csv"
    out_csv = tmp_path / "out.csv"
    df.to_csv(in_csv, index=False)

    result = generate_predictions(in_csv, out_csv)
    assert result.loc[0, "Lead_time"] == 4
    assert result.loc[0, "Predicted_No_show"] in {"Yes", "No"}


def test_normalizes_appointment_and_scheduled_timestamps(tmp_path):
    # Same calendar day booked later in the afternoon should give Lead_time == 0
    df = pd.DataFrame([
        _make_valid_row(
            ScheduledDay="2016-06-03T16:45:00Z",
            AppointmentDay="2016-06-03 09:00:00",
        )
    ])
    in_csv = tmp_path / "same_day.csv"
    out_csv = tmp_path / "out.csv"
    df.to_csv(in_csv, index=False)

    result = generate_predictions(in_csv, out_csv)
    assert result.loc[0, "Lead_time"] == 0


def test_rejects_negative_lead_time(tmp_path):
    df = pd.DataFrame([
        _make_valid_row(
            ScheduledDay="2016-06-05T10:00:00Z",
            AppointmentDay="2016-06-03T00:00:00Z",
        )
    ])
    in_csv = tmp_path / "neg_lead.csv"
    df.to_csv(in_csv, index=False)

    with pytest.raises(ValueError, match="Negative Lead_time"):
        generate_predictions(in_csv, tmp_path / "out.csv")


def test_rejects_negative_age(tmp_path):
    df = pd.DataFrame([_make_valid_row(Age=-1)])
    in_csv = tmp_path / "neg_age.csv"
    df.to_csv(in_csv, index=False)

    with pytest.raises(ValueError, match="Negative Age"):
        generate_predictions(in_csv, tmp_path / "out.csv")


def test_rejects_missing_feature_column(tmp_path):
    df = pd.DataFrame([_make_valid_row()]).drop(columns=["Neighbourhood"])
    in_csv = tmp_path / "missing_col.csv"
    df.to_csv(in_csv, index=False)

    with pytest.raises(ValueError, match="Missing feature columns"):
        generate_predictions(in_csv, tmp_path / "out.csv")


def test_rejects_missing_values_in_features(tmp_path):
    row = _make_valid_row(Age=None)
    df = pd.DataFrame([row])
    in_csv = tmp_path / "nan_age.csv"
    df.to_csv(in_csv, index=False)

    with pytest.raises(ValueError, match="Missing values found"):
        generate_predictions(in_csv, tmp_path / "out.csv")


def test_cli_works_from_different_working_directory(tmp_path):
    out_csv = tmp_path / "cli_out.csv"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "predict.py"),
            str(PROJECT_DIR / "sample_input.csv"),
            "-o",
            str(out_csv),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Predictions generated successfully!" in proc.stdout
    loaded = pd.read_csv(out_csv)
    assert len(loaded) == 100
    assert set(FEATURE_COLUMNS).issubset(loaded.columns)
