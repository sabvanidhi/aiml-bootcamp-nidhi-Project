import argparse
from pathlib import Path

import joblib
import pandas as pd


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "final_model.joblib"

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Neighbourhood",
    "Scholarship",
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap",
    "Lead_time",
]


def _parse_naive_dates(series: pd.Series) -> pd.Series:
    """Parse date/datetime strings consistently as timezone-naive timestamps."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(None)


def generate_predictions(
    input_file: str | Path,
    output_file: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Load the saved pipeline, validate input data, and write predictions CSV."""
    resolved_model_path = Path(model_path)
    if not resolved_model_path.exists():
        raise FileNotFoundError(
            f"Saved model file not found: {resolved_model_path}"
        )

    model = joblib.load(resolved_model_path)

    df = pd.read_csv(input_file)
    if df.empty:
        raise ValueError("Input CSV contains 0 records.")

    # Calculate Lead_time if it is not already available
    if "Lead_time" not in df.columns:
        required_dates = ["ScheduledDay", "AppointmentDay"]
        missing_date_cols = [
            col for col in required_dates if col not in df.columns
        ]
        if missing_date_cols:
            raise ValueError(
                f"Missing required column(s): {missing_date_cols}"
            )

        scheduled = _parse_naive_dates(df["ScheduledDay"])
        appointment = _parse_naive_dates(df["AppointmentDay"])

        if scheduled.isna().any() or appointment.isna().any():
            raise ValueError("Invalid or missing appointment dates found.")

        df["Lead_time"] = (
            appointment.dt.normalize() - scheduled.dt.normalize()
        ).dt.days

    if df["Lead_time"].isna().any():
        raise ValueError("Missing Lead_time values found.")

    if (df["Lead_time"] < 0).any():
        raise ValueError(
            "Negative Lead_time records found. "
            "Please review these records before prediction."
        )

    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing feature columns: {missing_columns}")

    X = df[FEATURE_COLUMNS]

    null_counts = X.isna().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        raise ValueError(
            f"Missing values found in feature columns: {cols_with_nulls}"
        )

    if (X["Age"] < 0).any():
        raise ValueError(
            "Negative Age records found. "
            "Please review these records before prediction."
        )

    predictions = model.predict(X)

    yes_index = list(model.classes_).index("Yes")
    probabilities = model.predict_proba(X)[:, yes_index]

    df["Predicted_No_show"] = predictions
    df["Probability_No_show_Yes"] = probabilities

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("Predictions generated successfully!")
    print("Total records:", len(df))
    print("Output file:", str(output_path))

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Medical Appointment No-Show Prediction"
    )
    parser.add_argument("input_file", help="Input CSV file")
    parser.add_argument(
        "-o",
        "--output",
        default="predictions.csv",
        help="Output CSV file",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to saved joblib model pipeline",
    )

    args = parser.parse_args()
    generate_predictions(args.input_file, args.output, model_path=args.model)
