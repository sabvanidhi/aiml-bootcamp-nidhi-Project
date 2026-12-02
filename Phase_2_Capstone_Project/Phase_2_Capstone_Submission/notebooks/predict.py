
import argparse
import joblib
import pandas as pd
from pathlib import Path


def generate_predictions(input_file, output_file):

    # Load the saved model
    model = joblib.load("final_model.joblib")

    # Read input CSV
    df = pd.read_csv(input_file)

    # Calculate Lead_time if it is not already available
    if "Lead_time" not in df.columns:

        required_dates = ["ScheduledDay", "AppointmentDay"]

        for column in required_dates:
            if column not in df.columns:
                raise ValueError(f"Missing required column: {column}")

        scheduled = pd.to_datetime(
            df["ScheduledDay"], errors="coerce"
        )
        appointment = pd.to_datetime(
            df["AppointmentDay"], errors="coerce"
        )

        if scheduled.isna().any() or appointment.isna().any():
            raise ValueError("Invalid or missing appointment dates found.")

        df["Lead_time"] = (
            appointment - scheduled.dt.normalize()
        ).dt.days

    # Check for negative lead times
    if (df["Lead_time"] < 0).any():
        raise ValueError(
            "Negative Lead_time records found. "
            "Please review these records before prediction."
        )

    # Select the same features used during training
    feature_columns = [
        "Gender",
        "Age",
        "Neighbourhood",
        "Scholarship",
        "Hipertension",
        "Diabetes",
        "Alcoholism",
        "Handcap",
        "Lead_time"
    ]

    missing_columns = [
        column for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    X = df[feature_columns]

    # Generate predictions
    predictions = model.predict(X)

    # Generate probability of missing an appointment
    yes_index = list(model.classes_).index("Yes")
    probabilities = model.predict_proba(X)[:, yes_index]

    # Add results to original data
    df["Predicted_No_show"] = predictions
    df["Probability_No_show_Yes"] = probabilities

    # Save predictions
    df.to_csv(output_file, index=False)

    print("Predictions generated successfully!")
    print("Total records:", len(df))
    print("Output file:", output_file)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Medical Appointment No-Show Prediction"
    )

    parser.add_argument("input_file", help="Input CSV file")
    parser.add_argument(
        "-o",
        "--output",
        default="predictions.csv",
        help="Output CSV file"
    )

    args = parser.parse_args()

    generate_predictions(args.input_file, args.output)
