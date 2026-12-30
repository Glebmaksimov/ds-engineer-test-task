"""Predict the target for data/hidden_test.csv with the trained model.

Reads models/model.joblib (created by train.py) and writes predictions.csv with
one "target" column, in the row order of hidden_test.csv.

Run from task2_regression/: python predict.py
"""

from pathlib import Path

import joblib
import pandas as pd

from train import MODEL_PATH, TARGET, make_features

BASE_DIR = Path(__file__).resolve().parent
TEST_PATH = BASE_DIR / "data" / "hidden_test.csv"
PREDICTIONS_PATH = BASE_DIR / "predictions.csv"


def predict() -> None:
    """Load the trained model, predict on the test data and save the predictions."""
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(TEST_PATH)
    predictions = pd.DataFrame({TARGET: model.predict(make_features(df))})
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Saved {len(predictions)} predictions to {PREDICTIONS_PATH}")


def main() -> None:
    predict()


if __name__ == "__main__":
    main()
