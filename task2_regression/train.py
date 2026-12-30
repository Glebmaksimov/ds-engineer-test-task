"""Train a regression model on data/train.csv and save it to models/model.joblib.

EDA (eda.ipynb) shows that the target is fully explained by two features:
target = feature_6 ** 2 + feature_7. The model is therefore a linear regression
on these two engineered features; all other features carry no signal.

Run from task2_regression/: python train.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "train.csv"
MODEL_PATH = BASE_DIR / "models" / "model.joblib"
TARGET = "target"
RANDOM_STATE = 42


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model input from raw features: feature 6 squared and feature 7."""
    return pd.DataFrame({"6_squared": df["6"] ** 2, "7": df["7"]})


def train() -> None:
    """Report hold-out RMSE, then fit on the full training set and save the model."""
    df = pd.read_csv(TRAIN_PATH)
    x = make_features(df)
    y = df[TARGET]

    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )
    model = LinearRegression().fit(x_train, y_train)
    rmse = root_mean_squared_error(y_valid, model.predict(x_valid))
    print(f"Validation RMSE: {rmse:.3e}")
    print(f"Coefficients: {np.round(model.coef_, 6)}, intercept: {model.intercept_:.6f}")

    model = LinearRegression().fit(x, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


def main() -> None:
    train()


if __name__ == "__main__":
    main()
