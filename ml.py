from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "gold_stock.csv"
ARTIFACT_PATH = BASE_DIR / "artifacts.joblib"

FEATURE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "return_1d",
    "hl_spread",
    "oc_change",
    "ma_5",
    "ma_20",
    "vol_ma_5",
]


def load_clean_gold_df(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    df = raw[~raw["Price"].isin(["Ticker", "Date"])].copy()
    df["Date"] = pd.to_datetime(df["Price"], errors="coerce")

    for col in ["Close", "High", "Low", "Open", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Date", "Close", "High", "Low", "Open", "Volume"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    df["return_1d"] = df["Close"].pct_change()
    df["hl_spread"] = (df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)
    df["oc_change"] = (df["Close"] - df["Open"]) / df["Open"].replace(0, np.nan)
    df["ma_5"] = df["Close"].rolling(5).mean()
    df["ma_20"] = df["Close"].rolling(20).mean()
    df["vol_ma_5"] = df["Volume"].rolling(5).mean()
    df["target_next_close"] = df["Close"].shift(-1)

    return df.dropna(subset=FEATURE_COLS + ["target_next_close"]).reset_index(drop=True)


def main():
    df = load_clean_gold_df(DATA_PATH)
    X = df[FEATURE_COLS]
    y = df["target_next_close"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, preds))
    r2 = float(r2_score(y_test, preds))

    print(f"Rows trained/evaluated: {len(df)}")
    print(f"Test MAE: {mae:.4f}")
    print(f"Test R2:  {r2:.4f}")

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_cols": FEATURE_COLS,
            "test_mae": mae,
            "test_r2": r2,
        },
        ARTIFACT_PATH,
    )
    print(f"Saved artifact to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()