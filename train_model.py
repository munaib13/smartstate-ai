"""Train SmartEstate AI models and save the best one.

Usage:
    python train_model.py              # train from dataset/Bengaluru_House_Data.csv
    python train_model.py --download   # download the CSV first (third-party GitHub mirror)

Outputs (in models/):
    house_price_model.joblib   best model (full sklearn pipeline)
    model_metadata.json        metrics, split sizes, calibration, locations, versions
    test_predictions.csv       actual vs predicted values on the held-out test set
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src import evaluation as ev
from src import preprocessing as pp

MODELS_DIR = pp.ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "house_price_model.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"
RANDOM_STATE = 42


def download_dataset(dest: Path = pp.DATASET_PATH) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {pp.DATASET_MIRROR_URL} ...")
    try:
        urllib.request.urlretrieve(pp.DATASET_MIRROR_URL, dest)
    except Exception as exc:
        raise SystemExit(
            f"Download failed ({exc}). Download the file manually from Kaggle: "
            "https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data "
            f"and save it as {dest}"
        )
    print(f"Saved to {dest}")


def make_pipeline(estimator) -> TransformedTargetRegressor:
    """Preprocessing + regressor trained on log(price) and converted back to Lakhs."""
    inner = Pipeline([("prep", pp.build_preprocessor()), ("est", estimator)])
    return TransformedTargetRegressor(regressor=inner, func=np.log, inverse_func=np.exp)


def candidate_models() -> dict:
    return {
        "Linear Regression": make_pipeline(LinearRegression()),
        "Random Forest": make_pipeline(
            RandomForestRegressor(
                n_estimators=150, min_samples_leaf=3, max_features=0.6,
                n_jobs=-1, random_state=RANDOM_STATE,
            )
        ),
    }


def train(data_path: Path = pp.DATASET_PATH, verbose: bool = True) -> dict:
    """Run the full training workflow and write artifacts. Returns the metadata dict."""
    log = print if verbose else (lambda *a, **k: None)
    started = time.time()

    raw = pp.load_raw_data(data_path)
    clean, cleaning_report = pp.clean_dataset(raw)
    log(cleaning_report.to_string(index=False))

    # 60/15/... split: test 20%, calibration 12%, train 68% of cleaned rows.
    dev, test = train_test_split(clean, test_size=0.20, random_state=RANDOM_STATE)
    train_full, calib = train_test_split(dev, test_size=0.15, random_state=RANDOM_STATE)
    train_df = pp.trim_price_outliers(train_full)
    log(f"Rows -> train {len(train_df)} (trimmed from {len(train_full)}), "
        f"calibration {len(calib)}, test {len(test)}")

    X_train, y_train = pp.engineer_features(train_df)[pp.MODEL_FEATURES], train_df[pp.TARGET]
    X_cal, y_cal = pp.engineer_features(calib)[pp.MODEL_FEATURES], calib[pp.TARGET]
    X_test, y_test = pp.engineer_features(test)[pp.MODEL_FEATURES], test[pp.TARGET]

    results, fitted = {}, {}
    for name, pipe in candidate_models().items():
        log(f"Training {name} ...")
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2", n_jobs=1)
        pipe.fit(X_train, y_train)
        metrics = ev.regression_metrics(y_test, pipe.predict(X_test))
        metrics["cv_r2_mean"] = float(cv_r2.mean())
        metrics["cv_r2_std"] = float(cv_r2.std())
        results[name], fitted[name] = metrics, pipe
        log(f"  test MAE={metrics['mae']:.2f}  RMSE={metrics['rmse']:.2f}  "
            f"R2={metrics['r2']:.3f}  (5-fold CV R2 on train: {metrics['cv_r2_mean']:.3f})")

    best_name = min(results, key=lambda n: results[n]["rmse"])  # lowest test RMSE
    best = fitted[best_name]
    log(f"Best model by test RMSE: {best_name}")

    # Prediction-interval calibration (split conformal, in log space).
    margin = ev.conformal_log_margin(y_cal, best.predict(X_cal))
    test_pred = best.predict(X_test)
    coverage = ev.interval_coverage(y_test, test_pred, margin)
    calibrated = ev.is_calibrated(coverage)
    log(f"80% interval: x/÷ {np.exp(margin):.3f}; empirical test coverage {coverage:.1%}; "
        f"{'calibrated' if calibrated else 'NOT calibrated (range will be hidden)'}")

    importance = ev.grouped_feature_importance(best)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH, compress=3)
    pd.DataFrame({
        "location": test["location"].values, "total_sqft": test["total_sqft"].values,
        "bhk": test["bhk"].values, "actual_lakh": y_test.values, "predicted_lakh": test_pred,
    }).to_csv(PREDICTIONS_PATH, index=False)

    loc_counts = clean["location"].value_counts()
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_seconds": round(time.time() - started, 1),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "best_model": best_name,
        "target_unit": "Lakh INR",
        "city": pp.CITY,
        "metrics": results,
        "rows": {"raw": int(len(raw)), "cleaned": int(len(clean)), "train": int(len(train_df)),
                 "train_before_trim": int(len(train_full)), "calibration": int(len(calib)),
                 "test": int(len(test))},
        "interval": {"nominal_coverage": ev.NOMINAL_COVERAGE, "log_margin": margin,
                     "test_coverage": coverage, "calibrated": bool(calibrated)},
        "locations": sorted(loc_counts.index.tolist()),
        "frequent_locations": sorted(loc_counts[loc_counts >= pp.MIN_LOCATION_FREQUENCY].index.tolist()),
        "area_types": sorted(clean["area_type"].unique().tolist()),
        "possession_options": [pp.POSSESSION_READY, pp.POSSESSION_UC],
        "feature_ranges": {
            "total_sqft": [float(clean["total_sqft"].min()), float(clean["total_sqft"].max())],
            "bhk": [int(clean["bhk"].min()), int(clean["bhk"].max())],
            "bath": [int(clean["bath"].min()), int(clean["bath"].max())],
            "balcony": [0, 3],
        },
        "feature_importance": importance.to_dict(orient="records") if importance is not None else None,
        "cleaning_report": cleaning_report.to_dict(orient="records"),
        "dataset_summary": pp.dataset_summary(clean),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    log(f"Saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB), "
        f"{META_PATH.name}, {PREDICTIONS_PATH.name} in {time.time() - started:.0f}s")
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the SmartEstate AI price model.")
    parser.add_argument("--data", type=Path, default=pp.DATASET_PATH, help="path to the CSV dataset")
    parser.add_argument("--download", action="store_true", help="download the dataset first")
    args = parser.parse_args(argv)
    if args.download:
        download_dataset(args.data)
    try:
        train(args.data)
    except pp.DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
