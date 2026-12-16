"""Model evaluation helpers: metrics, interval calibration and feature importance."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

NOMINAL_COVERAGE = 0.80
COVERAGE_TOLERANCE = 0.05  # interval is "calibrated" if test coverage is within +/- 5 points


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    """MAE, RMSE and R2 in Lakhs, plus median absolute percentage error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "median_ape_pct": float(np.median(np.abs(y_true - y_pred) / y_true) * 100.0),
    }


def conformal_log_margin(y_cal, pred_cal, coverage: float = NOMINAL_COVERAGE) -> float:
    """Split-conformal margin in log space from a held-out calibration set.

    The interval for a new prediction p is [p * exp(-q), p * exp(q)].
    """
    residuals = np.abs(np.log(np.asarray(y_cal, float)) - np.log(np.asarray(pred_cal, float)))
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(residuals, level, method="higher"))


def interval_coverage(y_true, y_pred, margin: float) -> float:
    """Share of true values that fall inside [pred * exp(-margin), pred * exp(margin)]."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    lower, upper = y_pred * np.exp(-margin), y_pred * np.exp(margin)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def is_calibrated(empirical_coverage: float, nominal: float = NOMINAL_COVERAGE) -> bool:
    return abs(empirical_coverage - nominal) <= COVERAGE_TOLERANCE


def grouped_feature_importance(pipeline, top_n: int = 15) -> pd.DataFrame | None:
    """Aggregate random-forest importances back to the original input features.

    Returns None for models without feature_importances_ (e.g. Linear Regression).
    """
    fitted = getattr(pipeline, "regressor_", pipeline)  # unwrap TransformedTargetRegressor
    inner = fitted.named_steps["est"]
    if not hasattr(inner, "feature_importances_"):
        return None
    names = fitted.named_steps["prep"].get_feature_names_out()
    totals: Dict[str, float] = {}
    for name, value in zip(names, inner.feature_importances_):
        # names look like "num__log_sqft", "cat__area_type_Plot Area", "loc__location_Whitefield"
        _, rest = name.split("__", 1)
        if name.startswith(("loc__", "locenc__")):
            key = "location"
        elif name.startswith("cat__"):
            key = "area_type" if rest.startswith("area_type") else "possession"
        else:
            key = rest
        totals[key] = totals.get(key, 0.0) + float(value)
    labels = {
        "log_sqft": "Area (sq ft)", "bhk": "BHK", "bath": "Bathrooms", "balcony": "Balconies",
        "log_sqft_per_bhk": "Area per bedroom", "bath_per_bhk": "Bathrooms per BHK",
        "extra_baths": "Bathrooms minus BHK", "area_type": "Area basis",
        "possession": "Possession status", "location": "Location",
    }
    out = pd.DataFrame({"Feature": [labels.get(k, k) for k in totals], "Importance": list(totals.values())})
    return out.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)
