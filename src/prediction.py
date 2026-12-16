"""Loading the trained model, validating inputs, predicting prices and building reports."""
from __future__ import annotations

import io
import json
import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src import preprocessing as pp

MODEL_PATH = pp.ROOT_DIR / "models" / "house_price_model.joblib"
META_PATH = pp.ROOT_DIR / "models" / "model_metadata.json"
OTHER_LOCATION = "Other / not listed"


class ModelError(RuntimeError):
    """Raised when the trained model is missing, unreadable or incompatible."""


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def indian_grouping(number: float) -> str:
    """12345678 -> '1,23,45,678' (Indian digit grouping)."""
    n = int(round(number))
    sign = "-" if n < 0 else ""
    digits = str(abs(n))
    if len(digits) <= 3:
        return sign + digits
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return sign + ",".join(parts + [tail])


def format_inr(lakh: float) -> str:
    """Full rupee amount from a value in Lakhs, e.g. 85.5 -> '₹ 85,50,000'."""
    return f"₹ {indian_grouping(lakh * pp.LAKH)}"


def format_lakh_crore(lakh: float) -> str:
    """Short form: '₹ 85.50 Lakh' or '₹ 1.25 Crore'."""
    if lakh >= 100:
        return f"₹ {lakh / 100:.2f} Crore"
    return f"₹ {lakh:.2f} Lakh"


def pdf_money(lakh: float) -> str:
    """PDF-safe rupee text (the built-in PDF fonts have no rupee glyph)."""
    return f"Rs. {indian_grouping(lakh * pp.LAKH)}"


# --------------------------------------------------------------------------- #
# Artifact loading
# --------------------------------------------------------------------------- #
def load_metadata() -> dict:
    if not META_PATH.exists():
        raise ModelError("Model metadata not found. Run `python train_model.py` to train the model.")
    try:
        return json.loads(META_PATH.read_text())
    except json.JSONDecodeError as exc:
        raise ModelError(f"Model metadata is corrupted ({exc}). Re-run `python train_model.py`.") from exc


def load_artifacts() -> Tuple[object, dict]:
    """Load the saved model and its metadata, or raise ModelError with a clear message."""
    if not MODEL_PATH.exists():
        raise ModelError("Trained model not found. Run `python train_model.py` to create it.")
    meta = load_metadata()
    import sklearn

    if meta.get("sklearn_version") != sklearn.__version__:
        raise ModelError(
            f"The saved model was trained with scikit-learn {meta.get('sklearn_version')} but "
            f"{sklearn.__version__} is installed. Re-run `python train_model.py`."
        )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise ModelError(f"Could not load the model file ({exc}). Re-run `python train_model.py`.") from exc
    return model, meta


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class ValidationResult:
    cleaned: Dict[str, object] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _to_number(value, name: str, errors: List[str]) -> Optional[float]:
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        errors.append(f"{name} must be a number.")
        return None
    if math.isnan(number) or math.isinf(number):
        errors.append(f"{name} must be a finite number.")
        return None
    return number


def validate_inputs(raw: dict, meta: dict) -> ValidationResult:
    """Check every field. Returns cleaned values plus user-readable errors and warnings."""
    res = ValidationResult()
    errors, notes = res.errors, res.warnings
    ranges = meta["feature_ranges"]

    location = str(raw.get("location") or "").strip()
    if not location:
        errors.append("Please choose a location.")
    area = _to_number(raw.get("total_sqft"), "Area", errors)
    bhk = _to_number(raw.get("bhk"), "BHK", errors)
    bath = _to_number(raw.get("bath"), "Bathrooms", errors)
    balcony = _to_number(raw.get("balcony"), "Balconies", errors)

    area_type = raw.get("area_type")
    possession = raw.get("possession")
    if area_type not in meta["area_types"]:
        errors.append(f"Area basis must be one of: {', '.join(meta['area_types'])}.")
    if possession not in meta["possession_options"]:
        errors.append(f"Possession status must be one of: {', '.join(meta['possession_options'])}.")

    lo_a, hi_a = ranges["total_sqft"]
    if area is not None and not (pp.MIN_SQFT_PER_BHK <= area <= pp.MAX_SQFT):
        errors.append(f"Area must be between {pp.MIN_SQFT_PER_BHK:,} and {pp.MAX_SQFT:,} sq ft.")
        area = None
    for label, value, (lo, hi) in (
        ("BHK", bhk, ranges["bhk"]), ("Bathrooms", bath, ranges["bath"]), ("Balconies", balcony, ranges["balcony"]),
    ):
        if value is None:
            continue
        if value != int(value) or not (lo <= value <= hi):
            errors.append(f"{label} must be a whole number between {lo} and {hi}.")

    if not errors:
        if area / bhk < pp.MIN_SQFT_PER_BHK:
            errors.append(
                f"{int(bhk)} BHK in {area:,.0f} sq ft is only {area / bhk:,.0f} sq ft per bedroom. "
                f"Listings below {pp.MIN_SQFT_PER_BHK} sq ft per bedroom were excluded from the "
                "dataset. Increase the area or reduce the BHK."
            )
        if bath > bhk + 2:
            errors.append("Bathrooms cannot exceed BHK + 2 in this model's training data.")

    if not errors:
        if area > 8000:
            notes.append("Very large properties are rare in the dataset, so the estimate is less reliable.")
        known = {name.lower(): name for name in meta["locations"]}
        frequent = {name.lower() for name in meta["frequent_locations"]}
        if location == OTHER_LOCATION:
            notes.append("No specific location selected: the estimate uses a Bengaluru-wide location average.")
        elif location.lower() not in known:
            notes.append(f"'{location}' is not in the training data. The estimate uses a Bengaluru-wide location average.")
        else:
            location = known[location.lower()]
            if location.lower() not in frequent:
                notes.append(f"'{location}' has fewer than {pp.MIN_LOCATION_FREQUENCY} listings in the dataset; "
                             "the location effect is only approximate.")
        res.cleaned = {
            "city": pp.CITY, "location": location, "total_sqft": float(area), "bhk": int(bhk),
            "bath": int(bath), "balcony": int(balcony), "area_type": area_type, "possession": possession,
        }
    return res


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
@dataclass
class PredictionResult:
    inputs: Dict[str, object]
    price_lakh: float
    low_lakh: Optional[float]
    high_lakh: Optional[float]
    warnings: List[str]
    timestamp: str

    @property
    def price_per_sqft(self) -> float:
        return self.price_lakh * pp.LAKH / self.inputs["total_sqft"]

    def to_record(self) -> dict:
        i = self.inputs
        return {
            "Time": self.timestamp, "City": i["city"], "Location": i["location"],
            "Area (sq ft)": round(i["total_sqft"]), "BHK": i["bhk"], "Bathrooms": i["bath"],
            "Balconies": i["balcony"], "Area basis": i["area_type"], "Possession": i["possession"],
            "Predicted price (INR)": int(round(self.price_lakh * pp.LAKH)),
            "Predicted price (Lakh)": round(self.price_lakh, 2),
            "Range low (INR)": int(round(self.low_lakh * pp.LAKH)) if self.low_lakh else "",
            "Range high (INR)": int(round(self.high_lakh * pp.LAKH)) if self.high_lakh else "",
            "Price per sq ft (INR)": int(round(self.price_per_sqft)),
        }


def predict(model, meta: dict, inputs: dict) -> PredictionResult:
    """Validate then predict with the trained model. Raises ValueError listing all input errors."""
    check = validate_inputs(inputs, meta)
    if not check.ok:
        raise ValueError(" ".join(check.errors))
    row = pd.DataFrame([check.cleaned])
    features = pp.engineer_features(row)[pp.MODEL_FEATURES]
    price = float(model.predict(features)[0])
    if not np.isfinite(price) or price <= 0:
        raise ValueError("The model returned an invalid value for these inputs. Try different values.")
    interval = meta.get("interval", {})
    low = high = None
    if interval.get("calibrated"):
        margin = interval["log_margin"]
        low, high = price * math.exp(-margin), price * math.exp(margin)
    return PredictionResult(
        inputs=check.cleaned, price_lakh=price, low_lakh=low, high_lakh=high,
        warnings=check.warnings, timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def history_to_csv(results: List[PredictionResult]) -> bytes:
    return pd.DataFrame([r.to_record() for r in results]).to_csv(index=False).encode("utf-8")


def build_pdf_report(result: PredictionResult, meta: dict) -> bytes:
    """One-page PDF with the property details, the estimate and model information."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm, title="SmartEstate AI Prediction Report")
    base = getSampleStyleSheet()
    navy = colors.HexColor("#0B1B3A")
    title = ParagraphStyle("t", parent=base["Title"], textColor=navy, fontSize=22, alignment=0)
    h2 = ParagraphStyle("h2", parent=base["Heading2"], textColor=navy, spaceBefore=10)
    body = ParagraphStyle("b", parent=base["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    big = ParagraphStyle("big", parent=base["Title"], textColor=colors.HexColor("#1D4ED8"), fontSize=26, alignment=0)

    def table(rows, widths):
        t = Table(rows, colWidths=widths)
        t.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#334155")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#F1F5F9"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    i = result.inputs
    story = [
        Paragraph("SmartEstate AI", title),
        Paragraph(f"House price prediction report &nbsp;|&nbsp; Generated {result.timestamp}", body),
        Spacer(1, 8),
        Paragraph("Estimated property value", h2),
        Paragraph(pdf_money(result.price_lakh), big),
        Paragraph(f"({format_lakh_crore(result.price_lakh).replace('₹', 'Rs.')})", body),
    ]
    if result.low_lakh and result.high_lakh:
        cov = int(meta["interval"]["nominal_coverage"] * 100)
        story.append(Paragraph(
            f"{cov}% prediction range: {pdf_money(result.low_lakh)} to {pdf_money(result.high_lakh)} "
            f"(measured coverage on held-out test data: {meta['interval']['test_coverage']:.0%}).", body))
    story += [
        Paragraph("Property details", h2),
        table([
            ["City", i["city"]], ["Location", i["location"]],
            ["Area", f"{i['total_sqft']:,.0f} sq ft ({i['area_type']})"],
            ["Bedrooms (BHK)", str(i["bhk"])], ["Bathrooms", str(i["bath"])], ["Balconies", str(i["balcony"])],
            ["Possession", i["possession"]],
            ["Estimated price per sq ft", f"Rs. {indian_grouping(result.price_per_sqft)}"],
        ], [60 * mm, 110 * mm]),
        Paragraph("Model information", h2),
    ]
    m = meta["metrics"][meta["best_model"]]
    story.append(table([
        ["Model", meta["best_model"]], ["Trained on", f"{meta['rows']['train']:,} cleaned Bengaluru listings"],
        ["Test R-squared", f"{m['r2']:.3f}"], ["Test MAE", f"Rs. {m['mae']:.1f} Lakh"],
        ["Test RMSE", f"Rs. {m['rmse']:.1f} Lakh"], ["Median % error (test)", f"{m['median_ape_pct']:.1f}%"],
    ], [60 * mm, 110 * mm]))
    if result.warnings:
        story.append(Paragraph("Notes", h2))
        story += [Paragraph(f"- {w}", body) for w in result.warnings]
    story += [
        Spacer(1, 12),
        Paragraph("This is a statistical estimate from a model trained on historical listing prices "
                  "(Bengaluru House Price Data, Kaggle). It is not a valuation, appraisal or financial advice.", small),
    ]
    doc.build(story)
    return buffer.getvalue()
