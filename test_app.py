"""Automated checks: python -m pytest -q   (or: python tests/test_app.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from streamlit.testing.v1 import AppTest

from src import prediction as pr
from src import preprocessing as pp

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["🏠 Home", "🔮 Predict Price", "📊 Analytics", "⚖️ Compare", "🕘 History",
         "🗂️ Dataset", "🧠 Model Performance", "ℹ️ About"]


def run_page(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["page"] = page
    return at.run()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(page):
    at = run_page(page)
    assert not at.exception, [e.value for e in at.exception]


def test_predict_flow_uses_model():
    at = run_page("🔮 Predict Price")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["last_result"].price_lakh > 0
    assert len(at.session_state["history"]) == 1


def test_predict_rejects_too_small_area_per_bedroom():
    at = run_page("🔮 Predict Price")
    at.selectbox(key="p_bhk").set_value(5)
    at.number_input(key="p_area").set_value(500.0)
    at.button[0].click().run()
    assert at.error and "per bedroom" in at.error[0].value
    assert at.session_state["last_result"] is None if "last_result" in at.session_state else True


def test_compare_flow():
    at = run_page("⚖️ Compare")
    at.button[0].click().run()
    assert not at.exception
    assert len(at.session_state["history"]) == 2


def test_model_is_real_and_not_constant():
    model, meta = pr.load_artifacts()
    base = dict(location="Whitefield", total_sqft=1200, bhk=2, bath=2, balcony=1,
                area_type="Super built-up Area", possession="Ready to Move")
    small = pr.predict(model, meta, base).price_lakh
    large = pr.predict(model, meta, {**base, "total_sqft": 2400, "bhk": 4, "bath": 4}).price_lakh
    pricey = pr.predict(model, meta, {**base, "location": "Indira Nagar"}).price_lakh
    assert large > small * 1.5
    assert pricey != small


def test_unseen_location_is_handled():
    model, meta = pr.load_artifacts()
    r = pr.predict(model, meta, dict(location="Nowhere Nagar", total_sqft=1200, bhk=2, bath=2, balcony=1,
                                     area_type="Built-up Area", possession="Ready to Move"))
    assert r.price_lakh > 0 and any("not in the training data" in w for w in r.warnings)


def test_parse_sqft():
    assert pp.parse_sqft("1200") == 1200
    assert pp.parse_sqft("2100 - 2850") == 2475
    assert abs(pp.parse_sqft("34.46Sq. Meter") - 370.9) < 1
    assert pp.parse_sqft("garbage") != pp.parse_sqft("garbage")  # NaN


def test_indian_grouping():
    assert pr.indian_grouping(12345678) == "1,23,45,678"
    assert pr.indian_grouping(8500000) == "85,00,000"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
