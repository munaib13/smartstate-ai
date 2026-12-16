"""SmartEstate AI - House Price Prediction System (Streamlit entry point).

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import html
import io
import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src import preprocessing as pp  # noqa: E402
from src import prediction as pr  # noqa: E402
from src.styles import CSS, SKYLINE_SVG  # noqa: E402

st.set_page_config(page_title="SmartEstate AI | House Price Prediction", page_icon="🏙️",
                   layout="wide", initial_sidebar_state="auto")

PAGES = ["🏠 Home", "🔮 Predict Price", "📊 Analytics", "⚖️ Compare", "🕘 History",
         "🗂️ Dataset", "🧠 Model Performance", "ℹ️ About"]
KAGGLE_URL = "https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data"
COLORWAY = ["#4F8CFF", "#22D3EE", "#F5C26B", "#A78BFA", "#34D399", "#FB7185"]

_ver = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}


# --------------------------------------------------------------------------- #
# Small UI helpers
# --------------------------------------------------------------------------- #
def md_html(markup: str) -> None:
    """Render HTML. Leading whitespace and blank lines are stripped so Markdown never turns it into code."""
    st.markdown("\n".join(line.strip() for line in markup.strip().splitlines() if line.strip()),
                unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="se-kpi"><div class="se-kpi-label">{html.escape(label)}</div>'
            f'<div class="se-kpi-value">{html.escape(value)}</div>'
            f'<div class="se-kpi-sub">{html.escape(sub)}</div></div>')


def card(icon: str, title: str, text: str) -> str:
    return (f'<div class="se-card"><div class="se-card-icon">{icon}</div>'
            f'<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>')


def section(title: str, sub: str = "") -> None:
    md_html(f'<h2 class="se-section-title">{html.escape(title)}</h2>'
            + (f'<div class="se-section-sub">{html.escape(sub)}</div>' if sub else ""))


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#C9D6F2"), colorway=COLORWAY, height=height,
        margin=dict(l=10, r=10, t=55, b=10), title_font=dict(family="Sora, sans-serif", size=16),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(125,155,225,0.12)", zerolinecolor="rgba(125,155,225,0.2)")
    fig.update_yaxes(gridcolor="rgba(125,155,225,0.12)", zerolinecolor="rgba(125,155,225,0.2)")
    return fig


def show(fig: go.Figure, key: str, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), key=key, **STRETCH)


def show_mpl(fig) -> None:
    """Render a Matplotlib figure with a transparent background."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", transparent=True, dpi=170, bbox_inches="tight")
    plt.close(fig)
    st.image(buffer.getvalue(), **STRETCH)


def go_to(page: str) -> None:
    st.session_state["page"] = page


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _load_model():
    try:
        return pr.load_artifacts()
    except pr.ModelError:
        if not pp.DATASET_PATH.exists():
            raise
    # Model missing or incompatible but the dataset exists: train once, then load.
    with st.spinner("Training the model on the dataset (about a minute, first launch only)..."):
        import train_model

        train_model.train(verbose=False)
    return pr.load_artifacts()


def get_model():
    """Return (model, metadata) or show a clear error and stop the script."""
    try:
        with st.spinner("Loading trained model..."):
            return _load_model()
    except (pr.ModelError, pp.DatasetError) as exc:
        st.error(f"**The prediction model is not available.** {exc}")
        st.markdown("Fix it by running these commands in the project folder, then reloading this page:")
        st.code("pip install -r requirements.txt\npython train_model.py --download", language="bash")
        st.stop()
    except Exception as exc:  # unexpected
        st.error(f"Unexpected error while loading the model: {exc}")
        st.stop()


@st.cache_data(show_spinner="Loading dataset...")
def _load_dataset():
    raw = pp.load_raw_data()
    clean, report = pp.clean_dataset(raw)
    return raw, clean, report


def get_dataset(required: bool = True):
    """Return (raw, clean, report); on failure show a message and stop (required) or return None."""
    try:
        return _load_dataset()
    except pp.DatasetError as exc:
        if not required:
            return None
        st.error(f"**Dataset unavailable.** {exc}")
        st.code("python train_model.py --download", language="bash")
        st.stop()


@st.cache_data(show_spinner=False)
def _load_test_predictions():
    path = pr.MODEL_PATH.parent / "test_predictions.csv"
    return pd.read_csv(path) if path.exists() else None


# --------------------------------------------------------------------------- #
# Shared input widgets
# --------------------------------------------------------------------------- #
def property_inputs(meta: dict, prefix: str, defaults: dict) -> dict:
    """Render the property fields and return the raw values."""
    locations = meta["frequent_locations"] + [pr.OTHER_LOCATION]
    default_loc = defaults.get("location")
    loc_index = locations.index(default_loc) if default_loc in locations else 0
    ranges = meta["feature_ranges"]
    st.selectbox("City", [meta["city"]], key=f"{prefix}_city", disabled=True,
                 help="The training dataset covers Bengaluru only.")
    location = st.selectbox("Location", locations, index=loc_index, key=f"{prefix}_loc",
                            help="Localities with at least 10 listings in the dataset.")
    area = st.number_input("Property area (sq ft)", min_value=float(pp.MIN_SQFT_PER_BHK),
                           max_value=float(pp.MAX_SQFT), value=float(defaults.get("total_sqft", 1200)),
                           step=50.0, key=f"{prefix}_area")
    bhk = st.selectbox("Bedrooms (BHK)", list(range(ranges["bhk"][0], ranges["bhk"][1] + 1)),
                       index=defaults.get("bhk", 2) - ranges["bhk"][0], key=f"{prefix}_bhk")
    max_bath = min(ranges["bath"][1], 12)
    bath = st.selectbox("Bathrooms", list(range(ranges["bath"][0], max_bath + 1)),
                        index=defaults.get("bath", 2) - ranges["bath"][0], key=f"{prefix}_bath")
    balcony = st.selectbox("Balconies", list(range(ranges["balcony"][0], ranges["balcony"][1] + 1)),
                           index=defaults.get("balcony", 1), key=f"{prefix}_balcony")
    area_types = meta["area_types"]
    area_default = area_types.index("Super built-up Area") if "Super built-up Area" in area_types else 0
    area_type = st.selectbox("Area basis", area_types, index=area_default, key=f"{prefix}_areatype",
                             help="How the listing measured its area.")
    possession = st.selectbox("Possession status", meta["possession_options"], key=f"{prefix}_poss")
    return {"location": location, "total_sqft": area, "bhk": bhk, "bath": bath, "balcony": balcony,
            "area_type": area_type, "possession": possession}


def record(result: pr.PredictionResult) -> None:
    st.session_state.setdefault("history", []).append(result)


def render_result(result: pr.PredictionResult, meta: dict, key: str) -> None:
    i = result.inputs
    range_html = ""
    if result.low_lakh and result.high_lakh:
        cov = int(meta["interval"]["nominal_coverage"] * 100)
        range_html = (f'<div class="se-result-sub">Likely range ({cov}%): '
                      f'{pr.format_lakh_crore(result.low_lakh)} to {pr.format_lakh_crore(result.high_lakh)}</div>')
    md_html(f'''
        <div class="se-result">
        <div class="se-result-label">Estimated value of your property</div>
        <div class="se-result-price">{pr.format_inr(result.price_lakh)}</div>
        <div class="se-result-sub">{pr.format_lakh_crore(result.price_lakh)} &nbsp;·&nbsp; about ₹ {pr.indian_grouping(result.price_per_sqft)} per sq ft</div>
        {range_html}
        </div>''')
    for note in result.warnings:
        st.warning(note)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Location", i["location"])
    c2.metric("Area", f"{i['total_sqft']:,.0f} sq ft")
    c3.metric("Configuration", f"{i['bhk']} BHK · {i['bath']} bath")
    c4.metric("Model", meta["best_model"])

    got = get_dataset(required=False)
    if got is not None:
        clean = got[1]
        local = clean[clean["location"] == i["location"]]
        if len(local) >= 5:
            med = local["price_per_sqft"].median()
            diff = (result.price_per_sqft / med - 1) * 100
            st.info(f"In the dataset, {len(local)} listings in **{i['location']}** have a median price of "
                    f"₹ {pr.indian_grouping(med)} per sq ft. This estimate is {abs(diff):.0f}% "
                    f"{'above' if diff >= 0 else 'below'} that.")

    dl1, dl2, _ = st.columns([1, 1, 2])
    dl1.download_button("Download report (CSV)", pr.history_to_csv([result]), file_name="smartestate_prediction.csv",
                        mime="text/csv", key=f"csv_{key}", **STRETCH)
    try:
        pdf = pr.build_pdf_report(result, meta)
        dl2.download_button("Download report (PDF)", pdf, file_name="smartestate_prediction.pdf",
                            mime="application/pdf", key=f"pdf_{key}", **STRETCH)
    except Exception as exc:
        dl2.warning(f"PDF report unavailable: {exc}")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_home() -> None:
    _, meta = get_model()
    s, m = meta["dataset_summary"], meta["metrics"][meta["best_model"]]
    md_html(f'''
        <div class="se-hero">{SKYLINE_SVG}
        <h1>Know what a Bengaluru home is worth before you make an offer</h1>
        <p>SmartEstate AI estimates property prices with a machine-learning model trained on {s["listings"]:,}
        real listings, and tells you how far to trust each estimate.</p>
        </div>''')
    st.write("")
    st.button("Predict Your Property Value", type="primary", on_click=go_to, args=("🔮 Predict Price",),
              key="home_cta")

    section("The dataset in numbers", "Every figure below is computed from the cleaned training dataset.")
    md_html('<div class="se-grid">'
            + kpi("Cleaned listings", f"{s['listings']:,}", f"from {meta['rows']['raw']:,} raw rows")
            + kpi("Localities", f"{s['locations']:,}", f"{s['frequent_locations']} with 10+ listings")
            + kpi("Median price", pr.format_lakh_crore(s["median_price_lakh"]), "per listing")
            + kpi("Median price per sq ft", f"₹ {pr.indian_grouping(s['median_price_per_sqft'])}",
                  f"median area {s['median_sqft']:,.0f} sq ft")
            + kpi("Typical error", f"{m['median_ape_pct']:.0f}%", "median error on unseen test listings")
            + kpi("Test R²", f"{m['r2']:.2f}", f"{meta['best_model']}, held-out data") + "</div>")

    section("How the AI works")
    steps = [
        ("Real listings", "The model learns from Bengaluru property listings: location, area, bedrooms, bathrooms, balconies and possession status."),
        ("Cleaning and features", "Duplicates and impossible rows are removed. Features such as area per bedroom and bathrooms per BHK are added."),
        ("Two models compete", "Linear Regression and Random Forest are trained on the same data. The one with the lower error on unseen test listings is kept."),
        ("Estimate with a range", "Your inputs go through the saved model. The price range is calibrated on separate held-out listings and checked on the test set."),
    ]
    cols = st.columns(4)
    for n, (col, (title, text)) in enumerate(zip(cols, steps), start=1):
        with col:
            md_html(f'<div class="se-card"><div class="se-step"><div class="se-step-n">{n}</div>'
                    f'<div><h4>{title}</h4><p>{html.escape(text)}</p></div></div></div>')

    section("What you can do")
    items = [
        ("🔮", "Predict a price", "Enter a property and get an estimate in rupees with a calibrated likely range."),
        ("📊", "Explore the market", "Interactive charts of prices by locality, BHK, area and possession status."),
        ("⚖️", "Compare properties", "Put two or three properties side by side and see how the price changes."),
        ("📄", "Download reports", "Save any estimate as a CSV or a one-page PDF report."),
        ("🧠", "Inspect the model", "See error metrics, actual versus predicted prices and feature importance."),
        ("🗂️", "Check the data", "Read where the data comes from and exactly how it was cleaned."),
    ]
    for row in (items[:3], items[3:]):
        for col, (icon, title, text) in zip(st.columns(3), row):
            with col:
                md_html(card(icon, title, text))
        st.write("")

    section("About this project",
            "SmartEstate AI is a portfolio project: an end-to-end machine-learning application built with "
            "Python, scikit-learn and Streamlit. Estimates are statistical and are not a property valuation.")


def page_predict() -> None:
    model, meta = get_model()
    st.title("Predict your property value")
    st.caption("Fill in the details and the trained model estimates the price in Indian Rupees.")
    with st.form("predict_form"):
        values = property_inputs(meta, "p", {"location": "Whitefield", "total_sqft": 1200, "bhk": 2, "bath": 2, "balcony": 1})
        submitted = st.form_submit_button("Predict price", type="primary", **STRETCH)

    with st.expander("Why are furnishing, property age, parking and property type not asked?"):
        st.markdown(
            "The dataset this model learns from (Bengaluru House Price Data) records area basis, possession "
            "status, location, area, BHK, bathrooms and balconies. It has **no** furnishing, age, parking or "
            "property-type columns. Asking for them would only be decoration, because the model could not "
            "use them, so they are left out rather than faked. To add them, train on a dataset that "
            "includes them (see the README)."
        )

    if submitted:
        check = pr.validate_inputs(values, meta)
        if not check.ok:
            for problem in check.errors:
                st.error(problem)
        else:
            try:
                with st.spinner("Estimating price..."):
                    result = pr.predict(model, meta, values)
                record(result)
                st.session_state["last_result"] = result
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    result = st.session_state.get("last_result")
    if result is not None:
        st.write("")
        render_result(result, meta, key="predict")


def page_analytics() -> None:
    st.title("Market analytics")
    st.caption("All charts are computed from the cleaned dataset (price in Lakh ₹, 1 Lakh = 100,000).")
    _, df, _ = get_dataset()
    _, meta = get_model()
    k = st.columns(4)
    k[0].metric("Listings", f"{len(df):,}")
    k[1].metric("Average price", pr.format_lakh_crore(df["price"].mean()))
    k[2].metric("Median price", pr.format_lakh_crore(df["price"].median()))
    k[3].metric("Avg price per sq ft", f"₹ {pr.indian_grouping(df['price_per_sqft'].mean())}")

    tabs = st.tabs(["Average prices", "By location", "By BHK", "Area vs price", "Distribution", "Model"])

    with tabs[0]:
        by_type = df.groupby("area_type")["price"].agg(["mean", "median"]).reset_index().melt(
            "area_type", var_name="Statistic", value_name="Price (Lakh ₹)")
        by_type["Statistic"] = by_type["Statistic"].map({"mean": "Average", "median": "Median"})
        show(px.bar(by_type, x="area_type", y="Price (Lakh ₹)", color="Statistic", barmode="group",
                    title="Price by area basis", labels={"area_type": "Area basis"}), "an_type")
        cap = float(df["price"].quantile(0.99))
        hidden = int((df["price"] > cap).sum())
        fig = px.histogram(df[df["price"] <= cap], x="price", nbins=60, title="Price distribution",
                           labels={"price": "Price (Lakh ₹)"})
        show(fig, "an_hist")
        st.caption(f"The histogram stops at the 99th percentile ({pr.format_lakh_crore(cap)}); "
                   f"{hidden} higher-priced listings are not drawn but are used everywhere else.")
        by_poss = df.groupby("possession")["price"].mean().reset_index()
        show(px.bar(by_poss, x="possession", y="price", title="Average price by possession status",
                    labels={"price": "Average price (Lakh ₹)", "possession": ""}), "an_poss", 320)

    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        top_n = c1.slider("Localities to show", 5, 30, 15)
        metric = c2.radio("Rank by", ["Average price", "Average price per sq ft"], horizontal=True)
        min_n = c3.number_input("Minimum listings per locality", 5, 100, 15, step=5)
        grouped = df.groupby("location").agg(price=("price", "mean"), pps=("price_per_sqft", "mean"),
                                             listings=("price", "size")).reset_index()
        grouped = grouped[grouped["listings"] >= min_n]
        if grouped.empty:
            st.info("No locality has that many listings. Lower the minimum.")
        else:
            col, label = ("price", "Average price (Lakh ₹)") if metric == "Average price" else ("pps", "Average ₹ per sq ft")
            top = grouped.nlargest(top_n, col).sort_values(col)
            fig = px.bar(top, x=col, y="location", orientation="h", hover_data={"listings": True},
                         title=f"Top {len(top)} localities by {metric.lower()}",
                         labels={col: label, "location": ""})
            show(fig, "an_loc", max(360, 26 * len(top) + 100))

    with tabs[2]:
        bhk_df = df[df["bhk"] <= 8]
        g = bhk_df.groupby("bhk")["price"].agg(["mean", "median", "size"]).reset_index()
        fig = go.Figure()
        fig.add_bar(x=g["bhk"], y=g["mean"], name="Average", text=[f"{v:.0f}" for v in g["mean"]])
        fig.add_bar(x=g["bhk"], y=g["median"], name="Median")
        fig.update_layout(barmode="group", title="Price by BHK (up to 8 BHK)", xaxis_title="BHK",
                          yaxis_title="Price (Lakh ₹)", xaxis=dict(dtick=1))
        show(fig, "an_bhk")
        cap = float(bhk_df["price"].quantile(0.99))
        box = px.box(bhk_df[bhk_df["price"] <= cap], x="bhk", y="price", title="Price spread by BHK",
                     labels={"bhk": "BHK", "price": "Price (Lakh ₹)"})
        show(box, "an_box")
        st.caption("Listings per BHK: " + ", ".join(f"{int(r.bhk)} BHK = {int(r['size']):,}" for _, r in g.iterrows()))

    with tabs[3]:
        log_axes = st.checkbox("Logarithmic axes", value=True)
        sample = df.sample(min(3000, len(df)), random_state=1).copy()
        sample["BHK"] = sample["bhk"].astype(int).astype(str)
        fig = px.scatter(sample, x="total_sqft", y="price", color="BHK", opacity=0.6, hover_name="location",
                         title=f"Area versus price ({len(sample):,} randomly sampled listings)",
                         labels={"total_sqft": "Area (sq ft)", "price": "Price (Lakh ₹)"},
                         category_orders={"BHK": sorted(sample["BHK"].unique(), key=int)})
        if log_axes:
            fig.update_xaxes(type="log")
            fig.update_yaxes(type="log")
        show(fig, "an_scatter", 460)
        corr = np.corrcoef(np.log(df["total_sqft"]), np.log(df["price"]))[0, 1]
        st.caption(f"Correlation between log area and log price across all {len(df):,} listings: {corr:.2f}.")

    with tabs[4]:
        c1, c2 = st.columns(2)
        counts = df[df["bhk"] <= 8]["bhk"].astype(int).value_counts().sort_index().reset_index()
        counts.columns = ["BHK", "Listings"]
        counts["BHK"] = counts["BHK"].astype(str) + " BHK"
        with c1:
            show(px.pie(counts, names="BHK", values="Listings", hole=0.55, title="Listings by BHK"), "an_pie", 360)
        with c2:
            at = df["area_type"].value_counts().reset_index()
            at.columns = ["Area basis", "Listings"]
            show(px.bar(at, x="Area basis", y="Listings", title="Listings by area basis"), "an_atype", 360)
        top_loc = df["location"].value_counts().head(15).sort_values().reset_index()
        top_loc.columns = ["Location", "Listings"]
        show(px.bar(top_loc, x="Listings", y="Location", orientation="h", title="15 localities with the most listings"),
             "an_toploc", 460)

    with tabs[5]:
        rows = [{"Model": name, "MAE (Lakh ₹)": v["mae"], "RMSE (Lakh ₹)": v["rmse"], "R²": v["r2"]}
                for name, v in meta["metrics"].items()]
        perf = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        with c1:
            err = perf.melt("Model", ["MAE (Lakh ₹)", "RMSE (Lakh ₹)"], var_name="Metric", value_name="Lakh ₹")
            show(px.bar(err, x="Model", y="Lakh ₹", color="Metric", barmode="group", title="Error on test data (lower is better)"),
                 "an_err", 360)
        with c2:
            show(px.bar(perf, x="Model", y="R²", title="R² on test data (higher is better)", text_auto=".3f"), "an_r2", 360)
        st.caption("See the Model Performance page for actual versus predicted prices and feature importance.")


def page_compare() -> None:
    model, meta = get_model()
    st.title("Compare properties")
    st.caption("Estimate two or three properties side by side to see how location, size and layout change the price.")
    count = st.radio("Number of properties", [2, 3], horizontal=True)
    freq = meta["frequent_locations"]
    preferred = [loc for loc in ("Whitefield", "Electronic City", "Sarjapur Road") if loc in freq]
    preferred += [loc for loc in freq if loc not in preferred]
    labels = ["A", "B", "C"]
    with st.form("compare_form"):
        cols = st.columns(count)
        raws = []
        for idx, col in enumerate(cols):
            with col:
                st.markdown(f"**Property {labels[idx]}**")
                raws.append(property_inputs(meta, f"c{idx}", {
                    "location": preferred[idx], "total_sqft": 1200 + 300 * idx, "bhk": 2 + (idx > 0),
                    "bath": 2 + (idx > 0), "balcony": 1}))
        submitted = st.form_submit_button("Compare prices", type="primary", **STRETCH)

    if not submitted:
        return
    results, failed = [], False
    for label, raw in zip(labels, raws):
        check = pr.validate_inputs(raw, meta)
        if not check.ok:
            failed = True
            for problem in check.errors:
                st.error(f"Property {label}: {problem}")
    if failed:
        return
    try:
        results = [pr.predict(model, meta, raw) for raw in raws]
    except Exception as exc:
        st.error(f"Comparison failed: {exc}")
        return
    for r in results:
        record(r)
    cheapest = min(r.price_lakh for r in results)
    table = pd.DataFrame([{
        "Property": lab, "Location": r.inputs["location"], "Area (sq ft)": f"{r.inputs['total_sqft']:,.0f}",
        "Layout": f"{r.inputs['bhk']} BHK, {r.inputs['bath']} bath", "Estimated price": pr.format_inr(r.price_lakh),
        "Likely range": (f"{pr.format_lakh_crore(r.low_lakh)} to {pr.format_lakh_crore(r.high_lakh)}" if r.low_lakh else "n/a"),
        "Per sq ft": f"₹ {pr.indian_grouping(r.price_per_sqft)}",
        "Versus cheapest": "cheapest" if r.price_lakh == cheapest else f"+{(r.price_lakh / cheapest - 1) * 100:.0f}%",
    } for lab, r in zip(labels, results)])
    st.dataframe(table, hide_index=True, **STRETCH)
    fig = go.Figure(go.Bar(
        x=[f"Property {lab}" for lab in labels[:count]], y=[r.price_lakh for r in results],
        error_y=dict(type="data", symmetric=False,
                     array=[(r.high_lakh - r.price_lakh) if r.high_lakh else 0 for r in results],
                     arrayminus=[(r.price_lakh - r.low_lakh) if r.low_lakh else 0 for r in results]),
        marker_color=COLORWAY[:count], text=[pr.format_lakh_crore(r.price_lakh) for r in results], textposition="outside"))
    fig.update_layout(title="Estimated price with likely range", yaxis_title="Price (Lakh ₹)")
    show(fig, "cmp_chart", 420)
    for warning_owner, r in zip(labels, results):
        for note in r.warnings:
            st.warning(f"Property {warning_owner}: {note}")
    st.download_button("Download comparison (CSV)", pr.history_to_csv(results), file_name="smartestate_comparison.csv",
                       mime="text/csv", key="cmp_csv")


def page_history() -> None:
    _, meta = get_model()
    st.title("Prediction history")
    st.caption("Predictions made in this browser session. History is cleared when the session ends.")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No predictions yet. Open **Predict Price** and estimate a property to see it here.")
        return
    frame = pd.DataFrame([r.to_record() for r in history])
    st.dataframe(frame, hide_index=True, **STRETCH)
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Download history (CSV)", pr.history_to_csv(history), file_name="smartestate_history.csv",
                       mime="text/csv", **STRETCH)
    if c2.button("Clear history", **STRETCH):
        st.session_state["history"] = []
        st.session_state["last_result"] = None
        st.rerun()
    chart = frame.assign(Entry=[f"#{n + 1} {loc}" for n, loc in enumerate(frame["Location"])])
    show(px.bar(chart, x="Entry", y="Predicted price (Lakh)", color="BHK", title="Predicted prices this session",
                labels={"Predicted price (Lakh)": "Price (Lakh ₹)"}), "hist_chart", 360)
    pick = st.selectbox("Create a PDF report for entry", range(len(history)),
                        format_func=lambda n: f"#{n + 1}  {history[n].inputs['location']}, {history[n].inputs['total_sqft']:,.0f} sq ft, "
                                              f"{history[n].inputs['bhk']} BHK, {pr.format_lakh_crore(history[n].price_lakh)}")
    try:
        st.download_button("Download PDF report", pr.build_pdf_report(history[pick], meta),
                           file_name=f"smartestate_report_{pick + 1}.pdf", mime="application/pdf", key="hist_pdf")
    except Exception as exc:
        st.warning(f"PDF report unavailable: {exc}")


def page_dataset() -> None:
    st.title("Dataset information")
    raw, clean, report = get_dataset()
    st.markdown(
        f"**Bengaluru House Price Data**, published on Kaggle by Amit Abhajoy ([source]({KAGGLE_URL})). "
        "It lists residential properties for sale in Bengaluru with their price in Lakh ₹. "
        "Check the Kaggle page for the dataset's license and terms before reusing it."
    )
    k = st.columns(4)
    k[0].metric("Raw rows", f"{len(raw):,}")
    k[1].metric("Cleaned rows", f"{len(clean):,}")
    k[2].metric("Localities", f"{clean['location'].nunique():,}")
    k[3].metric("Price range", f"{clean['price'].min():.0f} to {clean['price'].max():,.0f} Lakh")

    section("Columns")
    desc = {
        "area_type": "How the listing measured its area (super built-up, built-up, plot, carpet).",
        "availability": "'Ready To Move' or the month the property becomes available.",
        "location": "Locality within Bengaluru.", "size": "Bedrooms, such as '2 BHK' or '4 Bedroom'.",
        "society": "Housing society name (mostly missing, not used by the model).",
        "total_sqft": "Area in sq ft; some rows hold ranges or other units that are converted during cleaning.",
        "bath": "Number of bathrooms.", "balcony": "Number of balconies.", "price": "Price in Lakh ₹ (target).",
    }
    schema = pd.DataFrame({
        "Column": raw.columns, "Type in raw file": [str(t) for t in raw.dtypes],
        "Missing values": raw.isna().sum().values, "Description": [desc.get(c, "") for c in raw.columns],
    })
    st.dataframe(schema, hide_index=True, **STRETCH)

    section("Cleaning steps", "Rules that use the target price (outlier trimming) are applied to the training split only.")
    st.dataframe(report, hide_index=True, **STRETCH)
    section("Engineered features")
    st.markdown(
        "- `bhk`: bedrooms parsed from `size`\n- `possession`: Ready to Move or Under Construction, from `availability`\n"
        "- `log_sqft`, `log_sqft_per_bhk`: log of area and area per bedroom\n"
        "- `bath_per_bhk`, `extra_baths`: bathroom ratios and surplus over BHK\n"
        "- Location is one-hot encoded (rare locations pooled) and also target-encoded with cross-fitting"
    )
    section("Sample of the cleaned data")
    st.dataframe(clean[["location", "area_type", "possession", "total_sqft", "bhk", "bath", "balcony", "price",
                        "price_per_sqft"]].head(25), hide_index=True, **STRETCH)
    section("Summary statistics")
    st.dataframe(clean[["total_sqft", "bhk", "bath", "balcony", "price", "price_per_sqft"]].describe().round(2), **STRETCH)


def page_model() -> None:
    _, meta = get_model()
    st.title("Model performance")
    best = meta["best_model"]
    m = meta["metrics"][best]
    st.success(f"Selected model: **{best}**, chosen for the lowest RMSE on the held-out test set.")
    k = st.columns(4)
    k[0].metric("MAE", f"{m['mae']:.1f} Lakh ₹")
    k[1].metric("RMSE", f"{m['rmse']:.1f} Lakh ₹")
    k[2].metric("R²", f"{m['r2']:.3f}")
    k[3].metric("Median % error", f"{m['median_ape_pct']:.1f}%")

    section("Model comparison", "Both models were trained on log(price) and scored on the same unseen test listings.")
    table = pd.DataFrame([{
        "Model": n, "MAE (Lakh ₹)": round(v["mae"], 2), "RMSE (Lakh ₹)": round(v["rmse"], 2), "R²": round(v["r2"], 3),
        "Median % error": round(v["median_ape_pct"], 1),
        "5-fold CV R² (train)": f"{v['cv_r2_mean']:.3f} ± {v['cv_r2_std']:.3f}",
    } for n, v in meta["metrics"].items()])
    st.dataframe(table, hide_index=True, **STRETCH)
    st.caption("MAE and RMSE are in Lakh ₹ and are pulled up by a small number of very expensive listings. "
               "The median percentage error describes a typical listing better.")

    preds = _load_test_predictions()
    if preds is not None:
        section("Actual versus predicted")
        c1, c2 = st.columns(2)
        plt.rcParams.update({"text.color": "#C9D6F2", "axes.labelcolor": "#C9D6F2", "xtick.color": "#93A4C7",
                             "ytick.color": "#93A4C7", "axes.edgecolor": "#2A3A62"})
        with c1:
            fig, ax = plt.subplots(figsize=(5.4, 4.6))
            fig.patch.set_facecolor("none")
            ax.set_facecolor("#0A1228")
            ax.scatter(preds["actual_lakh"], preds["predicted_lakh"], s=7, alpha=0.35, color="#4F8CFF")
            lim = [preds["actual_lakh"].min(), preds["actual_lakh"].max()]
            ax.plot(lim, lim, color="#F5C26B", lw=1.2, label="Perfect prediction")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Actual price (Lakh ₹)")
            ax.set_ylabel("Predicted price (Lakh ₹)")
            ax.set_title("Test set, log scales", color="#E8EEFB")
            ax.legend(facecolor="#0A1228", edgecolor="#2A3A62", labelcolor="#C9D6F2")
            show_mpl(fig)
        with c2:
            rel = (preds["predicted_lakh"] / preds["actual_lakh"] - 1) * 100
            fig, ax = plt.subplots(figsize=(5.4, 4.6))
            fig.patch.set_facecolor("none")
            ax.set_facecolor("#0A1228")
            ax.hist(rel.clip(-100, 200), bins=60, color="#22D3EE", alpha=0.85)
            ax.axvline(0, color="#F5C26B", lw=1.2)
            ax.set_xlabel("Prediction error (% of actual price, clipped to -100..200)")
            ax.set_ylabel("Listings")
            ax.set_title("Error distribution", color="#E8EEFB")
            show_mpl(fig)
    else:
        st.info("Test-set predictions file not found. Re-run `python train_model.py` to create it.")

    if meta.get("feature_importance"):
        imp = pd.DataFrame(meta["feature_importance"]).sort_values("Importance")
        show(px.bar(imp, x="Importance", y="Feature", orientation="h", title=f"Feature importance ({best})"),
             "mp_imp", 380)

    section("Prediction range calibration")
    iv = meta["interval"]
    st.markdown(
        f"The likely range is built from errors on {meta['rows']['calibration']:,} listings that the model never trained on. "
        f"Its target coverage is {iv['nominal_coverage']:.0%}; on the separate test set it actually contained the true price "
        f"**{iv['test_coverage']:.1%}** of the time. "
        + ("That is within 5 points of the target, so the range is shown." if iv["calibrated"]
           else "That is not within 5 points of the target, so the range is hidden.")
    )

    section("Training details")
    r = meta["rows"]
    st.markdown(
        f"- Rows: {r['raw']:,} raw, {r['cleaned']:,} after cleaning\n"
        f"- Split: {r['train']:,} train (after trimming price outliers from {r['train_before_trim']:,}), "
        f"{r['calibration']:,} calibration, {r['test']:,} test\n"
        f"- Trained {meta['trained_at']} in {meta['training_seconds']} s with scikit-learn {meta['sklearn_version']}"
    )


def page_about() -> None:
    st.title("About SmartEstate AI")
    st.markdown(
        "SmartEstate AI is an end-to-end machine-learning project: data cleaning, feature engineering, model "
        "comparison, calibrated prediction ranges, a Streamlit interface, and report downloads."
    )
    c1, c2 = st.columns(2)
    with c1:
        md_html(card("🧪", "Technologies", "Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Plotly, Joblib and ReportLab."))
    with c2:
        md_html(card("📚", "Data source", "Bengaluru House Price Data from Kaggle (Amit Abhajoy). See the Dataset page for details."))
    section("Known limitations")
    st.markdown(
        "- **Bengaluru only.** The dataset has no other city.\n"
        "- **Listing prices, not sale prices.** The data holds asking prices from listings, collected around 2018-2019, so absolute values are dated.\n"
        "- **Limited inputs.** Furnishing, property age, parking and property type are not in the dataset, so they are not used.\n"
        "- **Luxury homes are hard.** Very large or very expensive properties are rare, so their errors are larger.\n"
        "- **Not a valuation.** Do not use an estimate as the sole basis for a financial or legal decision."
    )
    section("Retrain the model")
    st.code("python train_model.py --download\nstreamlit run app.py", language="bash")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
ROUTES = {
    "🏠 Home": page_home, "🔮 Predict Price": page_predict, "📊 Analytics": page_analytics,
    "⚖️ Compare": page_compare, "🕘 History": page_history, "🗂️ Dataset": page_dataset,
    "🧠 Model Performance": page_model, "ℹ️ About": page_about,
}


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("page", PAGES[0])
    st.session_state.setdefault("history", [])
    with st.sidebar:
        md_html('<div class="se-brand"><div class="se-brand-mark">🏙️</div><div><div class="se-brand-name">SmartEstate AI</div>'
                '<div class="se-brand-sub">House price prediction</div></div></div>')
        st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        st.caption("Estimates are statistical and are not a property valuation.")
    try:
        ROUTES[st.session_state["page"]]()
    except Exception as exc:  # last line of defence: never show a raw stack trace
        if type(exc).__name__ in {"StopException", "RerunException"}:
            raise
        st.error(f"Something went wrong on this page: {exc}")
        with st.expander("Technical details"):
            st.code(traceback.format_exc())


main()
