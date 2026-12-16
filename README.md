# SmartEstate AI: House Price Prediction System

A machine-learning web app that estimates Bengaluru property prices in Indian Rupees (₹). It trains two
scikit-learn models on a real public dataset, keeps the better one, and serves it through a Streamlit dashboard
with analytics, property comparison, session history and CSV/PDF reports.

> **Live demo:** none yet. GitHub Pages cannot run Python, so pushing this repo to GitHub does not make it live.
> Follow [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud) to publish it.

## Screenshots

Screenshots are not bundled, because they have to be taken from your own running copy. After
`streamlit run app.py`, capture the pages below, save them in `docs/screenshots/`, and link them here:

`Home` · `Predict Price` · `Analytics` · `Compare` · `Model Performance`

## Features

- **Prediction** with the trained model only. No random or hard-coded prices. Input validation with plain-language errors.
- **Calibrated price range.** The 80% range comes from held-out calibration data (split-conformal in log space), and is
  shown only if its measured coverage on the test set is within 5 points of 80%.
- **Analytics dashboard** (Plotly): price by area basis, locality, BHK, area vs price, distributions, model performance.
  Every chart is computed from the dataset.
- **Compare** two or three properties side by side. **History** of the session. **CSV and PDF** report downloads.
- **Dataset** page (source, columns, every cleaning step with row counts) and **Model Performance** page
  (metrics, actual vs predicted, error distribution, feature importance, calibration).
- **Error handling:** missing dataset, missing/corrupt/incompatible model, invalid input, unseen locations.
- Dark navy theme, responsive CSS for mobile, tablet and desktop.

## Important: what the dataset can and cannot do

The requested form had furnishing, property age, parking and property type. **No public Indian housing dataset I
could access contains all of those**, and the one used here (Bengaluru House Price Data) contains none of them.
Rather than fake inputs the model cannot use, the app asks only for fields that are real features:

| Input | Notes |
|---|---|
| City | Bengaluru only (the dataset covers one city) |
| Location | 229 localities with 10+ listings, plus "Other / not listed" |
| Area (sq ft), BHK, bathrooms, balconies | |
| Area basis | super built-up, built-up, plot or carpet |
| Possession status | Ready to Move or Under Construction |

Other limits: prices are asking prices from listings of around 2018-2019, so absolute values are dated; very large
or luxury properties are rare and predicted less accurately.

To use a richer dataset, adapt `REQUIRED_COLUMNS`, `clean_dataset`, `engineer_features` and the feature lists in
`src/preprocessing.py`, plus `property_inputs` in `app.py`.

## Results

Measured on 2,390 held-out listings the model never saw (random split, seed 42). Prices in Lakh ₹:

| Model | MAE | RMSE | R² | Median % error | 5-fold CV R² (train) |
|---|---|---|---|---|---|
| Linear Regression | 36.2 | 128.8 | 0.444 | 17.9% | 0.710 |
| **Random Forest (selected)** | **33.4** | **108.6** | **0.605** | **15.8%** | **0.733** |

Reading these honestly: the test set is *not* filtered for price outliers, so a handful of very expensive listings
dominate RMSE and R². A typical listing is off by about 16%. Figures vary slightly from run to run (the target
encoder is not seeded), so your own `python train_model.py` output is the reference. The 80% range covered 80.8% of
test listings in the reference run.

### Method

1. Load CSV, drop duplicates and rows missing key fields, parse `total_sqft` (ranges are averaged; sq. meter, sq. yard,
   acre, etc. are converted), parse BHK from `size`.
2. Structural cleaning that never looks at price: BHK 1-10, area ≤ 30,000 sq ft, ≥ 300 sq ft per bedroom, bathrooms ≤ BHK + 2.
3. Split: 20% test, then 15% of the remainder for calibration, the rest for training.
4. Price-per-sq-ft outlier trimming on the **training split only**, so test metrics are not flattered.
5. Features: log area, BHK, bathrooms, balconies, area per bedroom, bathrooms per BHK, bathroom surplus, area basis,
   possession, location (one-hot with rare locations pooled, plus cross-fitted target encoding).
6. Train Linear Regression and Random Forest on log(price); select the lower test RMSE; save with Joblib.

## Project structure

```
smartestate-ai/
├── app.py                 Streamlit app (entry point)
├── train_model.py         Training, comparison, calibration, saving
├── requirements.txt
├── README.md  LICENSE  .gitignore
├── dataset/               README.md + Bengaluru_House_Data.csv
├── models/                house_price_model.joblib, model_metadata.json, test_predictions.csv
├── src/
│   ├── preprocessing.py   loading, cleaning, features, sklearn pipeline
│   ├── prediction.py      model loading, validation, prediction, CSV/PDF reports
│   ├── evaluation.py      metrics, interval calibration, feature importance
│   └── styles.py          CSS theme
├── tests/test_app.py      automated tests (every page, prediction flow, validation)
└── .streamlit/config.toml
```

## Run locally

Tested on Python 3.12 (streamlit 1.68, scikit-learn 1.9, pandas 3.0). Python 3.10 or newer is expected to work.

```bash
git clone https://github.com/<your-username>/smartestate-ai.git
cd smartestate-ai
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py --download   # skip --download if dataset/Bengaluru_House_Data.csv already exists
streamlit run app.py
```

Training takes about a minute. If `models/` is empty or was trained with a different scikit-learn version, the app
retrains automatically on first launch (when the dataset is present) and tells you so.

Run the tests: `pip install pytest && python -m pytest tests -q`

## Upload to GitHub

1. Create an empty repository on https://github.com/new named `smartestate-ai` (no README, no license).
2. In the project folder:

```bash
git init
git add .
git commit -m "SmartEstate AI: house price prediction app"
git branch -M main
git remote add origin https://github.com/<your-username>/smartestate-ai.git
git push -u origin main
```

Keep `dataset/Bengaluru_House_Data.csv` (0.9 MB) and `models/*.joblib` (9 MB) committed so the deployed app works
immediately. Check the dataset's license on Kaggle first (see `dataset/README.md`).

## Deploy to Streamlit Community Cloud

GitHub Pages only serves static files and cannot run this app. Streamlit Community Cloud is free and runs it from
your repository.

1. Sign in at https://share.streamlit.io with your GitHub account and authorise access to the repository.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/smartestate-ai`, branch: `main`, **Main file path: `app.py`**.
4. Open **Advanced settings** and choose Python 3.11 or 3.12.
5. Click **Deploy**. The first build installs `requirements.txt` (a few minutes).

If Cloud installs a different scikit-learn version than the one the bundled model was trained with, the app detects
this and retrains once on startup (about 1-3 minutes, shown with a spinner), then runs normally. To avoid that
delay, run `pip freeze | grep -i scikit-learn` locally, pin that version in `requirements.txt`, retrain locally and
commit the new `models/` files.

## Troubleshooting

| Message | Fix |
|---|---|
| "The prediction model is not available" | Run `python train_model.py --download` |
| "Dataset not found" | Put the CSV in `dataset/` (see `dataset/README.md`) |
| "…was trained with scikit-learn X but Y is installed" | Re-run `python train_model.py` |
| Download fails behind a firewall | Download the CSV from Kaggle manually |

## Technologies

Python · Streamlit · Pandas · NumPy · Scikit-learn · Matplotlib · Plotly · Joblib · ReportLab (PDF)

## Dataset attribution

Bengaluru House Price Data by Amit Abhajoy, Kaggle:
https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data. Credit the original author and follow the
dataset's terms when reusing it.

## Disclaimer

Estimates are statistical outputs of a model trained on historical listing prices. They are not a valuation,
appraisal or financial advice.

## License

Code: MIT (see `LICENSE`). Dataset: see its Kaggle page.
