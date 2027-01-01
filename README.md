# Sri Lankan Food Price ML Application

An individual-assignment project that builds a one-month-ahead food-price
estimator from selected Central Bank of Sri Lanka (CBSL) Daily Price Reports.

## Dataset

The source is the [CBSL Daily Price Report archive](https://www.cbsl.gov.lk/en/publications/price).
For each month from January 2024 through December 2026, the selected report is
the latest one on or before the 25th.
The eight selected items are Beans, Carrot, Tomato, Samba, Nadu, Big Onion
(Imp), Potato (Imp), and Dried Chilli (Imp), from January 2024 through
December 2026.

- Downloaded original PDFs (local, Git-ignored) and the source manifest:
  `data/raw/`
- Requested item/market/type grid, including unavailable combinations:
  `data/processed/monthly_prices.csv`
- Observed vegetable, rice, and staple prices for modeling:
  `data/processed/model_ready_prices.csv`
- Missing-value counts and explanations:
  `data/processed/missingness_summary.csv`
- Dataset details and limitations: `data/processed/DATA_CARD.md`

CBSL's market coverage varies by category. The dataset does not relabel or
invent unsupported values: rice wholesale prices are for Marandagahamula, not
Dambulla/Pettah, so those requested combinations remain missing. Fish was
replaced with imported Big Onion, Potato, and Dried Chilli, which have prices
for the requested markets in the CBSL table. The image-only 25 September 2025
report is marked unextractable. Missing numeric values are shown as `NA`;
the model-ready file includes observed price pairs only. See the data card
before using the data.

## Setup and run locally

Python 3.10 or later is recommended. From the repository root:

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_cbs_dataset.py --download
python scripts/train_model.py
python -m streamlit run app.py
```

The app runs locally at `http://localhost:8501`. It takes an item, market,
price type, and latest observed price, then shows the CatBoost next-month
estimate. The light-market themed screen uses separate item, market, and price
type dropdowns, with prediction and holdout evaluation panels side by side. It
is an educational estimate, not an official CBSL forecast.

Run focused tests:

```powershell
python -m unittest discover -s tests -v
```

Training writes the CatBoost native `.cbm` model and pickle (`.pkl`) artifacts
for CatBoost and the Linear Regression baseline to `models/`. The Streamlit app
loads the CatBoost pickle. Only load pickle files you trust.
`models/evaluation.json` contains chronological holdout results for CatBoost,
Linear Regression, and persistence; `models/holdout_predictions.csv` contains
row-level predictions.

The full requested grid has 1,152 rows, with 955 observed price pairs retained
for modeling and 884 consecutive-month supervised examples. The evaluation
focuses on MAE (typical price error), RMSE (penalty for large
errors), R2 (fit), MAPE (relative error), and Theil's U2 (RMSE relative to
persistence). It also reports price-increase precision, recall, and F1. An
increase is strictly above the prior consecutive month's price; unchanged and
falling prices are grouped as non-increases. MAPE and direction scores that
cannot be computed are reported as unavailable.

## Model and evaluation

CatBoost Regressor is tuned against a chronological validation period and
compared with a Linear Regression baseline and persistence baseline (predict
the latest observed price). The final holdout covers July–December 2026; each
prediction uses only the prior consecutive month's observation. See
`models/evaluation.json` for holdout metrics; the assignment report is prepared
locally as a separate Moodle deliverable.

## Dataset publication and submission

This public repository is the dataset publication location:

- Repository: https://github.com/JPPawani22/ML-application-SL
- Dataset CSV: https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/monthly_prices.csv
- Data card: https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/DATA_CARD.md
- Optional public app: not deployed; local Streamlit deployment is provided.

The raw CBSL report PDFs and `deliverables/` folder stay local (excluded from
Git). The processed data, data card, source, and model outputs are in the
repository. Review and personalize the report and slides, and cite CBSL and the
Python libraries in your submission.

Generate the separately submitted assignment files locally with:

```powershell
python scripts/create_deliverables.py
```

The generated report PDF, three-minute presentation PDF, and source ZIP are
kept in the ignored `deliverables/` folder for separate Moodle submission.

## Rebuild processed data

The source reports are downloaded from CBSL when absent. Existing PDFs are
preserved.

```powershell
python scripts/prepare_cbs_dataset.py --download
```