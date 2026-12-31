# Sri Lankan Food Price ML Application

An individual-assignment project that builds a one-month-ahead food-price
estimator from selected Central Bank of Sri Lanka (CBSL) Daily Price Reports.

## Dataset

The source is the [CBSL Daily Price Report archive](https://www.cbsl.gov.lk/en/publications/price).
For each month, the selected report is the latest one on or before the 25th.
The eight selected items are Beans, Carrot, Tomato, Samba, Nadu, Big Onion
(Imp), Potato (Imp), and Dried Chilli (Imp), from January 2025 through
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
estimate. It is an educational estimate, not an official CBSL forecast.

Run focused tests:

```powershell
python -m unittest discover -s tests -v
```

Training writes the CatBoost model and reproducible evaluation outputs to
`models/`. `models/evaluation.json` contains the chronological holdout results;
`models/holdout_predictions.csv` contains the row-level predictions.

## Model and evaluation

CatBoost Regressor is tuned against a chronological validation period and
compared with a persistence baseline (predict the latest observed price). The
final holdout covers July–December 2026; each prediction uses only the prior
consecutive month's observation. See [`report/assignment_report.md`](report/assignment_report.md)
for the metrics, model selection, limitations, and submission-link checklist.
The CatBoost model did not beat the persistence baseline on this small holdout;
that result is reported rather than hidden.

## Dataset publication and submission

This public repository is the dataset publication location:

- Repository: https://github.com/JPPawani22/ML-application-SL
- Dataset CSV: https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/monthly_prices.csv
- Data card: https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/DATA_CARD.md
- Optional public app: not deployed; local Streamlit deployment is provided.

The raw report PDFs stay local (excluded from Git); the processed data, data
card, source, model outputs, report, and presentation are included in the
repository. Review and personalize the report and slides, and cite CBSL and the
Python libraries in your submission.

Assignment materials:

- Report: `report/assignment_report.md`
- Three-minute presentation: `deliverables/presentation.pdf`
- Source-code bundle: `deliverables/source_code.zip`

## Rebuild processed data

The source reports are downloaded from CBSL when absent. Existing PDFs are
preserved.

```powershell
python scripts/prepare_cbs_dataset.py --download
```