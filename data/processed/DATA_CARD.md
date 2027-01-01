# CBSL Monthly Food Prices — Data Card

## Source

Central Bank of Sri Lanka (CBSL), [Daily Price Reports](https://www.cbsl.gov.lk/en/publications/price).
The source reports are kept unchanged in `data/raw/`; `report_manifest.csv`
records the source URL and actual report date for each monthly sample.
The processed CSV and this card are published with the project at
[monthly_prices.csv](https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/monthly_prices.csv)
and [DATA_CARD.md](https://github.com/JPPawani22/ML-application-SL/blob/main/data/processed/DATA_CARD.md).

## Collection

- Period: January 2024–December 2026 (36 monthly samples).
- Selection rule: latest CBSL report dated on or before the 25th of each month.
- Selected items: Beans, Carrot, Tomato, Samba, Nadu, Big Onion (Imp),
  Potato (Imp), and Dried Chilli (Imp).
- Categories: three vegetables, two rice varieties, and three imported staples.
- Requested markets: Dambulla and Pettah.
- Requested price types: retail and wholesale.
- Report prices are in Sri Lankan rupees; the selected items are reported in
  `Rs./kg` where available.
- The requested grid contains 1,152 rows (36 reports × 8 items × 2 markets ×
  2 price types); observed prices are limited to CBSL-supported series.
- The model-ready file contains 955 observed price pairs across the selected
  series; after requiring a valid previous consecutive-month price, 884 rows remain
  for supervised one-month-ahead training and evaluation.
- Missing prices in `monthly_prices.csv` are serialized as the literal `NA`,
  not empty cells. `missingness_summary.csv` counts missing values and explains
  their statuses. It records 381 missing price cells: 280 for unsupported
  market combinations, 37 explicitly not reported by CBSL, and 64 from the
  image-only report. No missing price is replaced with zero or carried forward.

## Files and columns

- `monthly_prices.csv`: full requested item × market × price-type grid, including
  rows whose prices CBSL does not publish for that market/category. Missing
  numeric values are marked `NA`; `availability_status` gives the reason.
- `missingness_summary.csv`: row counts and missing previous/current price
  counts by availability status.
- `model_ready_prices.csv`: observed prices for the selected vegetables, rice,
  and imported staples only; all rows have observed price pairs and no missing
  cells. This is a small sampled dataset, not a daily time series.
- Fish was replaced by imported Big Onion, Potato, and Dried Chilli because
  CBSL fish prices are not available for the requested Dambulla/Pettah markets.
- `scheduled_date`: month’s 25th, used to identify the requested sample.
- `report_date`: actual CBSL report date used.
- `previous_price` / `current_price`: the report’s comparison and current values.
- `availability_status`: whether the price is available or why it is missing.
- `source_url` / `source_file`: provenance for each row.

## Known limitations

CBSL does not publish every commodity at the same markets and price types.
Vegetables and the selected imported staples have Dambulla/Pettah wholesale and
retail series. For rice, wholesale prices are reported for Marandagahamula, not
Dambulla or Pettah; Dambulla/Pettah retail prices are available. Unsupported
rice wholesale combinations are retained as missing in `monthly_prices.csv`,
never filled with zero or mislabeled.

One selected report (25 September 2025) is image-only and has no extractable
text; its requested grid rows are marked `source_not_text_extractable`. The data
therefore has gaps and should not be presented as complete coverage. Although
the dataset spans 36 months, each series has at most 36 monthly samples; it is
suitable for a small exploratory project, not reliable daily price forecasting.
