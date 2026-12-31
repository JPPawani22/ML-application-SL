# CBSL Monthly Food Prices — Data Card

## Source

Central Bank of Sri Lanka (CBSL), [Daily Price Reports](https://www.cbsl.gov.lk/en/publications/price).
The source reports are kept unchanged in `data/raw/`; `report_manifest.csv`
records the source URL and actual report date for each monthly sample.

## Collection

- Period: January 2025–December 2026 (24 monthly samples).
- Selection rule: latest CBSL report dated on or before the 25th of each month.
- Selected items: Beans, Carrot, Tomato, Brinjal, Samba, Nadu, Balaya, and Salaya.
- Requested markets: Dambulla and Pettah.
- Requested price types: retail and wholesale.
- Report prices are in Sri Lankan rupees; the selected items are reported in
  `Rs./kg` where available.
- The requested grid contains 768 rows (24 reports × 8 items × 2 markets ×
  2 price types); 502 observed vegetable/rice rows are usable for modeling.

## Files and columns

- `monthly_prices.csv`: full requested item × market × price-type grid, including
  rows whose prices CBSL does not publish for that market/category.
- `model_ready_prices.csv`: observed vegetable and rice values only; rows with
  unavailable prices and fish are excluded. This is a small sampled dataset,
  not a daily time series.
- `scheduled_date`: month’s 25th, used to identify the requested sample.
- `report_date`: actual CBSL report date used.
- `previous_price` / `current_price`: the report’s comparison and current values.
- `availability_status`: whether the price is available or why it is missing.
- `source_url` / `source_file`: provenance for each row.

## Known limitations

CBSL does not publish every commodity at the same markets and price types.
Vegetables have the requested Dambulla/Pettah wholesale and retail series. For
rice, the second wholesale series is Marandagahamula; there is no Dambulla
wholesale column, though Dambulla retail prices are available. Fish prices are
reported for fish markets such as Peliyagoda and Negombo, not Dambulla/Pettah.
Those unsupported combinations are retained as missing in `monthly_prices.csv`,
never filled with zero or mislabeled.

One selected report (25 September 2025) is image-only and has no extractable text;
its requested grid rows are marked `source_not_text_extractable`. The data
therefore has gaps and should not be presented as complete coverage. With only
monthly samples, it is suitable for a small exploratory project, not reliable
daily price forecasting.
