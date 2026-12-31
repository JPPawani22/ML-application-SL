# Sri Lankan Food Price ML Application

This project uses selected CBSL Daily Price Reports to assemble a monthly
Sri Lankan food-price dataset for 2025–2026.

## Dataset

The source is the [CBSL Daily Price Report archive](https://www.cbsl.gov.lk/en/publications/price).
For each month, the selected report is the latest one on or before the 25th.
The eight selected items are Beans, Carrot, Tomato, Brinjal, Samba, Nadu,
Balaya, and Salaya.

- Original PDFs and their source manifest: `data/raw/`
- Requested item/market/type grid, including unavailable combinations:
  `data/processed/monthly_prices.csv`
- Observed vegetable and rice prices for modeling:
  `data/processed/model_ready_prices.csv`
- Dataset details and limitations: `data/processed/DATA_CARD.md`

CBSL's market coverage varies by category. The dataset does not relabel or
invent unsupported values: rice wholesale prices use Marandagahamula instead of
Dambulla, and fish prices are reported for markets such as Peliyagoda/Negombo,
not Dambulla/Pettah. The image-only 25 September 2025 report is marked
unextractable. See the data card before using the data.

## Rebuild the processed dataset

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_cbs_dataset.py
```

To download missing source PDFs as well:

```powershell
python scripts/prepare_cbs_dataset.py --download
```