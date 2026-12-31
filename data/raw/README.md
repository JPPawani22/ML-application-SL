# Raw CBSL reports

This folder contains the original CBSL Daily Price Report PDFs used for this
dataset. Reports are selected as the latest available report on or before the
25th of each month from January 2025 through December 2026. Their original
publication dates and URLs are recorded in `report_manifest.csv`.

The PDFs are source material; do not edit them. Rebuild the processed files
with `python scripts/prepare_cbs_dataset.py`.

The source PDFs are excluded from Git; retrieve missing reports with:

```powershell
python scripts/prepare_cbs_dataset.py --download
```
