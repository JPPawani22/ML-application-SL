"""Download selected CBSL reports and build the monthly price panel."""

from __future__ import annotations

import argparse
import csv
import urllib.request
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MISSINGNESS_PATH = PROCESSED_DIR / "missingness_summary.csv"

REPORTS = (
    ("20240124", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240124_e.pdf"),
    ("20240222", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240222_e.pdf"),
    ("20240325", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240325.pdf"),
    ("20240425", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240425_e.pdf"),
    ("20240522", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240522_e.pdf"),
    ("20240625", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240625_e.pdf"),
    ("20240725", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240725_e.pdf"),
    ("20240823", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240823_e.pdf"),
    ("20240925", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20240925_e.pdf"),
    ("20241025", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20241025_e.pdf"),
    ("20241125", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20241125_e.pdf"),
    ("20241224", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20241224_e.pdf"),
    ("20250124", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250124_e.pdf"),
    ("20250225", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250225_e.pdf"),
    ("20250325", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250325_e.pdf"),
    ("20250425", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250425_e.pdf"),
    ("20250523", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250523_e.pdf"),
    ("20250625", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250625_e.pdf"),
    ("20250725", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250725_e.pdf"),
    ("20250825", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250825_e.pdf"),
    ("20250925", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20250925_e.pdf"),
    ("20251024", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20251024_e.pdf"),
    ("20251125", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20251125_e.pdf"),
    ("20251224", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20251224_e.pdf"),
    ("20260123", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260123_e.pdf"),
    ("20260225", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260225_e.pdf"),
    ("20260325", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260325_e.pdf"),
    ("20260424", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260424_e.pdf"),
    ("20260525", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260525_e.pdf"),
    ("20260625", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260625_e.pdf"),
    ("20260724", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260724_e.pdf"),
    ("20260825", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260825_e.pdf"),
    ("20260925", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20260925_e.pdf"),
    ("20261023", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20261023_e.pdf"),
    ("20261125", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20261125_e.pdf"),
    ("20261224", "https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/price_report_20261224_e_0.pdf"),
)

ITEMS = {
    "Beans": "vegetable",
    "Carrot": "vegetable",
    "Tomato": "vegetable",
    "Samba": "rice",
    "Nadu": "rice",
    "Big Onion (Imp)": "staple",
    "Potato (Imp)": "staple",
    "Dried Chilli (Imp)": "staple",
}

# Price-pair indexes are read from the table's left-to-right columns.
# Vegetables and other staples: wholesale Pettah/Dambulla; retail
# Pettah/Dambulla/Narahenpita.
# Rice: wholesale Marandagahamula; retail Pettah/Dambulla/Narahenpita.
TARGET_SERIES = {
    "vegetable": {
        ("Pettah", "wholesale"): 0,
        ("Dambulla", "wholesale"): 1,
        ("Pettah", "retail"): 2,
        ("Dambulla", "retail"): 3,
    },
    "rice": {
        ("Pettah", "wholesale"): None,
        ("Dambulla", "wholesale"): None,
        ("Pettah", "retail"): 2,
        ("Dambulla", "retail"): 3,
    },
    "staple": {
        ("Pettah", "wholesale"): 0,
        ("Dambulla", "wholesale"): 1,
        ("Pettah", "retail"): 2,
        ("Dambulla", "retail"): 3,
    },
}

SLOTS = ((145, 235), (235, 320), (320, 405), (405, 490), (490, 580))
GRID_FIELDS = (
    "scheduled_date",
    "report_date",
    "item",
    "category",
    "market",
    "price_type",
    "unit",
    "previous_price",
    "current_price",
    "availability_status",
    "source_url",
    "source_file",
)
MISSINGNESS_FIELDS = (
    "availability_status",
    "row_count",
    "previous_price_missing",
    "current_price_missing",
    "meaning",
)
STATUS_MEANINGS = {
    "available": "Both source prices are present.",
    "market_not_in_source": "CBSL does not publish this item/market/price-type combination.",
    "not_reported": "CBSL marks at least one price as not available (n.a.).",
    "source_not_text_extractable": "The source report is image-only and was not machine-readable.",
    "item_not_found": "The selected commodity was not found in the extractable report text.",
    "price_pair_not_found": "The expected market price pair was not found in the extracted table.",
}


def scheduled_date(report_date: str) -> str:
    actual = date.fromisoformat(f"{report_date[:4]}-{report_date[4:6]}-{report_date[6:]}")
    return actual.replace(day=25).isoformat()


def download_reports() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for report_date, url in REPORTS:
        destination = RAW_DIR / f"price_report_{report_date}.pdf"
        if destination.exists() and destination.stat().st_size > 10_000:
            continue
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        if not content.startswith(b"%PDF"):
            raise RuntimeError(f"CBSL returned a non-PDF response for {report_date}: {url}")
        destination.write_bytes(content)


def parse_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "")
    if cleaned.lower().replace(" ", "") in {"n.a.", "na", "n/a"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def table_rows(pdf_path: Path) -> tuple[dict[str, Any], bool]:
    reader = PdfReader(str(pdf_path))
    if len(reader.pages) < 2:
        raise ValueError(f"{pdf_path.name} has no second-page commodity table")

    fragments: dict[float, list[tuple[float, str]]] = defaultdict(list)

    def collect(text: str, _cm: Any, tm: Any, _font: Any, _size: Any) -> None:
        if text.strip():
            y = round(float(tm[5]), 1)
            fragments[y].append((float(tm[4]), text.strip()))

    reader.pages[1].extract_text(visitor_text=collect)
    rows: dict[str, Any] = {}
    for cells in fragments.values():
        names = [text for x, text in cells if x < 90]
        if not names:
            continue
        item = names[0].strip()
        if item not in ITEMS:
            continue

        unit = next((text.replace(" ", "") for x, text in cells if 90 <= x < 145), "")
        values_by_slot: dict[int, list[tuple[float, str]]] = defaultdict(list)
        for x, text in cells:
            for slot, (left, right) in enumerate(SLOTS):
                if left <= x < right:
                    values_by_slot[slot].append((x, text))
                    break

        row_values = {}
        for slot, values in values_by_slot.items():
            ordered = [text for _, text in sorted(values)]
            if len(ordered) >= 2:
                row_values[slot] = (parse_number(ordered[0]), parse_number(ordered[1]))
        rows[item] = {"unit": unit, "slots": row_values}

    return rows, bool(reader.pages[1].extract_text() or "")


def build_rows() -> list[dict[str, Any]]:
    output = []
    for report_date, url in REPORTS:
        report_iso = f"{report_date[:4]}-{report_date[4:6]}-{report_date[6:]}"
        pdf_path = RAW_DIR / f"price_report_{report_date}.pdf"
        if not pdf_path.exists() or pdf_path.stat().st_size <= 10_000:
            raise FileNotFoundError(f"Missing or invalid raw report: {pdf_path}")

        parsed, has_text = table_rows(pdf_path)
        for item, category in ITEMS.items():
            for market in ("Dambulla", "Pettah"):
                for price_type in ("retail", "wholesale"):
                    slot = TARGET_SERIES[category][(market, price_type)]
                    row_data = parsed.get(item)

                    previous_price = None
                    current_price = None
                    unit = ""
                    if not has_text:
                        status = "source_not_text_extractable"
                    elif slot is None:
                        status = "market_not_in_source"
                    elif row_data is None:
                        status = "item_not_found"
                    else:
                        unit = row_data["unit"]
                        pair = row_data["slots"].get(slot)
                        if pair is None:
                            status = "price_pair_not_found"
                        else:
                            previous_price, current_price = pair
                            if any(value is None for value in (previous_price, current_price)):
                                status = "not_reported"
                            else:
                                status = "available"

                    output.append(
                        {
                            "scheduled_date": scheduled_date(report_date),
                            "report_date": report_iso,
                            "item": item,
                            "category": category,
                            "market": market,
                            "price_type": price_type,
                            "unit": unit or "Rs./kg",
                            "previous_price": previous_price,
                            "current_price": current_price,
                            "availability_status": status,
                            "source_url": url,
                            "source_file": pdf_path.name,
                        }
                    )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: "NA" if row.get(field) is None or row.get(field) == "" else row.get(field)
                    for field in fields
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download any missing source PDFs before building the dataset.",
    )
    args = parser.parse_args()

    if args.download:
        download_reports()

    rows = build_rows()
    write_csv(PROCESSED_DIR / "monthly_prices.csv", rows, GRID_FIELDS)

    model_rows = [
        row
        for row in rows
        if row["availability_status"] == "available"
        and row["category"] in {"vegetable", "rice", "staple"}
    ]
    write_csv(PROCESSED_DIR / "model_ready_prices.csv", model_rows, GRID_FIELDS)

    status_counts = Counter(row["availability_status"] for row in rows)
    missingness_rows = []
    for status, count in sorted(status_counts.items()):
        status_rows = [row for row in rows if row["availability_status"] == status]
        missingness_rows.append(
            {
                "availability_status": status,
                "row_count": count,
                "previous_price_missing": sum(row["previous_price"] is None for row in status_rows),
                "current_price_missing": sum(row["current_price"] is None for row in status_rows),
                "meaning": STATUS_MEANINGS[status],
            }
        )
    write_csv(MISSINGNESS_PATH, missingness_rows, MISSINGNESS_FIELDS)

    manifest = [
        {
            "scheduled_date": scheduled_date(report_date),
            "report_date": f"{report_date[:4]}-{report_date[4:6]}-{report_date[6:]}",
            "source_url": url,
            "source_file": f"price_report_{report_date}.pdf",
        }
        for report_date, url in REPORTS
    ]
    write_csv(
        RAW_DIR / "report_manifest.csv",
        manifest,
        ("scheduled_date", "report_date", "source_url", "source_file"),
    )

    print(f"Monthly grid: {len(rows)} rows")
    print(f"Model-ready observations: {len(model_rows)} rows")
    print("Availability:", dict(sorted(status_counts.items())))
    print(f"Missingness summary: {MISSINGNESS_PATH}")
    print(f"Output: {PROCESSED_DIR / 'monthly_prices.csv'}")
    print(f"Output: {PROCESSED_DIR / 'model_ready_prices.csv'}")


if __name__ == "__main__":
    main()
