"""Create a printable report, three-minute slides, and source bundle."""

from __future__ import annotations

import csv
import json
import textwrap
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLES = ROOT / "deliverables"
REPORT_SOURCE = ROOT / "report" / "assignment_report.md"
EVALUATION = ROOT / "models" / "evaluation.json"

NAVY = "#12243A"
BLUE = "#1976A5"
TEAL = "#11A6A0"
LIGHT = "#F2F6F9"
INK = "#263238"
MUTED = "#5E6A71"


def create_slides(metrics: dict, observed_count: int) -> None:
    cat = metrics["test_metrics"]["catboost"]
    persistence = metrics["test_metrics"]["persistence_baseline"]
    linear = metrics["test_metrics"]["linear_regression_baseline"]
    hyperparameters = metrics["selected_hyperparameters"]
    best_model = min(
        metrics["test_metrics"].items(),
        key=lambda item: item[1]["mae_rs_per_kg"],
    )[0]
    slides = [
        (
            "Sri Lankan Monthly Food Price Estimation",
            [
                "Machine-learning application using selected CBSL Daily Price Reports",
                "Question: what is the next monthly reported price for an item and market?",
                "Student: add your name and registration number before presenting",
            ],
        ),
        (
            "Local data, real coverage limits",
            [
                "CBSL reports, January 2024–December 2026; latest report on or before each 25th",
                "8 selected items: 3 vegetables, 2 rice varieties, and 3 imported staples",
                f"1,152 requested combinations; {observed_count} observed price pairs for supported series",
                "Fish was replaced because its CBSL markets differ; rice-wholesale prices remain unavailable for Dambulla/Pettah",
                "September 2025 report is image-only and marked unextractable",
            ],
        ),
        (
            "Preprocessing and prediction setup",
            [
                "Normalize report dates and numeric Rs./kg prices; keep each source URL",
                "Missing, unsupported and non-consecutive observations are never filled with zero",
                f"{metrics['dataset_period']['usable_supervised_rows']} supervised rows after requiring a valid previous consecutive-month price",
                "Features: item, market, price type, target month and previous month's observed price",
                "Chronological validation: Jan–Mar 2026; final holdout: Jul–Dec 2026",
            ],
        ),
        (
            "CatBoost vs. regression baselines",
            [
                f"CatBoost: depth {hyperparameters['depth']}, learning rate {hyperparameters['learning_rate']}, {hyperparameters['best_iteration']} boosting iterations",
                "Tuned on a chronological validation period; tested as rolling one-month-ahead estimates",
                f"Holdout MAE (Rs./kg): CatBoost {cat['mae_rs_per_kg']:.2f} · Linear Regression {linear['mae_rs_per_kg']:.2f} · Persistence {persistence['mae_rs_per_kg']:.2f}",
                f"Lowest MAE: {best_model.replace('_', ' ')}; the limited data calls for cautious interpretation",
                "Dashboard highlights MAE, RMSE, MAPE, R2, Theil's U2 and price-increase precision, recall and F1",
            ],
        ),
        (
            "Local application and next steps",
            [
                "Streamlit app: choose supported series, enter latest price, view next-month estimate",
                "Run locally: python -m streamlit run app.py",
                "Model output is an educational estimate, not a CBSL forecast",
                "Dataset and data card are published in the public GitHub repository",
                "Improve with longer structured data, verified OCR, per-series evaluation and fresh holdouts",
            ],
        ),
    ]

    with PdfPages(DELIVERABLES / "presentation.pdf") as pdf:
        for index, (title, bullets) in enumerate(slides, start=1):
            fig = plt.figure(figsize=(13.33, 7.5), facecolor=LIGHT)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_axis_off()
            ax.add_patch(plt.Rectangle((0, 0.78), 1, 0.22, color=NAVY, transform=ax.transAxes))
            ax.text(0.06, 0.885, title, color="white", fontsize=24, weight="bold", transform=ax.transAxes)
            y = 0.70
            for bullet in bullets:
                wrapped = textwrap.wrap(bullet, width=88)
                ax.text(0.075, y, "•", color=TEAL, fontsize=22, weight="bold", transform=ax.transAxes)
                ax.text(
                    0.115,
                    y,
                    "\n".join(wrapped),
                    color=INK,
                    fontsize=16,
                    va="top",
                    linespacing=1.35,
                    transform=ax.transAxes,
                )
                y -= 0.13 if len(wrapped) == 1 else 0.18
            ax.text(
                0.06,
                0.045,
                "CM4371 · Machine Learning & Pattern Recognition",
                color=MUTED,
                fontsize=10,
                transform=ax.transAxes,
            )
            ax.text(0.94, 0.045, f"{index} / 5", color=MUTED, fontsize=10, ha="right", transform=ax.transAxes)
            pdf.savefig(fig)
            plt.close(fig)


def create_report_pdf() -> None:
    lines = REPORT_SOURCE.read_text(encoding="utf-8").splitlines()
    with PdfPages(DELIVERABLES / "assignment_report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        ax = fig.add_axes([0.09, 0.07, 0.82, 0.86])
        ax.set_axis_off()
        y = 1.0
        for line in lines:
            stripped = line.strip()
            if not stripped:
                y -= 0.012
                continue
            if stripped.startswith("# "):
                font, size = "bold", 17
                text = stripped[2:]
                gap = 0.028
            elif stripped.startswith("## "):
                font, size = "bold", 12
                text = stripped[3:]
                gap = 0.02
            elif stripped.startswith("|"):
                font, size = "normal", 7.5
                text = stripped.replace("|", "  ")
                gap = 0.012
            elif stripped.startswith("- "):
                font, size = "normal", 9
                text = "• " + stripped[2:]
                gap = 0.016
            else:
                font, size = "normal", 9
                text = stripped.replace("`", "")
                gap = 0.016
            wrapped = textwrap.wrap(text, width=95) or [""]
            if y - len(wrapped) * gap < 0.02:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")
                ax = fig.add_axes([0.09, 0.07, 0.82, 0.86])
                ax.set_axis_off()
                y = 1.0
            ax.text(0, y, "\n".join(wrapped), fontsize=size, weight=font, va="top", color=INK)
            y -= len(wrapped) * gap + 0.005
        pdf.savefig(fig)
        plt.close(fig)


def create_source_zip() -> None:
    included = [
        ROOT / ".gitignore",
        ROOT / ".streamlit" / "config.toml",
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "app.py",
        ROOT / "scripts" / "prepare_cbs_dataset.py",
        ROOT / "scripts" / "monthly_price_model.py",
        ROOT / "scripts" / "train_model.py",
        ROOT / "scripts" / "create_deliverables.py",
        ROOT / "data" / "processed" / "monthly_prices.csv",
        ROOT / "data" / "processed" / "model_ready_prices.csv",
        ROOT / "data" / "processed" / "missingness_summary.csv",
        ROOT / "data" / "processed" / "DATA_CARD.md",
        ROOT / "data" / "raw" / "README.md",
        ROOT / "data" / "raw" / "report_manifest.csv",
        ROOT / "tests" / "test_monthly_price_model.py",
        ROOT / "report" / "assignment_report.md",
        ROOT / "deliverables" / "presentation.pdf",
        ROOT / "deliverables" / "assignment_report.pdf",
        ROOT / "models" / "catboost_monthly_price.cbm",
        ROOT / "models" / "catboost_monthly_price.pkl",
        ROOT / "models" / "linear_regression_baseline.pkl",
        ROOT / "models" / "evaluation.json",
        ROOT / "models" / "metadata.json",
        ROOT / "models" / "holdout_predictions.csv",
    ]
    missing = [path for path in included if not path.exists()]
    if missing:
        raise FileNotFoundError("Cannot create source ZIP; missing: " + ", ".join(str(p) for p in missing))
    with zipfile.ZipFile(DELIVERABLES / "source_code.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in included:
            archive.write(path, path.relative_to(ROOT).as_posix())


def main() -> None:
    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    if not EVALUATION.exists():
        raise FileNotFoundError("Run scripts/train_model.py before creating assignment deliverables.")
    metrics = json.loads(EVALUATION.read_text(encoding="utf-8"))
    with (ROOT / "data" / "processed" / "model_ready_prices.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        observed_count = sum(1 for _ in csv.DictReader(source))
    create_slides(metrics, observed_count)
    create_report_pdf()
    create_source_zip()
    print("Created presentation.pdf, assignment_report.pdf, and source_code.zip.")


if __name__ == "__main__":
    main()
