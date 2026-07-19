"""
run_etl.py — Execute the full ETL pipeline: download → clean → load to DB.

Usage:
    python scripts/run_etl.py
    python scripts/run_etl.py --force-download
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.etl.ingest import run_ingestion


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Telco churn ETL pipeline.")
    parser.add_argument(
        "--force-download", action="store_true",
        help="Re-download dataset even if it already exists locally."
    )
    args = parser.parse_args()

    print("=" * 55)
    print("  Customer Churn & LTV Engine — ETL Pipeline")
    print("=" * 55)

    count = run_ingestion(force_download=args.force_download)
    print(f"\n[SUCCESS] ETL complete. {count:,} customer records loaded into PostgreSQL.")


if __name__ == "__main__":
    main()
