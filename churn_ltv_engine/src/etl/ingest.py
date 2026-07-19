"""
ingest.py — Download the Telco Customer Churn CSV and load it into PostgreSQL.

Steps
-----
1. Download CSV if not present locally (from IBM GitHub mirror).
2. Parse and clean the raw DataFrame.
3. Upsert rows into the `customers` table (idempotent).

Usage:
    from src.etl.ingest import run_ingestion
    run_ingestion()
"""
import logging
from pathlib import Path

import pandas as pd
import requests
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from src.config import settings
from src.database.connection import db_session
from src.database.models import Customer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


# ── 1. Download ───────────────────────────────────────────────────────────────
def download_dataset(force: bool = False) -> Path:
    """Download Telco CSV if not cached locally."""
    dest = settings.raw_data_path
    if dest.exists() and not force:
        logger.info("Dataset already present at %s – skipping download.", dest)
        return dest

    logger.info("Downloading dataset from %s …", settings.dataset_url)
    response = requests.get(settings.dataset_url, timeout=30)
    response.raise_for_status()
    dest.write_bytes(response.content)
    logger.info("Saved %d bytes → %s", len(response.content), dest)
    return dest


# ── 2. Parse & clean ─────────────────────────────────────────────────────────
def _parse_bool(series: pd.Series) -> pd.Series:
    """Convert Yes/No strings to Python bools."""
    return series.str.strip().str.lower().map({"yes": True, "no": False})


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Read CSV and normalise column types to match the ORM model."""
    df = pd.read_csv(csv_path)

    # Standardise column names
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # TotalCharges may be " " for new customers — coerce to float
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
    df["totalcharges"] = df["totalcharges"].fillna(df["monthlycharges"])

    # Boolean conversions
    bool_cols = ["partner", "dependents", "phoneservice", "paperlessbilling"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = _parse_bool(df[col])

    df["seniorcitizen"] = df["seniorcitizen"].astype(bool)
    df["churn"] = _parse_bool(df["churn"])

    # Rename to match ORM field names
    rename_map = {
        "customerid": "customer_id",
        "seniorcitizen": "senior_citizen",
        "phoneservice": "phone_service",
        "multiplelines": "multiple_lines",
        "internetservice": "internet_service",
        "onlinesecurity": "online_security",
        "onlinebackup": "online_backup",
        "deviceprotection": "device_protection",
        "techsupport": "tech_support",
        "streamingtv": "streaming_tv",
        "streamingmovies": "streaming_movies",
        "paperlessbilling": "paperless_billing",
        "paymentmethod": "payment_method",
        "monthlycharges": "monthly_charges",
        "totalcharges": "total_charges",
    }
    df.rename(columns=rename_map, inplace=True)

    logger.info("Loaded %d rows, %d columns from CSV.", len(df), len(df.columns))
    return df


# ── 3. Upsert into PostgreSQL ─────────────────────────────────────────────────
_ORM_FIELDS = [c.key for c in Customer.__table__.columns if c.key not in ("id", "created_at", "updated_at")]


def upsert_customers(df: pd.DataFrame) -> int:
    """
    Upsert DataFrame rows into the `customers` table.
    Returns the number of rows processed.
    """
    records = df[[c for c in _ORM_FIELDS if c in df.columns]].to_dict(orient="records")

    with db_session() as session:
        stmt = pg_insert(Customer).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=["customer_id"],
            set_={k: stmt.excluded[k] for k in _ORM_FIELDS if k != "customer_id"},
        )
        session.execute(stmt)

    logger.info("Upserted %d customer records.", len(records))
    return len(records)


# ── Public entry-point ────────────────────────────────────────────────────────
def run_ingestion(force_download: bool = False) -> int:
    """Download → clean → upsert. Returns row count."""
    csv_path = download_dataset(force=force_download)
    df = load_and_clean(csv_path)
    return upsert_customers(df)
