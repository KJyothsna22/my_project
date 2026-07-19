"""
setup_db.py — Create all PostgreSQL tables from SQLAlchemy models.
Run once before the ETL pipeline.

Usage:
    python scripts/setup_db.py
"""
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.connection import engine, Base
from src.database import models  # noqa: F401 — registers all ORM models


def main() -> None:
    print("[INIT] Creating database schema ...")
    Base.metadata.create_all(bind=engine)
    tables = list(Base.metadata.tables.keys())
    print(f"[SUCCESS] Created {len(tables)} table(s): {', '.join(tables)}")


if __name__ == "__main__":
    main()
