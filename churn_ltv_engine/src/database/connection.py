"""
SQLAlchemy engine and session factory.
Configured for Supabase (hosted PostgreSQL) — SSL required.
"""
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session

from src.config import settings


# ── Engine ────────────────────────────────────────────────────────────────────
# Supabase requires SSL and benefits from a smaller pool
# (free tier has connection limits)
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,        # detect dropped connections
    pool_size=5,               # Supabase free tier: max 15 connections
    max_overflow=10,
    pool_recycle=300,          # recycle connections every 5 minutes
    connect_args={
        "sslmode": "require",  # mandatory for Supabase
        "connect_timeout": 10,
    },
    echo=(settings.app_env == "development"),
)


# ── Session Factory ───────────────────────────────────────────────────────────
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


# ── Base declarative class ────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── FastAPI dependency ────────────────────────────────────────────────────────
def get_db() -> Generator[Session, None, None]:
    """Yield a DB session; close it when the request is done."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Context-manager helper (for scripts) ─────────────────────────────────────
@contextmanager
def db_session() -> Generator[Session, None, None]:
    """Synchronous context-manager session for use in CLI scripts."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ── Connection test ───────────────────────────────────────────────────────────
def test_connection() -> bool:
    """Verify connectivity to Supabase. Returns True if successful."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        print(f"[FAIL] Connection failed: {exc}")
        return False
