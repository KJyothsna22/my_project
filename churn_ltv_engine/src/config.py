"""
Central configuration — reads from .env file via pydantic-settings.
All other modules import settings from here.
"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


BASE_DIR = Path(__file__).resolve().parent.parent          # project root
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# Ensure directories exist at import time
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database (Supabase connection pooler — Singapore/ap-southeast-1) ─
    database_url: str = Field(
        default=(
            "postgresql://postgres.xozbrmbkgxvcnwsyupnz:jyothsna0208"
            "@aws-0-ap-southeast-1.pooler.supabase.com:6543/postgres"
            "?sslmode=require"
        )
    )

    # ── Application ─────────────────────────────────────────
    app_env: str = "development"
    secret_key: str = "change-me"

    # ── Model artifacts ─────────────────────────────────────
    churn_model_path: Path = MODELS_DIR / "churn_model.pkl"
    ltv_model_path: Path = MODELS_DIR / "ltv_model.pkl"
    scaler_path: Path = MODELS_DIR / "scaler.pkl"
    feature_names_path: Path = MODELS_DIR / "feature_names.pkl"

    # ── Dataset ─────────────────────────────────────────────
    raw_data_path: Path = DATA_DIR / "telco_churn.csv"

    # IBM Watson mirror URL for auto-download
    dataset_url: str = (
        "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
        "/master/data/Telco-Customer-Churn.csv"
    )

    # ── SQLAlchemy connect_args for Supabase SSL ─────────────
    @property
    def db_connect_args(self) -> dict:
        """Extra args passed to SQLAlchemy create_engine for SSL."""
        return {"sslmode": "require"}


settings = Settings()
