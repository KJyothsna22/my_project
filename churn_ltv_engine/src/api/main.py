"""
main.py — FastAPI application entry-point.

Run with:
    uvicorn src.api.main:app --reload --port 8000

Swagger UI: http://localhost:8000/docs
ReDoc:       http://localhost:8000/redoc
"""
import logging
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path

from src.api.routers import predict, customers, analytics
from src.api.schemas import HealthResponse
from src.config import settings

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn & LTV Prediction Engine",
    description=(
        "## Predictive Analytics for Telecom & Subscription Businesses\n\n"
        "This API serves:\n"
        "- **Churn Predictions** — XGBoost classifier with SHAP explanations\n"
        "- **LTV Predictions** — GradientBoosting regressor\n"
        "- **Analytics** — Aggregated business intelligence from PostgreSQL\n"
        "- **Customer Data** — Full CRUD + search + risk scoring\n\n"
        "Train models by running:\n"
        "```bash\n"
        "python scripts/setup_db.py\n"
        "python scripts/run_etl.py\n"
        "python scripts/train_models.py\n"
        "```"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    contact={
        "name": "Churn LTV Engine",
        "url": "http://localhost:8000",
    },
    license_info={
        "name": "MIT",
    },
)

# ── Middleware ────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


# ── Request logging ───────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    logger.info("→ %s %s", request.method, request.url.path)
    response = await call_next(request)
    logger.info("← %s %s [%d]", request.method, request.url.path, response.status_code)
    return response


# ── Global exception handler ──────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Check server logs."},
    )


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(predict.router)
app.include_router(customers.router)
app.include_router(analytics.router)


# ── Static files (dashboard) ──────────────────────────────────────────────────
DASHBOARD_DIR = Path(__file__).resolve().parent.parent.parent / "dashboard"
if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")


# ── Health check ──────────────────────────────────────────────────────────────
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="API health check",
)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=datetime.now(timezone.utc),
    )


@app.get("/", tags=["System"], include_in_schema=False)
def root():
    return {
        "service": "Customer Churn & LTV Prediction Engine",
        "version": "1.0.0",
        "docs": "/docs",
        "dashboard": "/dashboard",
        "health": "/health",
    }
