# Customer Churn Prediction & LTV Engine

> A production-grade predictive analytics system for telecom and subscription businesses — identifying at-risk customers and segmenting them by predicted Customer Lifetime Value.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Telco CSV (7,000+ rows)                                    │
│  ↓  ETL Pipeline (src/etl/)                                 │
│  PostgreSQL Data Warehouse                                   │
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────▼───────────────────────────────────────────────┐
│  ML Pipeline (src/ml/)                                      │
│  ├── Week 1: EDA (notebooks/eda.py)                         │
│  ├── Week 2: Model Comparison LR / RF / XGBoost             │
│  │           + SHAP Explainability                          │
│  └── Week 3: LTV Regression (GradientBoosting)              │
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────▼───────────────────────────────────────────────┐
│  FastAPI Service (src/api/)                                 │
│  ├── /predict/churn      Single churn prediction + SHAP    │
│  ├── /predict/ltv        Single LTV prediction              │
│  ├── /predict/full       Combined churn + LTV               │
│  ├── /predict/batch      Batch up to 500 customers          │
│  ├── /customers          CRUD + search + top-risk           │
│  └── /analytics          Summary KPIs + segments            │
└─────────────┬───────────────────────────────────────────────┘
              │
┌─────────────▼───────────────────────────────────────────────┐
│  Visualization (Week 4)                                     │
│  ├── Apache Superset  → http://localhost:8088               │
│  └── Metabase         → http://localhost:3000               │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
churn_ltv_engine/
├── data/                         # Raw CSV (auto-downloaded)
├── models/                       # Trained model artifacts (.pkl)
├── reports/
│   ├── eda_output/               # Week 1 EDA plots + summary
│   ├── model_comparison/         # Week 2 comparison charts
│   └── shap/                     # SHAP explainability plots
├── notebooks/
│   ├── eda.py                    # Week 1: Exploratory Data Analysis
│   ├── model_comparison.py       # Week 2: LR vs RF vs XGBoost
│   └── shap_report.py            # Week 2 Day 7: SHAP explanations
├── src/
│   ├── config.py                 # Centralised settings
│   ├── database/
│   │   ├── connection.py         # SQLAlchemy engine + session
│   │   └── models.py             # ORM: Customer, ChurnScore, ModelMetadata
│   ├── etl/
│   │   ├── ingest.py             # Download + load CSV → PostgreSQL
│   │   └── preprocess.py        # Feature engineering pipeline
│   ├── ml/
│   │   ├── train_churn.py        # XGBoost churn classifier
│   │   ├── train_ltv.py          # GradientBoosting LTV regressor
│   │   └── explain.py            # SHAP TreeExplainer wrapper
│   └── api/
│       ├── main.py               # FastAPI app
│       ├── schemas.py            # Pydantic v2 I/O models
│       └── routers/
│           ├── predict.py        # /predict/* endpoints
│           ├── customers.py      # /customers/* endpoints
│           └── analytics.py      # /analytics/* endpoints
├── scripts/
│   ├── setup_db.py              # Create DB schema
│   ├── run_etl.py               # Run full ETL pipeline
│   └── train_models.py          # Train churn + LTV models
├── Dockerfile                   # API container
├── docker-compose.yml           # Full stack (PG + API + Metabase + Superset)
├── requirements.txt
└── .env.example
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Docker Desktop
- PostgreSQL (via Docker)

### Step 1 — Clone & configure

```bash
cd churn_ltv_engine
cp .env.example .env          # edit if needed
pip install -r requirements.txt
```

### Step 2 — Start PostgreSQL

```bash
docker compose up postgres pgadmin -d
```

### Step 3 — Initialize database schema

```bash
python scripts/setup_db.py
```

Output:
```
✅  Created 3 table(s): customers, churn_scores, model_metadata
```

### Step 4 — Run ETL pipeline (Week 1)

```bash
python scripts/run_etl.py
```

Downloads the Telco dataset (~7,000 rows) and loads it into PostgreSQL.

### Step 5 — Exploratory Data Analysis (Week 1)

```bash
python notebooks/eda.py
```

Generates 7 plots in `reports/eda_output/`:
- Churn distribution pie + bar
- Tenure histogram & box plot by churn
- Contract type churn rates
- Monthly charges violin + scatter
- Internet service analysis
- Feature correlation heatmap
- Payment method churn rates

### Step 6 — Model Comparison (Week 2)

```bash
python notebooks/model_comparison.py
```

Compares Logistic Regression, Random Forest, and XGBoost with 5-fold CV.
Best model (by ROC-AUC) is automatically saved to `models/churn_model.pkl`.

### Step 7 — SHAP Explainability (Week 2, Day 7)

```bash
python notebooks/shap_report.py
```

Generates beeswarm, global bar, and waterfall plots in `reports/shap/`.

### Step 8 — Train production models (Week 3)

```bash
python scripts/train_models.py
```

Trains XGBoost churn + GradientBoosting LTV models with hyperparameter search.

### Step 9 — Launch FastAPI (Week 3)

```bash
uvicorn src.api.main:app --reload --port 8000
```

| URL | Description |
|-----|-------------|
| http://localhost:8000/docs | Interactive Swagger UI |
| http://localhost:8000/redoc | ReDoc documentation |
| http://localhost:8000/health | Health check |

### Step 10 — Launch Visualization Stack (Week 4)

```bash
docker compose up -d
```

| Service | URL | Credentials |
|---------|-----|-------------|
| **Metabase** | http://localhost:3000 | Set up on first visit |
| **Apache Superset** | http://localhost:8088 | admin / admin123 |
| **pgAdmin** | http://localhost:5050 | admin@churn.local / admin123 |
| **FastAPI** | http://localhost:8000 | — |

---

## Connecting Superset / Metabase to PostgreSQL

### Metabase
1. Open http://localhost:3000
2. Follow setup wizard → Add Database
3. Type: **PostgreSQL**
4. Host: `postgres` (or `localhost` if running outside Docker)
5. Port: `5432`, DB: `churn_ltv_db`, User: `churn_user`, Password: `churn_pass`

### Apache Superset
1. Open http://localhost:8088 → login: admin / admin123
2. **Data → Databases → + Database**
3. SQLAlchemy URI:
   ```
   postgresql://churn_user:churn_pass@postgres:5432/churn_ltv_db
   ```
4. Create charts from tables: `customers`, `churn_scores`, `model_metadata`

### Recommended Dashboard Charts

| Chart | Table | X-axis | Y-axis |
|-------|-------|--------|--------|
| Churn rate by contract | customers | contract | AVG(churn) |
| LTV by segment | churn_scores | ltv_segment | AVG(predicted_ltv) |
| High-risk customers | churn_scores | customer_id | churn_probability (sorted desc) |
| Revenue by segment | churn_scores JOIN customers | ltv_segment | SUM(monthly_charges) |
| Churn by tenure bucket | customers | tenure | AVG(churn) |

---

## API Reference

### POST `/predict/churn`
Predict churn probability for one customer, with SHAP explanations.

**Request:**
```json
{
  "gender": "Male",
  "senior_citizen": false,
  "partner": true,
  "dependents": false,
  "tenure": 3,
  "contract": "Month-to-month",
  "paperless_billing": true,
  "payment_method": "Electronic check",
  "monthly_charges": 75.5,
  "total_charges": 226.5,
  "phone_service": true,
  "multiple_lines": "No",
  "internet_service": "Fiber optic",
  "online_security": "No",
  "online_backup": "No",
  "device_protection": "No",
  "tech_support": "No",
  "streaming_tv": "Yes",
  "streaming_movies": "Yes"
}
```

**Response:**
```json
{
  "churn_probability": 0.8721,
  "churn_prediction": true,
  "churn_risk_tier": "HIGH",
  "confidence_pct": 87.2,
  "shap_top_features": [
    {"feature": "tenure", "shap_value": -0.42, "direction": "increases_churn"},
    {"feature": "contract", "shap_value": -0.38, "direction": "increases_churn"}
  ],
  "model_version": "v1.0"
}
```

### POST `/predict/ltv`
Predict Customer Lifetime Value.

### POST `/predict/full`
Combined churn + LTV prediction in one request.

### POST `/predict/batch`
Batch predict up to 500 customers.

### GET `/analytics/summary`
Executive KPI summary: churn rate, LTV segments, risk distribution.

### GET `/analytics/feature-importance`
Global SHAP feature importance from production model.

### GET `/analytics/churn-by-tenure`
Churn rates bucketed by customer tenure (months).

### GET `/customers`
Paginated customer list with search, contract, and internet-service filters.

### GET `/customers/{id}/score`
Latest churn & LTV score for a specific customer.

### GET `/customers/risk/top`
Top N highest-risk customers.

### GET `/customers/ltv/top`
Top N customers by predicted LTV.

---

## ML Models

| Model | Algorithm | Task | Key Metric |
|-------|-----------|------|------------|
| Churn Classifier | XGBoost | Binary classification | ROC-AUC ~0.85 |
| LTV Regressor | GradientBoosting | Regression | RMSE, R² |

### Feature Engineering
- **Ordinal encoding**: contract type (0=monthly, 1=1yr, 2=2yr)
- **Binary encoding**: all Yes/No service columns
- **Derived features**:
  - `avg_monthly_spend` = total_charges / tenure
  - `charge_trend` = monthly_charges / avg_monthly_spend
  - `service_count` = number of active add-on services
- **StandardScaler** applied to numeric columns

### LTV Proxy Formula
Since Telco dataset lacks true LTV labels:
```
remaining_tenure = max(contract_expected_months - tenure, 3)
loyalty_factor   = 1.10 if tenure > 24 else 1.0
proxy_ltv        = total_charges + (monthly_charges × remaining_tenure × loyalty_factor)
```

---

## Database Schema

### `customers`
Stores all 7,000+ raw Telco customer records.

### `churn_scores`
Model predictions per customer: `churn_probability`, `churn_risk_tier`, `predicted_ltv`, `ltv_segment`, `shap_top_features`.

### `model_metadata`
Version tracking for deployed models: algorithm, metrics, training date, artifact path.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.11 |
| Data Engineering | Pandas, NumPy, SQLAlchemy |
| Storage | PostgreSQL 15 |
| ML Models | Scikit-Learn, XGBoost |
| Explainability | SHAP |
| API | FastAPI + Uvicorn |
| Visualization | Apache Superset, Metabase |
| Containerization | Docker, Docker Compose |

---

## Expected Business Impact

- **Reduce churn** by proactively targeting HIGH-risk customers with retention offers
- **Optimize marketing budget** by prioritizing VIP/HIGH LTV segments
- **Increase revenue per customer** through data-driven personalization
- **Reduce acquisition costs** by retaining existing profitable customers

---

## 4-Week Development Timeline

| Week | Focus | Scripts |
|------|-------|---------|
| 1 | DB setup, ETL, EDA | `setup_db.py`, `run_etl.py`, `eda.py` |
| 2 | Feature engineering, model comparison, SHAP | `model_comparison.py`, `shap_report.py` |
| 3 | LTV regression, FastAPI | `train_models.py`, `uvicorn src.api.main:app` |
| 4 | Superset/Metabase dashboards, Docker | `docker compose up -d` |
