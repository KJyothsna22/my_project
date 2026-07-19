"""
customers.py — CRUD and search endpoints for the customers table.
"""
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import or_, func

from src.api.schemas import CustomerResponse, CustomerListResponse, ChurnScoreResponse
from src.database.connection import get_db
from src.database.models import Customer, ChurnScore

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/customers", tags=["Customers"])


# ── List customers with pagination & filter ───────────────────────────────────
@router.get(
    "",
    response_model=CustomerListResponse,
    summary="List customers with pagination, search, and churn filter",
)
def list_customers(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=500, description="Records per page"),
    search: Optional[str] = Query(None, description="Search by customer ID"),
    churn: Optional[bool] = Query(None, description="Filter by known churn status"),
    contract: Optional[str] = Query(None, description="Filter by contract type"),
    internet_service: Optional[str] = Query(None, description="Filter by internet service type"),
    db: Session = Depends(get_db),
) -> CustomerListResponse:

    q = db.query(Customer)

    if search:
        q = q.filter(Customer.customer_id.ilike(f"%{search}%"))
    if churn is not None:
        q = q.filter(Customer.churn == churn)
    if contract:
        q = q.filter(Customer.contract == contract)
    if internet_service:
        q = q.filter(Customer.internet_service == internet_service)

    total = q.count()
    offset = (page - 1) * page_size
    customers = q.order_by(Customer.id).offset(offset).limit(page_size).all()

    return CustomerListResponse(
        total=total,
        page=page,
        page_size=page_size,
        customers=[CustomerResponse.model_validate(c) for c in customers],
    )


# ── Get single customer ───────────────────────────────────────────────────────
@router.get(
    "/{customer_id}",
    response_model=CustomerResponse,
    summary="Get a single customer by ID",
)
def get_customer(customer_id: str, db: Session = Depends(get_db)) -> CustomerResponse:
    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
    return CustomerResponse.model_validate(customer)


# ── Get customer churn score ──────────────────────────────────────────────────
@router.get(
    "/{customer_id}/score",
    response_model=ChurnScoreResponse,
    summary="Get the latest churn & LTV score for a customer",
)
def get_customer_score(customer_id: str, db: Session = Depends(get_db)) -> ChurnScoreResponse:
    score = (
        db.query(ChurnScore)
        .filter(ChurnScore.customer_id == customer_id)
        .order_by(ChurnScore.scored_at.desc())
        .first()
    )
    if not score:
        raise HTTPException(
            status_code=404,
            detail=f"No score found for customer '{customer_id}'. Run batch scoring first.",
        )
    return ChurnScoreResponse.model_validate(score)


# ── Top at-risk customers ─────────────────────────────────────────────────────
@router.get(
    "/risk/top",
    response_model=list[ChurnScoreResponse],
    summary="Get the top N customers at highest churn risk",
)
def top_at_risk(
    n: int = Query(20, ge=1, le=200, description="Number of top-risk customers to return"),
    db: Session = Depends(get_db),
) -> list[ChurnScoreResponse]:
    scores = (
        db.query(ChurnScore)
        .order_by(ChurnScore.churn_probability.desc())
        .limit(n)
        .all()
    )
    return [ChurnScoreResponse.model_validate(s) for s in scores]


# ── Top VIP customers by LTV ──────────────────────────────────────────────────
@router.get(
    "/ltv/top",
    response_model=list[ChurnScoreResponse],
    summary="Get the top N customers by predicted LTV",
)
def top_ltv(
    n: int = Query(20, ge=1, le=200, description="Number of top-LTV customers to return"),
    db: Session = Depends(get_db),
) -> list[ChurnScoreResponse]:
    scores = (
        db.query(ChurnScore)
        .filter(ChurnScore.predicted_ltv.isnot(None))
        .order_by(ChurnScore.predicted_ltv.desc())
        .limit(n)
        .all()
    )
    return [ChurnScoreResponse.model_validate(s) for s in scores]
