from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app import crud, schemas
from app.database import get_db


router = APIRouter(prefix="/companies", tags=["companies"])


@router.post("", response_model=schemas.CompanyRead)
def create_company(payload: schemas.CompanyCreate, db: Session = Depends(get_db)):
    existing = crud.get_company_by_ticker(db, payload.ticker)
    if existing:
        raise HTTPException(status_code=400, detail="Ticker already exists")
    return crud.create_company(db, payload)


@router.get("", response_model=list[schemas.CompanyRead])
def list_companies(
    search: Optional[str] = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    return crud.list_companies(db, search=search, skip=skip, limit=limit)


@router.get("/{company_id}", response_model=schemas.CompanyRead)
def get_company(company_id: int, db: Session = Depends(get_db)):
    row = crud.get_company(db, company_id)
    if not row:
        raise HTTPException(status_code=404, detail="Company not found")
    return row
