from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app import crud, schemas
from app.database import get_db


router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("", response_model=list[schemas.ScraperJobRead])
def list_jobs(db: Session = Depends(get_db)):
    return crud.list_jobs(db)


@router.get("/{job_id}", response_model=schemas.ScraperJobRead)
def get_job(job_id: int, db: Session = Depends(get_db)):
    row = crud.get_job(db, job_id)
    if not row:
        raise HTTPException(status_code=404, detail="Job not found")
    return row
