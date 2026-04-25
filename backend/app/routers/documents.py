from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app import crud, models, schemas
from app.database import get_db
from app.services.etl_service import run_etl_for_document
from app.services.scraper_service import scrape_disclosure_text
from app.utils.sample_data import fallback_disclosure_text

LEGAL_KEYWORDS = {
    "litigation",
    "regulation",
    "regulatory",
    "compliance",
    "investigation",
    "legal",
    "lawsuit",
    "settlement",
    "violation",
    "enforcement",
}

FIN_WARNING_KEYWORDS = {
    "decline",
    "loss",
    "default",
    "impairment",
    "bankruptcy",
    "downgrade",
    "headwind",
    "liquidity",
    "debt",
    "restructuring",
    "going concern",
    "revenue pressure",
    "material weakness",
}

RISK_KEYWORDS = {
    "risk",
    "uncertainty",
    "volatility",
    "macroeconomic",
    "cybersecurity",
    "supply chain",
    "inflation",
    "geopolitical",
    "disruption",
}

POSITIVE_KEYWORDS = {
    "growth",
    "improved",
    "improvement",
    "record",
    "strong",
    "expansion",
    "increased",
    "momentum",
    "opportunity",
    "resilient",
    "beat",
    "outperform",
}


def _keyword_hits(text: str, keywords: set[str]) -> int:
    lowered = (text or "").lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def _infer_document_label(cleaned_text: str, document_type: str) -> str:
    legal_score = _keyword_hits(cleaned_text, LEGAL_KEYWORDS)
    financial_warning_score = _keyword_hits(cleaned_text, FIN_WARNING_KEYWORDS)
    risk_score = _keyword_hits(cleaned_text, RISK_KEYWORDS)
    positive_score = _keyword_hits(cleaned_text, POSITIVE_KEYWORDS)

    if legal_score >= 2:
        return "Legal or Regulatory Concern"
    if financial_warning_score >= 2:
        return "Financial Warning"

    if document_type == models.DocumentType.ANNUAL_REPORT.value and risk_score >= 1:
        return "Risk Disclosure"
    if document_type == models.DocumentType.QUARTERLY_REPORT.value and risk_score >= 2:
        return "Risk Disclosure"

    if positive_score >= 2 and positive_score > (risk_score + financial_warning_score):
        return "Positive Business Update"
    if risk_score >= 2:
        return "Risk Disclosure"
    return "Neutral Operational Update"


router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/scrape", response_model=schemas.DocumentRead)
def scrape_document(payload: schemas.DocumentScrapeRequest, db: Session = Depends(get_db)):
    company = None
    if payload.company_id is not None:
        company = crud.get_company(db, payload.company_id)
    elif payload.ticker:
        company = crud.get_company_by_ticker(db, payload.ticker)
    if company is None:
        if not payload.company_name or not payload.ticker:
            raise HTTPException(
                status_code=400,
                detail="Provide company_id or both company_name and ticker to create the company.",
            )
        company = crud.create_company(
            db,
            schemas.CompanyCreate(
                name=payload.company_name,
                ticker=payload.ticker,
                sector="Unknown",
                country="Unknown",
                description="Auto-created during scrape request.",
            ),
        )

    job = crud.create_scraper_job(
        db,
        company_id=company.id,
        source_url=payload.source_url,
        status=models.JobStatus.RUNNING.value,
        message="Scraping in progress",
    )

    scrape_result = scrape_disclosure_text(payload.source_url)
    success = scrape_result.get("success") == "true"
    title = payload.title or scrape_result.get("title") or f"{company.ticker} {payload.document_type} {payload.year}"

    if success:
        raw_text = scrape_result.get("text", "")
        message = scrape_result.get("message", "Scrape succeeded")
    else:
        partial_text = (scrape_result.get("text") or "").strip()
        fallback_text = fallback_disclosure_text(company.name, payload.document_type, payload.year)
        if partial_text and len(partial_text) >= 80:
            raw_text = f"{partial_text}\n\n{fallback_text}"
            message = (
                "Partial scrape extracted; fallback context appended. "
                f"{scrape_result.get('message', 'No details')}"
            )
        else:
            raw_text = fallback_text
            message = f"Scrape fallback used. {scrape_result.get('message', 'No details')}."

    document = crud.create_document(
        db,
        company_id=company.id,
        source_url=payload.source_url,
        document_type=payload.document_type,
        year=payload.year,
        raw_text=raw_text,
        cleaned_text=None,
        title=title,
        processing_status=models.ProcessingStatus.RAW.value,
        true_label=None,
    )

    run_etl_for_document(db, document)
    document.true_label = _infer_document_label(document.cleaned_text or raw_text, payload.document_type)

    document.processing_status = models.ProcessingStatus.RAW.value
    db.commit()
    db.refresh(document)

    crud.update_scraper_job(
        db,
        job,
        status=models.JobStatus.SUCCESS.value,
        message=message,
        document_id=document.id,
    )

    return document


@router.get("", response_model=list[schemas.DocumentRead])
def list_documents(
    search: Optional[str] = Query(default=None),
    year: Optional[int] = Query(default=None),
    document_type: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    sentiment: Optional[str] = Query(default=None),
    model_type: Optional[str] = Query(default=None),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    return crud.list_documents(
        db,
        search=search,
        year=year,
        document_type=document_type,
        risk_level=risk_level,
        sentiment=sentiment,
        model_type=model_type,
        skip=skip,
        limit=limit,
    )


@router.get("/{document_id}", response_model=schemas.DocumentDetailResponse)
def get_document(document_id: int, db: Session = Depends(get_db)):
    document = crud.get_document(db, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    company = crud.get_company(db, document.company_id)
    if not company:
        raise HTTPException(status_code=404, detail="Company not found for this document")

    chunk_sentiment = (
        db.query(models.SentimentResult)
        .filter(models.SentimentResult.document_id == document.id, models.SentimentResult.chunk_id.is_not(None))
        .order_by(models.SentimentResult.created_at.desc())
        .all()
    )

    doc_sentiment = (
        db.query(models.SentimentResult)
        .filter(models.SentimentResult.document_id == document.id, models.SentimentResult.chunk_id.is_(None))
        .order_by(models.SentimentResult.created_at.desc())
        .first()
    )

    risk = (
        db.query(models.RiskAnalysisResult)
        .filter(models.RiskAnalysisResult.document_id == document.id)
        .first()
    )
    topics = db.query(models.TopicResult).filter(models.TopicResult.document_id == document.id).all()
    summary = (
        db.query(models.Summary)
        .filter(models.Summary.document_id == document.id)
        .order_by(models.Summary.created_at.desc())
        .first()
    )

    return schemas.DocumentDetailResponse(
        document=document,
        company=company,
        chunks=document.chunks,
        preprocessing=document.preprocessing_result,
        sentiment=doc_sentiment,
        chunk_sentiment_preview=chunk_sentiment,
        risk=risk,
        topics=topics,
        summary=summary,
    )


@router.delete("/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    document = crud.get_document(db, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    crud.delete_document(db, document)
    return {"status": "deleted", "document_id": document_id}
