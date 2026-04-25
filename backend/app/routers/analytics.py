from collections import Counter

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from app import crud, models, schemas
from app.database import get_db
from app.services.preprocessing_service import run_preprocessing
from app.services.risk_service import run_risk_analysis
from app.services.sentiment_service import run_sentiment_analysis
from app.services.summarization_service import summarize_document
from app.services.topic_service import run_topic_modeling


router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.post("/process/{document_id}")
def process_document(document_id: int, db: Session = Depends(get_db)):
    document = crud.get_document(db, document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    preprocessing = run_preprocessing(db, document)
    sentiment = run_sentiment_analysis(db, document)
    risk = run_risk_analysis(db, document, model_option="logistic")
    topics = run_topic_modeling(db, document)
    summary = summarize_document(db, document)

    document.processing_status = models.ProcessingStatus.PROCESSED.value
    db.commit()
    db.refresh(document)

    return {
        "document_id": document.id,
        "status": "processed",
        "preprocessing_result_id": preprocessing.id,
        "sentiment_result_id": sentiment["document_result"].id,
        "risk_result_id": risk.id,
        "topic_count": len(topics),
        "summary_id": summary.id,
    }


@router.get("/dashboard", response_model=schemas.DashboardResponse)
def dashboard(db: Session = Depends(get_db)):
    total_companies = db.query(func.count(models.Company.id)).scalar() or 0
    total_documents = db.query(func.count(models.Document.id)).scalar() or 0
    total_processed_documents = (
        db.query(func.count(models.Document.id))
        .filter(models.Document.processing_status == models.ProcessingStatus.PROCESSED.value)
        .scalar()
        or 0
    )
    total_document_chunks = db.query(func.count(models.DocumentChunk.id)).scalar() or 0

    avg_sentiment = (
        db.query(func.avg(models.SentimentResult.sentiment_score))
        .filter(models.SentimentResult.chunk_id.is_(None))
        .scalar()
    )

    high_risk_count = (
        db.query(func.count(models.RiskAnalysisResult.id))
        .filter(models.RiskAnalysisResult.risk_level == "High")
        .scalar()
        or 0
    )

    latest_jobs = db.query(models.ScraperJob).order_by(models.ScraperJob.created_at.desc()).limit(6).all()

    sentiment_rows = (
        db.query(models.SentimentResult.sentiment_label, func.count(models.SentimentResult.id))
        .filter(models.SentimentResult.chunk_id.is_(None))
        .group_by(models.SentimentResult.sentiment_label)
        .all()
    )
    sentiment_distribution = {label: count for label, count in sentiment_rows}

    risk_rows = (
        db.query(models.RiskAnalysisResult.risk_level, func.count(models.RiskAnalysisResult.id))
        .group_by(models.RiskAnalysisResult.risk_level)
        .all()
    )
    risk_distribution = {label: count for label, count in risk_rows}

    benchmark_summary = (
        db.query(models.ModelBenchmarkResult)
        .order_by(models.ModelBenchmarkResult.created_at.desc())
        .limit(6)
        .all()
    )

    best_model = (
        db.query(models.ModelBenchmarkResult)
        .order_by(models.ModelBenchmarkResult.f1_score.desc(), models.ModelBenchmarkResult.created_at.desc())
        .first()
    )

    topic_rows = db.query(models.TopicResult.topic_name).all()
    topic_counter = Counter(row[0] for row in topic_rows)
    topic_trends = [{"topic": topic, "count": count} for topic, count in topic_counter.most_common(6)]

    return schemas.DashboardResponse(
        total_companies=total_companies,
        total_documents=total_documents,
        total_processed_documents=total_processed_documents,
        total_document_chunks=total_document_chunks,
        average_sentiment_score=float(round(avg_sentiment or 0.0, 4)),
        high_risk_document_count=high_risk_count,
        latest_scraper_jobs=latest_jobs,
        sentiment_distribution=sentiment_distribution,
        risk_level_distribution=risk_distribution,
        benchmark_summary=benchmark_summary,
        best_model=best_model,
        topic_trends=topic_trends,
    )


@router.get("/sentiment/{document_id}", response_model=schemas.SentimentResultRead)
def get_sentiment(document_id: int, db: Session = Depends(get_db)):
    row = (
        db.query(models.SentimentResult)
        .filter(models.SentimentResult.document_id == document_id, models.SentimentResult.chunk_id.is_(None))
        .order_by(models.SentimentResult.created_at.desc())
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Sentiment result not found")
    return row


@router.get("/risk/{document_id}", response_model=schemas.RiskAnalysisResultRead)
def get_risk(document_id: int, db: Session = Depends(get_db)):
    row = (
        db.query(models.RiskAnalysisResult)
        .filter(models.RiskAnalysisResult.document_id == document_id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Risk analysis result not found")
    return row


@router.get("/topics/{document_id}", response_model=list[schemas.TopicResultRead])
def get_topics(document_id: int, db: Session = Depends(get_db)):
    rows = db.query(models.TopicResult).filter(models.TopicResult.document_id == document_id).all()
    return rows


@router.get("/summary/{document_id}", response_model=schemas.SummaryRead)
def get_summary(document_id: int, db: Session = Depends(get_db)):
    row = (
        db.query(models.Summary)
        .filter(models.Summary.document_id == document_id)
        .order_by(models.Summary.created_at.desc())
        .first()
    )
    if not row:
        raise HTTPException(status_code=404, detail="Summary not found")
    return row
