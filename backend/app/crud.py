from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import String, cast, desc, func, or_
from sqlalchemy.orm import Session

from app import models, schemas


def create_company(db: Session, payload: schemas.CompanyCreate) -> models.Company:
    company = models.Company(
        name=payload.name.strip(),
        ticker=payload.ticker.strip().upper(),
        sector=payload.sector,
        country=payload.country,
        description=payload.description,
    )
    db.add(company)
    db.commit()
    db.refresh(company)
    return company


def get_company(db: Session, company_id: int) -> Optional[models.Company]:
    return db.query(models.Company).filter(models.Company.id == company_id).first()


def get_company_by_ticker(db: Session, ticker: str) -> Optional[models.Company]:
    return db.query(models.Company).filter(func.lower(models.Company.ticker) == ticker.lower()).first()


def list_companies(db: Session, search: Optional[str] = None, skip: int = 0, limit: int = 100) -> List[models.Company]:
    query = db.query(models.Company)
    if search:
        term = search.strip()

        # Prefer exact ticker lookup when user searches a ticker like "COE".
        exact_ticker_rows = (
            query.filter(func.lower(models.Company.ticker) == term.lower())
            .order_by(models.Company.name.asc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        if exact_ticker_rows:
            return exact_ticker_rows

        # Allow exact numeric id lookup.
        exact_id_rows = (
            query.filter(cast(models.Company.id, String) == term)
            .order_by(models.Company.name.asc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        if exact_id_rows:
            return exact_id_rows

        like_term = f"%{term}%"
        query = query.filter(
            or_(
                models.Company.name.ilike(like_term),
                models.Company.ticker.ilike(like_term),
                cast(models.Company.id, String).ilike(like_term),
            )
        )
    return query.order_by(models.Company.name.asc()).offset(skip).limit(limit).all()


def create_document(
    db: Session,
    *,
    company_id: int,
    source_url: Optional[str],
    document_type: str,
    year: int,
    raw_text: str,
    cleaned_text: Optional[str],
    title: Optional[str],
    processing_status: str,
    true_label: Optional[str],
) -> models.Document:
    document = models.Document(
        company_id=company_id,
        source_url=source_url,
        document_type=document_type,
        year=year,
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        title=title,
        processing_status=processing_status,
        true_label=true_label,
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def get_document(db: Session, document_id: int) -> Optional[models.Document]:
    return db.query(models.Document).filter(models.Document.id == document_id).first()


def list_documents(
    db: Session,
    *,
    search: Optional[str] = None,
    year: Optional[int] = None,
    document_type: Optional[str] = None,
    risk_level: Optional[str] = None,
    sentiment: Optional[str] = None,
    model_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> List[models.Document]:
    query = db.query(models.Document).join(models.Company, models.Document.company_id == models.Company.id)

    if search:
        like_term = f"%{search.strip()}%"
        query = query.filter(or_(models.Company.name.ilike(like_term), models.Company.ticker.ilike(like_term)))
    if year:
        query = query.filter(models.Document.year == year)
    if document_type:
        query = query.filter(models.Document.document_type == document_type)
    if risk_level:
        query = query.join(
            models.RiskAnalysisResult,
            models.RiskAnalysisResult.document_id == models.Document.id,
            isouter=True,
        ).filter(models.RiskAnalysisResult.risk_level == risk_level)
    if sentiment:
        query = query.join(
            models.SentimentResult,
            models.SentimentResult.document_id == models.Document.id,
            isouter=True,
        ).filter(models.SentimentResult.chunk_id.is_(None), models.SentimentResult.sentiment_label == sentiment)
    # `model_type` is reserved for UI compatibility and benchmark filtering is
    # handled in `/experiments/benchmarks`.
    _ = model_type

    return query.order_by(desc(models.Document.created_at)).offset(skip).limit(limit).all()


def delete_document(db: Session, document: models.Document) -> None:
    db.delete(document)
    db.commit()


def replace_document_chunks(db: Session, document_id: int, chunks: List[Dict[str, object]]) -> List[models.DocumentChunk]:
    db.query(models.DocumentChunk).filter(models.DocumentChunk.document_id == document_id).delete()
    db.flush()

    records: List[models.DocumentChunk] = []
    for c in chunks:
        row = models.DocumentChunk(
            document_id=document_id,
            chunk_index=int(c["chunk_index"]),
            text=str(c["text"]),
            token_count=int(c["token_count"]),
        )
        db.add(row)
        records.append(row)

    db.commit()
    for row in records:
        db.refresh(row)
    return records


def create_scraper_job(
    db: Session,
    *,
    company_id: int,
    source_url: str,
    status: str = models.JobStatus.PENDING.value,
    message: Optional[str] = None,
) -> models.ScraperJob:
    job = models.ScraperJob(
        company_id=company_id,
        source_url=source_url,
        status=status,
        message=message,
        started_at=datetime.utcnow(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def update_scraper_job(
    db: Session,
    job: models.ScraperJob,
    *,
    status: str,
    message: Optional[str] = None,
    document_id: Optional[int] = None,
) -> models.ScraperJob:
    job.status = status
    if message is not None:
        job.message = message
    if document_id is not None:
        job.document_id = document_id
    job.finished_at = datetime.utcnow()
    db.commit()
    db.refresh(job)
    return job


def upsert_preprocessing_result(
    db: Session,
    *,
    document_id: int,
    metadata_json: Dict,
    speaker_segments_json: List[Dict],
    token_count: int,
    sentence_count: int,
    tfidf_top_terms_json: List[str],
    risk_keyword_counts_json: Dict[str, int],
) -> models.PreprocessingResult:
    row = (
        db.query(models.PreprocessingResult)
        .filter(models.PreprocessingResult.document_id == document_id)
        .first()
    )
    if row is None:
        row = models.PreprocessingResult(document_id=document_id)
        db.add(row)

    row.metadata_json = metadata_json
    row.speaker_segments_json = speaker_segments_json
    row.token_count = token_count
    row.sentence_count = sentence_count
    row.tfidf_top_terms_json = tfidf_top_terms_json
    row.risk_keyword_counts_json = risk_keyword_counts_json

    db.commit()
    db.refresh(row)
    return row


def upsert_document_sentiment(
    db: Session,
    *,
    document_id: int,
    sentiment_label: str,
    sentiment_score: float,
    method: str,
) -> models.SentimentResult:
    row = (
        db.query(models.SentimentResult)
        .filter(models.SentimentResult.document_id == document_id, models.SentimentResult.chunk_id.is_(None))
        .first()
    )
    if row is None:
        row = models.SentimentResult(document_id=document_id, chunk_id=None)
        db.add(row)

    row.sentiment_label = sentiment_label
    row.sentiment_score = sentiment_score
    row.method = method
    db.commit()
    db.refresh(row)
    return row


def replace_chunk_sentiments(
    db: Session,
    *,
    document_id: int,
    items: List[Dict[str, object]],
    method: str,
) -> List[models.SentimentResult]:
    db.query(models.SentimentResult).filter(
        models.SentimentResult.document_id == document_id,
        models.SentimentResult.chunk_id.is_not(None),
    ).delete()
    db.flush()

    rows: List[models.SentimentResult] = []
    for item in items:
        row = models.SentimentResult(
            document_id=document_id,
            chunk_id=int(item["chunk_id"]),
            sentiment_label=str(item["sentiment_label"]),
            sentiment_score=float(item["sentiment_score"]),
            method=method,
        )
        db.add(row)
        rows.append(row)

    db.commit()
    for row in rows:
        db.refresh(row)
    return rows


def upsert_risk_result(
    db: Session,
    *,
    document_id: int,
    risk_score: float,
    risk_level: str,
    keyword_counts_json: Dict[str, int],
    method: str,
) -> models.RiskAnalysisResult:
    row = (
        db.query(models.RiskAnalysisResult)
        .filter(models.RiskAnalysisResult.document_id == document_id)
        .first()
    )
    if row is None:
        row = models.RiskAnalysisResult(document_id=document_id)
        db.add(row)

    row.risk_score = risk_score
    row.risk_level = risk_level
    row.keyword_counts_json = keyword_counts_json
    row.method = method
    db.commit()
    db.refresh(row)
    return row


def replace_topics(
    db: Session,
    *,
    document_id: int,
    topics: List[Dict[str, object]],
    model_name: str,
) -> List[models.TopicResult]:
    db.query(models.TopicResult).filter(models.TopicResult.document_id == document_id).delete()
    db.flush()

    rows: List[models.TopicResult] = []
    for item in topics:
        row = models.TopicResult(
            document_id=document_id,
            topic_name=str(item["topic_name"]),
            top_keywords_json=list(item["top_keywords"]),
            topic_score=float(item["topic_score"]),
            model_name=model_name,
        )
        db.add(row)
        rows.append(row)

    db.commit()
    for row in rows:
        db.refresh(row)
    return rows


def upsert_summary(
    db: Session,
    *,
    document_id: int,
    provider: str,
    model_name: Optional[str],
    summary_text: str,
    extraction_json: Optional[Dict],
) -> models.Summary:
    row = db.query(models.Summary).filter(models.Summary.document_id == document_id).order_by(desc(models.Summary.created_at)).first()
    if row is None:
        row = models.Summary(document_id=document_id)
        db.add(row)

    row.provider = provider
    row.model_name = model_name
    row.summary_text = summary_text
    row.extraction_json = extraction_json
    db.commit()
    db.refresh(row)
    return row


def create_llm_evaluation(
    db: Session,
    *,
    document_id: int,
    provider_name: str,
    model_name: str,
    summary_quality_score: float,
    consistency_score: float,
    latency_ms: Optional[float],
    cost_estimate: Optional[str],
    notes: Optional[str],
    output_preview: Optional[str],
) -> models.LLMEvaluationResult:
    row = models.LLMEvaluationResult(
        document_id=document_id,
        provider_name=provider_name,
        model_name=model_name,
        summary_quality_score=summary_quality_score,
        consistency_score=consistency_score,
        latency_ms=latency_ms,
        cost_estimate=cost_estimate,
        notes=notes,
        output_preview=output_preview,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def clear_llm_evaluations(db: Session) -> None:
    db.query(models.LLMEvaluationResult).delete(synchronize_session=False)
    db.commit()


def create_experiment(
    db: Session,
    *,
    name: str,
    feature_type: str,
    model_name: str,
    dataset_split: str,
    precision: float,
    recall: float,
    f1_score: float,
    macro_f1: float,
    confusion_matrix_json: Optional[Dict],
    notes: Optional[str],
    training_mode: str,
) -> models.ClassificationExperiment:
    row = models.ClassificationExperiment(
        name=name,
        feature_type=feature_type,
        model_name=model_name,
        dataset_split=dataset_split,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        macro_f1=macro_f1,
        confusion_matrix_json=confusion_matrix_json,
        notes=notes,
        training_mode=training_mode,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def create_benchmark_result(
    db: Session,
    *,
    model_name: str,
    f1_score: float,
    macro_f1: float,
    improvement_over_baseline: float,
    held_out_f1: Optional[float],
    training_mode: str,
    notes: Optional[str],
    experiment_id: Optional[int] = None,
) -> models.ModelBenchmarkResult:
    row = models.ModelBenchmarkResult(
        experiment_id=experiment_id,
        model_name=model_name,
        f1_score=f1_score,
        macro_f1=macro_f1,
        improvement_over_baseline=improvement_over_baseline,
        held_out_f1=held_out_f1,
        training_mode=training_mode,
        notes=notes,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_experiments(db: Session) -> List[models.ClassificationExperiment]:
    return db.query(models.ClassificationExperiment).order_by(desc(models.ClassificationExperiment.created_at)).all()


def list_benchmarks(db: Session, model_name: Optional[str] = None) -> List[models.ModelBenchmarkResult]:
    query = db.query(models.ModelBenchmarkResult)
    if model_name:
        query = query.filter(models.ModelBenchmarkResult.model_name.ilike(f"%{model_name.strip()}%"))
    return query.order_by(desc(models.ModelBenchmarkResult.created_at)).all()


def latest_benchmark(db: Session) -> Optional[models.ModelBenchmarkResult]:
    return db.query(models.ModelBenchmarkResult).order_by(desc(models.ModelBenchmarkResult.created_at)).first()


def list_jobs(db: Session) -> List[models.ScraperJob]:
    return db.query(models.ScraperJob).order_by(desc(models.ScraperJob.created_at)).all()


def get_job(db: Session, job_id: int) -> Optional[models.ScraperJob]:
    return db.query(models.ScraperJob).filter(models.ScraperJob.id == job_id).first()


def list_llm_evaluations(db: Session) -> List[models.LLMEvaluationResult]:
    return db.query(models.LLMEvaluationResult).order_by(desc(models.LLMEvaluationResult.created_at)).all()
