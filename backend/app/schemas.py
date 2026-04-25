from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class CompanyBase(BaseModel):
    name: str
    ticker: str
    sector: Optional[str] = None
    country: Optional[str] = None
    description: Optional[str] = None


class CompanyCreate(CompanyBase):
    pass


class CompanyRead(CompanyBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentScrapeRequest(BaseModel):
    company_id: Optional[int] = None
    company_name: Optional[str] = None
    ticker: Optional[str] = None
    source_url: str
    document_type: str
    year: int
    title: Optional[str] = None


class DocumentBase(BaseModel):
    company_id: int
    source_url: Optional[str] = None
    document_type: str
    year: int
    title: Optional[str] = None
    raw_text: str
    cleaned_text: Optional[str] = None
    processing_status: str
    true_label: Optional[str] = None


class DocumentRead(DocumentBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentChunkRead(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    text: str
    token_count: int

    class Config:
        from_attributes = True


class ScraperJobRead(BaseModel):
    id: int
    company_id: int
    document_id: Optional[int] = None
    source_url: Optional[str] = None
    status: str
    message: Optional[str] = None
    started_at: datetime
    finished_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


class PreprocessingResultRead(BaseModel):
    id: int
    document_id: int
    metadata_json: Optional[Dict[str, Any]] = None
    speaker_segments_json: Optional[List[Dict[str, Any]]] = None
    token_count: int
    sentence_count: int
    tfidf_top_terms_json: Optional[List[str]] = None
    risk_keyword_counts_json: Optional[Dict[str, int]] = None
    created_at: datetime

    class Config:
        from_attributes = True


class SentimentResultRead(BaseModel):
    id: int
    document_id: int
    chunk_id: Optional[int] = None
    sentiment_label: str
    sentiment_score: float
    method: str
    created_at: datetime

    class Config:
        from_attributes = True


class RiskAnalysisResultRead(BaseModel):
    id: int
    document_id: int
    risk_score: float
    risk_level: str
    keyword_counts_json: Dict[str, int]
    method: str
    created_at: datetime

    class Config:
        from_attributes = True


class TopicResultRead(BaseModel):
    id: int
    document_id: int
    topic_name: str
    top_keywords_json: List[str]
    topic_score: float
    model_name: str
    created_at: datetime

    class Config:
        from_attributes = True


class SummaryRead(BaseModel):
    id: int
    document_id: int
    provider: str
    model_name: Optional[str] = None
    summary_text: str
    extraction_json: Optional[Dict[str, Any]] = None
    created_at: datetime

    class Config:
        from_attributes = True


class LLMEvaluationResultRead(BaseModel):
    id: int
    document_id: int
    provider_name: str
    model_name: str
    summary_quality_score: float
    consistency_score: float
    latency_ms: Optional[float] = None
    cost_estimate: Optional[str] = None
    notes: Optional[str] = None
    output_preview: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class ClassificationExperimentRead(BaseModel):
    id: int
    name: str
    feature_type: str
    model_name: str
    dataset_split: str
    precision: float
    recall: float
    f1_score: float
    macro_f1: float
    confusion_matrix_json: Optional[Dict[str, Any]] = None
    notes: Optional[str] = None
    training_mode: str
    created_at: datetime

    class Config:
        from_attributes = True


class ModelBenchmarkRead(BaseModel):
    id: int
    experiment_id: Optional[int] = None
    model_name: str
    f1_score: float
    macro_f1: float
    improvement_over_baseline: float
    held_out_f1: Optional[float] = None
    training_mode: str
    notes: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class DashboardResponse(BaseModel):
    total_companies: int
    total_documents: int
    total_processed_documents: int
    total_document_chunks: int
    average_sentiment_score: float
    high_risk_document_count: int
    latest_scraper_jobs: List[ScraperJobRead]
    sentiment_distribution: Dict[str, int]
    risk_level_distribution: Dict[str, int]
    benchmark_summary: List[ModelBenchmarkRead]
    best_model: Optional[ModelBenchmarkRead] = None
    topic_trends: List[Dict[str, Any]]


class DocumentDetailResponse(BaseModel):
    document: DocumentRead
    company: CompanyRead
    chunks: List[DocumentChunkRead]
    preprocessing: Optional[PreprocessingResultRead] = None
    sentiment: Optional[SentimentResultRead] = None
    chunk_sentiment_preview: List[SentimentResultRead] = Field(default_factory=list)
    risk: Optional[RiskAnalysisResultRead] = None
    topics: List[TopicResultRead]
    summary: Optional[SummaryRead] = None


class BaselineRunResponse(BaseModel):
    experiment: ClassificationExperimentRead
    benchmark: ModelBenchmarkRead


class TransformerComparisonResponse(BaseModel):
    benchmarks: List[ModelBenchmarkRead]
    note: str
