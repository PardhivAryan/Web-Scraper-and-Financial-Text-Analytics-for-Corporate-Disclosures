import enum
from datetime import datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship

from app.database import Base


class DocumentType(str, enum.Enum):
    EARNINGS_CALL = "Earnings Call Transcript"
    ANNUAL_REPORT = "Annual Report"
    QUARTERLY_REPORT = "Quarterly Report"
    CORPORATE_DISCLOSURE = "Corporate Disclosure"
    RISK_FILING = "Risk Filing"


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"


class ProcessingStatus(str, enum.Enum):
    RAW = "RAW"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"


class Company(Base):
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, index=True)
    ticker = Column(String(32), nullable=False, unique=True, index=True)
    sector = Column(String(120), nullable=True)
    country = Column(String(120), nullable=True)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    documents = relationship("Document", back_populates="company", cascade="all, delete-orphan")
    scraper_jobs = relationship("ScraperJob", back_populates="company", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    company_id = Column(Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True)
    title = Column(String(255), nullable=True)
    source_url = Column(String(500), nullable=True)
    document_type = Column(String(64), nullable=False, index=True)
    year = Column(Integer, nullable=False, index=True)
    raw_text = Column(Text, nullable=False)
    cleaned_text = Column(Text, nullable=True)
    processing_status = Column(String(32), nullable=False, default=ProcessingStatus.RAW.value)
    true_label = Column(String(120), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    company = relationship("Company", back_populates="documents")
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    scraper_jobs = relationship("ScraperJob", back_populates="document", cascade="all, delete-orphan")
    preprocessing_result = relationship(
        "PreprocessingResult", back_populates="document", uselist=False, cascade="all, delete-orphan"
    )
    sentiment_results = relationship("SentimentResult", back_populates="document", cascade="all, delete-orphan")
    risk_analysis_result = relationship(
        "RiskAnalysisResult", back_populates="document", uselist=False, cascade="all, delete-orphan"
    )
    topic_results = relationship("TopicResult", back_populates="document", cascade="all, delete-orphan")
    summaries = relationship("Summary", back_populates="document", cascade="all, delete-orphan")
    llm_evaluations = relationship("LLMEvaluationResult", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (UniqueConstraint("document_id", "chunk_index", name="uq_document_chunk_index"),)

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    token_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="chunks")
    sentiment_results = relationship("SentimentResult", back_populates="chunk")


class ScraperJob(Base):
    __tablename__ = "scraper_jobs"

    id = Column(Integer, primary_key=True, index=True)
    company_id = Column(Integer, ForeignKey("companies.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True)
    source_url = Column(String(500), nullable=True)
    status = Column(String(32), nullable=False, default=JobStatus.PENDING.value)
    message = Column(Text, nullable=True)
    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    finished_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    company = relationship("Company", back_populates="scraper_jobs")
    document = relationship("Document", back_populates="scraper_jobs")


class PreprocessingResult(Base):
    __tablename__ = "preprocessing_results"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    metadata_json = Column(JSON, nullable=True)
    speaker_segments_json = Column(JSON, nullable=True)
    token_count = Column(Integer, nullable=False, default=0)
    sentence_count = Column(Integer, nullable=False, default=0)
    tfidf_top_terms_json = Column(JSON, nullable=True)
    risk_keyword_counts_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="preprocessing_result")


class SentimentResult(Base):
    __tablename__ = "sentiment_results"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_id = Column(Integer, ForeignKey("document_chunks.id", ondelete="SET NULL"), nullable=True, index=True)
    sentiment_label = Column(String(24), nullable=False)
    sentiment_score = Column(Float, nullable=False)
    method = Column(String(80), nullable=False, default="lexicon-rule-based")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="sentiment_results")
    chunk = relationship("DocumentChunk", back_populates="sentiment_results")


class RiskAnalysisResult(Base):
    __tablename__ = "risk_analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    risk_score = Column(Float, nullable=False)
    risk_level = Column(String(16), nullable=False, index=True)
    keyword_counts_json = Column(JSON, nullable=False)
    method = Column(String(80), nullable=False, default="keyword+tfidf")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="risk_analysis_result")


class TopicResult(Base):
    __tablename__ = "topic_results"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    topic_name = Column(String(120), nullable=False)
    top_keywords_json = Column(JSON, nullable=False)
    topic_score = Column(Float, nullable=False, default=0.0)
    model_name = Column(String(80), nullable=False, default="tfidf-kmeans")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="topic_results")


class ClassificationExperiment(Base):
    __tablename__ = "classification_experiments"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    feature_type = Column(String(120), nullable=False)
    model_name = Column(String(120), nullable=False)
    dataset_split = Column(String(120), nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    macro_f1 = Column(Float, nullable=False)
    confusion_matrix_json = Column(JSON, nullable=True)
    notes = Column(Text, nullable=True)
    training_mode = Column(String(32), nullable=False, default="local")
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    benchmark_results = relationship("ModelBenchmarkResult", back_populates="experiment")


class ModelBenchmarkResult(Base):
    __tablename__ = "model_benchmark_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(
        Integer,
        ForeignKey("classification_experiments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_name = Column(String(120), nullable=False, index=True)
    f1_score = Column(Float, nullable=False)
    macro_f1 = Column(Float, nullable=False)
    improvement_over_baseline = Column(Float, nullable=False, default=0.0)
    held_out_f1 = Column(Float, nullable=True)
    training_mode = Column(String(32), nullable=False, default="local")
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    experiment = relationship("ClassificationExperiment", back_populates="benchmark_results")


class Summary(Base):
    __tablename__ = "summaries"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    provider = Column(String(80), nullable=False, default="local-extractive")
    model_name = Column(String(120), nullable=True)
    summary_text = Column(Text, nullable=False)
    extraction_json = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="summaries")


class LLMEvaluationResult(Base):
    __tablename__ = "llm_evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    provider_name = Column(String(80), nullable=False, index=True)
    model_name = Column(String(120), nullable=False)
    summary_quality_score = Column(Float, nullable=False)
    consistency_score = Column(Float, nullable=False)
    latency_ms = Column(Float, nullable=True)
    cost_estimate = Column(String(80), nullable=True)
    notes = Column(Text, nullable=True)
    output_preview = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    document = relationship("Document", back_populates="llm_evaluations")
