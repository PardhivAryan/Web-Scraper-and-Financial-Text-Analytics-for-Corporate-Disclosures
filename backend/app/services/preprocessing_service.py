from __future__ import annotations

from typing import Dict

from sqlalchemy.orm import Session

from app import crud, models
from app.utils.text_utils import (
    clean_text,
    count_risk_keywords,
    safe_sentence_tokenize,
    safe_word_tokenize,
    speaker_segmentation,
    tfidf_top_terms,
)


def run_preprocessing(db: Session, document: models.Document) -> models.PreprocessingResult:
    cleaned = document.cleaned_text or clean_text(document.raw_text)
    document.cleaned_text = cleaned

    speaker_segments = []
    if document.document_type == models.DocumentType.EARNINGS_CALL.value:
        speaker_segments = speaker_segmentation(document.raw_text)

    tokens = safe_word_tokenize(cleaned)
    sentences = safe_sentence_tokenize(document.raw_text)
    risk_counts = count_risk_keywords(cleaned)
    top_terms = tfidf_top_terms([cleaned], top_n=15)

    metadata: Dict[str, object] = {
        "speaker_segmentation": bool(speaker_segments),
        "text_cleaning": True,
        "lowercase": True,
        "stopword_removal": True,
        "lemmatization_or_stemming": True,
        "sentence_tokenization": True,
        "word_tokenization": True,
        "feature_extraction": ["tfidf", "risk-keyword-features"],
    }

    row = crud.upsert_preprocessing_result(
        db,
        document_id=document.id,
        metadata_json=metadata,
        speaker_segments_json=speaker_segments,
        token_count=len(tokens),
        sentence_count=len(sentences),
        tfidf_top_terms_json=top_terms,
        risk_keyword_counts_json=risk_counts,
    )

    db.commit()
    return row
