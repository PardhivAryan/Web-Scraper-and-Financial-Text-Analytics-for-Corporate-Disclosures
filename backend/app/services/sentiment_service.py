from __future__ import annotations

from typing import Dict, List

from sqlalchemy.orm import Session

from app import crud, models
from app.utils.text_utils import sentiment_score


METHOD = "lexicon-rule-based"


def run_sentiment_analysis(db: Session, document: models.Document) -> Dict[str, object]:
    text = document.cleaned_text or document.raw_text
    score, label = sentiment_score(text)

    doc_result = crud.upsert_document_sentiment(
        db,
        document_id=document.id,
        sentiment_label=label,
        sentiment_score=score,
        method=METHOD,
    )

    chunk_items: List[Dict[str, object]] = []
    for chunk in document.chunks:
        c_score, c_label = sentiment_score(chunk.text)
        chunk_items.append(
            {
                "chunk_id": chunk.id,
                "sentiment_label": c_label,
                "sentiment_score": c_score,
            }
        )

    chunk_results = crud.replace_chunk_sentiments(
        db,
        document_id=document.id,
        items=chunk_items,
        method=METHOD,
    )

    return {
        "document_result": doc_result,
        "chunk_results": chunk_results,
    }
