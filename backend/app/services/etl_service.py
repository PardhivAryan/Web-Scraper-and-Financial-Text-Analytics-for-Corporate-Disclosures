from __future__ import annotations

from typing import Dict

from sqlalchemy.orm import Session

from app import crud, models
from app.utils.text_utils import clean_text, split_text_into_chunks


def run_etl_for_document(db: Session, document: models.Document) -> Dict[str, object]:
    cleaned = clean_text(document.raw_text)
    chunks = split_text_into_chunks(cleaned, max_words=120)

    document.cleaned_text = cleaned
    document.processing_status = models.ProcessingStatus.RAW.value
    db.commit()

    chunk_rows = crud.replace_document_chunks(db, document_id=document.id, chunks=chunks)

    return {
        "cleaned_text": cleaned,
        "chunk_count": len(chunk_rows),
    }
