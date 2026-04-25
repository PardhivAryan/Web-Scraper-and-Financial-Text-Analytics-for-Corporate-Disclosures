from __future__ import annotations

from collections import Counter
from typing import Dict, List

from sqlalchemy.orm import Session

from app import crud, models
from app.config import settings
from app.utils.text_utils import safe_sentence_tokenize, safe_word_tokenize


def extractive_summary(text: str, max_sentences: int = 3) -> Dict[str, object]:
    sentences = safe_sentence_tokenize(text)
    if not sentences:
        return {"summary": "", "top_sentences": [], "keywords": []}

    words = [w.lower() for w in safe_word_tokenize(text) if len(w) > 2]
    freqs = Counter(words)

    sentence_scores: List[tuple] = []
    for sentence in sentences:
        score = 0
        sentence_tokens = [w.lower() for w in safe_word_tokenize(sentence)]
        for token in sentence_tokens:
            score += freqs.get(token, 0)
        sentence_scores.append((score, sentence))

    top_sentences = [s for _, s in sorted(sentence_scores, key=lambda x: x[0], reverse=True)[:max_sentences]]
    top_keywords = [w for w, _ in freqs.most_common(8)]

    # Preserve original order for readability.
    ordered = [s for s in sentences if s in top_sentences]
    summary = " ".join(ordered)

    return {
        "summary": summary,
        "top_sentences": ordered,
        "keywords": top_keywords,
    }


def provider_configured(provider: str) -> bool:
    normalized = provider.strip().lower()
    if normalized == "openai":
        return bool(settings.openai_api_key)
    if normalized == "kimi":
        return bool(settings.kimi_api_key)
    if normalized == "ollama":
        return bool(settings.ollama_base_url)
    return True


def summarize_document(db: Session, document: models.Document) -> models.Summary:
    source_text = document.raw_text if document.raw_text else (document.cleaned_text or "")
    result = extractive_summary(source_text)

    extraction = {
        "keywords": result["keywords"],
        "method": "frequency-based-extractive",
    }

    return crud.upsert_summary(
        db,
        document_id=document.id,
        provider="local-extractive",
        model_name="frequency-based",
        summary_text=result["summary"],
        extraction_json=extraction,
    )
