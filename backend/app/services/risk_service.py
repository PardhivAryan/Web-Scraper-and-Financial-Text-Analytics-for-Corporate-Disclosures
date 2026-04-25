from __future__ import annotations

from typing import Dict, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sqlalchemy.orm import Session

from app import crud, models
from app.utils.text_utils import count_risk_keywords


METHOD = "keyword+tfidf"


def _score_to_level(score: float) -> str:
    if score >= 0.08:
        return "High"
    if score >= 0.03:
        return "Medium"
    return "Low"


def _train_optional_logistic_model(
    db: Session,
) -> Tuple[Optional[TfidfVectorizer], Optional[LogisticRegression]]:
    docs = db.query(models.Document).filter(models.Document.cleaned_text.is_not(None)).all()
    if len(docs) < 8:
        return None, None

    texts = []
    labels = []
    for d in docs:
        text = d.cleaned_text or ""
        texts.append(text)
        counts = sum(count_risk_keywords(text).values())
        labels.append(1 if counts >= 3 else 0)

    if len(set(labels)) < 2:
        return None, None

    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english")
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=400)
    clf.fit(X, labels)
    return vec, clf


def run_risk_analysis(db: Session, document: models.Document, model_option: str = "keyword") -> models.RiskAnalysisResult:
    text = document.cleaned_text or document.raw_text
    keyword_counts = count_risk_keywords(text)
    keyword_hits = sum(keyword_counts.values())
    token_count = max(1, len(text.split()))
    keyword_score = keyword_hits / token_count

    tfidf_adjustment = 0.0
    if model_option.lower() == "logistic":
        vectorizer, classifier = _train_optional_logistic_model(db)
        if vectorizer is not None and classifier is not None:
            prob = classifier.predict_proba(vectorizer.transform([text]))[0][1]
            tfidf_adjustment = 0.2 * float(prob)

    risk_score = round(keyword_score + tfidf_adjustment, 4)
    risk_level = _score_to_level(risk_score)

    return crud.upsert_risk_result(
        db,
        document_id=document.id,
        risk_score=risk_score,
        risk_level=risk_level,
        keyword_counts_json=keyword_counts,
        method=METHOD,
    )
