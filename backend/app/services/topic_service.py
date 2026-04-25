from __future__ import annotations

from typing import Dict, List

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy.orm import Session

from app import crud, models


TOPIC_KEYWORD_MAP: Dict[str, List[str]] = {
    "Revenue and Growth": ["revenue", "growth", "margin", "profit", "sales", "guidance"],
    "Risk and Uncertainty": ["risk", "uncertainty", "decline", "loss", "volatility"],
    "Legal and Compliance": ["litigation", "regulation", "compliance", "legal"],
    "Operations and Supply Chain": ["operations", "supply", "inventory", "logistics", "chain"],
    "Market Conditions": ["market", "inflation", "macroeconomic", "demand"],
    "Technology and Cybersecurity": ["technology", "cybersecurity", "cloud", "security"],
}


def _map_keywords_to_topic(keywords: List[str]) -> str:
    best_topic = "Market Conditions"
    best_score = -1
    keyword_text = " ".join(keywords).lower()

    for topic, topic_keywords in TOPIC_KEYWORD_MAP.items():
        score = sum(1 for k in topic_keywords if k in keyword_text)
        if score > best_score:
            best_score = score
            best_topic = topic

    return best_topic


def run_topic_modeling(db: Session, document: models.Document) -> List[models.TopicResult]:
    docs = db.query(models.Document).filter(models.Document.cleaned_text.is_not(None)).all()
    corpus = [d.cleaned_text for d in docs if d.cleaned_text]

    if len(corpus) < 2:
        simple_keywords = (document.cleaned_text or document.raw_text).split()[:6]
        topics = [
            {
                "topic_name": _map_keywords_to_topic(simple_keywords),
                "top_keywords": simple_keywords,
                "topic_score": 0.5,
            }
        ]
        return crud.replace_topics(db, document_id=document.id, topics=topics, model_name="tfidf-kmeans")

    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(corpus)
    feature_names = vectorizer.get_feature_names_out()

    n_clusters = min(6, max(2, len(corpus) // 2))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(X)

    doc_text = document.cleaned_text or document.raw_text
    doc_vec = vectorizer.transform([doc_text])
    cluster_id = int(kmeans.predict(doc_vec)[0])

    centroid = kmeans.cluster_centers_[cluster_id]
    top_idx = centroid.argsort()[::-1][:8]
    top_keywords = [feature_names[i] for i in top_idx]

    primary_topic = _map_keywords_to_topic(top_keywords)
    topic_records = [
        {
            "topic_name": primary_topic,
            "top_keywords": top_keywords[:5],
            "topic_score": 0.78,
        }
    ]

    # Add a secondary rule-based topic when risk/legal terms are present.
    if any(term in doc_text.lower() for term in ["litigation", "regulation", "risk", "uncertainty"]):
        topic_records.append(
            {
                "topic_name": "Risk and Uncertainty",
                "top_keywords": [kw for kw in top_keywords if any(x in kw for x in ["risk", "uncertainty", "volatility"])]
                or ["risk", "uncertainty", "volatility"],
                "topic_score": 0.66,
            }
        )

    if any(term in doc_text.lower() for term in ["cybersecurity", "cloud", "technology"]):
        topic_records.append(
            {
                "topic_name": "Technology and Cybersecurity",
                "top_keywords": [kw for kw in top_keywords if any(x in kw for x in ["cyber", "cloud", "technology"])]
                or ["technology", "cybersecurity", "cloud"],
                "topic_score": 0.62,
            }
        )

    topic_records = topic_records[:3]
    return crud.replace_topics(db, document_id=document.id, topics=topic_records, model_name="tfidf-kmeans")
