import re
from collections import Counter
from typing import Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.tokenize import sent_tokenize, word_tokenize

    NLTK_AVAILABLE = True
except Exception:
    NLTK_AVAILABLE = False


RISK_KEYWORDS = [
    "uncertainty",
    "litigation",
    "decline",
    "loss",
    "debt",
    "inflation",
    "regulation",
    "impairment",
    "volatility",
    "cybersecurity",
    "supply chain",
    "default",
    "liquidity",
    "revenue pressure",
    "macroeconomic",
    "restructuring",
]

FALLBACK_STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "and",
    "or",
    "to",
    "of",
    "in",
    "for",
    "on",
    "with",
    "as",
    "by",
    "that",
    "this",
    "it",
    "at",
    "from",
    "be",
}

POSITIVE_WORDS = {
    "growth",
    "strong",
    "improved",
    "improvement",
    "profit",
    "record",
    "momentum",
    "positive",
    "opportunity",
    "resilient",
}

NEGATIVE_WORDS = {
    "decline",
    "loss",
    "pressure",
    "risk",
    "litigation",
    "uncertain",
    "volatility",
    "impairment",
    "default",
    "headwind",
    "disruption",
}


def _ensure_nltk_resource(resource_name: str, download_name: str) -> None:
    if not NLTK_AVAILABLE:
        return
    try:
        nltk.data.find(resource_name)
    except Exception:
        # Keep startup offline-friendly. We skip downloads and rely on
        # fallback tokenizers/stopwords when corpora are not available.
        _ = download_name


if NLTK_AVAILABLE:
    _ensure_nltk_resource("tokenizers/punkt", "punkt")
    _ensure_nltk_resource("corpora/stopwords", "stopwords")
    _ensure_nltk_resource("corpora/wordnet", "wordnet")


def safe_sentence_tokenize(text: str) -> List[str]:
    if not text:
        return []
    if NLTK_AVAILABLE:
        try:
            return [s.strip() for s in sent_tokenize(text) if s.strip()]
        except Exception:
            pass
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def safe_word_tokenize(text: str) -> List[str]:
    if not text:
        return []
    if NLTK_AVAILABLE:
        try:
            return [w for w in word_tokenize(text)]
        except Exception:
            pass
    return re.findall(r"[A-Za-z0-9']+", text)


def get_stopwords() -> set:
    if NLTK_AVAILABLE:
        try:
            return set(stopwords.words("english"))
        except Exception:
            return set(FALLBACK_STOPWORDS)
    return set(FALLBACK_STOPWORDS)


def clean_text(text: str, lowercase: bool = True, lemmatize: bool = True) -> str:
    if not text:
        return ""

    content = text
    content = re.sub(r"\s+", " ", content)
    content = re.sub(r"[^A-Za-z0-9\s\-.,:;()']", " ", content)

    if lowercase:
        content = content.lower()

    tokens = safe_word_tokenize(content)
    stop_words = get_stopwords()

    normalized: List[str] = []
    use_lemmatizer = False
    lemmatizer = None
    if NLTK_AVAILABLE and lemmatize:
        lemmatizer = WordNetLemmatizer()
        try:
            lemmatizer.lemmatize("testing")
            use_lemmatizer = True
        except Exception:
            use_lemmatizer = False

    if use_lemmatizer and lemmatizer is not None:
        for token in tokens:
            t = token.lower()
            if t in stop_words or len(t) <= 1:
                continue
            normalized.append(lemmatizer.lemmatize(t))
    elif NLTK_AVAILABLE:
        stemmer = PorterStemmer()
        for token in tokens:
            t = token.lower()
            if t in stop_words or len(t) <= 1:
                continue
            normalized.append(stemmer.stem(t))
    else:
        for token in tokens:
            t = token.lower()
            if t in stop_words or len(t) <= 1:
                continue
            normalized.append(t)

    return " ".join(normalized)


def speaker_segmentation(raw_text: str) -> List[Dict[str, str]]:
    """
    Segment transcripts using simple speaker-tag patterns like:
    "CEO: text", "Operator: text".
    """
    segments: List[Dict[str, str]] = []
    if not raw_text:
        return segments

    pattern = re.compile(r"(?:^|\n)([A-Z][A-Za-z .\-]{1,40}):\s", re.MULTILINE)
    matches = list(pattern.finditer(raw_text))

    if not matches:
        return [{"speaker": "Unknown", "text": raw_text.strip()}]

    for i, match in enumerate(matches):
        speaker = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)
        snippet = raw_text[start:end].strip()
        if snippet:
            segments.append({"speaker": speaker, "text": snippet})

    return segments or [{"speaker": "Unknown", "text": raw_text.strip()}]


def split_text_into_chunks(text: str, max_words: int = 120) -> List[Dict[str, object]]:
    words = safe_word_tokenize(text)
    if not words:
        return []

    chunks: List[Dict[str, object]] = []
    for idx in range(0, len(words), max_words):
        block = words[idx : idx + max_words]
        chunks.append(
            {
                "chunk_index": len(chunks),
                "text": " ".join(block),
                "token_count": len(block),
            }
        )
    return chunks


def tfidf_top_terms(texts: List[str], top_n: int = 15) -> List[str]:
    corpus = [t for t in texts if t and t.strip()]
    if not corpus:
        return []

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus)
    importance = matrix.sum(axis=0).A1
    features = vectorizer.get_feature_names_out()

    top_idx = importance.argsort()[::-1][:top_n]
    return [features[i] for i in top_idx]


def count_risk_keywords(text: str) -> Dict[str, int]:
    lowered = text.lower()
    counts: Dict[str, int] = {}
    for keyword in RISK_KEYWORDS:
        counts[keyword] = lowered.count(keyword)
    return counts


def sentiment_score(text: str) -> Tuple[float, str]:
    tokens = [t.lower() for t in safe_word_tokenize(text)]
    if not tokens:
        return 0.0, "Neutral"

    counter = Counter(tokens)
    pos = sum(counter[w] for w in POSITIVE_WORDS)
    neg = sum(counter[w] for w in NEGATIVE_WORDS)
    score = (pos - neg) / max(len(tokens), 1)

    if score > 0.01:
        label = "Positive"
    elif score < -0.01:
        label = "Negative"
    else:
        label = "Neutral"

    return float(round(score, 4)), label
