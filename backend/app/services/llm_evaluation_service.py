from __future__ import annotations

import json
import re
import time
from statistics import mean
from typing import Dict, List, Optional, Tuple

import requests
from sqlalchemy.orm import Session

from app import crud, models
from app.config import settings
from app.services.summarization_service import extractive_summary, provider_configured
from app.utils.text_utils import count_risk_keywords, safe_sentence_tokenize, sentiment_score, tfidf_top_terms


PROVIDERS = ["OpenAI", "Kimi", "Ollama"]
POSITIVE_CUES = {"growth", "improvement", "improved", "strong", "opportunity", "expansion", "momentum", "profit"}
ACTION_CUES = ("will", "plan", "expect", "expects", "target", "focus", "continue", "intend", "aim")


def _provider_model(provider: str) -> str:
    normalized = provider.lower()
    if normalized == "openai":
        return settings.openai_model
    if normalized == "kimi":
        return settings.kimi_model
    if normalized == "ollama":
        return settings.ollama_model
    return "unknown-model"


def _provider_base_url(provider: str) -> str:
    normalized = provider.lower()
    if normalized == "openai":
        return settings.openai_base_url
    if normalized == "kimi":
        return settings.kimi_base_url
    if normalized == "ollama":
        return settings.ollama_base_url
    return ""


def _provider_api_key(provider: str) -> str:
    normalized = provider.lower()
    if normalized == "openai":
        return settings.openai_api_key
    if normalized == "kimi":
        return settings.kimi_api_key
    return ""


def _build_prompt(source_text: str) -> Tuple[str, str]:
    system_prompt = (
        "You are a financial disclosure analyst. "
        "Return strict JSON only with no markdown or code fences."
    )
    user_prompt = (
        "Analyze the disclosure text and return JSON with EXACT keys:\n"
        "{\n"
        '  "summary": "<120-220 word concise summary>",\n'
        '  "sentiment_label": "Positive|Neutral|Negative",\n'
        '  "risk_level": "Low|Medium|High",\n'
        '  "key_risks": ["..."],\n'
        '  "key_opportunities": ["..."],\n'
        '  "material_entities": ["..."],\n'
        '  "action_items": ["..."]\n'
        "}\n"
        "Use only information grounded in the provided text.\n"
        "DISCLOSURE_TEXT:\n"
        f"{source_text}"
    )
    return system_prompt, user_prompt


def _extract_content_from_openai_like(payload: Dict[str, object]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content") if isinstance(message, dict) else ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
        return " ".join(parts).strip()
    return str(content or "").strip()


def _call_openai_compatible(
    *,
    base_url: str,
    api_key: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: int,
) -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    base_payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }

    response = requests.post(
        url,
        headers=headers,
        json={**base_payload, "response_format": {"type": "json_object"}},
        timeout=timeout_seconds,
    )
    if response.status_code >= 400:
        # Retry once without response_format for compatibility.
        response = requests.post(url, headers=headers, json=base_payload, timeout=timeout_seconds)
    response.raise_for_status()
    content = _extract_content_from_openai_like(response.json())
    if not content:
        raise ValueError("Provider returned empty content")
    return content


def _call_ollama(
    *,
    base_url: str,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: int,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2},
    }
    response = requests.post(url, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    data = response.json()
    message = data.get("message", {}) if isinstance(data, dict) else {}
    content = message.get("content", "") if isinstance(message, dict) else ""
    content = str(content or "").strip()
    if not content:
        raise ValueError("Ollama returned empty content")
    return content


def _first_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _parse_json_payload(text: str) -> Dict[str, object]:
    content = (text or "").strip()
    if not content:
        return {}

    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content).strip()

    for candidate in [content, _first_json_object(content)]:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


def _normalize_sentiment(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw.startswith("pos"):
        return "Positive"
    if raw.startswith("neg"):
        return "Negative"
    return "Neutral"


def _normalize_risk(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw.startswith("h"):
        return "High"
    if raw.startswith("m"):
        return "Medium"
    return "Low"


def _normalize_list(value: object, max_items: int) -> List[str]:
    items: List[str] = []
    if isinstance(value, str):
        items = [token.strip(" -\t\r\n") for token in re.split(r"[,\n;]+", value) if token.strip(" -\t\r\n")]
    elif isinstance(value, list):
        for token in value:
            text = str(token or "").strip()
            if text:
                items.append(text)

    deduped: List[str] = []
    seen = set()
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
        if len(deduped) >= max_items:
            break
    return deduped


def _risk_level_from_keyword_density(source_text: str) -> str:
    counts = count_risk_keywords(source_text)
    density = sum(counts.values()) / max(1, len(source_text.split()))
    if density >= 0.08:
        return "High"
    if density >= 0.03:
        return "Medium"
    return "Low"


def _heuristic_extraction(source_text: str, summary_text: str, top_keywords: List[str]) -> Dict[str, object]:
    clean_summary = (summary_text or "").strip()
    if not clean_summary:
        clean_summary = (extractive_summary(source_text).get("summary") or "").strip()

    score, sentiment = sentiment_score(clean_summary or source_text)
    _ = score
    risk_counts = count_risk_keywords(source_text)
    key_risks = [k for k, v in sorted(risk_counts.items(), key=lambda kv: kv[1], reverse=True) if v > 0][:5]
    if not key_risks:
        key_risks = [k for k in top_keywords if any(r in k for r in ("risk", "debt", "loss", "regulation"))][:5]

    source_tokens = re.findall(r"[A-Za-z]+", source_text.lower())
    token_set = set(source_tokens)
    key_opportunities = [kw for kw in top_keywords if kw.lower() in token_set and any(c in kw.lower() for c in POSITIVE_CUES)][:5]
    if not key_opportunities:
        key_opportunities = [kw for kw in top_keywords if kw.lower() not in {r.lower() for r in key_risks}][:5]

    entities_raw = re.findall(r"\b[A-Z][A-Za-z0-9&.\-]{1,}(?:\s+[A-Z][A-Za-z0-9&.\-]{1,}){0,2}\b", source_text[:6000])
    entities: List[str] = []
    banned = {"The", "And", "For", "Inc", "Ltd", "Form", "Report", "Commission", "United States"}
    for ent in entities_raw:
        if ent in banned:
            continue
        if ent not in entities:
            entities.append(ent)
        if len(entities) >= 8:
            break

    action_items: List[str] = []
    for sentence in safe_sentence_tokenize(clean_summary):
        lowered = sentence.lower()
        if any(cue in lowered for cue in ACTION_CUES):
            action_items.append(sentence.strip())
        if len(action_items) >= 5:
            break

    return {
        "summary": clean_summary,
        "sentiment_label": sentiment,
        "risk_level": _risk_level_from_keyword_density(source_text),
        "key_risks": key_risks,
        "key_opportunities": key_opportunities,
        "material_entities": entities,
        "action_items": action_items,
    }


def _normalize_extraction(raw_payload: Dict[str, object], source_text: str, fallback_summary: str, top_keywords: List[str]) -> Dict[str, object]:
    summary = str(raw_payload.get("summary") or fallback_summary or "").strip()
    sentiment = _normalize_sentiment(raw_payload.get("sentiment_label") or raw_payload.get("sentiment"))
    risk = _normalize_risk(raw_payload.get("risk_level") or raw_payload.get("risk"))
    key_risks = _normalize_list(raw_payload.get("key_risks"), 5)
    key_opps = _normalize_list(raw_payload.get("key_opportunities"), 5)
    entities = _normalize_list(raw_payload.get("material_entities"), 8)
    actions = _normalize_list(raw_payload.get("action_items"), 5)

    normalized = {
        "summary": summary,
        "sentiment_label": sentiment,
        "risk_level": risk,
        "key_risks": key_risks,
        "key_opportunities": key_opps,
        "material_entities": entities,
        "action_items": actions,
    }
    if summary and sentiment and risk:
        return normalized
    return _heuristic_extraction(source_text, summary or fallback_summary, top_keywords)


def _word_token_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _jaccard_similarity(left: set, right: set) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _list_overlap_score(left: List[str], right: List[str]) -> float:
    left_set = {item.strip().lower() for item in left if item.strip()}
    right_set = {item.strip().lower() for item in right if item.strip()}
    return _jaccard_similarity(left_set, right_set)


def _compute_quality_score(summary_text: str, extraction: Dict[str, object], source_text: str, top_keywords: List[str]) -> float:
    summary_tokens = _word_token_set(summary_text)
    source_tokens = _word_token_set(source_text)
    if not summary_tokens:
        return 0.0

    keyword_hits = 0
    for keyword in top_keywords:
        kw_tokens = _word_token_set(keyword)
        if kw_tokens and kw_tokens.issubset(summary_tokens):
            keyword_hits += 1
    keyword_coverage = keyword_hits / max(1, len(top_keywords))

    faithfulness = len(summary_tokens & source_tokens) / max(1, len(summary_tokens))

    completeness_checks = [
        bool(extraction.get("summary")),
        bool(extraction.get("sentiment_label")),
        bool(extraction.get("risk_level")),
        len(extraction.get("key_risks", [])) > 0,
        len(extraction.get("key_opportunities", [])) > 0,
        len(extraction.get("material_entities", [])) > 0,
        len(extraction.get("action_items", [])) > 0,
    ]
    completeness = sum(1.0 if item else 0.0 for item in completeness_checks) / len(completeness_checks)

    word_count = len(summary_text.split())
    if 90 <= word_count <= 260:
        length_score = 1.0
    else:
        length_score = max(0.0, 1.0 - abs(word_count - 170) / 170)

    score = (0.35 * keyword_coverage) + (0.35 * faithfulness) + (0.20 * completeness) + (0.10 * length_score)
    return round(max(0.0, min(1.0, score)), 3)


def _compute_consistency_score(primary: Dict[str, object], secondary: Dict[str, object]) -> float:
    summary_similarity = _jaccard_similarity(_word_token_set(str(primary.get("summary", ""))), _word_token_set(str(secondary.get("summary", ""))))
    extraction_similarity_parts = [
        1.0 if primary.get("sentiment_label") == secondary.get("sentiment_label") else 0.0,
        1.0 if primary.get("risk_level") == secondary.get("risk_level") else 0.0,
        _list_overlap_score(primary.get("key_risks", []), secondary.get("key_risks", [])),
        _list_overlap_score(primary.get("key_opportunities", []), secondary.get("key_opportunities", [])),
        _list_overlap_score(primary.get("material_entities", []), secondary.get("material_entities", [])),
        _list_overlap_score(primary.get("action_items", []), secondary.get("action_items", [])),
    ]
    extraction_similarity = mean(extraction_similarity_parts) if extraction_similarity_parts else 0.0
    score = (0.6 * summary_similarity) + (0.4 * extraction_similarity)
    return round(max(0.0, min(1.0, score)), 3)


def _estimate_cost(provider: str, source_text: str, summary_text: str, configured: bool) -> str:
    if not configured:
        return "N/A"
    if provider.lower() == "ollama":
        return "Local runtime only"

    prompt_tokens = max(1, len(source_text) // 4)
    output_tokens = max(1, len(summary_text) // 4)

    if provider.lower() == "openai":
        usd = (prompt_tokens / 1000.0) * 0.0003 + (output_tokens / 1000.0) * 0.0012
    else:
        usd = (prompt_tokens / 1000.0) * 0.0002 + (output_tokens / 1000.0) * 0.0006

    return f"${usd:.4f}/est-call"


def _run_provider_once(provider: str, source_text: str, timeout_seconds: int) -> Dict[str, object]:
    base_url = _provider_base_url(provider)
    model_name = _provider_model(provider)
    api_key = _provider_api_key(provider)
    system_prompt, user_prompt = _build_prompt(source_text)

    if provider.lower() == "ollama":
        raw = _call_ollama(
            base_url=base_url,
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_seconds=timeout_seconds,
        )
    else:
        raw = _call_openai_compatible(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_seconds=timeout_seconds,
        )
    return _parse_json_payload(raw)


def evaluate_llm_providers(db: Session, document: models.Document) -> List[models.LLMEvaluationResult]:
    source_text = (document.raw_text or document.cleaned_text or "").strip()
    if not source_text:
        raise ValueError("Document has no text available for summarization.")

    # Keep only the latest run in history: once a new document is summarized,
    # prior summary-evaluation records are removed.
    crud.clear_llm_evaluations(db)

    source_excerpt = source_text[: settings.llm_max_source_chars]
    base_summary = extractive_summary(source_excerpt)
    baseline_summary_text = str(base_summary.get("summary") or "").strip()
    top_keywords = list(base_summary.get("keywords") or tfidf_top_terms([source_excerpt], top_n=8))

    run_payloads: List[Dict[str, object]] = []

    for provider in PROVIDERS:
        started = time.perf_counter()
        configured = provider_configured(provider)
        model_name = _provider_model(provider)

        extraction_primary = _heuristic_extraction(source_excerpt, baseline_summary_text, top_keywords)
        extraction_secondary = dict(extraction_primary)
        mode = "fallback"
        failure_reason = ""

        if configured:
            try:
                first_payload = _run_provider_once(provider, source_excerpt, settings.llm_timeout_seconds)
                extraction_primary = _normalize_extraction(first_payload, source_excerpt, baseline_summary_text, top_keywords)

                if settings.llm_consistency_runs > 1:
                    try:
                        second_payload = _run_provider_once(provider, source_excerpt, settings.llm_timeout_seconds)
                        extraction_secondary = _normalize_extraction(
                            second_payload,
                            source_excerpt,
                            extraction_primary["summary"],
                            top_keywords,
                        )
                    except Exception:
                        extraction_secondary = dict(extraction_primary)
                else:
                    extraction_secondary = dict(extraction_primary)

                mode = "live"
            except Exception as exc:
                failure_reason = str(exc)

        summary_text = str(extraction_primary.get("summary") or baseline_summary_text).strip()
        extraction_primary["summary"] = summary_text
        extraction_secondary["summary"] = str(extraction_secondary.get("summary") or summary_text).strip()

        quality_score = _compute_quality_score(summary_text, extraction_primary, source_excerpt, top_keywords)
        self_consistency = _compute_consistency_score(extraction_primary, extraction_secondary)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        cost_estimate = _estimate_cost(provider, source_excerpt, summary_text, configured and mode == "live")

        if mode == "live":
            note_header = (
                "Provider response received. Quality and consistency were measured from source coverage, "
                "structure completeness, and repeat-run stability."
            )
        elif configured:
            note_header = (
                "Provider configured, but live call failed. Local extraction fallback was used for this run."
            )
        else:
            note_header = "Provider not configured. Local extraction fallback was used."

        if failure_reason:
            note_header = f"{note_header} Failure reason: {failure_reason[:220]}"

        notes = f"{note_header}\nEXTRACTION_JSON:{json.dumps(extraction_primary, ensure_ascii=False)}"

        run_payloads.append(
            {
                "provider_name": provider,
                "model_name": model_name,
                "summary_quality_score": quality_score,
                "self_consistency": self_consistency,
                "latency_ms": latency_ms,
                "cost_estimate": cost_estimate,
                "notes": notes,
                "output_preview": summary_text,
                "summary_text": summary_text,
                "extraction_primary": extraction_primary,
            }
        )

    # Blend self-consistency with cross-provider agreement.
    for payload in run_payloads:
        peer_scores = []
        for peer in run_payloads:
            if peer is payload:
                continue
            peer_score = _compute_consistency_score(
                payload["extraction_primary"],  # type: ignore[arg-type]
                peer["extraction_primary"],  # type: ignore[arg-type]
            )
            peer_scores.append(peer_score)

        peer_consistency = mean(peer_scores) if peer_scores else float(payload["self_consistency"])
        combined_consistency = (0.7 * float(payload["self_consistency"])) + (0.3 * peer_consistency)
        payload["consistency_score"] = round(max(0.0, min(1.0, combined_consistency)), 3)

    results: List[models.LLMEvaluationResult] = []
    for payload in run_payloads:
        row = crud.create_llm_evaluation(
            db,
            document_id=document.id,
            provider_name=str(payload["provider_name"]),
            model_name=str(payload["model_name"]),
            summary_quality_score=float(payload["summary_quality_score"]),
            consistency_score=float(payload["consistency_score"]),
            latency_ms=float(payload["latency_ms"]),
            cost_estimate=str(payload["cost_estimate"]),
            notes=str(payload["notes"]),
            output_preview=str(payload["output_preview"]),
        )
        results.append(row)

    return results
