from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from app.config import settings


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0 Safari/537.36"
)

JSON_KEY_HINTS = {
    "transcript",
    "disclosure",
    "report",
    "filing",
    "content",
    "body",
    "text",
    "description",
    "summary",
    "prepared",
    "remarks",
    "qa",
    "qna",
    "management",
    "outlook",
    "risk",
    "regulation",
    "financial",
    "revenue",
    "operations",
}

NOISE_PATTERNS = [
    "cookie policy",
    "privacy policy",
    "accept all cookies",
    "all rights reserved",
    "javascript is required",
]


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _is_meaningful_text(text: str, *, min_chars: int = 80, min_words: int = 12) -> bool:
    normalized = _normalize_space(text)
    if len(normalized) < min_chars:
        return False

    words = re.findall(r"[A-Za-z]{2,}", normalized)
    if len(words) < min_words:
        return False

    lowered = normalized.lower()
    noise_hits = sum(lowered.count(pattern) for pattern in NOISE_PATTERNS)
    if noise_hits >= 2:
        return False
    return True


def _dedupe_keep_order(values: Iterable[str]) -> List[str]:
    seen: Set[str] = set()
    deduped: List[str] = []
    for raw in values:
        value = _normalize_space(raw)
        if not value:
            continue
        key = value[:400]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(value)
    return deduped


def _extract_title_from_soup(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return _normalize_space(soup.title.string)

    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content"):
        return _normalize_space(str(og_title.get("content")))

    h1 = soup.find("h1")
    if h1:
        return _normalize_space(h1.get_text(" "))

    return ""


def _extract_text_from_dom(soup: BeautifulSoup) -> Tuple[List[str], str]:
    candidate_selectors = [
        "article",
        "main",
        "section",
        "div[class*='transcript']",
        "div[class*='earning']",
        "div[class*='disclosure']",
        "div[class*='report']",
        "div[class*='filing']",
        "div[id*='transcript']",
        "div[id*='content']",
        "div[id*='report']",
    ]

    chunks: List[str] = []
    for selector in candidate_selectors:
        for node in soup.select(selector)[:40]:
            text = _normalize_space(node.get_text(" "))
            if _is_meaningful_text(text, min_chars=120, min_words=18):
                chunks.append(text)

    # Global fallback text extraction after removing obvious noise blocks.
    soup_copy = BeautifulSoup(str(soup), "html.parser")
    for tag in soup_copy(["script", "style", "noscript", "header", "footer", "svg", "iframe"]):
        tag.extract()
    fallback_text = _normalize_space(" ".join(soup_copy.stripped_strings))

    if _is_meaningful_text(fallback_text, min_chars=280, min_words=45):
        chunks.append(fallback_text)

    return _dedupe_keep_order(chunks), fallback_text


def _collect_json_text(node: Any, path: str = "") -> List[str]:
    results: List[str] = []

    if isinstance(node, dict):
        for key, value in node.items():
            key_path = f"{path}.{key}" if path else str(key)
            results.extend(_collect_json_text(value, key_path))
        return results

    if isinstance(node, list):
        for item in node:
            results.extend(_collect_json_text(item, path))
        return results

    if not isinstance(node, str):
        return results

    text = _normalize_space(node)
    lowered_path = path.lower()
    key_hint = any(token in lowered_path for token in JSON_KEY_HINTS)

    if key_hint and len(text) >= 40:
        results.append(text)
    elif _is_meaningful_text(text):
        results.append(text)

    return results


def _json_candidates_from_script(script_text: str) -> List[str]:
    candidates: List[str] = []
    content = script_text.strip()
    if not content:
        return candidates

    candidates.append(content)

    # Common assignments like window.__NEXT_DATA__ = {...};
    if "=" in content and ("{" in content or "[" in content):
        start_obj = content.find("{")
        end_obj = content.rfind("}")
        if start_obj != -1 and end_obj > start_obj:
            candidates.append(content[start_obj : end_obj + 1])

        start_arr = content.find("[")
        end_arr = content.rfind("]")
        if start_arr != -1 and end_arr > start_arr:
            candidates.append(content[start_arr : end_arr + 1])

    return _dedupe_keep_order(candidates)


def _extract_embedded_json_text(soup: BeautifulSoup) -> List[str]:
    chunks: List[str] = []

    for script in soup.find_all("script"):
        script_type = (script.get("type") or "").lower()
        script_id = (script.get("id") or "").lower()
        raw = script.string or script.get_text("\n", strip=True)
        if not raw:
            continue

        should_parse = (
            "json" in script_type
            or script_id in {"__next_data__", "__nuxt_data__", "__apollo_state__"}
            or "__next_data__" in raw.lower()
            or "__apollo_state__" in raw.lower()
            or "window.__" in raw
        )
        if not should_parse:
            continue

        if len(raw) > 2_000_000:
            continue

        for candidate in _json_candidates_from_script(raw):
            try:
                payload = json.loads(candidate)
            except Exception:
                continue
            chunks.extend(_collect_json_text(payload))

    return _dedupe_keep_order(chunks)


def _same_or_subdomain(base_host: str, candidate_host: str) -> bool:
    if not candidate_host:
        return True
    base = (base_host or "").lower()
    candidate = candidate_host.lower()
    return candidate == base or candidate.endswith(f".{base}")


def _discover_api_candidates(soup: BeautifulSoup, source_url: str) -> List[str]:
    candidates: Set[str] = set()
    parsed = urlparse(source_url)
    base_host = parsed.hostname or ""

    def add_candidate(url: str) -> None:
        if not url:
            return
        absolute = urljoin(source_url, url)
        p = urlparse(absolute)
        if p.scheme not in {"http", "https"}:
            return
        if not _same_or_subdomain(base_host, p.hostname or ""):
            return
        candidates.add(absolute)

    for link in soup.find_all("link"):
        href = link.get("href")
        rel_tokens = " ".join(link.get("rel") or []).lower()
        link_type = (link.get("type") or "").lower()
        if href and ("json" in rel_tokens or "json" in link_type):
            add_candidate(str(href))

    for node in soup.find_all(attrs=True):
        for attr in ["data-api", "data-endpoint", "data-url", "data-src"]:
            value = node.get(attr)
            if value and isinstance(value, str) and ("/api/" in value or "graphql" in value or "wp-json" in value):
                add_candidate(value)

    regex_patterns = [
        r"https?://[^\"'\s]+(?:/api/|/graphql|/wp-json/)[^\"'\s]*",
        r"[\"'](/(?:api|graphql|wp-json)[^\"']*)[\"']",
    ]

    for script in soup.find_all("script"):
        raw = script.string or script.get_text("\n", strip=True)
        if not raw:
            continue
        if len(raw) > 600_000:
            continue
        for pattern in regex_patterns:
            for match in re.findall(pattern, raw):
                add_candidate(match)

    return sorted(candidates)[:10]


def _fetch_api_endpoint_text(session: requests.Session, api_url: str, timeout_seconds: int) -> Dict[str, Any]:
    try:
        response = session.get(
            api_url,
            timeout=timeout_seconds,
            headers={
                "Accept": "application/json, text/plain, */*",
                "X-Requested-With": "XMLHttpRequest",
            },
            allow_redirects=True,
        )
    except Exception as exc:
        return {
            "status": "error",
            "message": f"API fetch error for {api_url}: {exc}",
            "chunks": [],
        }

    if response.status_code in {401, 403, 429}:
        return {
            "status": "blocked",
            "message": f"API endpoint denied request ({response.status_code}) for {api_url}",
            "chunks": [],
        }

    if response.status_code >= 400:
        return {
            "status": "error",
            "message": f"API endpoint returned HTTP {response.status_code} for {api_url}",
            "chunks": [],
        }

    chunks: List[str] = []
    content_type = (response.headers.get("content-type") or "").lower()
    body = response.text

    try:
        if "json" in content_type or body.lstrip().startswith(("{", "[")):
            payload = response.json()
            chunks = _collect_json_text(payload)
        elif "xml" in content_type or body.lstrip().startswith("<"):
            soup = BeautifulSoup(body, "html.parser")
            text = _normalize_space(" ".join(soup.stripped_strings))
            if _is_meaningful_text(text, min_chars=220, min_words=35):
                chunks = [text]
    except Exception:
        chunks = []

    return {
        "status": "ok" if chunks else "empty",
        "message": f"API endpoint parsed for {api_url}",
        "chunks": _dedupe_keep_order(chunks),
    }


def _looks_js_heavy(soup: Optional[BeautifulSoup], visible_text_length: int) -> bool:
    if soup is None:
        return False

    script_count = len(soup.find_all("script"))
    root_markers = ["__next", "__nuxt", "root", "app"]
    has_root = any(soup.find(id=marker) is not None for marker in root_markers)
    return visible_text_length < 450 and (script_count >= 12 or has_root)


def _attempt_playwright_render(source_url: str, timeout_seconds: int) -> Dict[str, str]:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return {
            "success": "false",
            "title": "",
            "text": "",
            "message": (
                "Playwright not installed. Install with `pip install playwright` and run "
                "`playwright install chromium` to enable JS rendering mode."
            ),
        }

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(source_url, wait_until="networkidle", timeout=timeout_seconds * 1000)
            title = page.title() or ""
            text = page.evaluate("() => document.body ? document.body.innerText : ''") or ""
            browser.close()

        return {
            "success": "true",
            "title": _normalize_space(title),
            "text": _normalize_space(text),
            "message": "Playwright render completed.",
        }
    except Exception as exc:
        return {
            "success": "false",
            "title": "",
            "text": "",
            "message": f"Playwright render failed: {exc}",
        }


def _merge_chunks(chunks: List[str], max_chunks: int = 8) -> str:
    normalized = _dedupe_keep_order(chunks)
    ranked = sorted(normalized, key=len, reverse=True)
    selected = ranked[:max_chunks]
    return _normalize_space("\n\n".join(selected))


def scrape_disclosure_text(source_url: str, timeout_seconds: Optional[int] = None) -> Dict[str, str]:
    """
    Multi-strategy disclosure scraper for static HTML, embedded JSON, API-backed pages,
    and optional JS-rendered extraction using Playwright.

    Returns dict with success flag, title, text, and message.
    """
    timeout = timeout_seconds or settings.scraper_timeout_seconds
    min_text_length = settings.scraper_min_text_length

    diagnostics: List[str] = []
    strategies: List[str] = []
    blocked_api_requests = False
    js_heavy_page = False
    title = ""

    extracted_chunks: List[str] = []

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )

    try:
        response = session.get(source_url, timeout=timeout, allow_redirects=True)
    except Exception as exc:
        return {
            "success": "false",
            "title": "",
            "text": "",
            "message": f"Initial request failed: {exc}",
        }

    diagnostics.append(f"Initial response HTTP {response.status_code}")
    content_type = (response.headers.get("content-type") or "").lower()

    # Direct API / JSON endpoint.
    if "json" in content_type or response.text.lstrip().startswith(("{", "[")):
        try:
            payload = response.json()
            json_chunks = _collect_json_text(payload)
            extracted_chunks.extend(json_chunks)
            strategies.append("direct-json-endpoint")
        except Exception as exc:
            diagnostics.append(f"Direct JSON parse failed: {exc}")
    else:
        soup = BeautifulSoup(response.text, "html.parser")
        title = _extract_title_from_soup(soup)

        dom_chunks, fallback_visible_text = _extract_text_from_dom(soup)
        if dom_chunks:
            strategies.append("html-dom-extraction")
            extracted_chunks.extend(dom_chunks)

        embedded_json_chunks = _extract_embedded_json_text(soup)
        if embedded_json_chunks:
            strategies.append("embedded-json-extraction")
            extracted_chunks.extend(embedded_json_chunks)

        api_candidates = _discover_api_candidates(soup, source_url)
        if api_candidates:
            diagnostics.append(f"Discovered {len(api_candidates)} API-like endpoint(s)")

        for api_url in api_candidates:
            api_result = _fetch_api_endpoint_text(session, api_url, timeout)
            status = api_result.get("status")
            diagnostics.append(str(api_result.get("message")))
            if status == "blocked":
                blocked_api_requests = True
            if status == "ok" and api_result.get("chunks"):
                extracted_chunks.extend(api_result["chunks"])
                strategies.append("discovered-api-extraction")

        js_heavy_page = _looks_js_heavy(soup, len(fallback_visible_text))

    merged_text = _merge_chunks(extracted_chunks)
    success = len(merged_text) >= min_text_length

    if not success and (js_heavy_page or settings.enable_js_rendering_scraper):
        render_result = _attempt_playwright_render(source_url, timeout)
        diagnostics.append(render_result.get("message", ""))
        if render_result.get("success") == "true":
            rendered_text = _normalize_space(render_result.get("text", ""))
            if len(rendered_text) >= min_text_length:
                merged_text = rendered_text
                title = title or render_result.get("title", "")
                success = True
                strategies.append("playwright-rendered-extraction")
            elif rendered_text and not merged_text:
                merged_text = rendered_text

    if not title:
        parsed = urlparse(source_url)
        title = _normalize_space(parsed.path.strip("/")) or parsed.netloc

    if success:
        strategy_text = ", ".join(_dedupe_keep_order(strategies)) or "basic extraction"
        message = f"Scrape completed using: {strategy_text}."
        if blocked_api_requests:
            message += " Some API endpoints rejected requests (401/403/429); used publicly accessible page data instead."
        return {
            "success": "true",
            "title": title,
            "text": merged_text,
            "message": message,
        }

    message = "Scrape captured insufficient text for reliable disclosure extraction."
    if blocked_api_requests:
        message += " Some API endpoints rejected requests (401/403/429)."
    if js_heavy_page:
        message += " Page appears JavaScript-heavy."
    if diagnostics:
        message += f" Diagnostics: {' | '.join(_dedupe_keep_order(diagnostics)[:4])}."

    return {
        "success": "false",
        "title": title,
        "text": merged_text,
        "message": message,
    }
