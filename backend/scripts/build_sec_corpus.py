#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import deque
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests
from bs4 import BeautifulSoup
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models import (  # noqa: E402
    Base,
    Company,
    Document,
    DocumentType,
    JobStatus,
    ProcessingStatus,
    ScraperJob,
)
from app.utils.text_utils import clean_text  # noqa: E402


SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"
SUBMISSIONS_URL_TEMPLATE = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik_no_zero}/{accession_no_dash}/{primary_document}"
FULL_TEXT_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik_no_zero}/{accession_no_dash}/{accession_with_dash}.txt"

EXCLUDE_NAME_TOKENS = {
    " ETF",
    "FUND",
    "TRUST",
    "PORTFOLIO",
    "SERIES",
    "SHARES",
    "INDEX",
    "MONEY MARKET",
    "SPDR",
    "ISHARES",
    "PROSHARES",
    "VANECK",
}


LEGAL_KEYWORDS = {
    "litigation",
    "regulation",
    "regulatory",
    "compliance",
    "investigation",
    "legal",
    "lawsuit",
    "settlement",
    "violation",
    "enforcement",
    "sec inquiry",
}

FIN_WARNING_KEYWORDS = {
    "decline",
    "loss",
    "default",
    "impairment",
    "bankruptcy",
    "downgrade",
    "headwind",
    "liquidity",
    "debt",
    "restructuring",
    "going concern",
    "revenue pressure",
    "material weakness",
}

RISK_KEYWORDS = {
    "risk",
    "uncertainty",
    "volatility",
    "macroeconomic",
    "cybersecurity",
    "supply chain",
    "inflation",
    "geopolitical",
    "disruption",
}

POSITIVE_KEYWORDS = {
    "growth",
    "improved",
    "improvement",
    "record",
    "strong",
    "expansion",
    "increased",
    "momentum",
    "opportunity",
    "resilient",
    "beat",
    "outperform",
}


@dataclass
class FilingCandidate:
    cik: int
    company_name: str
    ticker: str
    exchange: str
    form: str
    filing_date: str
    accession_number: str
    primary_document: str

    @property
    def year(self) -> int:
        return int(self.filing_date[:4])

    @property
    def cik_no_zero(self) -> int:
        return int(self.cik)

    @property
    def accession_no_dash(self) -> str:
        return self.accession_number.replace("-", "")

    @property
    def source_url(self) -> str:
        return ARCHIVE_URL_TEMPLATE.format(
            cik_no_zero=self.cik_no_zero,
            accession_no_dash=self.accession_no_dash,
            primary_document=self.primary_document,
        )

    @property
    def full_text_url(self) -> str:
        return FULL_TEXT_URL_TEMPLATE.format(
            cik_no_zero=self.cik_no_zero,
            accession_no_dash=self.accession_no_dash,
            accession_with_dash=self.accession_number,
        )


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.min_interval = 0.0 if requests_per_second <= 0 else 1.0 / requests_per_second
        self._last_time = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.time()
        elapsed = now - self._last_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_time = time.time()


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def count_hits(text: str, keywords: Iterable[str]) -> int:
    lowered = text.lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def canonical_form(form: str) -> str:
    normalized = (form or "").upper().strip()
    if normalized.endswith("/A"):
        return normalized[:-2]
    return normalized


def infer_true_label(cleaned_text: str, form: str) -> str:
    legal_score = count_hits(cleaned_text, LEGAL_KEYWORDS)
    financial_warning_score = count_hits(cleaned_text, FIN_WARNING_KEYWORDS)
    risk_score = count_hits(cleaned_text, RISK_KEYWORDS)
    positive_score = count_hits(cleaned_text, POSITIVE_KEYWORDS)
    normalized_form = canonical_form(form)

    if legal_score >= 2:
        return "Legal or Regulatory Concern"
    if financial_warning_score >= 2:
        return "Financial Warning"

    if normalized_form in {"10-K", "20-F", "40-F"} and risk_score >= 1:
        return "Risk Disclosure"

    if normalized_form in {"10-Q"} and risk_score >= 2:
        return "Risk Disclosure"

    if positive_score >= 2 and positive_score > (risk_score + financial_warning_score):
        return "Positive Business Update"

    if risk_score >= 2:
        return "Risk Disclosure"

    return "Neutral Operational Update"


def map_document_type(form: str) -> str:
    normalized = canonical_form(form)
    if normalized in {"10-K", "20-F", "40-F"}:
        return DocumentType.ANNUAL_REPORT.value
    if normalized in {"10-Q"}:
        return DocumentType.QUARTERLY_REPORT.value
    if normalized in {"8-K", "6-K"}:
        return DocumentType.CORPORATE_DISCLOSURE.value
    return DocumentType.RISK_FILING.value


def text_from_response(body: str, content_type: str) -> str:
    payload = body or ""
    lower_type = (content_type or "").lower()
    if "html" in lower_type or payload.lstrip().startswith("<"):
        soup = BeautifulSoup(payload, "html.parser")
        for node in soup(["script", "style", "noscript", "iframe", "svg"]):
            node.extract()
        payload = " ".join(soup.stripped_strings)
    return normalize_whitespace(payload)


def fetch_json(session: requests.Session, url: str, limiter: RateLimiter, timeout: int) -> Optional[dict]:
    limiter.wait()
    response = session.get(url, timeout=timeout)
    if response.status_code != 200:
        return None
    return response.json()


def fetch_filing_text(
    session: requests.Session,
    filing: FilingCandidate,
    limiter: RateLimiter,
    timeout: int,
    min_word_count: int,
    max_chars: int,
) -> Tuple[Optional[str], str]:
    for url in (filing.source_url, filing.full_text_url):
        limiter.wait()
        response = session.get(url, timeout=timeout)
        if response.status_code != 200:
            continue
        extracted = text_from_response(response.text, response.headers.get("content-type", ""))
        if len(extracted.split()) < min_word_count:
            continue
        if len(extracted) > max_chars:
            extracted = extracted[:max_chars]
        return extracted, f"Fetched from {url}"
    return None, "No filing text source produced sufficient content"


def load_company_universe(
    session: requests.Session,
    limiter: RateLimiter,
    timeout: int,
    scan_company_pool: int,
) -> List[Dict[str, str]]:
    payload = fetch_json(session, SEC_TICKERS_URL, limiter, timeout)
    if not payload:
        raise RuntimeError("Failed to fetch SEC company universe")

    fields = payload.get("fields", [])
    rows = payload.get("data", [])
    idx = {name: i for i, name in enumerate(fields)}

    companies: List[Dict[str, str]] = []
    allowed_exchanges = {"NYSE", "Nasdaq", "NYSE American", "NYSE Arca"}
    for row in rows:
        exchange = str(row[idx["exchange"]]).strip()
        if exchange not in allowed_exchanges:
            continue
        name = str(row[idx["name"]]).strip()
        name_upper = f" {name.upper()} "
        if any(token in name_upper for token in EXCLUDE_NAME_TOKENS):
            continue

        companies.append(
            {
                "cik": int(row[idx["cik"]]),
                "name": name,
                "ticker": str(row[idx["ticker"]]).strip().upper(),
                "exchange": exchange,
            }
        )

    companies.sort(key=lambda item: (item["exchange"], item["ticker"]))
    return companies[:scan_company_pool]


def iterate_filings(
    submissions: dict,
    company: Dict[str, str],
    start_year: int,
    end_year: int,
    allowed_forms: Set[str],
    max_docs_per_company: int,
) -> List[FilingCandidate]:
    filings = submissions.get("filings", {}).get("recent", {})
    accession_numbers = filings.get("accessionNumber", [])
    filing_dates = filings.get("filingDate", [])
    forms = filings.get("form", [])
    primary_documents = filings.get("primaryDocument", [])

    all_candidates: List[FilingCandidate] = []

    for accession, filing_date, form, primary_document in zip(
        accession_numbers,
        filing_dates,
        forms,
        primary_documents,
    ):
        if not filing_date:
            continue
        year = int(str(filing_date)[:4])
        if year < start_year or year > end_year:
            continue

        upper_form = canonical_form(str(form))
        if upper_form not in allowed_forms:
            continue

        if not primary_document:
            continue

        all_candidates.append(
            FilingCandidate(
                cik=int(company["cik"]),
                company_name=str(company["name"]),
                ticker=str(company["ticker"]),
                exchange=str(company["exchange"]),
                form=upper_form,
                filing_date=str(filing_date),
                accession_number=str(accession),
                primary_document=str(primary_document),
            )
        )

    if not all_candidates:
        return []

    year_buckets: Dict[int, deque[FilingCandidate]] = {}
    for candidate in all_candidates:
        bucket = year_buckets.setdefault(candidate.year, deque())
        bucket.append(candidate)

    selected: List[FilingCandidate] = []
    ordered_years = sorted(year_buckets.keys(), reverse=True)

    while len(selected) < max_docs_per_company:
        added_in_cycle = False
        for year in ordered_years:
            bucket = year_buckets[year]
            if not bucket:
                continue
            selected.append(bucket.popleft())
            added_in_cycle = True
            if len(selected) >= max_docs_per_company:
                break
        if not added_in_cycle:
            break

    return selected


def upsert_company(db: Session, ticker: str, name: str, exchange: str) -> Company:
    existing = db.execute(select(Company).where(Company.ticker == ticker)).scalar_one_or_none()
    if existing:
        if not existing.sector:
            existing.sector = exchange
        if not existing.country:
            existing.country = "United States"
        return existing

    row = Company(
        name=name,
        ticker=ticker,
        sector=exchange,
        country="United States",
        description="Imported from SEC company universe for disclosure research.",
    )
    db.add(row)
    db.flush()
    return row


def existing_source_urls(db: Session) -> Set[str]:
    urls = db.execute(select(Document.source_url).where(Document.source_url.is_not(None))).all()
    return {str(row[0]).strip() for row in urls if row[0]}


def existing_company_tickers_with_docs(db: Session) -> Set[str]:
    rows = db.execute(
        select(Company.ticker).join(Document, Document.company_id == Company.id).distinct()
    ).all()
    return {str(row[0]).strip() for row in rows if row[0]}


def total_document_count(db: Session) -> int:
    value = db.execute(select(func.count(Document.id))).scalar_one()
    return int(value or 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build real SEC corpus for disclosure classification")
    parser.add_argument(
        "--database-url",
        default=f"sqlite:///{(ROOT_DIR / 'real_corpus.db').as_posix()}",
        help="SQLAlchemy DB URL for corpus storage",
    )
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--target-companies", type=int, default=420)
    parser.add_argument("--target-documents", type=int, default=5500)
    parser.add_argument(
        "--scan-company-pool",
        type=int,
        default=10000,
        help="How many SEC companies to scan before stopping",
    )
    parser.add_argument("--max-docs-per-company", type=int, default=20)
    parser.add_argument(
        "--pre-coverage-docs-per-company",
        type=int,
        default=2,
        help="Per-company cap until target company coverage is reached",
    )
    parser.add_argument("--forms", default="10-K,10-Q,8-K,6-K,20-F,40-F")
    parser.add_argument("--requests-per-second", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=int, default=30)
    parser.add_argument("--min-word-count", type=int, default=140)
    parser.add_argument("--max-chars", type=int, default=80000)
    parser.add_argument(
        "--user-agent",
        default="FinancialTextResearch/1.0 (contact: research@example.com)",
        help="SEC-compliant user agent string with contact info",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    allowed_forms = {item.strip().upper() for item in args.forms.split(",") if item.strip()}
    limiter = RateLimiter(args.requests_per_second)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": args.user_agent,
            "Accept": "application/json,text/plain,text/html,*/*",
            "Accept-Encoding": "gzip, deflate",
        }
    )

    engine = create_engine(args.database_url, future=True)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

    with SessionLocal() as db:
        known_urls = existing_source_urls(db)
        companies_with_docs = existing_company_tickers_with_docs(db)
        total_docs_so_far = total_document_count(db)
        inserted_docs = 0
        failed_submissions = 0

        universe = load_company_universe(session, limiter, args.timeout_seconds, args.scan_company_pool)
        print(f"Loaded {len(universe)} companies from SEC universe")
        print(
            f"Existing DB state: docs={total_docs_so_far}/{args.target_documents}, "
            f"companies_with_docs={len(companies_with_docs)}/{args.target_companies}"
        )

        started_at = time.time()
        for idx, company in enumerate(universe, start=1):
            if total_docs_so_far >= args.target_documents and len(companies_with_docs) >= args.target_companies:
                break

            ticker = str(company["ticker"])
            company_row = upsert_company(
                db,
                ticker=ticker,
                name=str(company["name"]),
                exchange=str(company["exchange"]),
            )
            submissions_url = SUBMISSIONS_URL_TEMPLATE.format(cik=int(company["cik"]))
            submissions = fetch_json(session, submissions_url, limiter, args.timeout_seconds)
            if not submissions:
                failed_submissions += 1
                db.add(
                    ScraperJob(
                        company_id=company_row.id,
                        source_url=submissions_url,
                        status=JobStatus.FAILED.value,
                        message="Failed to fetch SEC submissions JSON",
                        started_at=datetime.utcnow(),
                        finished_at=datetime.utcnow(),
                    )
                )
                db.commit()
                continue

            filings = iterate_filings(
                submissions,
                company,
                start_year=args.start_year,
                end_year=args.end_year,
                allowed_forms=allowed_forms,
                max_docs_per_company=args.max_docs_per_company,
            )

            if not filings:
                db.commit()
                continue

            docs_added_for_company = 0
            coverage_incomplete = len(companies_with_docs) < args.target_companies
            per_company_cap = (
                min(args.max_docs_per_company, args.pre_coverage_docs_per_company)
                if coverage_incomplete
                else args.max_docs_per_company
            )

            for filing in filings:
                if total_docs_so_far >= args.target_documents and len(companies_with_docs) >= args.target_companies:
                    break
                if docs_added_for_company >= per_company_cap:
                    break
                if filing.source_url in known_urls:
                    continue

                raw_text, message = fetch_filing_text(
                    session=session,
                    filing=filing,
                    limiter=limiter,
                    timeout=args.timeout_seconds,
                    min_word_count=args.min_word_count,
                    max_chars=args.max_chars,
                )

                if not raw_text:
                    db.add(
                        ScraperJob(
                            company_id=company_row.id,
                            source_url=filing.source_url,
                            status=JobStatus.FAILED.value,
                            message=message,
                            started_at=datetime.utcnow(),
                            finished_at=datetime.utcnow(),
                        )
                    )
                    continue

                cleaned = clean_text(raw_text)
                label = infer_true_label(cleaned, filing.form)
                document_type = map_document_type(filing.form)

                row = Document(
                    company_id=company_row.id,
                    title=f"{filing.form} filing ({filing.filing_date})",
                    source_url=filing.source_url,
                    document_type=document_type,
                    year=filing.year,
                    raw_text=raw_text,
                    cleaned_text=cleaned,
                    processing_status=ProcessingStatus.PROCESSED.value,
                    true_label=label,
                )
                db.add(row)
                db.flush()

                db.add(
                    ScraperJob(
                        company_id=company_row.id,
                        document_id=row.id,
                        source_url=filing.source_url,
                        status=JobStatus.SUCCESS.value,
                        message=f"{message} | weak_label={label}",
                        started_at=datetime.utcnow(),
                        finished_at=datetime.utcnow(),
                    )
                )

                known_urls.add(filing.source_url)
                inserted_docs += 1
                total_docs_so_far += 1
                companies_with_docs.add(ticker)
                docs_added_for_company += 1

                if inserted_docs % 50 == 0:
                    elapsed = time.time() - started_at
                    rate = inserted_docs / elapsed if elapsed > 0 else 0.0
                    print(
                        f"Progress: inserted_this_run={inserted_docs} "
                        f"docs_total={total_docs_so_far}/{args.target_documents} "
                        f"companies_with_docs={len(companies_with_docs)}/{args.target_companies} "
                        f"speed={rate:.2f} docs/s"
                    )
                    db.commit()

            db.commit()
            if idx % 25 == 0:
                elapsed = time.time() - started_at
                print(
                    f"Company progress: {idx}/{len(universe)} | "
                    f"inserted_this_run={inserted_docs} docs_total={total_docs_so_far} "
                    f"companies_with_docs={len(companies_with_docs)} "
                    f"elapsed={elapsed/60.0:.1f}m"
                )

        db.commit()

        total_docs = int(db.execute(select(func.count(Document.id))).scalar_one() or 0)
        total_companies = int(db.execute(select(func.count(Company.id))).scalar_one() or 0)
        print("--- Build Complete ---")
        print(f"Inserted docs in this run: {inserted_docs}")
        print(f"Companies with >=1 document in DB: {len(companies_with_docs)}")
        print(f"Failed submissions fetches: {failed_submissions}")
        print(f"Total docs in DB: {total_docs}")
        print(f"Total companies in DB: {total_companies}")


if __name__ == "__main__":
    main()
