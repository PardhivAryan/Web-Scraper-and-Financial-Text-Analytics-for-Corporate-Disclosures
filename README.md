# Web Scraper and Financial Text Analytics for Corporate Disclosures

This is a full-stack project for corporate disclosure scraping, ETL, NLP analytics, and LLM-based summarization with information extraction.

This file is the only project README and is the single source of truth.

## 1) Project Goal

Build an end-to-end system where you can:

- track companies
- scrape disclosure documents
- run NLP pipeline
- classify sentiment and risk
- benchmark classical ML vs transformer models on held-out disclosure data
- inspect document-level analytics
- generate LLM summaries and extraction outputs using OpenAI, Kimi, and Ollama provider integrations

## 2) Current Local Data Snapshot (as of April 25, 2026)

Using `backend/real_corpus_5500.db`:

- total companies: `732`
- total documents: `5500`
- companies with at least 1 document: `657`
- companies without documents: `75`
- document years: `2021` to `2025`

Note:

- `backend/real_corpus_5500.db` is kept local and is not versioned in Git (large file size).

## 3) Tech Stack

Backend:

- Python
- FastAPI
- SQLAlchemy
- Pydantic
- scikit-learn
- NLTK
- Requests + BeautifulSoup

Database:

- SQLite (default local DB file)
- PostgreSQL (optional via `DATABASE_URL`)

Frontend:

- HTML
- CSS
- Vanilla JavaScript
- Vite

## 4) High-Level Architecture

1. `companies` stores company master records (name, ticker, sector, country, description)
2. `documents` stores scraped disclosures linked to a company
3. analytics tables store preprocessing/sentiment/risk/topic outputs
4. `llm_evaluation_results` stores provider-wise summary + extraction quality/consistency outputs
5. UI pages consume backend APIs and show operational analytics

## 5) End-to-End Flow (Start to End)

1. Add or search a company in **Companies / Add Company**
2. In **Scrape**, choose existing company or enter company + ticker, then submit URL
3. Document is stored in `documents` and a scrape job is recorded
4. Open **Documents** and use filters (company/ticker, year, type, risk, sentiment)
5. Open **View Detail** and run NLP processing
6. NLP stores cleaned text, features, sentiment, risk, topics, and summary
7. In **LLM Summary**, pick a document and run provider summarization/extraction
8. UI shows latest provider outputs (summary + extracted signals) for comparison

## 6) Directory Structure

```text
backend/
  app/
    routers/
      analytics.py
      companies.py
      documents.py
      experiments.py
      jobs.py
    services/
      benchmark_service.py
      classification_service.py
      etl_service.py
      llm_evaluation_service.py
      preprocessing_service.py
      risk_service.py
      scraper_service.py
      sentiment_service.py
      summarization_service.py
      topic_service.py
    utils/
    config.py
    crud.py
    database.py
    main.py
    models.py
    schemas.py
  notebooks/
  scripts/
  Dockerfile
  requirements.runtime.txt
  requirements.txt
  real_corpus_5500.db
  .env.example

frontend/
  app.js
  index.html
  Dockerfile
  nginx.conf
  styles.css
  package.json

docker-compose.yml
```

## 7) Prerequisites

- Python 3.9+
- Node.js 18+
- npm

Optional:

- PostgreSQL (if you do not want SQLite)
- Ollama local runtime (for live Ollama summaries)
- OpenAI/Kimi API keys (for live provider calls)

## 8) Environment Setup

Create `backend/.env`:

```env
DATABASE_URL=sqlite:///real_corpus_5500.db
OPENAI_API_KEY=
KIMI_API_KEY=
OLLAMA_BASE_URL=http://localhost:11434
AUTO_SEED=false
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Notes:

- keep `AUTO_SEED=false` for this real-data setup
- if PostgreSQL is used, replace `DATABASE_URL` accordingly

## 9) Run Instructions

### Docker (recommended one-command setup)

From project root:

```bash
docker compose up --build
```

Run in detached mode:

```bash
docker compose up --build -d
```

Stop:

```bash
docker compose down
```

Services:

- frontend: `http://localhost:5173`
- backend API: `http://localhost:8010`
- backend docs: `http://localhost:8010/docs`

Notes:

- Docker compose uses `docker-compose.yml` in root.
- Frontend calls backend through nginx proxy (`/api` -> `backend:8000` inside Docker network).
- Backend container internal port is `8000`, mapped to host port `8010`.
- SQLite DB file is mounted from host path `./backend/real_corpus_5500.db`.

### Backend (local dev)

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Backend:

- API: `http://localhost:8000`
- Swagger docs: `http://localhost:8000/docs`

### Frontend (local dev)

```bash
cd frontend
npm install
npm run dev
```

Frontend:

- `http://localhost:5173`

Dev note:

- Frontend now uses `VITE_API_BASE` (default `/api`).
- Local `npm run dev` works via Vite proxy to `http://localhost:8000`.

## Single command to run both backend + frontend (from project root)

```bash
(cd backend && source venv/bin/activate && uvicorn app.main:app --reload) & (cd frontend && npm run dev)
```

## 10) Frontend Pages

- `#dashboard` - global metrics, latest jobs, distributions
- `#companies` - search by name/ticker/id
- `#add-company` - create company records
- `#documents` - filter and browse documents
- `#document/{id}` - detail page + NLP pipeline output
- `#scrape` - scrape and store new disclosures
- `#llm` - provider summary + extraction output view

## 11) Core APIs

Companies:

- `POST /companies`
- `GET /companies`
- `GET /companies/{company_id}`

Documents:

- `POST /documents/scrape`
- `GET /documents`
- `GET /documents/{document_id}`
- `DELETE /documents/{document_id}`

Analytics:

- `POST /analytics/process/{document_id}`
- `GET /analytics/dashboard`
- `GET /analytics/sentiment/{document_id}`
- `GET /analytics/risk/{document_id}`
- `GET /analytics/topics/{document_id}`
- `GET /analytics/summary/{document_id}`

LLM:

- `POST /experiments/evaluate-llm/{document_id}`
- `GET /experiments/llm-evaluations`

## 12) LLM Summary and Extraction Implementation

For each selected document, the system evaluates three providers:

- OpenAI
- Kimi
- Ollama

Stored output includes:

- summary text (`output_preview`)
- extraction payload (sentiment, risk level, key risks, opportunities, entities, action items)
- quality score
- consistency score
- latency
- cost estimate

If provider is not configured or unavailable, fallback extraction is used.

Current behavior: latest summary evaluation run is retained (old run history is cleared when a new run is generated).

## 13) Scripts and Notebooks

Scripts:

- `backend/scripts/build_sec_corpus.py`
- `backend/scripts/run_real_benchmarks.py`

Benchmark script highlights (`run_real_benchmarks.py`):

- compares `TF-IDF + Logistic Regression` baseline vs `bert-base-uncased` and `ProsusAI/finbert`
- supports baseline strength profile via `--baseline-profile` (`simple` default, `strong` optional)
- supports transformer text input mode via `--transformer-text-view` (`signal` default, `cleaned` optional)

Example benchmark run:

```bash
cd backend
source venv/bin/activate
python scripts/run_real_benchmarks.py \
  --database-url sqlite:///real_corpus_5500.db \
  --start-year 2021 --end-year 2025 \
  --test-size 0.2 \
  --max-samples 800 \
  --epochs 1 \
  --batch-size 8 \
  --max-length 256 \
  --models bert-base-uncased,ProsusAI/finbert \
  --transformer-text-view signal \
  --baseline-profile simple
```

Latest benchmark snapshot (`backend/artifacts/real_benchmarks/20260422_100204`):

- Baseline (`TF-IDF + Logistic Regression`): macro-F1 `0.3136`
- BERT (`bert-base-uncased`): macro-F1 `0.3247` (`+0.0111` over baseline)
- FinBERT (`ProsusAI/finbert`): macro-F1 `0.4974` (`+0.1838` over baseline, best in this run)

Notebooks:

- `backend/notebooks/01_preprocessing_local.ipynb`
- `backend/notebooks/02_baseline_tfidf_logistic_regression.ipynb`
- `backend/notebooks/03_transformer_comparison_notes.ipynb`
- `backend/notebooks/04_topic_modeling_local.ipynb`
- `backend/notebooks/05_real_corpus_and_transformer_benchmark.ipynb`

## 14) Troubleshooting

1. `Failed to fetch` in frontend
- if running local dev: ensure backend is running on `:8000`
- if running Docker: ensure backend is available on host `:8010`
- check CORS in `.env`

2. No LLM live output
- configure `OPENAI_API_KEY` / `KIMI_API_KEY`
- start Ollama and ensure `OLLAMA_BASE_URL` is reachable

3. Scrape fails for JS-heavy pages
- install playwright in backend venv
- enable JS mode if needed

4. Company search returns empty
- search by exact ticker/name/id token
- click `Search` after typing

## 15) Maintenance Note

- Keep documentation updates only in this file (`README.md`).
- No separate backend/frontend README is maintained.
