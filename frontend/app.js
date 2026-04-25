const API_BASE = (import.meta.env.VITE_API_BASE || "/api").replace(/\/$/, "");
const app = document.getElementById("app");
const nav = document.getElementById("mainNav");
const menuToggle = document.getElementById("menuToggle");

const state = {
  companySearch: "",
  companyUniverse: null,
  llmDocumentUniverse: null,
  llmDocumentPicker: {
    query: "",
    year: "ALL",
    selectedDocumentId: "",
  },
  scrapeCompanyPicker: {
    query: "",
    letter: "ALL",
    selectedCompanyId: "",
  },
  documentFilters: {
    search: "",
    year: "",
    document_type: "",
    risk_level: "",
    sentiment: "",
  },
};

if (menuToggle) {
  menuToggle.addEventListener("click", () => {
    nav.classList.toggle("open");
  });
}

window.addEventListener("hashchange", () => {
  nav.classList.remove("open");
  renderRoute();
});

window.addEventListener("DOMContentLoaded", () => {
  if (!location.hash) {
    location.hash = "#dashboard";
    return;
  }
  renderRoute();
});

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function formatNumber(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "0";
  return Number(value).toLocaleString();
}

function shortText(value, length = 220) {
  const text = value || "";
  if (text.length <= length) return text;
  return `${text.slice(0, length)}...`;
}

function parseExtractionFromNotes(notes) {
  const marker = "EXTRACTION_JSON:";
  const text = String(notes || "");
  const idx = text.indexOf(marker);
  if (idx < 0) return null;

  const payload = text.slice(idx + marker.length).trim();
  if (!payload) return null;

  try {
    const parsed = JSON.parse(payload);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch (_error) {
    const start = payload.indexOf("{");
    const end = payload.lastIndexOf("}");
    if (start >= 0 && end > start) {
      try {
        const parsed = JSON.parse(payload.slice(start, end + 1));
        return parsed && typeof parsed === "object" ? parsed : null;
      } catch (_nestedError) {
        return null;
      }
    }
    return null;
  }
}

function extractionPreviewText(extraction) {
  if (!extraction) return "No extraction available.";
  const sentiment = extraction.sentiment_label || "N/A";
  const risk = extraction.risk_level || "N/A";
  const risks = Array.isArray(extraction.key_risks) && extraction.key_risks.length ? extraction.key_risks.join(", ") : "N/A";
  const opps =
    Array.isArray(extraction.key_opportunities) && extraction.key_opportunities.length
      ? extraction.key_opportunities.join(", ")
      : "N/A";
  const entities =
    Array.isArray(extraction.material_entities) && extraction.material_entities.length
      ? extraction.material_entities.join(", ")
      : "N/A";
  const actions =
    Array.isArray(extraction.action_items) && extraction.action_items.length
      ? extraction.action_items.join("; ")
      : "N/A";
  return `Sentiment: ${sentiment}\nRisk: ${risk}\nKey Risks: ${risks}\nOpportunities: ${opps}\nEntities: ${entities}\nAction Items: ${actions}`;
}

function setActiveNav(route) {
  document.querySelectorAll(".main-nav a").forEach((a) => {
    a.classList.toggle("active", a.dataset.route === route);
  });
}

function parseRoute() {
  const raw = (location.hash || "#dashboard").slice(1);
  const [page, id] = raw.split("/");
  return { page: page || "dashboard", id };
}

function showLoading(message = "Loading...") {
  app.innerHTML = `<div class="loading">${escapeHtml(message)}</div>`;
}

function showError(error) {
  const msg = typeof error === "string" ? error : error?.message || "Unexpected error.";
  app.innerHTML = `<div class="error">${escapeHtml(msg)}</div>`;
}

function sectionHeader(title, subtitle) {
  return `
    <div class="card">
      <h2 class="page-title">${escapeHtml(title)}</h2>
      <p class="page-subtitle">${escapeHtml(subtitle)}</p>
    </div>
  `;
}

function barRows(entries) {
  if (!entries.length) return `<p class="small muted">No data available.</p>`;
  const max = Math.max(...entries.map(([, value]) => Number(value || 0)), 1);
  return `
    <div class="metric-bars">
      ${entries
        .map(([label, value]) => {
          const ratio = Math.round((Number(value || 0) / max) * 100);
          return `
            <div class="metric-row">
              <span class="tiny muted">${escapeHtml(label)}</span>
              <div class="bar-track"><div class="bar-fill" style="width:${ratio}%;"></div></div>
              <span class="tiny muted">${escapeHtml(value)}</span>
            </div>
          `;
        })
        .join("")}
    </div>
  `;
}

function sentimentBadge(label) {
  if (!label) return "";
  const cls = label.toLowerCase();
  return `<span class="badge ${cls}">Sentiment: ${escapeHtml(label)}</span>`;
}

function riskBadge(level) {
  if (!level) return "";
  const cls = level.toLowerCase();
  return `<span class="badge ${cls}">Risk: ${escapeHtml(level)}</span>`;
}

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || "Request failed");
  }

  const type = response.headers.get("content-type") || "";
  if (type.includes("application/json")) {
    return response.json();
  }
  return response.text();
}

function queryString(params = {}) {
  const q = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== null && v !== undefined && v !== "") q.set(k, v);
  });
  const str = q.toString();
  return str ? `?${str}` : "";
}

function normalizeSearchTerm(value) {
  return String(value || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function buildSearchTerms(query) {
  const raw = String(query || "").trim();
  if (!raw) return [];

  // Explicit list mode: allow searching multiple companies in one input.
  if (/[,\n;|]/.test(raw)) {
    return raw
      .split(/[,\n;|]+/)
      .map((term) => term.trim())
      .filter(Boolean);
  }

  const words = raw.split(/\s+/).filter(Boolean);
  if (words.length > 1) {
    // Keep the phrase and words so both "Bank of America" and "COE BAC" can match.
    return [raw, ...words];
  }
  return [raw];
}

function matchesCompanyTerm(company, term) {
  const trimmed = String(term || "").trim();
  const normalizedTerm = normalizeSearchTerm(trimmed);
  if (!normalizedTerm) return false;

  const name = normalizeSearchTerm(company.name);
  const ticker = normalizeSearchTerm(company.ticker);
  const idValue = String(company.id ?? "");
  const normalizedId = normalizeSearchTerm(idValue);

  if (idValue === trimmed) return true;
  if (name.includes(normalizedTerm) || ticker.includes(normalizedTerm) || normalizedId.includes(normalizedTerm)) {
    return true;
  }

  const tokens = normalizedTerm.split(" ").filter(Boolean);
  return tokens.every((token) => name.includes(token) || ticker.includes(token) || normalizedId.includes(token));
}

function matchesCompany(company, query) {
  const terms = buildSearchTerms(query);
  if (!terms.length) return true;
  return terms.some((term) => matchesCompanyTerm(company, term));
}

function dedupeCompanies(rows) {
  const seen = new Set();
  return rows.filter((row) => {
    if (seen.has(row.id)) return false;
    seen.add(row.id);
    return true;
  });
}

function filterCompanies(allCompanies, query) {
  const terms = buildSearchTerms(query);
  if (!terms.length) return [];

  const results = [];

  for (const term of terms) {
    const raw = String(term || "").trim();
    const normalized = normalizeSearchTerm(raw);
    if (!normalized) continue;

    const exactTicker = allCompanies.filter(
      (company) => normalizeSearchTerm(company.ticker) === normalized
    );
    if (exactTicker.length) {
      results.push(...exactTicker);
      continue;
    }

    const exactId = allCompanies.filter((company) => String(company.id ?? "") === raw);
    if (exactId.length) {
      results.push(...exactId);
      continue;
    }

    results.push(...allCompanies.filter((company) => matchesCompanyTerm(company, raw)));
  }

  return dedupeCompanies(results);
}

function companyInitialKey(company) {
  const source = `${company?.name || ""} ${company?.ticker || ""}`.trim().toUpperCase();
  const hit = source.match(/[A-Z0-9]/);
  if (!hit) return "#";
  if (/\d/.test(hit[0])) return "0-9";
  return hit[0];
}

function filterScrapeCompanies(allCompanies, query, letter) {
  const normalizedLetter = (letter || "ALL").toUpperCase();
  const normalizedQuery = normalizeSearchTerm(query);

  return allCompanies.filter((company) => {
    const initial = companyInitialKey(company);
    const letterMatch = normalizedLetter === "ALL" ? true : initial === normalizedLetter;
    if (!letterMatch) return false;
    if (!normalizedQuery) return true;

    const ticker = normalizeSearchTerm(company.ticker);
    const name = normalizeSearchTerm(company.name);
    const idValue = String(company.id ?? "");

    // Exact matches first.
    if (ticker === normalizedQuery || idValue === String(query || "").trim()) return true;

    // Prefix-first filtering for short queries like "DA" to avoid noisy contains matches.
    if (ticker.startsWith(normalizedQuery) || name.startsWith(normalizedQuery)) return true;

    const nameTokens = name.split(" ").filter(Boolean);
    if (nameTokens.some((token) => token.startsWith(normalizedQuery))) return true;

    // For longer queries, allow contains to keep search flexible.
    if (normalizedQuery.length >= 4) {
      return ticker.includes(normalizedQuery) || name.includes(normalizedQuery);
    }

    return false;
  });
}

function scrapeLetterOptions(companies) {
  const bucket = new Set(["ALL"]);
  companies.forEach((company) => bucket.add(companyInitialKey(company)));
  return Array.from(bucket).sort((a, b) => {
    if (a === "ALL") return -1;
    if (b === "ALL") return 1;
    if (a === "0-9") return 1;
    if (b === "0-9") return -1;
    return a.localeCompare(b);
  });
}

function buildCompanyOptions(companies, selectedCompanyId) {
  const selected = String(selectedCompanyId || "");
  if (!companies.length) {
    return `<option value="">No companies match current filter</option>`;
  }
  return [
    `<option value="">Select existing company</option>`,
    ...companies.map((c) => {
      const isSelected = selected && selected === String(c.id);
      return `<option value="${c.id}" ${isSelected ? "selected" : ""}>${escapeHtml(c.name)} (${escapeHtml(c.ticker)})</option>`;
    }),
  ].join("");
}

function filterLlmDocuments(allDocuments, query, year) {
  const normalizedYear = String(year || "ALL").toUpperCase();
  const rawQuery = String(query || "").trim();
  const normalizedQuery = normalizeSearchTerm(rawQuery);

  return allDocuments.filter((doc) => {
    const yearMatch = normalizedYear === "ALL" ? true : String(doc.year || "") === normalizedYear;
    if (!yearMatch) return false;
    if (!normalizedQuery) return true;

    const idText = String(doc.id ?? "");
    const title = normalizeSearchTerm(doc.title || "");
    const docType = normalizeSearchTerm(doc.document_type || "");
    const yearText = String(doc.year || "");

    if (idText === rawQuery || yearText === rawQuery) return true;
    if (idText.startsWith(rawQuery)) return true;
    if (title.startsWith(normalizedQuery) || docType.startsWith(normalizedQuery)) return true;

    if (normalizedQuery.length >= 4) {
      return title.includes(normalizedQuery) || docType.includes(normalizedQuery) || yearText.includes(normalizedQuery);
    }

    return false;
  });
}

function llmYearOptions(allDocuments) {
  const years = new Set(["ALL"]);
  allDocuments.forEach((doc) => {
    if (doc?.year) years.add(String(doc.year));
  });
  return Array.from(years).sort((a, b) => {
    if (a === "ALL") return -1;
    if (b === "ALL") return 1;
    return Number(b) - Number(a);
  });
}

function buildLlmDocumentOptions(documents, selectedDocumentId) {
  const selected = String(selectedDocumentId || "");
  if (!documents.length) {
    return `<option value="">No documents match current filter</option>`;
  }
  return [
    `<option value="">Select document</option>`,
    ...documents.map((d) => {
      const isSelected = selected && selected === String(d.id);
      const label = `${d.id} - ${d.title || `${d.document_type} ${d.year}`}`;
      return `<option value="${d.id}" ${isSelected ? "selected" : ""}>${escapeHtml(label)}</option>`;
    }),
  ].join("");
}

async function fetchAllCompaniesForSearch(forceRefresh = false) {
  if (!forceRefresh && Array.isArray(state.companyUniverse) && state.companyUniverse.length) {
    return state.companyUniverse;
  }

  const pageSize = 500;
  const maxPages = 20;
  let skip = 0;
  const rows = [];

  for (let page = 0; page < maxPages; page += 1) {
    const batch = await api.getCompanies({ skip, limit: pageSize });
    if (!Array.isArray(batch) || batch.length === 0) break;
    rows.push(...batch);
    if (batch.length < pageSize) break;
    skip += pageSize;
  }

  state.companyUniverse = rows;
  return rows;
}

async function fetchAllDocumentsForLlm(forceRefresh = false) {
  if (!forceRefresh && Array.isArray(state.llmDocumentUniverse) && state.llmDocumentUniverse.length) {
    return state.llmDocumentUniverse;
  }

  const pageSize = 500;
  const maxPages = 40;
  let skip = 0;
  const rows = [];

  for (let page = 0; page < maxPages; page += 1) {
    const batch = await api.getDocuments({ skip, limit: pageSize });
    if (!Array.isArray(batch) || batch.length === 0) break;
    rows.push(...batch);
    if (batch.length < pageSize) break;
    skip += pageSize;
  }

  state.llmDocumentUniverse = rows;
  return rows;
}

const api = {
  getDashboard: () => request("/analytics/dashboard"),
  processDocument: (id) => request(`/analytics/process/${id}`, { method: "POST" }),

  getCompanies: (params = {}) => request(`/companies${queryString(params)}`),
  createCompany: (body) => request("/companies", { method: "POST", body: JSON.stringify(body) }),

  getDocuments: (params = {}) => request(`/documents${queryString(params)}`),
  getDocument: (id) => request(`/documents/${id}`),
  scrapeDocument: (body) => request("/documents/scrape", { method: "POST", body: JSON.stringify(body) }),

  getLLMEvaluations: () => request("/experiments/llm-evaluations"),
  evaluateLLM: (docId) => request(`/experiments/evaluate-llm/${docId}`, { method: "POST" }),

  getJobs: () => request("/jobs"),
};

async function renderDashboard() {
  setActiveNav("dashboard");
  showLoading("Loading dashboard...");

  try {
    const [dashboard, jobs] = await Promise.all([api.getDashboard(), api.getJobs()]);

    const stats = [
      ["Total Companies", formatNumber(dashboard.total_companies)],
      ["Total Documents", formatNumber(dashboard.total_documents)],
      ["Processed Documents", formatNumber(dashboard.total_processed_documents)],
      ["Document Chunks", formatNumber(dashboard.total_document_chunks)],
      ["Average Sentiment", dashboard.average_sentiment_score ?? 0],
      ["High-Risk Documents", formatNumber(dashboard.high_risk_document_count)],
    ];

    const statCards = stats
      .map(
        ([label, value]) => `
          <article class="card">
            <p class="stat-label">${escapeHtml(label)}</p>
            <h3 class="stat-value">${escapeHtml(value)}</h3>
          </article>
        `
      )
      .join("");

    const latestJobs = jobs
      .slice(0, 7)
      .map(
        (job) => `
          <li>
            <strong>Job #${job.id}</strong> | ${escapeHtml(job.status)}<br />
            <span class="tiny muted">${escapeHtml(job.message || "No status message")}</span>
          </li>
        `
      )
      .join("");

    app.innerHTML = `
      <section class="page">
        ${sectionHeader(
          "Dashboard",
          "Overview of scraping, NLP processing, and risk/sentiment analytics."
        )}

        <div class="grid grid-4">${statCards}</div>

        <div class="grid grid-2">
          <article class="card">
            <h3>Latest Scraper Jobs</h3>
            <ul class="list">${latestJobs || "<li class='small muted'>No jobs available.</li>"}</ul>
          </article>

          <article class="card">
            <h3>Distributions</h3>
            <p class="small muted">Sentiment</p>
            ${barRows(Object.entries(dashboard.sentiment_distribution || {}))}
            <p class="small muted" style="margin-top:10px;">Risk Levels</p>
            ${barRows(Object.entries(dashboard.risk_level_distribution || {}))}
          </article>
        </div>
      </section>
    `;
  } catch (error) {
    showError(error);
  }
}

async function renderCompanies() {
  setActiveNav("companies");
  showLoading("Loading companies...");

  try {
    const searchValue = state.companySearch.trim();
    const allCompanies = searchValue ? await fetchAllCompaniesForSearch() : [];
    const companies = searchValue ? filterCompanies(allCompanies, searchValue) : [];

    app.innerHTML = `
      <section class="page">
        ${sectionHeader("Companies", "Search by company name or ticker and review your tracked universe.")}

        <article class="card">
          <form id="companySearchForm" class="row">
            <input class="input" name="search" value="${escapeHtml((state.companySearch || "").toUpperCase())}" placeholder="Search company name, ticker, or company ID" />
            <button class="btn" type="submit">Search</button>
            <button class="btn btn-muted" type="button" id="clearCompanySearch">Clear</button>
            <a class="btn btn-secondary" href="#add-company">Add Company</a>
          </form>
        </article>

        <div class="grid grid-3">
          ${
            !searchValue
              ? "<article class='card small muted'>Type a company name or ticker and click Search.</article>"
              : companies.length
                ? companies
                    .map(
                      (c) => `
                    <article class="card">
                      <h3>${escapeHtml(c.name)} (${escapeHtml(c.ticker)})</h3>
                      <p class="tiny muted">${escapeHtml(c.sector || "N/A")} | ${escapeHtml(c.country || "N/A")}</p>
                      <p class="small muted">${escapeHtml(c.description || "No description")}</p>
                    </article>
                  `
                    )
                    .join("")
                : "<article class='card small muted'>No companies found for this search.</article>"
          }
        </div>
      </section>
    `;

    const companySearchForm = document.getElementById("companySearchForm");
    const companySearchInput = companySearchForm?.querySelector('input[name="search"]');

    companySearchInput?.addEventListener("input", (event) => {
      const input = event.currentTarget;
      const upper = input.value.toUpperCase();
      if (input.value !== upper) input.value = upper;
    });

    companySearchForm?.addEventListener("submit", (event) => {
      event.preventDefault();
      state.companySearch = event.currentTarget.search.value.trim().toUpperCase();
      renderCompanies();
    });

    document.getElementById("clearCompanySearch")?.addEventListener("click", () => {
      state.companySearch = "";
      renderCompanies();
    });
  } catch (error) {
    showError(error);
  }
}

async function renderAddCompany() {
  setActiveNav("add-company");

  app.innerHTML = `
    <section class="page">
      ${sectionHeader("Add Company", "Create company records for disclosure tracking and classification workflows.")}

      <form id="addCompanyForm" class="card form-grid">
        <input class="input" name="name" placeholder="Company Name" required />
        <input class="input" name="ticker" placeholder="Ticker" required />
        <input class="input" name="sector" placeholder="Sector" />
        <input class="input" name="country" placeholder="Country" />
        <textarea class="textarea full" name="description" placeholder="Description"></textarea>
        <div class="full row">
          <button class="btn" type="submit">Create Company</button>
          <a class="btn btn-muted" href="#companies">Back</a>
        </div>
        <div id="addCompanyMessage" class="full"></div>
      </form>
    </section>
  `;

  document.getElementById("addCompanyForm")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const message = document.getElementById("addCompanyMessage");
    if (message) message.innerHTML = "";

    const payload = {
      name: form.name.value.trim(),
      ticker: form.ticker.value.trim().toUpperCase(),
      sector: form.sector.value.trim() || null,
      country: form.country.value.trim() || null,
      description: form.description.value.trim() || null,
    };

    try {
      await api.createCompany(payload);
      form.reset();
      state.companyUniverse = null;
      if (message) message.innerHTML = `<div class="notice">Company created successfully.</div>`;
    } catch (error) {
      if (message) message.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
    }
  });
}

function documentsFilterHtml(filters) {
  const docTypes = [
    "",
    "Earnings Call Transcript",
    "Annual Report",
    "Quarterly Report",
    "Corporate Disclosure",
    "Risk Filing",
  ];

  return `
    <form id="documentsFilterForm" class="card form-grid">
      <input class="input" name="search" value="${escapeHtml((filters.search || "").toUpperCase())}" placeholder="Search company or ticker" />
      <input class="input" name="year" value="${escapeHtml(filters.year)}" placeholder="Year" />
      <select class="select" name="document_type">
        ${docTypes
          .map((value) => `<option value="${escapeHtml(value)}" ${filters.document_type === value ? "selected" : ""}>${
            value || "All Document Types"
          }</option>`)
          .join("")}
      </select>
      <select class="select" name="risk_level">
        ${["", "Low", "Medium", "High"]
          .map((value) => `<option value="${escapeHtml(value)}" ${filters.risk_level === value ? "selected" : ""}>${
            value || "All Risk Levels"
          }</option>`)
          .join("")}
      </select>
      <select class="select" name="sentiment">
        ${["", "Positive", "Neutral", "Negative"]
          .map((value) => `<option value="${escapeHtml(value)}" ${filters.sentiment === value ? "selected" : ""}>${
            value || "All Sentiments"
          }</option>`)
          .join("")}
      </select>

      <div class="row">
        <button class="btn" type="submit">Apply Filters</button>
        <button class="btn btn-muted" id="resetDocumentFilters" type="button">Reset</button>
      </div>
    </form>
  `;
}

function hasDocumentFilters(filters) {
  return Object.values(filters || {}).some((value) => String(value || "").trim() !== "");
}

async function renderDocuments() {
  setActiveNav("documents");
  showLoading("Loading documents...");

  try {
    const shouldShowDocumentCards = hasDocumentFilters(state.documentFilters);
    const docs = shouldShowDocumentCards ? await api.getDocuments(state.documentFilters) : [];
    const documentCardsMarkup = shouldShowDocumentCards
      ? docs.length
        ? docs
            .map(
              (d) => `
                    <article class="card">
                      <h3>${escapeHtml(d.title || `${d.document_type} ${d.year}`)}</h3>
                      <p class="tiny muted">${escapeHtml(d.document_type)} | ${escapeHtml(d.year)}</p>
                      <p class="small muted">${escapeHtml(shortText(d.cleaned_text || d.raw_text, 260))}</p>
                      <div class="row">
                        <a class="btn btn-secondary" href="#document/${d.id}">View Detail</a>
                      </div>
                    </article>
                  `
            )
            .join("")
        : "<article class='card small muted'>No documents match current filters.</article>"
      : "";

    app.innerHTML = `
      <section class="page">
        ${sectionHeader("Documents", "Explore scraped disclosures with filter controls and detail drill-down.")}

        ${documentsFilterHtml(state.documentFilters)}

        ${
          !shouldShowDocumentCards
            ? "<p class='small muted'>Apply at least one filter to view documents.</p>"
            : ""
        }
        <div class="grid grid-3">
          ${documentCardsMarkup}
        </div>
      </section>
    `;

    const documentsFilterForm = document.getElementById("documentsFilterForm");
    const documentsSearchInput = documentsFilterForm?.querySelector('input[name="search"]');

    documentsSearchInput?.addEventListener("input", (event) => {
      const input = event.currentTarget;
      const upper = input.value.toUpperCase();
      if (input.value !== upper) input.value = upper;
    });

    documentsFilterForm?.addEventListener("submit", (event) => {
      event.preventDefault();
      state.documentFilters = {
        search: event.currentTarget.search.value.trim().toUpperCase(),
        year: event.currentTarget.year.value.trim(),
        document_type: event.currentTarget.document_type.value,
        risk_level: event.currentTarget.risk_level.value,
        sentiment: event.currentTarget.sentiment.value,
      };
      renderDocuments();
    });

    document.getElementById("resetDocumentFilters")?.addEventListener("click", () => {
      state.documentFilters = {
        search: "",
        year: "",
        document_type: "",
        risk_level: "",
        sentiment: "",
      };
      renderDocuments();
    });
  } catch (error) {
    showError(error);
  }
}

async function renderDocumentDetail(id) {
  setActiveNav("documents");
  showLoading("Loading document detail...");

  try {
    const detail = await api.getDocument(id);

    const riskKeywords = detail.risk?.keyword_counts_json
      ? Object.entries(detail.risk.keyword_counts_json)
          .filter(([, count]) => Number(count) > 0)
          .map(([k, v]) => `<li>${escapeHtml(k)}: ${escapeHtml(v)}</li>`)
          .join("")
      : "";

    const chunkRows = (detail.chunk_sentiment_preview || [])
      .slice(0, 10)
      .map((c) => `<li>Chunk ${escapeHtml(c.chunk_id)}: ${escapeHtml(c.sentiment_label)} (${escapeHtml(c.sentiment_score)})</li>`)
      .join("");

    const speakerRows = (detail.preprocessing?.speaker_segments_json || [])
      .slice(0, 8)
      .map((s) => `<li><strong>${escapeHtml(s.speaker)}:</strong> ${escapeHtml(shortText(s.text, 260))}</li>`)
      .join("");

    const topicCards = (detail.topics || [])
      .map(
        (t) => `
          <article class="card">
            <h4>${escapeHtml(t.topic_name)}</h4>
            <p class="small muted">Keywords: ${escapeHtml((t.top_keywords_json || []).join(", "))}</p>
            <p class="tiny muted">Score: ${escapeHtml(t.topic_score)}</p>
          </article>
        `
      )
      .join("");

    app.innerHTML = `
      <section class="page">
        <article class="card">
          <div class="row row-between">
            <div>
              <h2 class="page-title">${escapeHtml(
                detail.document.title || `${detail.document.document_type} ${detail.document.year}`
              )}</h2>
              <p class="small muted">${escapeHtml(detail.company.name)} (${escapeHtml(detail.company.ticker)}) | ${escapeHtml(
      detail.company.sector || "N/A"
    )}</p>
              <p class="tiny muted">${escapeHtml(detail.document.document_type)} | ${escapeHtml(detail.document.year)}</p>
              <p class="tiny muted">Source: <a href="${escapeHtml(detail.document.source_url || "#")}" target="_blank" rel="noreferrer">${escapeHtml(
      detail.document.source_url || "N/A"
    )}</a></p>
            </div>
            <div class="row">
              ${riskBadge(detail.risk?.risk_level)}
              ${sentimentBadge(detail.sentiment?.sentiment_label)}
            </div>
          </div>

          <div class="row" style="margin-top:10px;">
            <button id="runProcessBtn" class="btn">Run NLP Pipeline</button>
            <a href="#documents" class="btn btn-muted">Back to Documents</a>
          </div>
          <div id="processMessage"></div>
        </article>

        <div class="grid grid-2">
          <article class="card">
            <h3>Raw Text Preview</h3>
            <div class="code-box">${escapeHtml(shortText(detail.document.raw_text, 3200))}</div>
          </article>
          <article class="card">
            <h3>Cleaned Text Preview</h3>
            <div class="code-box">${escapeHtml(shortText(detail.document.cleaned_text, 3200))}</div>
          </article>
        </div>

        <div class="grid grid-2">
          <article class="card">
            <h3>Speaker Segmentation</h3>
            <ul class="list">${speakerRows || "<li class='small muted'>No speaker segments available.</li>"}</ul>
          </article>

          <article class="card">
            <h3>Sentiment and Risk</h3>
            <p class="small">Document Sentiment: <strong>${escapeHtml(detail.sentiment?.sentiment_label || "N/A")}</strong> (${escapeHtml(
      detail.sentiment?.sentiment_score ?? "N/A"
    )})</p>
            <p class="small">Risk Score: <strong>${escapeHtml(detail.risk?.risk_score ?? "N/A")}</strong> (${escapeHtml(
      detail.risk?.risk_level || "N/A"
    )})</p>
            <p class="small muted">Risk Keywords Found:</p>
            <ul class="list">${riskKeywords || "<li class='small muted'>No risk keywords detected.</li>"}</ul>
          </article>
        </div>

        <article class="card">
          <h3>Chunk-Level Sentiment Preview</h3>
          <ul class="list">${chunkRows || "<li class='small muted'>No chunk-level sentiment entries available.</li>"}</ul>
        </article>

        <div class="grid grid-3">${topicCards || "<article class='card small muted'>No topic records available.</article>"}</div>

        <article class="card">
          <h3>Summary</h3>
          <div class="code-box">${escapeHtml(detail.summary?.summary_text || "No summary available.")}</div>
        </article>
      </section>
    `;

    document.getElementById("runProcessBtn")?.addEventListener("click", async () => {
      const message = document.getElementById("processMessage");
      message.innerHTML = `<p class="small muted">Processing document...</p>`;
      try {
        await api.processDocument(id);
        message.innerHTML = `<div class="notice">Processing completed. Reloading detail...</div>`;
        setTimeout(() => renderDocumentDetail(id), 450);
      } catch (error) {
        message.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      }
    });
  } catch (error) {
    showError(error);
  }
}

async function renderScrape() {
  setActiveNav("scrape");
  showLoading("Loading scraping form...");

  try {
    const allCompanies = await fetchAllCompaniesForSearch();
    const letterOptions = scrapeLetterOptions(allCompanies);
    const filteredCompanies = filterScrapeCompanies(
      allCompanies,
      state.scrapeCompanyPicker.query,
      state.scrapeCompanyPicker.letter
    );

    app.innerHTML = `
      <section class="page">
        ${sectionHeader(
          "Scrape and ETL",
          "Submit disclosure URLs for scraping, parsing, normalization, and chunk generation. Fallback text is used when scrape fails."
        )}

        <form id="scrapeForm" class="card form-grid">
          <label class="tiny muted full">Company Picker</label>
          <input class="input" name="company_filter_query" value="${escapeHtml(
            state.scrapeCompanyPicker.query
          )}" placeholder="Filter company by name or ticker (e.g., DELL, BANK, BAC-PP)" />
          <select class="select" name="company_filter_letter">
            ${letterOptions
              .map((letter) => {
                const selected = (state.scrapeCompanyPicker.letter || "ALL") === letter ? "selected" : "";
                const label = letter === "ALL" ? "All Letters" : letter;
                return `<option value="${escapeHtml(letter)}" ${selected}>${escapeHtml(label)}</option>`;
              })
              .join("")}
          </select>

          <p id="scrapeCompanyStats" class="tiny muted full">
            Showing ${escapeHtml(filteredCompanies.length)} of ${escapeHtml(allCompanies.length)} companies.
          </p>

          <label class="tiny muted full">Existing Company (optional)</label>
          <select class="select full" name="company_id">
            ${buildCompanyOptions(filteredCompanies, state.scrapeCompanyPicker.selectedCompanyId)}
          </select>

          <input class="input" name="company_name" placeholder="Company name (if not selected)" />
          <input class="input" name="ticker" placeholder="Ticker (if not selected)" />
          <input class="input" name="source_url" placeholder="Source URL" required />

          <select class="select" name="document_type">
            ${[
              "Earnings Call Transcript",
              "Annual Report",
              "Quarterly Report",
              "Corporate Disclosure",
              "Risk Filing",
            ]
              .map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`)
              .join("")}
          </select>

          <input class="input" name="year" type="number" required value="${new Date().getFullYear()}" />
          <input class="input full" name="title" placeholder="Document title (optional)" />

          <div class="full row">
            <button class="btn" type="submit">Scrape and Store</button>
            <a class="btn btn-muted" href="#documents">Go to Documents</a>
          </div>

          <div id="scrapeMessage" class="full"></div>
        </form>
      </section>
    `;

    const scrapeForm = document.getElementById("scrapeForm");
    const companySelect = scrapeForm?.querySelector('select[name="company_id"]');
    const companyFilterQueryInput = scrapeForm?.querySelector('input[name="company_filter_query"]');
    const companyFilterLetterSelect = scrapeForm?.querySelector('select[name="company_filter_letter"]');
    const companyStats = document.getElementById("scrapeCompanyStats");

    const repaintCompanyOptions = () => {
      const query = companyFilterQueryInput?.value?.trim() || "";
      const letter = companyFilterLetterSelect?.value || "ALL";
      const filtered = filterScrapeCompanies(allCompanies, query, letter);
      state.scrapeCompanyPicker.query = query;
      state.scrapeCompanyPicker.letter = letter;

      const priorSelected = String(state.scrapeCompanyPicker.selectedCompanyId || "");
      const stillExists = filtered.some((c) => String(c.id) === priorSelected);
      if (!stillExists) {
        state.scrapeCompanyPicker.selectedCompanyId = "";
      }

      if (companySelect) {
        companySelect.innerHTML = buildCompanyOptions(filtered, state.scrapeCompanyPicker.selectedCompanyId);
      }
      if (companyStats) {
        companyStats.textContent = `Showing ${filtered.length} of ${allCompanies.length} companies.`;
      }
    };

    companyFilterQueryInput?.addEventListener("input", repaintCompanyOptions);
    companyFilterLetterSelect?.addEventListener("change", repaintCompanyOptions);
    companySelect?.addEventListener("change", (event) => {
      state.scrapeCompanyPicker.selectedCompanyId = event.currentTarget.value || "";
    });

    scrapeForm?.addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = document.getElementById("scrapeMessage");
      message.innerHTML = `<p class="small muted">Submitting scrape request...</p>`;

      const payload = {
        company_id: event.currentTarget.company_id.value ? Number(event.currentTarget.company_id.value) : null,
        company_name: event.currentTarget.company_name.value.trim() || null,
        ticker: event.currentTarget.ticker.value.trim().toUpperCase() || null,
        source_url: event.currentTarget.source_url.value.trim(),
        document_type: event.currentTarget.document_type.value,
        year: Number(event.currentTarget.year.value),
        title: event.currentTarget.title.value.trim() || null,
      };

      try {
        const doc = await api.scrapeDocument(payload);
        state.companyUniverse = null;
        state.llmDocumentUniverse = null;
        message.innerHTML = `
          <div class="notice">
            Document saved with ID <strong>${escapeHtml(doc.id)}</strong>.
            <a href="#document/${doc.id}">Open detail</a>
          </div>
        `;
      } catch (error) {
        message.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      }
    });
  } catch (error) {
    showError(error);
  }
}

async function renderLLM() {
  setActiveNav("llm");
  showLoading("Loading LLM summary panel...");

  try {
    const [allDocuments, rows] = await Promise.all([fetchAllDocumentsForLlm(), api.getLLMEvaluations()]);
    const yearOptions = llmYearOptions(allDocuments);
    const filteredDocuments = filterLlmDocuments(
      allDocuments,
      state.llmDocumentPicker.query,
      state.llmDocumentPicker.year
    );
    const selectedDocId = String(state.llmDocumentPicker.selectedDocumentId || "");
    if (selectedDocId && !filteredDocuments.some((d) => String(d.id) === selectedDocId)) {
      state.llmDocumentPicker.selectedDocumentId = "";
    }

    const docTitleById = new Map(
      allDocuments.map((d) => [d.id, d.title || `${d.document_type} ${d.year}`])
    );
    const latestRows = [];
    const seen = new Set();
    for (const row of rows) {
      const key = `${row.document_id}:${row.provider_name}`;
      if (seen.has(key)) continue;
      seen.add(key);
      latestRows.push(row);
    }

    app.innerHTML = `
      <section class="page">
        ${sectionHeader(
          "LLM Summary",
          "Generate provider summaries plus information extraction and review the latest provider outputs per document."
        )}

        <article class="card form-grid">
          <label class="tiny muted full">Document Picker</label>
          <input
            id="llmDocQuery"
            class="input"
            value="${escapeHtml((state.llmDocumentPicker.query || "").toUpperCase())}"
            placeholder="Filter by document ID, title, or type"
          />
          <select id="llmDocYear" class="select">
            ${yearOptions
              .map((year) => {
                const selected = (state.llmDocumentPicker.year || "ALL") === year ? "selected" : "";
                const label = year === "ALL" ? "All Years" : year;
                return `<option value="${escapeHtml(year)}" ${selected}>${escapeHtml(label)}</option>`;
              })
              .join("")}
          </select>
          <p id="llmDocStats" class="tiny muted full">
            Showing ${escapeHtml(filteredDocuments.length)} of ${escapeHtml(allDocuments.length)} documents.
          </p>
          <select id="llmDocumentSelect" class="select full">
            ${buildLlmDocumentOptions(filteredDocuments, state.llmDocumentPicker.selectedDocumentId)}
          </select>
          <button id="runLlmEvalBtn" class="btn">Generate Summaries</button>
          <div id="llmMessage"></div>
        </article>

        <article class="card">
          <p class="small muted">
            This page shows latest provider summaries and extracted disclosure signals. Internal evaluation metrics are hidden from end users.
          </p>
        </article>

        <article class="card table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th>Document</th>
                <th>Provider</th>
                <th>Model</th>
                <th>Summary</th>
                <th>Information Extraction</th>
                <th>Updated</th>
              </tr>
            </thead>
            <tbody>
              ${
                latestRows.length
                  ? latestRows
                      .map(
                        (r) => `
                      <tr>
                        <td>${escapeHtml(docTitleById.get(r.document_id) || `Document #${r.document_id}`)}</td>
                        <td>${escapeHtml(r.provider_name)}</td>
                        <td>${escapeHtml(r.model_name)}</td>
                        <td class="llm-summary-cell">${escapeHtml(r.output_preview || "No summary available.")}</td>
                        <td class="llm-extraction-cell">${escapeHtml(extractionPreviewText(parseExtractionFromNotes(r.notes)))}</td>
                        <td>${escapeHtml(new Date(r.created_at).toLocaleString())}</td>
                      </tr>
                    `
                      )
                      .join("")
                  : "<tr><td colspan='6'>No provider summary records found.</td></tr>"
              }
            </tbody>
          </table>
        </article>
      </section>
    `;

    const llmDocQueryInput = document.getElementById("llmDocQuery");
    const llmDocYearSelect = document.getElementById("llmDocYear");
    const llmDocSelect = document.getElementById("llmDocumentSelect");
    const llmDocStats = document.getElementById("llmDocStats");

    const repaintLlmDocuments = () => {
      const query = llmDocQueryInput?.value?.trim() || "";
      const year = llmDocYearSelect?.value || "ALL";
      const docs = filterLlmDocuments(allDocuments, query, year);

      state.llmDocumentPicker.query = query;
      state.llmDocumentPicker.year = year;

      const priorSelected = String(state.llmDocumentPicker.selectedDocumentId || "");
      const stillExists = docs.some((d) => String(d.id) === priorSelected);
      if (!stillExists) {
        state.llmDocumentPicker.selectedDocumentId = "";
      }

      if (llmDocSelect) {
        llmDocSelect.innerHTML = buildLlmDocumentOptions(docs, state.llmDocumentPicker.selectedDocumentId);
      }
      if (llmDocStats) {
        llmDocStats.textContent = `Showing ${docs.length} of ${allDocuments.length} documents.`;
      }
    };

    llmDocQueryInput?.addEventListener("input", (event) => {
      const input = event.currentTarget;
      const upper = input.value.toUpperCase();
      if (input.value !== upper) input.value = upper;
      repaintLlmDocuments();
    });
    llmDocYearSelect?.addEventListener("change", repaintLlmDocuments);
    llmDocSelect?.addEventListener("change", (event) => {
      state.llmDocumentPicker.selectedDocumentId = event.currentTarget.value || "";
    });

    document.getElementById("runLlmEvalBtn")?.addEventListener("click", async () => {
      const docId = (document.getElementById("llmDocumentSelect")?.value || "").trim();
      const message = document.getElementById("llmMessage");
      if (!docId) {
        message.innerHTML = `<div class="error">Please select a document first.</div>`;
        return;
      }

      message.innerHTML = `<p class="small muted">Generating provider summaries...</p>`;
      try {
        await api.evaluateLLM(Number(docId));
        message.innerHTML = `<div class="notice">Summary generation completed.</div>`;
        renderLLM();
      } catch (error) {
        message.innerHTML = `<div class="error">${escapeHtml(error.message)}</div>`;
      }
    });
  } catch (error) {
    showError(error);
  }
}

async function renderRoute() {
  const { page, id } = parseRoute();

  switch (page) {
    case "dashboard":
      return renderDashboard();
    case "companies":
      return renderCompanies();
    case "add-company":
      return renderAddCompany();
    case "documents":
      return renderDocuments();
    case "document":
      if (!id) {
        location.hash = "#documents";
        return;
      }
      return renderDocumentDetail(id);
    case "scrape":
      return renderScrape();
    case "llm":
      return renderLLM();
    case "experiments":
    case "benchmarks":
      location.hash = "#dashboard";
      return;
    default:
      location.hash = "#dashboard";
      return;
  }
}
