from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BACKEND_DIR / ".env"
DEFAULT_DB_PATH = BACKEND_DIR / "real_corpus_5500.db"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ENV_PATH), env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Web Scraper and Financial Text Analytics for Corporate Disclosures"
    api_prefix: str = "/"
    database_url: str = Field(
        default=f"sqlite:///{DEFAULT_DB_PATH.as_posix()}",
        alias="DATABASE_URL",
    )
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")
    kimi_api_key: str = Field(default="", alias="KIMI_API_KEY")
    kimi_base_url: str = Field(default="https://api.moonshot.cn/v1", alias="KIMI_BASE_URL")
    kimi_model: str = Field(default="kimi-k2", alias="KIMI_MODEL")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.1:8b", alias="OLLAMA_MODEL")
    llm_timeout_seconds: int = Field(default=45, alias="LLM_TIMEOUT_SECONDS")
    llm_max_source_chars: int = Field(default=12000, alias="LLM_MAX_SOURCE_CHARS")
    llm_consistency_runs: int = Field(default=2, alias="LLM_CONSISTENCY_RUNS")
    cors_origins_raw: str = Field(default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS")
    auto_seed: bool = Field(default=False, alias="AUTO_SEED")
    scraper_timeout_seconds: int = Field(default=12, alias="SCRAPER_TIMEOUT_SECONDS")
    scraper_min_text_length: int = Field(default=220, alias="SCRAPER_MIN_TEXT_LENGTH")
    enable_js_rendering_scraper: bool = Field(default=False, alias="ENABLE_JS_RENDERING_SCRAPER")

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
