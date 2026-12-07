import os
from pydantic_settings import BaseSettings

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings(BaseSettings):
    llm_base_url: str = "https://digitrail-reports.openai.azure.com/openai"
    llm_api_key: str = ""
    llm_model: str = "gpt-4.1-aireports"
    llm_api_version: str = "2024-12-01-preview"
    embedding_model: str = "text-embedding-3-small"

    sources_dir: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "sources")
    glossary_path: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "glossary.csv")
    port: int = 8102

    max_tokens: int = 200
    temperature: float = 0.0
    llm_timeout: int = 40

    semantic_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 5
    similarity_threshold: float = 0.45
    high_confidence_threshold: float = 0.82

    model_config = {"env_file": os.path.join(_PROJECT_ROOT, "2_openai_api", ".env"), "extra": "ignore"}


settings = Settings()
