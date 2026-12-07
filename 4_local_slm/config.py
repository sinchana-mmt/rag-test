import os
from pydantic_settings import BaseSettings

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings(BaseSettings):
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen3:1.7b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    sources_dir: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "sources")
    glossary_path: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "glossary.csv")
    port: int = 8104

    max_tokens: int = 200
    temperature: float = 0.0
    llm_timeout: int = 60

    semantic_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 5
    similarity_threshold: float = 0.45
    high_confidence_threshold: float = 0.82

    model_config = {"env_file": os.path.join(_PROJECT_ROOT, "4_local_slm", ".env"), "extra": "ignore"}


settings = Settings()
