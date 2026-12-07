import os
from pydantic_settings import BaseSettings

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Settings(BaseSettings):
    sources_dir: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "sources")
    glossary_path: str = os.path.join(_PROJECT_ROOT, "docs", "rag", "glossary.csv")
    port: int = 8101

    semantic_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 5
    similarity_threshold: float = 0.35
    high_confidence_threshold: float = 0.82

    model_config = {"env_file": os.path.join(_PROJECT_ROOT, "1_semantic_search", ".env"), "extra": "ignore"}


settings = Settings()
