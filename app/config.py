from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    llm_provider: str = "openai"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    embedding_model: str = "text-embedding-3-small"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "digitrac_assistant"

    host: str = "0.0.0.0"
    port: int = 8100

    semantic_weight: float = 0.7
    bm25_weight: float = 0.3
    top_k: int = 5
    similarity_threshold: float = 0.45
    high_confidence_threshold: float = 0.82

    max_tokens: int = 200
    temperature: float = 0.0
    llm_timeout: int = 40

    sources_dir: str = "docs/rag/sources"
    glossary_path: str = "docs/rag/glossary.csv"

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
