import logging
import os
import re
from difflib import SequenceMatcher

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import settings
from app.glossary import expand_query
from app.models import Chunk, SearchResult

logger = logging.getLogger(__name__)

_embedder = None
_chunks: list[Chunk] = []
_embeddings: np.ndarray | None = None
_bm25: BM25Okapi | None = None
_message_index: dict[str, Chunk] = {}


def _get_openai_client():
    from openai import OpenAI
    return OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)


def _embed_texts_openai(texts: list[str]) -> np.ndarray:
    client = _get_openai_client()
    batch_size = 100
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
        for item in resp.data:
            all_embeddings.append(item.embedding)
    return np.array(all_embeddings)


def _get_fastembed():
    global _embedder
    if _embedder is None:
        try:
            from fastembed import TextEmbedding
            _embedder = TextEmbedding(model_name=settings.embedding_model)
        except Exception as e:
            logger.warning("fastembed not available: %s", e)
            _embedder = False
    return _embedder


def _embed_texts(texts: list[str]) -> np.ndarray:
    if settings.llm_provider == "openai" or settings.embedding_model.startswith("text-embedding"):
        return _embed_texts_openai(texts)
    embedder = _get_fastembed()
    if embedder and embedder is not False:
        return np.array(list(embedder.embed(texts)))
    return _embed_texts_openai(texts)


def build_index(chunks: list[Chunk]) -> None:
    global _chunks, _embeddings, _bm25, _message_index

    _chunks = chunks
    if not chunks:
        logger.warning("No chunks to index")
        return

    texts = [c.text for c in chunks]

    logger.info("Embedding %d chunks...", len(texts))
    try:
        _embeddings = _embed_texts(texts)
    except Exception as e:
        logger.error("Embedding failed: %s — search will use BM25 only", e)
        _embeddings = None

    tokenized = [_tokenize(t) for t in texts]
    _bm25 = BM25Okapi(tokenized)

    _message_index = {}
    for chunk in chunks:
        if chunk.message:
            key = _normalize(chunk.message)
            _message_index[key] = chunk

    logger.info(
        "Index built: %d chunks, %d messages indexed", len(chunks), len(_message_index)
    )


def search(query: str) -> list[SearchResult]:
    if not _chunks:
        return []

    message_match = _match_message(query)
    if message_match:
        return [SearchResult(chunk=message_match, score=1.0, tier=0)]

    expanded = expand_query(query)

    semantic_scores = _semantic_search(expanded)
    bm25_scores = _bm25_search(expanded)

    combined: dict[int, float] = {}
    if semantic_scores:
        for idx, score in semantic_scores.items():
            combined[idx] = settings.semantic_weight * score
    for idx, score in bm25_scores.items():
        combined.setdefault(idx, 0.0)
        combined[idx] += settings.bm25_weight * score

    if not semantic_scores:
        for idx in combined:
            combined[idx] = combined[idx] / settings.bm25_weight

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in ranked[: settings.top_k]:
        if score < settings.similarity_threshold:
            continue
        chunk = _chunks[idx]
        tier = 1 if chunk.source_type == "faq" and score >= settings.high_confidence_threshold else 2
        results.append(SearchResult(chunk=chunk, score=round(score, 4), tier=tier))

    return results


def _match_message(query: str) -> Chunk | None:
    q_norm = _normalize(query)
    if not q_norm:
        return None

    best_score = 0.0
    best_chunk = None
    for key, chunk in _message_index.items():
        if key in q_norm or q_norm in key:
            return chunk
        ratio = SequenceMatcher(None, q_norm, key).ratio()
        if ratio > best_score:
            best_score = ratio
            best_chunk = chunk

    if best_score >= 0.75:
        return best_chunk
    return None


def _semantic_search(query: str) -> dict[int, float]:
    if _embeddings is None:
        return {}
    try:
        q_emb = _embed_texts([query])[0]
    except Exception as e:
        logger.error("Query embedding failed: %s", e)
        return {}
    norms = np.linalg.norm(_embeddings, axis=1) * np.linalg.norm(q_emb)
    norms = np.where(norms == 0, 1, norms)
    similarities = np.dot(_embeddings, q_emb) / norms
    top_indices = np.argsort(similarities)[::-1][: settings.top_k * 2]
    return {int(i): float(similarities[i]) for i in top_indices if similarities[i] > 0.2}


def _bm25_search(query: str) -> dict[int, float]:
    if _bm25 is None:
        return {}
    tokens = _tokenize(query)
    scores = _bm25.get_scores(tokens)
    if scores.max() > 0:
        scores = scores / scores.max()
    top_indices = np.argsort(scores)[::-1][: settings.top_k * 2]
    return {int(i): float(scores[i]) for i in top_indices if scores[i] > 0.05}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def get_chunk_count() -> int:
    return len(_chunks)
