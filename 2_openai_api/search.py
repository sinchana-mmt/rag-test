import logging
import re
from difflib import SequenceMatcher

import numpy as np
from openai import AzureOpenAI
from rank_bm25 import BM25Okapi

from common.glossary import expand_query
from common.models import Chunk, SearchResult

logger = logging.getLogger(__name__)

_chunks: list[Chunk] = []
_embeddings: np.ndarray | None = None
_bm25: BM25Okapi | None = None
_message_index: dict[str, Chunk] = {}


def _embed_openai(texts: list[str], cfg) -> np.ndarray:
    client = AzureOpenAI(
        azure_endpoint=cfg.llm_base_url.replace("/openai", ""),
        api_key=cfg.llm_api_key,
        api_version=cfg.llm_api_version,
    )
    all_emb = []
    for i in range(0, len(texts), 100):
        resp = client.embeddings.create(model=cfg.embedding_model, input=texts[i : i + 100])
        all_emb.extend([item.embedding for item in resp.data])
    return np.array(all_emb)


def build_index(chunks: list[Chunk], cfg) -> None:
    global _chunks, _embeddings, _bm25, _message_index
    _chunks = chunks
    if not chunks:
        return

    texts = [c.text for c in chunks]
    logger.info("Embedding %d chunks via OpenAI (%s)...", len(texts), cfg.embedding_model)
    try:
        _embeddings = _embed_openai(texts, cfg)
    except Exception as e:
        logger.error("OpenAI embedding failed: %s — BM25 only", e)
        _embeddings = None

    _bm25 = BM25Okapi([_tokenize(t) for t in texts])

    _message_index = {}
    for chunk in chunks:
        if chunk.message:
            _message_index[_normalize(chunk.message)] = chunk
    logger.info("Index: %d chunks, %d messages", len(chunks), len(_message_index))


def search(query: str, cfg) -> list[SearchResult]:
    if not _chunks:
        return []
    msg = _match_message(query)
    if msg:
        return [SearchResult(chunk=msg, score=1.0, tier=0)]

    expanded = expand_query(query)
    semantic = _semantic_search(expanded, cfg)
    bm25 = _bm25_search(expanded, cfg)

    combined: dict[int, float] = {}
    if semantic:
        for idx, s in semantic.items():
            combined[idx] = cfg.semantic_weight * s
    for idx, s in bm25.items():
        combined.setdefault(idx, 0.0)
        combined[idx] += cfg.bm25_weight * s
    if not semantic:
        for idx in combined:
            combined[idx] /= cfg.bm25_weight

    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in ranked[: cfg.top_k]:
        if score < cfg.similarity_threshold:
            continue
        chunk = _chunks[idx]
        tier = 1 if chunk.source_type == "faq" and score >= cfg.high_confidence_threshold else 2
        results.append(SearchResult(chunk=chunk, score=round(score, 4), tier=tier))
    return results


def _match_message(query: str) -> Chunk | None:
    q = _normalize(query)
    if not q:
        return None
    best_score, best = 0.0, None
    for key, chunk in _message_index.items():
        if key in q or q in key:
            return chunk
        ratio = SequenceMatcher(None, q, key).ratio()
        if ratio > best_score:
            best_score, best = ratio, chunk
    return best if best_score >= 0.75 else None


def _semantic_search(query: str, cfg) -> dict[int, float]:
    if _embeddings is None:
        return {}
    try:
        q_emb = _embed_openai([query], cfg)[0]
    except Exception:
        return {}
    norms = np.linalg.norm(_embeddings, axis=1) * np.linalg.norm(q_emb)
    norms = np.where(norms == 0, 1, norms)
    sims = np.dot(_embeddings, q_emb) / norms
    top = np.argsort(sims)[::-1][: cfg.top_k * 2]
    return {int(i): float(sims[i]) for i in top if sims[i] > 0.2}


def _bm25_search(query: str, cfg) -> dict[int, float]:
    if _bm25 is None:
        return {}
    tokens = _tokenize(query)
    scores = _bm25.get_scores(tokens)
    if scores.max() > 0:
        scores /= scores.max()
    top = np.argsort(scores)[::-1][: cfg.top_k * 2]
    return {int(i): float(scores[i]) for i in top if scores[i] > 0.05}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def get_chunk_count() -> int:
    return len(_chunks)
