"""
Approach 1: Semantic Search (no LLM)
Hybrid retrieval (fastembed embeddings + BM25). Returns matched passages directly.
No model generation — the document text IS the answer.
Port: 8101
"""

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from common.glossary import load_glossary
from common.loaders import load_sources
from common.models import ChatRequest, ChatResponse

from config import settings
from search import build_index, get_chunk_count, search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DigiTrail — Semantic Search Only", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

APPROACH = "Semantic Search"


@app.on_event("startup")
async def startup():
    load_glossary(settings.glossary_path)
    chunks = load_sources(settings.sources_dir)
    if chunks:
        build_index(chunks, settings)
        logger.info("Loaded %d chunks", len(chunks))
    else:
        logger.warning("No sources in %s", settings.sources_dir)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "approach": APPROACH,
        "chunks_indexed": get_chunk_count(),
        "generation": "none — returns passages directly",
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    results = search(req.question, settings)

    if not results:
        return ChatResponse(
            answer="I could not find this in the documentation. Please contact support.",
            sources=[],
            tier=2,
            confidence=0.0,
        )

    best = results[0]
    answer = f"{best.chunk.text}\n\nSource: {best.chunk.section}"
    sources = [
        {"section": r.chunk.section, "source": r.chunk.source, "score": r.score}
        for r in results[:3]
    ]
    return ChatResponse(
        answer=answer, sources=sources, tier=best.tier, confidence=best.score
    )


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=settings.port, reload=True)
