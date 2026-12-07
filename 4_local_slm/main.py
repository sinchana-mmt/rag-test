"""
Approach 4: Local SLM (1.7B via Ollama)
Local fastembed embeddings + BM25 for retrieval.
Ollama qwen3:1.7b for answer generation. Lightweight, runs on CPU.
Fully offline. Requires: ollama pull qwen3:1.7b
Port: 8104
"""

import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from common.glossary import load_glossary
from common.loaders import load_sources
from common.models import ChatRequest, ChatResponse

from config import settings
from search import build_index, get_chunk_count, search
from llm import generate_answer, generate_answer_stream

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DigiTrail — Local SLM", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

APPROACH = "Local SLM (1.7B)"


@app.on_event("startup")
async def startup():
    load_glossary(settings.glossary_path)
    chunks = load_sources(settings.sources_dir)
    if chunks:
        build_index(chunks, settings)
        logger.info("Loaded %d chunks", len(chunks))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "approach": APPROACH,
        "chunks_indexed": get_chunk_count(),
        "embedding": "fastembed (local)",
        "llm": settings.llm_model,
        "llm_url": settings.llm_base_url,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    results = search(req.question, settings)
    if not results:
        return ChatResponse(
            answer="I could not find this in the documentation. Please contact support.",
            sources=[], tier=2, confidence=0.0,
        )

    best = results[0]
    sources = [{"section": r.chunk.section, "source": r.chunk.source, "score": r.score} for r in results[:3]]

    if best.tier <= 1:
        answer = f"{best.chunk.text}\n\nSource: {best.chunk.section}"
        return ChatResponse(answer=answer, sources=sources, tier=best.tier, confidence=best.score)

    answer = generate_answer(req.question, results, settings)
    return ChatResponse(answer=answer, sources=sources, tier=2, confidence=best.score)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    results = search(req.question, settings)
    sources = [{"section": r.chunk.section, "source": r.chunk.source, "score": r.score} for r in results[:3]]
    tier = results[0].tier if results else 2

    if not results:
        async def empty():
            yield {"data": json.dumps({"type": "token", "token": "I could not find this in the documentation. Please contact support."})}
            yield {"data": json.dumps({"type": "done"})}
        return EventSourceResponse(empty())

    if tier <= 1:
        text = f"{results[0].chunk.text}\n\nSource: {results[0].chunk.section}"
        async def direct():
            yield {"data": json.dumps({"type": "sources", "sources": sources, "tier": tier})}
            yield {"data": json.dumps({"type": "token", "token": text})}
            yield {"data": json.dumps({"type": "done"})}
        return EventSourceResponse(direct())

    async def stream():
        yield {"data": json.dumps({"type": "sources", "sources": sources, "tier": 2})}
        for token in generate_answer_stream(req.question, results, settings):
            yield {"data": json.dumps({"type": "token", "token": token})}
        yield {"data": json.dumps({"type": "done"})}
    return EventSourceResponse(stream())


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(os.path.join(os.path.dirname(__file__), "index.html"), encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=settings.port, reload=True)
