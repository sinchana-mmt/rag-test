import json
import logging
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from app.config import settings
from app.glossary import load_glossary
from app.llm import generate_answer, generate_answer_stream
from app.loaders import load_sources
from app.models import ChatRequest, ChatResponse, SearchResult
from app.search import build_index, get_chunk_count, search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="DigiTrail Assistant", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    load_glossary()
    chunks = load_sources(settings.sources_dir)
    if chunks:
        build_index(chunks)
        logger.info("Loaded %d chunks from %s", len(chunks), settings.sources_dir)
    else:
        logger.warning("No source documents found in %s", settings.sources_dir)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "chunks_indexed": get_chunk_count(),
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    results = search(req.question)
    tier, confidence, answer, sources = _resolve(req.question, results)
    return ChatResponse(answer=answer, sources=sources, tier=tier, confidence=confidence)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    results = search(req.question)
    tier, confidence, _, sources = _resolve(req.question, results, skip_llm=True)

    if tier <= 1:
        answer_text = _tier_01_answer(results)

        async def tier01_stream():
            yield {"data": json.dumps({"type": "sources", "sources": sources, "tier": tier})}
            yield {"data": json.dumps({"type": "token", "token": answer_text})}
            yield {"data": json.dumps({"type": "done"})}

        return EventSourceResponse(tier01_stream())

    async def llm_stream():
        yield {"data": json.dumps({"type": "sources", "sources": sources, "tier": tier})}
        for token in generate_answer_stream(req.question, results):
            yield {"data": json.dumps({"type": "token", "token": token})}
        yield {"data": json.dumps({"type": "done"})}

    return EventSourceResponse(llm_stream())


@app.post("/api/reindex")
async def reindex():
    load_glossary()
    chunks = load_sources(settings.sources_dir)
    build_index(chunks)
    return {"status": "reindexed", "chunks": len(chunks)}


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = os.path.join(os.path.dirname(__file__), "..", "static", "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


def _resolve(
    question: str,
    results: list[SearchResult],
    skip_llm: bool = False,
) -> tuple[int, float, str, list[dict]]:
    if not results:
        return (
            2,
            0.0,
            "I could not find this in the documentation. Please contact support.",
            [],
        )

    sources = [
        {"section": r.chunk.section, "source": r.chunk.source, "score": r.score}
        for r in results[:3]
    ]

    best = results[0]

    if best.tier == 0:
        return 0, 1.0, _tier_01_answer(results), sources

    if best.tier == 1 and best.chunk.source_type == "faq":
        return 1, best.score, _tier_01_answer(results), sources

    if skip_llm:
        return 2, best.score, "", sources

    answer = generate_answer(question, results)
    return 2, best.score, answer, sources


def _tier_01_answer(results: list[SearchResult]) -> str:
    best = results[0]
    return f"{best.chunk.text}\n\nSource: {best.chunk.section}"
