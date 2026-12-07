from pydantic import BaseModel


class Chunk(BaseModel):
    id: str
    text: str
    source: str
    source_type: str
    section: str
    screen: str = ""
    message: str = ""


class SearchResult(BaseModel):
    chunk: Chunk
    score: float
    tier: int


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    tier: int
    confidence: float
