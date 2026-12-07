from pydantic import BaseModel


class Chunk(BaseModel):
    id: str
    text: str
    source: str
    source_type: str  # faq, manual, table, ticket
    section: str
    screen: str = ""
    message: str = ""


class SearchResult(BaseModel):
    chunk: Chunk
    score: float
    tier: int  # 0=message match, 1=faq direct, 2=search+SLM


class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    tier: int
    confidence: float
