import logging

from openai import OpenAI

from app.config import settings
from app.models import SearchResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a DigiTrail support assistant. Answer ONLY from the provided context.

Rules:
- Use simple English with at most 5 numbered steps.
- Use the exact button and screen names from the context.
- Cite the source (FAQ case number or Manual section).
- If the answer is not in the context, reply: "I could not find this in the documentation. Please contact support."
- Do not guess or add information not in the context."""


def get_client() -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
    )


def generate_answer(question: str, results: list[SearchResult]) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."

    context = _build_context(results)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    try:
        client = get_client()
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout=settings.llm_timeout,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        return _fallback_answer(results)


def generate_answer_stream(question: str, results: list[SearchResult]):
    if not results:
        yield "I could not find this in the documentation. Please contact support."
        return

    context = _build_context(results)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]

    try:
        client = get_client()
        stream = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout=settings.llm_timeout,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        logger.error("LLM stream failed: %s", e)
        yield _fallback_answer(results)


def _build_context(results: list[SearchResult]) -> str:
    parts = []
    for r in results[:3]:
        source_label = r.chunk.section or r.chunk.source
        parts.append(f"[Source: {source_label}]\n{r.chunk.text}")
    return "\n\n---\n\n".join(parts)


def _fallback_answer(results: list[SearchResult]) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."
    best = results[0]
    return f"{best.chunk.text}\n\nSource: {best.chunk.section}"
