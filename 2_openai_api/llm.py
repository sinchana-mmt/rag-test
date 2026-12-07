import logging

from openai import AzureOpenAI

from common.models import SearchResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a DigiTrail support assistant. Answer ONLY from the provided context.

Rules:
- Use simple English with at most 5 numbered steps.
- Use the exact button and screen names from the context.
- Cite the source (FAQ case number or Manual section).
- If the answer is not in the context, reply: "I could not find this in the documentation. Please contact support."
- Do not guess or add information not in the context."""


def generate_answer(question: str, results: list[SearchResult], cfg) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."

    context = _build_context(results)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]

    try:
        client = AzureOpenAI(
            azure_endpoint=cfg.llm_base_url.replace("/openai", ""),
            api_key=cfg.llm_api_key,
            api_version=cfg.llm_api_version,
        )
        resp = client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.llm_timeout,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.error("Azure OpenAI LLM failed: %s", e)
        return _fallback(results)


def generate_answer_stream(question: str, results: list[SearchResult], cfg):
    if not results:
        yield "I could not find this in the documentation. Please contact support."
        return

    context = _build_context(results)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]

    try:
        client = AzureOpenAI(
            azure_endpoint=cfg.llm_base_url.replace("/openai", ""),
            api_key=cfg.llm_api_key,
            api_version=cfg.llm_api_version,
        )
        stream = client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.llm_timeout,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        logger.error("Azure OpenAI stream failed: %s", e)
        yield _fallback(results)


def _build_context(results: list[SearchResult]) -> str:
    parts = []
    for r in results[:3]:
        parts.append(f"[Source: {r.chunk.section}]\n{r.chunk.text}")
    return "\n\n---\n\n".join(parts)


def _fallback(results: list[SearchResult]) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."
    return f"{results[0].chunk.text}\n\nSource: {results[0].chunk.section}"
