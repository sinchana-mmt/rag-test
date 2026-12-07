import logging

from openai import OpenAI

from common.models import SearchResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a DigiTrail support assistant. Answer ONLY from the provided context.

Rules:
- Use simple English with at most 5 numbered steps.
- Use the exact button and screen names from the context.
- Cite the source (FAQ case number or Manual section).
- If the answer is not in the context, reply: "I could not find this in the documentation. Please contact support."
- Do not guess or add information not in the context.
/no_think"""


def generate_answer(question: str, results: list[SearchResult], cfg) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."

    context = _build_context(results)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]

    try:
        client = OpenAI(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key)
        resp = client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.llm_timeout,
        )
        answer = resp.choices[0].message.content.strip()
        return _strip_think_tags(answer)
    except Exception as e:
        logger.error("SLM failed: %s", e)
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
        client = OpenAI(base_url=cfg.llm_base_url, api_key=cfg.llm_api_key)
        stream = client.chat.completions.create(
            model=cfg.llm_model,
            messages=messages,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.llm_timeout,
            stream=True,
        )
        buffer = ""
        in_think = False
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                buffer += token
                if "<think>" in buffer:
                    in_think = True
                if "</think>" in buffer:
                    in_think = False
                    buffer = buffer.split("</think>", 1)[-1]
                    if buffer:
                        yield buffer
                    buffer = ""
                    continue
                if not in_think:
                    yield token
                    buffer = ""
    except Exception as e:
        logger.error("SLM stream failed: %s", e)
        yield _fallback(results)


def _strip_think_tags(text: str) -> str:
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _build_context(results: list[SearchResult]) -> str:
    parts = []
    for r in results[:3]:
        parts.append(f"[Source: {r.chunk.section}]\n{r.chunk.text}")
    return "\n\n---\n\n".join(parts)


def _fallback(results: list[SearchResult]) -> str:
    if not results:
        return "I could not find this in the documentation. Please contact support."
    return f"{results[0].chunk.text}\n\nSource: {results[0].chunk.section}"
