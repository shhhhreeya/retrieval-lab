"""Context + question -> cited answer. Provider .env se choose hota hai:
LLM_PROVIDER = gemini (default, free tier) | groq (free tier) | anthropic (paid)
"""
from __future__ import annotations

import os
import random
import time

from .config import LLM_MODEL, LLM_PROVIDER

SYSTEM = """You answer questions using ONLY the numbered sources provided.
- After every claim, cite the source number like [1] or [2][3].
- If the sources do not contain the answer, say: "Mujhe notes me ye nahi mila."
- If the sources come from different documents, say which document each point comes from.
- Sources marked VISUAL are machine-read descriptions of page images. Numbers read from plots (prefixed with ~) are approximate: say so. Exact numbers come from tables and text.
- Refer to documents by file name and page (e.g. bahdanau_nmt.pdf, p.5), never as "Document 2"; use [n] only for citations.
- Use LaTeX ($...$) only for real formulas, not for plain numbers.
- Do not use outside knowledge."""


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = []
    for n, h in enumerate(hits, 1):
        m = h["meta"]
        tag = ", VISUAL description of page image" if m.get("kind") == "visual" else ""
        blocks.append(f"[{n}] ({m['filename']}, page {m['page_number']}{tag})\n{h['text']}")
    return "SOURCES:\n\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def _gemini(prompt: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=2048),
    )
    return resp.text


def _groq(prompt: str) -> str:
    from openai import OpenAI  # Groq OpenAI-compatible hai

    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=1000,
    )
    return resp.choices[0].message.content


def _anthropic(prompt: str) -> str:
    import anthropic

    msg = anthropic.Anthropic().messages.create(
        model=LLM_MODEL, max_tokens=1000, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text


def _gemini_stream(prompt: str):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for chunk in client.models.generate_content_stream(
        model=LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, max_output_tokens=2048),
    ):
        if chunk.text:
            yield chunk.text


def _groq_stream(prompt: str):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        max_tokens=1000,
        stream=True,
    )
    for ev in stream:
        delta = ev.choices[0].delta.content if ev.choices else None
        if delta:
            yield delta


def _anthropic_stream(prompt: str):
    import anthropic

    with anthropic.Anthropic().messages.stream(
        model=LLM_MODEL, max_tokens=1000, system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        yield from stream.text_stream


STREAMERS = {"gemini": _gemini_stream, "groq": _groq_stream, "anthropic": _anthropic_stream}


def _retryable(e: Exception) -> bool:
    """503 UNAVAILABLE / 429 rate limit / overloaded jaise temporary errors."""
    msg = f"{type(e).__name__} {e}".lower()
    return any(t in msg for t in ("503", "429", "unavailable", "resource_exhausted", "overloaded", "rate limit", "timeout"))


def friendly_error(e: Exception) -> str:
    if _retryable(e):
        return "The language model is busy or rate-limited right now. Your sources were retrieved; please press Retry in a moment."
    return f"{type(e).__name__}: {e}"


def answer_stream(question: str, hits: list[dict], retries: int = 3):
    """Token-by-token generator (API ke liye). Pehla token aane se pehle temporary errors pe backoff ke saath retry."""
    prompt = build_prompt(question, hits)
    for attempt in range(retries + 1):
        started = False
        try:
            for tok in STREAMERS[LLM_PROVIDER](prompt):
                started = True
                yield tok
            return
        except Exception as e:
            if started or attempt == retries or not _retryable(e):
                raise
            time.sleep(2**attempt + random.random())  # ~1s, 2s, 4s


PROVIDERS = {"gemini": _gemini, "groq": _groq, "anthropic": _anthropic}


def answer(question: str, hits: list[dict]) -> str:
    return PROVIDERS[LLM_PROVIDER](build_prompt(question, hits))
