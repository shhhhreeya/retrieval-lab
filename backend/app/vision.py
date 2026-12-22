"""Vision ingestion: figure/table/equation wale pages ka image Gemini ko do -> searchable 'visual' chunks.

Output cache hota hai (data/vision/...), to dobara ingest karne pe API call nahi lagti, aur fail hua run resume ho jaata hai.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import time
from pathlib import Path
from typing import Callable

import pymupdf

from .chunking import Chunk, _doc_title
from .config import DATA_DIR, LLM_MODEL
from .parsing import PageData

MODEL = os.getenv("VISION_MODEL") or LLM_MODEL
VISION_DIR = DATA_DIR / "vision"
SLEEP_S = 4.0  # free-tier rate limit ke liye har fresh call ke baad

PROMPT = """You are reading ONE page of a research paper as an image. Your output is indexed by a search engine that answers
questions about figures, tables and equations, so be precise and never invent anything.

Output one block per figure, table or displayed equation on the page, in reading order. Every block starts with a heading line:
### FIGURE <number>: <short title>
### TABLE <number>: <short title>
### EQUATION (<number>): <short title>
(Use the numbers printed on the page.) Each block must make sense on its own, because it is stored separately.

FIGURE / PLOT block:
- Caption: verbatim.
- Axes: label, range and unit of x and y; legend entries.
- Series: one line per series/line/bar with its name, the trend, AND its approximate readings in that same line,
  e.g. "RNNsearch-50: roughly flat, ~26 at x=20, ~27 at x=30". State each number only once, in that line.
  Prefix every value read from a plot with "~". If a value is not reliably readable, write "not readable" instead of guessing.
- Takeaway: one sentence.

TABLE block:
- Caption verbatim, then the complete table as a Markdown table with the EXACT numbers shown. Note which values are bold.

EQUATION block:
- The equation in LaTeX, then one sentence saying what each symbol means if the page defines it.

If the page has no figure, table or displayed equation, answer exactly: NONE
Do not describe ordinary paragraphs of text."""


# ------------------------------------------------------------ page selection
_CAPTION = re.compile(r"\b(?:Figure|Fig\.|Table)\s+\d+\s*[:.]")
_EQ_NUMBER = re.compile(r"(?m)^\(\d{1,2}\)\s*$")  # "(3)" akeli line = numbered equation


def needs_vision(pg: PageData) -> bool:
    return bool(pg.num_tables or pg.image_paths or _CAPTION.search(pg.text) or _EQ_NUMBER.search(pg.text))


# ----------------------------------------------------------------- gemini
def render_page(pdf_path: str | Path, page: int, dpi: int = 150) -> bytes:
    with pymupdf.open(pdf_path) as doc:
        return doc[page - 1].get_pixmap(dpi=dpi).tobytes("png")


def describe(png: bytes, retries: int = 3) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for attempt in range(retries + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), PROMPT],
                config=types.GenerateContentConfig(max_output_tokens=4096, temperature=0),
            )
            return resp.text or ""
        except Exception as e:
            transient = any(t in str(e) for t in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if attempt == retries or not transient:
                raise
            time.sleep(2 ** (attempt + 1) + random.random())
    return ""


# ------------------------------------------------------------------ chunks
def _cache_file(doc_id: str, page: int) -> Path:
    key = hashlib.sha1((PROMPT + MODEL).encode()).hexdigest()[:8]  # prompt/model badla to cache apne aap naya
    return VISION_DIR / doc_id / key / f"p{page:04d}.md"


def split_items(text: str) -> list[str]:
    text = text.strip()
    if not text or text.upper().startswith("NONE"):
        return []
    parts = re.split(r"(?m)^###\s+", text)
    return [p.strip() for p in parts if p.strip() and not p.strip().upper().startswith("NONE")]


def visual_chunks(
    pdf_path: str | Path,
    pages: list[PageData],
    describe_fn: Callable[[bytes], str] = describe,
    sleep_s: float = SLEEP_S,
    max_pages: int | None = None,
) -> list[Chunk]:
    out: list[Chunk] = []
    todo = [pg for pg in pages if needs_vision(pg)][:max_pages]
    print(f"  vision: {len(todo)} of {len(pages)} pages have figures/tables/equations")
    for pg in todo:
        cache = _cache_file(pg.doc_id, pg.page_number)
        if cache.exists():
            text = cache.read_text(encoding="utf-8")
        else:
            try:
                text = describe_fn(render_page(pdf_path, pg.page_number))
            except Exception as e:
                print(f"  vision skipped p.{pg.page_number}: {type(e).__name__}: {str(e)[:80]}")
                continue  # cache nahi likhte -> dobara chalane pe yahi page retry hoga
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(text, encoding="utf-8")
            time.sleep(sleep_s)
        title = _doc_title(pg.filename)
        for k, item in enumerate(split_items(text)):
            out.append(
                Chunk(
                    chunk_id=f"{pg.doc_id}-p{pg.page_number}-v{k}",
                    doc_id=pg.doc_id,
                    filename=pg.filename,
                    page_number=pg.page_number,
                    text=f"[{title} | visual description of page {pg.page_number}]\n### {item}",
                    strategy="visual",
                    image_paths=pg.image_paths,
                    page_image_path=pg.page_image_path,
                    has_table=pg.num_tables > 0,
                    kind="visual",
                )
            )
    return out
