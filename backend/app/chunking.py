"""Chunking strategies (Phase 3).

Rule: chunk kabhi page boundary cross nahi karta -> page number hamesha exact,
aur saari strategies ke eval numbers aapas me comparable rehte hain.

Strategies:
  fixed            naive: har 800 char pe kaato, overlap nahi, separators ka dhyan nahi
  recursive        paragraph > line > sentence > word pe todta hai (800 / overlap 120)  [Phase 1 wala]
  recursive_400    chhote chunks
  recursive_1200   bade chunks
  recursive_ctx    recursive + har chunk ke aage '[Paper title | section]' header
  section          headings ("3.2 Attention", "Abstract"...) pe todta hai, chhote tukde merge karta hai
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .parsing import PageData


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    strategy: str
    image_paths: list[str] = field(default_factory=list)
    page_image_path: str = ""
    has_table: bool = False
    kind: str = "text"  # "text" | "visual" (vision LLM ne page image se banaya)


def _mk(pg: PageData, k: int, text: str, strategy: str) -> Chunk:
    return Chunk(
        chunk_id=f"{pg.doc_id}-p{pg.page_number}-c{k}",
        doc_id=pg.doc_id,
        filename=pg.filename,
        page_number=pg.page_number,
        text=text,
        strategy=strategy,
        image_paths=pg.image_paths,
        page_image_path=pg.page_image_path,
        has_table=pg.num_tables > 0,
    )


# ---------------------------------------------------------------- fixed
def fixed_chunks(pages: list[PageData], size: int = CHUNK_SIZE) -> list[Chunk]:
    out: list[Chunk] = []
    for pg in pages:
        t = pg.text
        for k, i in enumerate(range(0, len(t), size)):
            piece = t[i : i + size].strip()
            if piece:
                out.append(_mk(pg, k, piece, "fixed"))
    return out


# ------------------------------------------------------------ recursive
def make_recursive(size: int, overlap: int, name: str):
    def fn(pages: list[PageData]) -> list[Chunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        out: list[Chunk] = []
        for pg in pages:
            if pg.text:
                for k, piece in enumerate(splitter.split_text(pg.text)):
                    out.append(_mk(pg, k, piece, name))
        return out
    return fn


# -------------------------------------------------------------- section
# "1 Introduction", "3.2.1 Scaled Dot-Product Attention", "Abstract", "References", "A Appendix"
HEADING = re.compile(
    r"^(?:\d+(?:\.\d+){0,3}\.?\s+[A-Z][^\n]{1,80}"
    r"|(?:Abstract|Acknowledg(?:e)?ments?|References|Appendix|Conclusions?)\b[^\n]{0,40})$"
)


NUM_ONLY = re.compile(r"^(\d{1,2})((?:\.\d{1,2}){0,3})\.?$")  # "5.3"  (PyMuPDF aksar number aur title alag line me deta hai)


def heading_positions(text: str) -> list[tuple[int, str]]:
    """[(char_offset, "5.3 Optimizer"), ...]. Single-line ("3.2 Attention") aur
    two-line ("5.3" newline "Optimizer") dono headings pakadta hai."""
    out: list[tuple[int, str]] = []
    lines = text.split("\n")
    pos, i = 0, 0
    while i < len(lines):
        s = lines[i].strip()
        title, used = None, 1
        if s and len(s) < 90 and HEADING.match(s) and not s.endswith((".", ",")):
            title = s
        else:
            m = NUM_ONLY.match(s)
            if m and 1 <= int(m.group(1)) <= 15 and i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and nxt[0].isupper() and len(nxt) < 80 and not nxt.endswith((".", ",")):
                    title, used = f"{s} {nxt}", 2
        if title:
            out.append((pos, title))
        pos += sum(len(l) + 1 for l in lines[i : i + used])
        i += used
    return out


def split_by_headings(text: str) -> list[str]:
    """Page text ko heading positions pe tod ke sections (heading + body) me."""
    cuts = [0] + [p for p, _ in heading_positions(text) if p > 0] + [len(text)]
    return [text[x:y].strip() for x, y in zip(cuts, cuts[1:]) if text[x:y].strip()]


def section_chunks(pages: list[PageData], min_chars: int = 200, max_chars: int = 1200) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
    )
    out: list[Chunk] = []
    for pg in pages:
        if not pg.text:
            continue
        # 1) heading pe todo, 2) bahut chhote tukde pichle se jod do, 3) bahut bade ko recursive se todo
        merged: list[str] = []
        for sec in split_by_headings(pg.text):
            if merged and len(merged[-1]) < min_chars:
                merged[-1] += "\n" + sec
            else:
                merged.append(sec)
        if len(merged) > 1 and len(merged[-1]) < min_chars:
            merged[-2] += "\n" + merged.pop()
        pieces: list[str] = []
        for sec in merged:
            pieces.extend(splitter.split_text(sec) if len(sec) > max_chars else [sec])
        for k, piece in enumerate(pieces):
            out.append(_mk(pg, k, piece, "section"))
    return out


# ------------------------------------------------- recursive + context header
def _doc_title(filename: str) -> str:
    stem = filename.rsplit(".", 1)[0]
    return re.sub(r"[_\-]+", " ", stem).strip().title()


def recursive_ctx_chunks(pages: list[PageData], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """recursive + har chunk ke aage '[Paper title | section]' header.
    Multi-PDF corpus me 'the Transformer' jaise sawaal ko sahi document tak pahunchane ke liye."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out: list[Chunk] = []
    section = ""  # pichle page se carry hota hai
    for pg in pages:
        if not pg.text:
            continue
        title = _doc_title(pg.filename)
        heads = heading_positions(pg.text)
        for k, d in enumerate(splitter.create_documents([pg.text])):
            mid = d.metadata["start_index"] + len(d.page_content) // 2  # chunk ke beech tak ka last heading
            cur = section
            for p, t in heads:
                if p <= mid:
                    cur = t
            header = f"[{title} | {cur}]" if cur else f"[{title}]"
            out.append(_mk(pg, k, f"{header}\n{d.page_content}", "recursive_ctx"))
        if heads:
            section = heads[-1][1]
    return out


STRATEGIES: dict[str, Callable[[list[PageData]], list[Chunk]]] = {
    "fixed": fixed_chunks,
    "recursive": make_recursive(CHUNK_SIZE, CHUNK_OVERLAP, "recursive"),
    "recursive_400": make_recursive(400, 60, "recursive_400"),
    "recursive_1200": make_recursive(1200, 180, "recursive_1200"),
    "section": section_chunks,
    "recursive_ctx": recursive_ctx_chunks,
}


def make_chunks(pages: list[PageData], strategy: str = "recursive") -> list[Chunk]:
    return STRATEGIES[strategy](pages)
