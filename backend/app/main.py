"""FastAPI backend.
Run (backend folder se):  uvicorn app.main:app --reload --port 8000
Docs/test UI:             http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import retrieval, store
from .chunking import make_chunks
from .config import DATA_DIR
from .llm import answer_stream, friendly_error
from .parsing import parse_pdf
from .vision import visual_chunks

ASSETS = DATA_DIR / "assets"
PROJECTS = DATA_DIR / "projects"
CHUNK_STRATEGY = "recursive_ctx"   # Phase 3/4.5 ke eval ka winner
DEFAULT_MODE = "hybrid"            # reranker optional toggle: mode="hybrid_rerank"
for d in (ASSETS, PROJECTS):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RAG Notes API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")


# ------------------------------------------------------------- helpers
def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-_")
    if len(s) < 2:
        raise HTTPException(400, "Project ka naam kam se kam 2 letters/numbers ka rakho.")
    return s[:40]


def collection(slug: str) -> str:
    return f"proj_{slug}"


def docs_path(slug: str) -> Path:
    return PROJECTS / slug / "docs.json"


def load_docs(slug: str) -> list[dict]:
    p = docs_path(slug)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def save_docs(slug: str, docs: list[dict]) -> None:
    p = docs_path(slug)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(docs, indent=2), encoding="utf-8")


def require_project(slug: str) -> str:
    slug = slugify(slug)
    if not (PROJECTS / slug).exists():
        raise HTTPException(404, f"Project '{slug}' nahi mila.")
    return slug


def asset_url(path_str: str | None) -> str | None:
    if not path_str:
        return None
    try:
        rel = Path(path_str).resolve().relative_to(ASSETS.resolve())
    except ValueError:
        return None
    return "/assets/" + rel.as_posix()


def source_payload(n: int, hit: dict) -> dict:
    m = hit["meta"]
    return {
        "n": n,
        "filename": m["filename"],
        "page": m["page_number"],
        "text": hit["text"],
        "score": hit["score"],
        "page_image": asset_url(m.get("page_image_path")),
        "images": [u for u in (asset_url(x) for x in (m.get("image_paths") or "").split("|") if x) if u],
        "has_table": bool(m.get("has_table")),
        "kind": m.get("kind", "text"),
    }


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


# ------------------------------------------------------------ projects
class ProjectIn(BaseModel):
    name: str


@app.get("/projects")
def list_projects():
    return [
        {"name": d.name, "documents": len(load_docs(d.name))}
        for d in sorted(PROJECTS.iterdir()) if d.is_dir()
    ]


@app.post("/projects")
def create_project(body: ProjectIn):
    slug = slugify(body.name)
    save_docs(slug, load_docs(slug))
    return {"name": slug, "documents": len(load_docs(slug))}


# ----------------------------------------------------------- documents
@app.post("/projects/{slug}/documents")
def upload_document(slug: str, file: UploadFile = File(...), vision: bool = False):
    slug = require_project(slug)
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Abhi sirf PDF files supported hain.")
    dest = PROJECTS / slug / "uploads" / Path(file.filename).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(file.file.read())

    pages = parse_pdf(dest, ASSETS)
    chunks = make_chunks(pages, CHUNK_STRATEGY)
    if not chunks:
        raise HTTPException(422, "Is PDF me text nahi mila (scanned PDF? OCR abhi supported nahi).")
    visual = visual_chunks(dest, pages) if vision else []
    store.add_chunks(collection(slug), chunks + visual)
    retrieval._bm25_index.cache_clear()  # BM25 index ko naye chunks dikhne chahiye

    record = {
        "doc_id": pages[0].doc_id,
        "filename": dest.name,
        "pages": len(pages),
        "text_pages": sum(1 for p in pages if p.text),
        "images": sum(len(p.image_paths) for p in pages),
        "tables": sum(p.num_tables for p in pages),
        "chunks": len(chunks),
        "strategy": CHUNK_STRATEGY,
        "visual_chunks": len(visual),
    }
    docs = [d for d in load_docs(slug) if d["doc_id"] != record["doc_id"]] + [record]
    save_docs(slug, docs)
    return record


@app.get("/projects/{slug}/documents")
def list_documents(slug: str):
    return load_docs(require_project(slug))


@app.get("/projects/{slug}/documents/{doc_id}/chunks")
def inspect_document(slug: str, doc_id: str):
    """Ingestion inspector: is document ke saare chunks (page ke hisaab se)."""
    slug = require_project(slug)
    data = store._collection(collection(slug)).get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    rows = [
        {
            "id": i,
            "page": m["page_number"],
            "text": t,
            "chars": len(t),
            "has_table": bool(m.get("has_table")),
            "kind": m.get("kind", "text"),
            "page_image": asset_url(m.get("page_image_path")),
        }
        for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
    ]
    return sorted(rows, key=lambda r: (r["page"], r["id"]))


@app.delete("/projects/{slug}/documents/{doc_id}")
def delete_document(slug: str, doc_id: str):
    slug = require_project(slug)
    store._collection(collection(slug)).delete(where={"doc_id": doc_id})
    retrieval._bm25_index.cache_clear()
    save_docs(slug, [d for d in load_docs(slug) if d["doc_id"] != doc_id])
    return {"deleted": doc_id}


# ---------------------------------------------------------------- chat
class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    mode: str = DEFAULT_MODE
    k: int = Field(default=5, ge=1, le=10)


@app.post("/projects/{slug}/chat")
def chat(slug: str, body: ChatIn):
    """Server-Sent Events: pehle 'sources', phir 'token' events, end me 'done'."""
    slug = require_project(slug)
    if body.mode not in retrieval.RETRIEVERS:
        raise HTTPException(400, f"mode in me se ek hona chahiye: {list(retrieval.RETRIEVERS)}")
    if not load_docs(slug):
        raise HTTPException(400, "Is project me abhi koi document nahi hai. Pehle PDF upload karo.")

    def stream():
        try:
            hits = retrieval.RETRIEVERS[body.mode](collection(slug), body.question, body.k)
            yield sse({"type": "sources", "sources": [source_payload(n, h) for n, h in enumerate(hits, 1)]})
            for tok in answer_stream(body.question, hits):
                yield sse({"type": "token", "text": tok})
            yield sse({"type": "done"})
        except Exception as e:  # frontend ko error dikhane ke liye
            logging.exception("chat failed")
            yield sse({"type": "error", "message": friendly_error(e)})

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
