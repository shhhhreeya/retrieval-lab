"""Chroma wrapper. 1 project = 1 collection."""
from __future__ import annotations

import chromadb
from chromadb.utils import embedding_functions

from .chunking import Chunk
from .config import CHROMA_DIR, EMBED_MODEL, TOP_K

SEP = "|"  # Chroma metadata me list allowed nahi, isliye string join


def _collection(project: str):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    return client.get_or_create_collection(
        name=project, embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )


def add_chunks(project: str, chunks: list[Chunk]) -> int:
    if not chunks:
        return 0
    col = _collection(project)
    col.upsert(  # upsert -> re-ingest safe
        ids=[c.chunk_id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {
                "doc_id": c.doc_id,
                "filename": c.filename,
                "page_number": c.page_number,
                "strategy": c.strategy,
                "image_paths": SEP.join(c.image_paths),
                "page_image_path": c.page_image_path,
                "has_table": c.has_table,
                "kind": c.kind,
            }
            for c in chunks
        ],
    )
    return len(chunks)


def search(project: str, query: str, k: int = TOP_K) -> list[dict]:
    col = _collection(project)
    res = col.query(query_texts=[query], n_results=k)
    hits = []
    for i in range(len(res["ids"][0])):
        hits.append(
            {
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "meta": res["metadatas"][0][i],
                "score": 1 - res["distances"][0][i],  # cosine similarity
            }
        )
    return hits
