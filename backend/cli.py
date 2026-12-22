"""Usage:
  python cli.py ingest path/to/notes.pdf --project aiml
  python cli.py ask "What is the Baum-Welch algorithm?" --project aiml
  python cli.py inspect path/to/notes.pdf        # parsing + chunking dekho (no embeddings)
"""
import argparse
from pathlib import Path

from app.chunking import make_chunks
from app.config import DATA_DIR
from app.parsing import parse_pdf


def cmd_inspect(a):
    pages = parse_pdf(a.pdf, DATA_DIR / "assets")
    chunks = make_chunks(pages, a.strategy)
    print(f"pages={len(pages)}  images={sum(len(p.image_paths) for p in pages)}  "
          f"tables={sum(p.num_tables for p in pages)}  chunks={len(chunks)}")
    for c in chunks[: a.show]:
        print(f"\n--- {c.chunk_id}  (page {c.page_number}, {len(c.text)} chars)")
        print(c.text[:200].replace("\n", " "))


def cmd_ingest(a):
    from app.store import add_chunks
    pages = parse_pdf(a.pdf, DATA_DIR / "assets")
    chunks = make_chunks(pages, a.strategy)
    n = add_chunks(a.project, chunks)
    print(f"Ingested {n} chunks from {Path(a.pdf).name} into '{a.project}'")


def cmd_build(a):
    """Har PDF ek baar parse -> har strategy ke liye alag project (<prefix>_<strategy>)."""
    from app.chunking import STRATEGIES
    from app.store import add_chunks
    strategies = a.strategies or list(STRATEGIES)
    pdfs = [p for p in sorted(Path(a.dir).glob("*.pdf")) if p.name not in a.exclude]
    print(f"{len(pdfs)} PDFs: {[p.name for p in pdfs]}")
    stats = {s: [] for s in strategies}
    for pdf in pdfs:
        pages = parse_pdf(pdf, DATA_DIR / "assets")
        for s in strategies:
            chunks = make_chunks(pages, s)
            add_chunks(f"{a.prefix}_{s}", chunks)
            stats[s] += [len(c.text) for c in chunks]
        print(f"  done: {pdf.name}")
    print("\nstrategy         chunks  avg_chars")
    for s, lens in stats.items():
        print(f"{s:16s} {len(lens):6d}  {sum(lens) / max(len(lens), 1):8.0f}")


def cmd_debug(a):
    """Ek sawaal ke liye: target page ka chunk dense/bm25/hybrid me kis rank pe hai, aur reranker use kitna score deta hai."""
    from app import store
    from app.retrieval import bm25, rerank, rrf

    def is_target(h):
        m = h["meta"]
        return m["page_number"] == a.page and (not a.source or m["filename"] == a.source)

    def rank_of(hits):
        return next((i for i, h in enumerate(hits, 1) if is_target(h)), None)

    d, b = store.search(a.project, a.question, 50), bm25(a.project, a.question, 50)
    print(f"target: {a.source or 'any pdf'} p.{a.page}   (None = top-50 me nahi)")
    print(f"  dense rank: {rank_of(d)} | bm25 rank: {rank_of(b)} | hybrid(RRF) rank: {rank_of(rrf([d, b]))}")

    where = {"page_number": a.page}
    if a.source:
        where = {"$and": [{"page_number": a.page}, {"filename": a.source}]}
    data = store._collection(a.project).get(where=where, include=["documents", "metadatas"])
    chunks = [{"id": i, "text": t, "meta": m, "score": 0.0}
              for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])]
    print(f"\nis page ke {len(chunks)} chunks, reranker score ke saath (query: {a.question!r}):")
    for h in rerank(a.question, chunks, len(chunks)):
        print(f"\n--- {h['id']}  reranker={h['score']:.3f}  ({len(h['text'])} chars)")
        print(h["text"][: a.chars])


def cmd_build_vision(a):
    """recursive_ctx text chunks + vision (figure/table/equation) chunks -> ek naya project (eval ke liye before/after)."""
    from app.store import add_chunks
    from app.vision import visual_chunks
    pdfs = [p for p in sorted(Path(a.dir).glob("*.pdf")) if p.name not in a.exclude]
    total_t = total_v = 0
    for pdf in pdfs:
        print(pdf.name)
        pages = parse_pdf(pdf, DATA_DIR / "assets")
        text = make_chunks(pages, "recursive_ctx")
        vis = visual_chunks(pdf, pages, max_pages=a.max_pages)
        add_chunks(a.project, text + vis)
        total_t += len(text); total_v += len(vis)
        print(f"  -> {len(text)} text chunks + {len(vis)} visual chunks")
    print(f"\nproject '{a.project}': {total_t} text + {total_v} visual chunks")


def cmd_ask(a):
    from app.llm import answer
    from app.retrieval import RETRIEVERS
    hits = RETRIEVERS[a.mode](a.project, a.question, a.k)
    for n, h in enumerate(hits, 1):
        m = h["meta"]
        print(f"[{n}] {m['filename']} p.{m['page_number']}  {m.get('kind', 'text'):6s} score={h['score']:.3f}")
    print("\n" + answer(a.question, hits))


p = argparse.ArgumentParser()
sub = p.add_subparsers(required=True)

s = sub.add_parser("inspect"); s.add_argument("pdf"); s.add_argument("--strategy", default="recursive")
s.add_argument("--show", type=int, default=5); s.set_defaults(fn=cmd_inspect)

s = sub.add_parser("ingest"); s.add_argument("pdf"); s.add_argument("--project", default="default")
s.add_argument("--strategy", default="recursive"); s.set_defaults(fn=cmd_ingest)

s = sub.add_parser("build-strategies"); s.add_argument("dir"); s.add_argument("--prefix", default="aiml")
s.add_argument("--strategies", nargs="*"); s.add_argument("--exclude", nargs="*", default=["sample.pdf"])
s.set_defaults(fn=cmd_build)

s = sub.add_parser("build-vision"); s.add_argument("dir"); s.add_argument("--project", default="aiml_ctx_vision")
s.add_argument("--exclude", nargs="*", default=["sample.pdf"]); s.add_argument("--max-pages", type=int, default=None)
s.set_defaults(fn=cmd_build_vision)

s = sub.add_parser("ask"); s.add_argument("question"); s.add_argument("--project", default="default")
s.add_argument("--k", type=int, default=5); s.add_argument("--mode", default="hybrid_rerank"); s.set_defaults(fn=cmd_ask)

s = sub.add_parser("debug"); s.add_argument("question"); s.add_argument("--project", default="default")
s.add_argument("--page", type=int, required=True); s.add_argument("--source", default=None)
s.add_argument("--chars", type=int, default=500); s.set_defaults(fn=cmd_debug)

a = p.parse_args()
a.fn(a)
