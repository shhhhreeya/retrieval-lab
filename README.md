# RAG Notes (work in progress)
Chat with your college notes / research papers: hybrid search, reranker, page-level citations, evaluation.

## Phase 1 setup
```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # free Gemini key daalo (aistudio.google.com/apikey)
python cli.py inspect ../data/sample.pdf
python cli.py ingest ../data/sample.pdf --project aiml
python cli.py ask "your question" --project aiml
```
