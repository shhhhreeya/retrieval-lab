# RetrievalLab: chat with research papers, with page-level citations

A full-stack RAG app for asking questions about PDFs (papers, lecture notes). Answers stream in real time, every claim links to the exact **page of the original PDF**, and figures/tables are read by a vision model so questions about them work too.

I built it to learn how retrieval quality is actually measured and improved, so the repo includes an evaluation harness and the ablations behind each design choice, including the things that did not work.

<!-- TODO: add a screenshot and a 30-60s demo GIF here -->
![demo](docs/demo.gif)

## Features

- **PDF upload and ingestion inspector**: see how many pages, tables, images and chunks each document produced, and browse every chunk.
- **Hybrid retrieval**: dense embeddings + BM25, fused with Reciprocal Rank Fusion; optional cross-encoder reranker.
- **Contextual chunk headers**: each chunk is prefixed with `[paper title | section]`, which fixed cross-document confusion in a multi-paper corpus.
- **Vision ingestion (optional)**: pages with figures, tables or equations are rendered to images and described by a vision model (Gemini); descriptions become separate searchable chunks, clearly labelled "AI-read from page image" in the UI.
- **Streaming answers with citations**: clickable `[n]` markers open the source page image and the retrieved chunk; LaTeX is rendered with KaTeX.
- **Evaluation harness**: retrieval metrics (Hit@k, MRR), answer-level checks, a per-query rank tracer and a run-to-run diff tool.
- Runs on free tiers only: local embeddings and reranker, Gemini free tier for generation and vision.

## Architecture

```mermaid
flowchart LR
  PDF[PDF upload] --> P[PyMuPDF: text, images, page PNGs]
  P --> C[Recursive chunking + context header]
  P --> V[Vision model on pages with figures/tables/equations]
  V --> VC[Visual chunks]
  C --> I[(Chroma vectors + BM25 index)]
  VC --> I
  Q[Question] --> D[Dense search]
  Q --> B[BM25]
  I --> D
  I --> B
  D --> F[RRF fusion]
  B --> F
  F -. optional .-> R[Cross-encoder reranker]
  F --> L[LLM, streaming]
  R -.-> L
  L --> A[Answer + citations in Next.js UI]
```

**Stack:** FastAPI, ChromaDB, `bge-small-en-v1.5` embeddings, `rank_bm25`, `bge-reranker-base`, Gemini (free tier), Next.js 14 + Tailwind, react-markdown + KaTeX.

## Results

Corpus: 4 related papers (Attention Is All You Need, BERT, Adam, Bahdanau attention), so retrieval has realistic distractors.
Eval set: 42 questions (36 answerable: 20 text, 8 table, 8 formula; 6 unanswerable), page-level labels.
<!-- TODO: say honestly how the questions and page labels were created and verified, e.g. "drafted with an LLM, page labels checked manually" -->
Small benchmark: **one question = 2.8 percentage points**, so differences of 1-2 questions are noise. I report where the signal is consistent across metrics and say so where it is not.

### Retrieval ablation (5 retrievers, with and without contextual headers)

| Setup | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|---|
| dense (baseline) | 55.6% | 80.6% | 86.1% | 91.7% | 0.698 |
| BM25 | 69.4% | 91.7% | 91.7% | 94.4% | 0.790 |
| hybrid (dense + BM25, RRF) | 61.1% | 88.9% | 88.9% | 94.4% | 0.757 |
| dense + reranker | 69.4% | 86.1% | 86.1% | 91.7% | 0.777 |
| hybrid + reranker | 72.2% | 91.7% | **97.2%** | **97.2%** | 0.824 |
| *with contextual headers* | | | | | |
| dense | 63.9% | 80.6% | 83.3% | 91.7% | 0.738 |
| BM25 | 72.2% | 88.9% | 91.7% | 94.4% | 0.811 |
| **hybrid** | **80.6%** | 88.9% | 91.7% | 94.4% | **0.851** |
| dense + reranker | 75.0% | 91.7% | 91.7% | 94.4% | 0.827 |
| hybrid + reranker | 75.0% | 91.7% | 91.7% | 94.4% | 0.828 |

- Dense baseline to hybrid + headers: **Hit@1 55.6% to 80.6%, MRR 0.698 to 0.851**.
- Headers improved MRR for every retriever (hybrid: 0.757 to 0.851; 9 questions improved, 2 got worse). Hit@5 was mixed, so I claim better *ranking*, not better recall.
- With headers, the reranker no longer adds anything on top of hybrid search. The reranker is therefore **off by default** (a toggle in the UI).
- BM25 is strong partly because my questions share vocabulary with the papers; paraphrased questions would favour dense search more.

### Chunking strategies (dense retrieval, no headers)

| Strategy | Hit@1 | Hit@5 | Hit@10 | MRR |
|---|---|---|---|---|
| fixed 800 | 55.6% | 88.9% | 91.7% | 0.692 |
| recursive 800 (chosen) | 55.6% | 86.1% | 91.7% | 0.698 |
| recursive 400 | 58.3% | 83.3% | 88.9% | 0.684 |
| recursive 1200 | 69.4% | 77.8% | 86.1% | 0.747 |
| heading-based* | 66.7% | 83.3% | 88.9% | 0.752 |

Larger chunks rank the right chunk higher but cover fewer distinct places in the top 5; smaller chunks do the opposite. Since a reranker only reorders what retrieval returns, I chose by Hit@10 (pool quality) with MRR as tie-break.
\*The heading-based run predates a bug fix (PyMuPDF emits `5.3` and `Optimizer` on separate lines, which the first heading detector missed); it was not re-run, so treat that row as unreliable.

### Figures and tables: text-only vs text + vision chunks

15 table/formula questions, graded by checking that the exact expected numbers appear in the generated answer (all numbers cross-checked against the PDF pages).
<!-- TODO: confirm q07 and q14 expected values against the PDF pages before publishing -->

| Pipeline | Passed |
|---|---|
| text chunks only | 13 / 15 |
| text + vision chunks | 15 / 15 |

Both text-only failures were structurally complex tables (Transformer Table 3 variations, BERT Table 6 model-size ablation), where plain text extraction loses column alignment. The sample is small, so read it as "vision helps on complex tables", not as a precise accuracy figure.

Qualitative example (Bahdanau Figure 2, sentence length vs BLEU). *"Which model has the lowest BLEU for the longest sentences, and roughly what value?"*
<!-- TODO: keep this example only after checking the plot yourself (page 5 of bahdanau_nmt.pdf) -->
- Text-only: answered "RNNenc-50, about 5". The paper's text never states plot values, so this was a guess.
- With vision chunks: answered "RNNenc-30, roughly 2", citing the AI-read description of the figure, labelled approximate in the UI.

### Other measured behaviour

- Questions whose answer is not in the documents: the model declined in 6 of 6 cases (prompt-based refusal).
- Using the reranker score as a "not found" threshold does not work: the correct formula chunk scored 0.011 while an irrelevant chunk for an unanswerable question scored 0.416.

## What did not work (and what I learned)

- **The reranker hurt formula questions.** A learning-rate question was ranked 1st by hybrid search but pushed out of the top 10 by the reranker (garbled formula text scores ~0.01). I found it with a per-query rank tracer (`cli.py debug`), not by staring at aggregate metrics.
- **Cross-document confusion**: "the Transformer" queries retrieved Adam/BERT chunks. Prefixing each chunk with its paper title and section fixed most of it, at zero model cost.
- **Heading-based chunking** looked good until I noticed my heading regex missed two-line headings; I now treat that result as unreliable.
- **Eval labels need care.** A "role of the decoder" question was labelled with one page while the answer legitimately spans several; I treat page-level hit rate as an approximation.

## Limitations

- LLMs make arithmetic mistakes: the app once answered `28.45 - 17.82 = 10.64` (correct: 10.63) while quoting the table values correctly. Always verify numbers against the page image.
- Values read from plots are approximate, and heatmap-style figures are not read reliably.
- No scanned-PDF support (no OCR), no conversation memory (each question is independent), single-user and local only.
- Retrieved chunk boundaries can split a formula from its explanation.
- Small evaluation sets; numbers are for comparing configurations, not absolute accuracy claims.

## Run it

```bash
# backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # add GEMINI_API_KEY (free: aistudio.google.com/apikey) and LLM_MODEL
uvicorn app.main:app --reload --port 8000

# frontend (new terminal)
cd frontend
cp .env.local.example .env.local
npm install && npm run dev    # http://localhost:3000
```

In the UI: create a project, upload PDFs (tick "Read figures & tables with vision" for the vision chunks), ask questions, click a citation to see the source page.

## Reproduce the evaluation

```bash
# retrieval metrics, no LLM calls
python -m eval.run --project aiml_recursive_ctx --retriever hybrid --label ctx_hybrid \
  --questions eval/aiml_eval_questions.jsonl --source attention_is_all_you_need.pdf
python -m eval.run --compare --filter ctx_

# answer-level check (uses the LLM)
python -m eval.answers --project aiml_ctx_vision --label ans_vision --questions eval/aiml_answer_questions.jsonl

# where does a specific page rank for a specific question?
python cli.py debug "your question" --project aiml_recursive_ctx --page 7 --source attention_is_all_you_need.pdf
```

Evaluation PDFs are not included in this repo; download them from arXiv (1706.03762, 1810.04805, 1412.6980, 1409.0473) and see `eval/` for the question files.

## Project layout

```
backend/  app/ (parsing, chunking, vision, store, retrieval, llm, main)  eval/  cli.py
frontend/ app/  components/  lib/
```
