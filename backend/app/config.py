import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"                 # parsed assets live here
CHROMA_DIR = DATA_DIR / "chroma"         # vector DB persistence

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
LLM_MODEL = os.getenv("LLM_MODEL", "")  # .env me daalo (AI Studio se model name dekho)

# Chunking defaults (Phase 3 me hum inhe compare karenge)
CHUNK_SIZE = 800       # characters
CHUNK_OVERLAP = 120

TOP_K = 5

# Phase 4: hybrid + reranker
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_POOL = 20   # reranker ko kitne candidates dene hain
RRF_K = 60         # Reciprocal Rank Fusion constant
