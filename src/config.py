"""
Configuration and environment variables for the Financial AI Agent.
Loads from .env; never commit .env to version control.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (parent of src/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = _PROJECT_ROOT / "data"
RAW_DOCS_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma_db"))

# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 200
# Approximate chars per token for RecursiveCharacterTextSplitter (rough 4 chars/token)
CHUNK_SIZE_CHARS: int = CHUNK_SIZE * 4
CHUNK_OVERLAP_CHARS: int = CHUNK_OVERLAP * 4

# ---------------------------------------------------------------------------
# Embeddings & Vector Store
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
CHROMA_COLLECTION_NAME: str = "financial_documents"

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = 5
