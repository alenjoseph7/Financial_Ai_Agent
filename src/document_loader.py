"""
Load and chunk financial PDF documents for the Financial AI Agent.
Uses PyPDF2 / LangChain's PyPDFLoader and RecursiveCharacterTextSplitter
with configurable chunk size and overlap. Attaches metadata: source filename,
page number, and company name (inferred from filename or config).
"""

from pathlib import Path
from typing import List, Optional, Dict, Any
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from src.config import (
    RAW_DOCS_DIR,
    PROCESSED_DIR,
    CHUNK_SIZE_CHARS,
    CHUNK_OVERLAP_CHARS,
)


# ---------------------------------------------------------------------------
# Company name inference from filename
# ---------------------------------------------------------------------------
def _infer_company_from_filename(filename: str) -> str:
    """
    Infer company name from PDF filename for metadata.
    Examples: 'apple_10k_2024.pdf' -> 'Apple', 'Tesla_10Q_Q3_2024.pdf' -> 'Tesla'.
    """
    stem = Path(filename).stem
    # Remove common filing suffixes and year-like numbers
    stem = re.sub(r"_?(10[KQ]|10-Q|10-K).*$", "", stem, flags=re.I)
    stem = re.sub(r"_?Q[1-4]?_?\d{4}$", "", stem, flags=re.I)
    stem = re.sub(r"_?\d{4}$", "", stem)
    stem = stem.strip("_ ")
    if not stem:
        return "Unknown"
    # Capitalize words
    return stem.replace("_", " ").replace("-", " ").title()


def _ensure_dirs() -> None:
    """Ensure raw and processed directories exist."""
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------
def load_pdf_documents(
    source_dir: Optional[Path] = None,
    company_name_override: Optional[Dict[str, str]] = None,
) -> List[Document]:
    """
    Load all PDFs from source_dir (default: data/raw/) into LangChain Documents.
    Each page becomes one Document with metadata: source, page.
    company_name_override: optional dict mapping filename -> company name.
    """
    source_dir = source_dir or RAW_DOCS_DIR
    _ensure_dirs()
    override = company_name_override or {}
    docs: List[Document] = []
    pdf_paths = list(Path(source_dir).glob("*.pdf"))
    if not pdf_paths:
        return docs

    for pdf_path in pdf_paths:
        path_str = str(pdf_path)
        try:
            loader = PyPDFLoader(path_str)
            pages = loader.load()
            filename = pdf_path.name
            company = override.get(filename) or _infer_company_from_filename(filename)
            for i, doc in enumerate(pages):
                doc.metadata["source"] = filename
                doc.metadata["page"] = i + 1
                doc.metadata["company"] = company
            docs.extend(pages)
        except Exception as e:
            raise RuntimeError(f"Failed to load PDF {path_str}: {e}") from e
    return docs


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def get_text_splitter(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    separators: Optional[List[str]] = None,
) -> RecursiveCharacterTextSplitter:
    """
    Return a RecursiveCharacterTextSplitter with 500-1000 token equivalent.
    Default: chunk_size=3200 chars (~800 tokens), overlap=800 chars (~200 tokens).
    """
    chunk_size = chunk_size or CHUNK_SIZE_CHARS
    chunk_overlap = chunk_overlap or CHUNK_OVERLAP_CHARS
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=separators,
    )


def chunk_documents(
    documents: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """
    Split documents into chunks while preserving metadata (source, page, company).
    """
    splitter = get_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    return chunks


# ---------------------------------------------------------------------------
# Main pipeline: load + chunk
# ---------------------------------------------------------------------------
def load_and_chunk_documents(
    source_dir: Optional[Path] = None,
    company_name_override: Optional[Dict[str, str]] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """
    Load all PDFs from source_dir, split into chunks (default ~800 tokens, 200 overlap),
    and return list of Document chunks with metadata: source, page, company.
    """
    documents = load_pdf_documents(
        source_dir=source_dir,
        company_name_override=company_name_override,
    )
    if not documents:
        return []
    return chunk_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def save_chunks_to_disk(chunks: List[Document], output_dir: Optional[Path] = None) -> Path:
    """
    Save chunk texts and metadata to processed/ for inspection (one file per chunk).
    Returns output_dir.
    """
    output_dir = output_dir or PROCESSED_DIR
    _ensure_dirs()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, doc in enumerate(chunks):
        meta = doc.metadata
        name = f"chunk_{i:05d}_{meta.get('source', 'unknown').replace('.pdf', '')}_p{meta.get('page', 0)}.txt"
        path = output_dir / name
        path.write_text(doc.page_content, encoding="utf-8")
    return output_dir
