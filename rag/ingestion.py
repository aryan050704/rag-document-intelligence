"""
Document ingestion: load PDF / TXT / DOCX files and split into chunks.
"""
from __future__ import annotations
import re
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: int


def _split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return [c for c in chunks if len(c.strip()) > 20]


def load_txt(path: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    raw_chunks = _split_text(text, chunk_size, overlap)
    return [Chunk(text=c, source=Path(path).name, page=0, chunk_id=i) for i, c in enumerate(raw_chunks)]


def load_pdf(path: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")

    doc = fitz.open(path)
    chunks: list[Chunk] = []
    chunk_id = 0
    for page_num, page in enumerate(doc):
        text = page.get_text()
        for c in _split_text(text, chunk_size, overlap):
            chunks.append(Chunk(text=c, source=Path(path).name, page=page_num + 1, chunk_id=chunk_id))
            chunk_id += 1
    return chunks


def load_docx(path: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")

    doc = Document(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raw_chunks = _split_text(text, chunk_size, overlap)
    return [Chunk(text=c, source=Path(path).name, page=0, chunk_id=i) for i, c in enumerate(raw_chunks)]


def load_file(path: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    ext = Path(path).suffix.lower()
    loaders = {".txt": load_txt, ".pdf": load_pdf, ".docx": load_docx, ".md": load_txt}
    if ext not in loaders:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {list(loaders)}")
    return loaders[ext](path, chunk_size, overlap)


def load_directory(dir_path: str, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in Path(dir_path).rglob("*"):
        if path.suffix.lower() in {".txt", ".pdf", ".docx", ".md"}:
            try:
                chunks.extend(load_file(str(path), chunk_size, overlap))
            except Exception as e:
                print(f"Skipping {path.name}: {e}")
    return chunks
