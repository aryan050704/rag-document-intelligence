"""
FAISS-backed vector store for document chunks.
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path
import numpy as np
from dataclasses import asdict
from rag.ingestion import Chunk
from rag.embedder import embed_texts, embed_query


class VectorStore:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.chunks: list[Chunk] = []
        self._index = None
        self._dim: int = 0

    def add(self, chunks: list[Chunk]) -> None:
        try:
            import faiss
        except ImportError:
            raise ImportError("Install faiss: pip install faiss-cpu")

        if not chunks:
            return

        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts, self.model_name)

        if self._index is None:
            self._dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(self._dim)  # inner product = cosine (embeddings are normalized)

        self._index.add(embeddings)
        self.chunks.extend(chunks)
        print(f"Added {len(chunks)} chunks. Total: {len(self.chunks)}")

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if self._index is None or len(self.chunks) == 0:
            return []

        q_vec = embed_query(query, self.model_name).reshape(1, -1)
        scores, indices = self._index.search(q_vec, min(top_k, len(self.chunks)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, path: str) -> None:
        import faiss
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(save_dir / "index.faiss"))
        with open(save_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(save_dir / "meta.json", "w") as f:
            json.dump({"model_name": self.model_name, "dim": self._dim, "n_chunks": len(self.chunks)}, f)
        print(f"Saved index to {path}")

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        import faiss
        save_dir = Path(path)
        with open(save_dir / "meta.json") as f:
            meta = json.load(f)
        store = cls(model_name=meta["model_name"])
        store._dim = meta["dim"]
        store._index = faiss.read_index(str(save_dir / "index.faiss"))
        with open(save_dir / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        print(f"Loaded index: {len(store.chunks)} chunks")
        return store

    def __len__(self):
        return len(self.chunks)
