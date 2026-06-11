"""
Text embeddings using sentence-transformers (fully local, no API key).
"""
from __future__ import annotations
import numpy as np
from typing import TYPE_CHECKING

_MODEL_CACHE: dict = {}


def get_model(model_name: str = "all-MiniLM-L6-v2"):
    if model_name not in _MODEL_CACHE:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("Install sentence-transformers: pip install sentence-transformers")
        print(f"Loading embedding model '{model_name}'...")
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def embed_texts(texts: list[str], model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64) -> np.ndarray:
    model = get_model(model_name)
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=len(texts) > 100, normalize_embeddings=True)
    return np.array(embeddings, dtype=np.float32)


def embed_query(query: str, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    return embed_texts([query], model_name)[0]
