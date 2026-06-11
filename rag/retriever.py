"""
Retrieval and answer generation.
Works in two modes:
  - extractive: returns top relevant chunks as context (no API key needed)
  - generative: uses an LLM (OpenAI / Ollama) to generate an answer
"""
from __future__ import annotations
from rag.vector_store import VectorStore
from rag.ingestion import Chunk


def build_context(results: list[tuple[Chunk, float]], max_tokens: int = 2000) -> str:
    context_parts = []
    total = 0
    for chunk, score in results:
        words = chunk.text.split()
        total += len(words)
        if total > max_tokens:
            break
        context_parts.append(f"[Source: {chunk.source}, Page: {chunk.page}, Score: {score:.3f}]\n{chunk.text}")
    return "\n\n---\n\n".join(context_parts)


def extractive_answer(query: str, store: VectorStore, top_k: int = 5) -> dict:
    results = store.search(query, top_k=top_k)
    if not results:
        return {"answer": "No relevant documents found.", "sources": [], "context": ""}
    context = build_context(results)
    sources = list({c.source for c, _ in results})
    return {"answer": context, "sources": sources, "context": context, "mode": "extractive"}


def generative_answer(query: str, store: VectorStore, top_k: int = 5, provider: str = "ollama", model: str = "llama3") -> dict:
    results = store.search(query, top_k=top_k)
    context = build_context(results)
    sources = list({c.source for c, _ in results})

    prompt = f"""You are a helpful assistant. Answer the question based ONLY on the context below.
If the answer is not in the context, say "I don't have enough information."

Context:
{context}

Question: {query}

Answer:"""

    if provider == "ollama":
        try:
            import requests
            resp = requests.post("http://localhost:11434/api/generate",
                json={"model": model, "prompt": prompt, "stream": False}, timeout=60)
            answer = resp.json().get("response", "Error: no response from Ollama")
        except Exception as e:
            answer = f"Ollama error: {e}. Falling back to extractive mode.\n\n{context}"

    elif provider == "openai":
        try:
            from openai import OpenAI
            client = OpenAI()
            resp = client.chat.completions.create(
                model=model or "gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = resp.choices[0].message.content
        except Exception as e:
            answer = f"OpenAI error: {e}"
    else:
        answer = context

    return {"answer": answer, "sources": sources, "context": context, "mode": f"generative/{provider}"}
