# RAG Document Intelligence

A fully local Retrieval-Augmented Generation (RAG) system. Upload PDFs, TXT, DOCX, or Markdown files and query them semantically using FAISS vector search and sentence-transformers — no API key required.

## Architecture

```
Documents → Ingestion → Chunking → Embeddings (sentence-transformers)
                                        ↓
                                  FAISS Index
                                        ↓
Query → Embed Query → Similarity Search → Top-K Chunks → Answer
```

## Features
- **Multi-format ingestion**: PDF (PyMuPDF), DOCX, TXT, Markdown
- **Semantic chunking** with configurable size and overlap
- **FAISS IndexFlatIP** — cosine similarity search over normalized embeddings
- **Three answer modes**: extractive (no API), Ollama (local LLM), OpenAI
- **Persistent index**: save/load FAISS index to disk
- **Streamlit chat UI** with source attribution

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Use as a Library

```python
from rag.ingestion import load_file
from rag.vector_store import VectorStore
from rag.retriever import extractive_answer

store = VectorStore()
store.add(load_file("report.pdf"))
store.save("my_index")

result = extractive_answer("What are the key findings?", store, top_k=5)
print(result["answer"])
```

## With Ollama (local LLM)

```bash
ollama pull llama3
# then select "Ollama" in the sidebar
```

## Tech Stack
`Python` `FAISS` `sentence-transformers` `PyMuPDF` `Streamlit` `NumPy`
