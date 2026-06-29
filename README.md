# RAG Document Intelligence

A local RAG (Retrieval-Augmented Generation) tool — upload a PDF/DOCX/TXT/Markdown file and ask questions about it. Runs fully offline with extractive answers; optionally hooks into Ollama or OpenAI for generative answers.

## How it works

```
Documents -> chunking -> embeddings (sentence-transformers) -> FAISS index
                                                                    |
Query -> embed query -> similarity search -> top-k chunks -> answer
```

## Features
- Handles PDF (via PyMuPDF), DOCX, TXT, Markdown
- Chunking with configurable size/overlap
- FAISS IndexFlatIP for cosine similarity search
- Three answer modes: extractive (no API key needed), Ollama, OpenAI
- Saves/loads the FAISS index to disk so you don't re-embed every run
- Streamlit chat UI that shows which chunks an answer came from

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Using it as a library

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

## With Ollama

```bash
ollama pull llama3
# then pick "Ollama" in the sidebar
```

## Stack
Python, FAISS, sentence-transformers, PyMuPDF, Streamlit, NumPy

## Notes / things I'd improve
- Extractive mode is fast but pretty literal — it just returns the closest chunks, no real synthesis
- Chunking is fixed-size, not semantic — splitting on headings/paragraphs would probably retrieve better
- No re-ranking step after the initial FAISS search
