import streamlit as st
import tempfile
import os
from pathlib import Path
from rag.ingestion import load_file
from rag.vector_store import VectorStore
from rag.retriever import extractive_answer, generative_answer

st.set_page_config(page_title="RAG Document Intelligence", layout="wide")
st.title("RAG Document Intelligence")
st.markdown("Upload documents (PDF, TXT, DOCX, MD) and ask questions. Retrieval runs fully locally using **FAISS + sentence-transformers**.")

# --- Session state ---
if "store" not in st.session_state:
    st.session_state.store = VectorStore()
if "history" not in st.session_state:
    st.session_state.history = []

# --- Sidebar ---
st.sidebar.header("Documents")
uploaded_files = st.sidebar.file_uploader("Upload files", type=["pdf", "txt", "docx", "md"], accept_multiple_files=True)

chunk_size = st.sidebar.slider("Chunk size (words)", 100, 1000, 500, 50)
overlap = st.sidebar.slider("Chunk overlap (words)", 0, 100, 50, 10)
top_k = st.sidebar.slider("Top-K chunks to retrieve", 1, 10, 5)

st.sidebar.divider()
st.sidebar.header("LLM (optional)")
provider = st.sidebar.selectbox("Provider", ["None (extractive only)", "Ollama (local)", "OpenAI"])
ollama_model = st.sidebar.text_input("Ollama model", "llama3") if "Ollama" in provider else ""
openai_model = st.sidebar.text_input("OpenAI model", "gpt-3.5-turbo") if "OpenAI" in provider else ""

if st.sidebar.button("Clear all documents"):
    st.session_state.store = VectorStore()
    st.session_state.history = []
    st.sidebar.success("Cleared.")

# --- Ingest ---
if uploaded_files:
    new_files = [f for f in uploaded_files if f.name not in {c.source for c in st.session_state.store.chunks}]
    if new_files:
        with st.spinner(f"Ingesting {len(new_files)} file(s)..."):
            for uf in new_files:
                suffix = Path(uf.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uf.read())
                    tmp_path = tmp.name
                try:
                    chunks = load_file(tmp_path, chunk_size=chunk_size, overlap=overlap)
                    for c in chunks:
                        c.source = uf.name
                    st.session_state.store.add(chunks)
                    st.sidebar.success(f"{uf.name}: {len(chunks)} chunks")
                except Exception as e:
                    st.sidebar.error(f"{uf.name}: {e}")
                finally:
                    os.unlink(tmp_path)

# --- Stats ---
n_chunks = len(st.session_state.store)
st.sidebar.metric("Indexed chunks", n_chunks)

# --- Chat ---
st.subheader("Ask a question")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"Sources: {', '.join(msg['sources'])}")

query = st.chat_input("Ask anything about your documents...")

if query:
    if n_chunks == 0:
        st.warning("Please upload at least one document first.")
    else:
        st.session_state.history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Searching..."):
                if "Ollama" in provider:
                    result = generative_answer(query, st.session_state.store, top_k=top_k, provider="ollama", model=ollama_model)
                elif "OpenAI" in provider:
                    result = generative_answer(query, st.session_state.store, top_k=top_k, provider="openai", model=openai_model)
                else:
                    result = extractive_answer(query, st.session_state.store, top_k=top_k)

            st.markdown(result["answer"])
            if result["sources"]:
                st.caption(f"Sources: {', '.join(result['sources'])}")

            with st.expander("Retrieved context"):
                st.text(result["context"])

        st.session_state.history.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
