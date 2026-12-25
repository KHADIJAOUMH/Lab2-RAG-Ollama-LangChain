"""Intégration LangChain/Ollama et persistance Chroma."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = os.getenv("RAG_EMBEDDING_MODEL", "qwen3-embedding:0.6b")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "qwen3.5:2b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
CHROMA_DIR = ROOT / "chroma"


def open_collection(collection: str):
    from langchain_chroma import Chroma
    from langchain_ollama import OllamaEmbeddings

    return Chroma(
        collection_name=collection,
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(model=MODEL, base_url=OLLAMA_URL),
    )


def add_passages(store, rows):
    from langchain_core.documents import Document

    docs = [
        Document(
            page_content=passage,
            metadata={"filename": filename, "page": page, "passage_id": i},
        )
        for i, (filename, page, passage) in enumerate(rows, 1)
    ]
    # Petits lots : limite la mémoire et évite les tailles de batch de Chroma.
    for i in range(0, len(docs), 32):
        batch = docs[i:i + 32]
        store.add_documents(
            documents=batch,
            ids=[str(d.metadata["passage_id"]) for d in batch],
        )
