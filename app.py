"""FastAPI local : /index, /retrieve, /ask et /status."""
from threading import RLock
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, model_validator
from typing import Literal

from embeddings import MODEL, CHAT_MODEL, open_collection, add_passages
from generation import generate
from ingest import MAX_BYTES, extract_pdf
from retrieval import retrieve
from storage import activate, get_active

app = FastAPI(
    title="Lab 2 - Local RAG",
    description="PDF Question Answering with Ollama, LangChain and Chroma",
    version="1.0.0",
)
lock = RLock()


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["dense", "hybrid"] = "dense"
    k: int = Field(default=4, ge=1, le=20)
    mmr: bool = False
    weight: float = Field(default=0.7, ge=0, le=1)

    @model_validator(mode="after")
    def check_query(self):
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("La question ne doit pas être vide.")
        if self.mmr and self.mode != "hybrid":
            raise ValueError("MMR est disponible uniquement en mode hybrid.")
        return self


@app.get("/")
def home():
    return {"message": "Local RAG API", "docs": "/docs"}


@app.get("/status")
def status():
    try:
        active = get_active()
        return {"active": active, "embedding_model": MODEL, "chat_model": CHAT_MODEL}
    except Exception as exc:
        raise HTTPException(503, f"SQLite indisponible : {exc}") from exc


@app.post("/index")
def index(file: UploadFile = File(...)):
    with lock:
        try:
            data = file.file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "PDF trop volumineux (maximum 25 MiB).")
            rows = extract_pdf(data, file.filename)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(400, f"Impossible d'extraire le PDF : {exc}") from exc
        finally:
            file.file.close()
        collection = "rag_" + uuid4().hex
        store = None
        try:
            store = open_collection(collection)
            add_passages(store, rows)
            activate(collection, rows, MODEL)
        except Exception as exc:
            # Ne remplace pas l'ancien index actif si l'indexation a échoué.
            if store is not None:
                try:
                    store.delete_collection()
                except Exception:
                    pass
            raise HTTPException(503, f"Indexation échouée. Vérifiez Ollama et SQLite : {exc}") from exc
        return {"filename": rows[0][0], "passage_count": len(rows),
                "collection": collection, "embedding_model": MODEL}


def search(query):
    active = get_active()
    if active is None:
        raise HTTPException(503, "Aucun PDF indexé. Appelez POST /index.")
    if active["embedding_model"] != MODEL:
        raise HTTPException(409, "Le modèle d'embedding a changé. Réindexez le PDF.")
    store = open_collection(active["collection"])
    result = retrieve(store, active["collection"], query.question,
                      query.mode, query.k, query.mmr, query.weight)
    return {"filename": active["filename"], **result}


@app.post("/retrieve")
def retrieve_route(query: Query):
    with lock:
        try:
            return search(query)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"Recherche échouée. Vérifiez Ollama et l'index : {exc}") from exc


@app.post("/ask")
def ask_route(query: Query):
    with lock:
        try:
            result = search(query)
            response = generate(query.question, result["passages"])
            return {"question": query.question, **result, **response}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, f"Génération échouée. Vérifiez Ollama : {exc}") from exc
