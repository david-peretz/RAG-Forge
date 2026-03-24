from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.config import settings
from app.rag import answer_with_citations, ingest_documents, load_documents_from_path
from app.schemas import IngestPathRequest, QueryRequest, QueryResponse

app = FastAPI(title="RAG-Forge", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "embedding_model": settings.openai_embedding_model,
        "chat_model": settings.openai_chat_model,
        "collection": settings.chroma_collection_name,
    }


@app.post("/ingest/path")
def ingest_path(payload: IngestPathRequest) -> dict:
    try:
        documents = load_documents_from_path(payload.path)
        chunks = ingest_documents(documents)
        return {"documents": len(documents), "chunks_indexed": chunks}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - defensive API boundary
        raise HTTPException(status_code=500, detail=f"Ingest failed: {exc}") from exc


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    if not settings.openai_api_key:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is missing.")
    answer, citations = answer_with_citations(payload.question, payload.k)
    return QueryResponse(answer=answer, citations=citations)
