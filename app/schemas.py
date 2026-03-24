from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    k: int = Field(default=4, ge=1, le=10)


class Citation(BaseModel):
    index: int
    source: str
    page: int | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]


class IngestPathRequest(BaseModel):
    path: str = Field(..., min_length=1)
