from __future__ import annotations

import os
from typing import Iterable

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pypdf import PdfReader

from app.config import settings


def _embedding_model() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )


def vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=_embedding_model(),
        persist_directory=settings.chroma_persist_dir,
    )


def load_documents_from_path(path: str) -> list[Document]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Path does not exist: {path}")

    docs: list[Document] = []
    if os.path.isfile(path):
        return _load_single_file(path)

    for root, _, files in os.walk(path):
        for file_name in files:
            if file_name.lower().endswith((".pdf", ".txt")):
                docs.extend(_load_single_file(os.path.join(root, file_name)))
    return docs


def _load_single_file(path: str) -> list[Document]:
    if path.lower().endswith(".pdf"):
        return _load_pdf(path)
    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return [
            Document(
                page_content=text,
                metadata={"source": os.path.basename(path), "page": None},
            )
        ]
    return []


def _load_pdf(path: str) -> list[Document]:
    reader = PdfReader(path)
    docs: list[Document] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": os.path.basename(path), "page": i + 1},
                )
            )
    return docs


def split_documents(documents: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(list(documents))


def ingest_documents(documents: list[Document]) -> int:
    if not documents:
        return 0
    chunks = split_documents(documents)
    vs = vector_store()
    vs.add_documents(chunks)
    return len(chunks)


def answer_with_citations(question: str, k: int = 4) -> tuple[str, list[dict]]:
    vs = vector_store()
    docs = vs.similarity_search(question, k=k)
    if not docs:
        return "No relevant context found in the indexed documents.", []

    context_blocks = []
    citations: list[dict] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        snippet = doc.page_content[:220].replace("\n", " ").strip()
        context_blocks.append(
            f"[{i}] source={source} page={page}\n{doc.page_content}"
        )
        citations.append(
            {"index": i, "source": source, "page": page, "snippet": snippet}
        )

    llm = ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    prompt = (
        "You are a precise RAG assistant.\n"
        "Answer only using the provided context.\n"
        "If the answer is not in context, say you do not know.\n"
        "Always cite evidence using [number] markers.\n\n"
        f"Question: {question}\n\n"
        "Context:\n"
        + "\n\n".join(context_blocks)
    )
    answer = llm.invoke(prompt).content
    return str(answer), citations
