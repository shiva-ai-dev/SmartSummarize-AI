from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from typing import Iterable

from modules.document_intelligence import DocumentChunk, build_chunks
from modules.pdf_reader import extract_text_from_pdf, MAX_PDF_BYTES

# LangChain / FAISS / Groq stack.
# These imports are lazy so the rest of the app keeps working even when the
# "Ask AI" dependencies are not installed.
_EMBEDDINGS = None
_VECTOR_STORE_CACHE: dict[str, object] = {}


@dataclass
class SourcePassage:
    filename: str
    page: int
    text: str
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QAResult:
    answer: str
    sources: list[dict]
    passages: list[SourcePassage]
    supported: bool = True


def _upload_signature(uploaded_file) -> str:
    """Stable signature for an uploaded file so reruns do not rebuild the index."""
    digest = hashlib.sha256()
    digest.update(uploaded_file.name.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(str(uploaded_file.size).encode())
    digest.update(b"\x00")
    digest.update(uploaded_file.getvalue())
    return digest.hexdigest()


def _get_embeddings():
    """Lazy-load the sentence-transformers embedding model once per process."""
    global _EMBEDDINGS
    if _EMBEDDINGS is not None:
        return _EMBEDDINGS
    from langchain_huggingface import HuggingFaceEmbeddings

    _EMBEDDINGS = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return _EMBEDDINGS


def _build_vector_store(chunks: list[DocumentChunk], embeddings):
    """Build a FAISS index over the document chunks."""
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document

    documents = [
        Document(
            page_content=chunk.text,
            metadata={
                "filename": chunk.filename,
                "page": chunk.page,
                "document_id": chunk.document_id,
            },
        )
        for chunk in chunks
    ]
    return FAISS.from_documents(documents, embeddings)


def _retrieve_sources(vector_store, question: str, top_k: int = 5) -> list[SourcePassage]:
    """Retrieve the most relevant chunks and return them as SourcePassages."""
    docs = vector_store.similarity_search_with_score(question, k=top_k)
    passages: list[SourcePassage] = []
    for doc, score in docs:
        passages.append(
            SourcePassage(
                filename=doc.metadata.get("filename", "document"),
                page=int(doc.metadata.get("page", 0)),
                text=doc.page_content,
                score=float(score),
            )
        )
    return passages


def _format_context(passages: list[SourcePassage]) -> str:
    """Build a citation-aware context block for the LLM."""
    blocks = []
    for idx, passage in enumerate(passages, start=1):
        blocks.append(
            f"[Source {idx}] ({passage.filename}, page {passage.page})\n{passage.text}"
        )
    return "\n\n".join(blocks)


def _build_prompt(context: str, question: str) -> str:
    return (
        "You are a helpful assistant answering questions about uploaded PDF documents. "
        "Answer ONLY using the provided source passages. "
        "If the answer is not supported by the sources, say so honestly instead of guessing. "
        "Cite each claim using the source numbers in brackets, e.g. [Source 1].\n\n"
        f"SOURCES:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )


def answer_with_groq(
    question: str,
    passages: list[SourcePassage],
    groq_api_key: str | None = None,
    model: str = "llama-3.1-8b-instant",
) -> str:
    """Ask Groq to answer a question from retrieved source passages."""
    if not passages:
        return "I could not find any relevant passages in the uploaded document."

    context = _format_context(passages)
    prompt = _build_prompt(context, question)

    try:
        from langchain_groq import ChatGroq
    except ImportError as exc:
        raise RuntimeError(
            "langchain-groq is required for AI answers. Install it with "
            "pip install langchain-groq"
        ) from exc

    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model,
        temperature=0.2,
    )
    response = llm.invoke(prompt)
    return response.content if hasattr(response, "content") else str(response)


def load_uploaded_document(uploaded_file) -> tuple[list[DocumentChunk], str]:
    """Extract text from an uploaded PDF and return (chunks, full_text)."""
    full_text, metadata, page_texts = extract_text_from_pdf(uploaded_file)
    chunks = build_chunks(uploaded_file.name, page_texts)
    return chunks, full_text


def build_or_get_vector_store(
    chunks: list[DocumentChunk],
    upload_signature: str,
):
    """Build (or reuse) a FAISS vector store for the given chunks."""
    if upload_signature in _VECTOR_STORE_CACHE:
        return _VECTOR_STORE_CACHE[upload_signature]

    embeddings = _get_embeddings()
    vector_store = _build_vector_store(chunks, embeddings)
    _VECTOR_STORE_CACHE[upload_signature] = vector_store
    return vector_store


def answer_question(
    question: str,
    vector_store,
    groq_api_key: str | None = None,
    model: str = "llama-3.1-8b-instant",
    top_k: int = 5,
) -> QAResult:
    """End-to-end: retrieve passages, ask Groq, return cited answer."""
    passages = _retrieve_sources(vector_store, question, top_k=top_k)

    if not passages:
        return QAResult(
            answer="I could not find relevant information in the uploaded document.",
            sources=[],
            passages=[],
            supported=False,
        )

    answer = answer_with_groq(question, passages, groq_api_key=groq_api_key, model=model)

    sources = [
        {"filename": p.filename, "page": p.page}
        for p in passages
    ]
    # De-duplicate sources while preserving order.
    seen = set()
    unique_sources = []
    for source in sources:
        key = (source["filename"], source["page"])
        if key not in seen:
            seen.add(key)
            unique_sources.append(source)

    return QAResult(
        answer=answer,
        sources=unique_sources,
        passages=passages,
        supported=True,
    )
