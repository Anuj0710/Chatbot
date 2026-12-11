from __future__ import annotations
import tempfile
import os
from typing import TypedDict, Annotated, Any, Dict, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


# ---- Embedding -----

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

#-- PDF Retriever store (per thread) ----
_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, dict] = {}


def _get_retriever(thread_id: Optional[str]):
    # fetch the retriever from a thread if available

    if not thread_id:
        return None

    return _THREAD_RETRIEVERS.get(str(thread_id))


def ingest_pdf(file_bytes: bytes, thread_id: str, filename:Optional[str] = None) -> dict:
    """
        Build Faiss retriever for the uploaded PDF and store it for the thread

        Return summary dict that can surfaced with ui
    """

    if not file_bytes:
        raise ValueError("No bytes received for ingestion")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(file_bytes)
        temp_path = temp_file.name

    try:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size = 1000, chunk_overlap= 200, separators = ["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(docs)

        if not chunks:
            raise ValueError("No text extracted from PDF")

        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(
            search_type = "similarity", search_kwargs={"k":4}
        )

        thread_id = str(thread_id)

        _THREAD_RETRIEVERS[thread_id] = retriever

        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

        return {
            "filename": filename or os.path.basename(temp_path),
            "documents": len(docs),
            "chunks": len(chunks),
        }

    finally:
        # the faiss store keep the copies of the text , so temp file is safe to remove
        try:
            os.remove(temp_path)
        except OSError:
            pass

def delete_pdf(thread_id: str):
    """Remove the PDF retriever associated with a thread."""

    thread_id = str(thread_id)

    _THREAD_RETRIEVERS.pop(thread_id, None)
    _THREAD_METADATA.pop(thread_id, None)