"""Ingestion: HTML -> chunks -> embeddings -> Chroma.

`index_version()` always wipes the collection first, so the DB only ever
contains ONE document version (this is what makes the "update" button work).
"""
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "Data"
CHROMA_DIR = str(BASE_DIR / "chroma_db")
COLLECTION = "bangalore"

# Version name -> HTML file
VERSIONS = {
    "v1": DATA_DIR / "Beng_old.html",
    "v2": DATA_DIR / "Beng_new.html",
}

# Free local embeddings (Hugging Face). Swap this one function to change tools,
# e.g. FastEmbedEmbeddings or OllamaEmbeddings.
_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embeddings


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def load_html(path: Path, version: str) -> list[Document]:
    """One Document per <section>, tagged with the page's version metadata."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    meta = lambda n: (soup.find("meta", attrs={"name": n}) or {}).get("content", "")
    doc_version, last_updated = meta("doc_version"), meta("last_updated")
    title = soup.title.get_text(strip=True) if soup.title else path.name

    docs = []
    for sec in soup.find_all("section"):
        heading = sec.find(["h1", "h2", "h3"])
        heading_text = heading.get_text(strip=True) if heading else "General"
        body = " ".join(p.get_text(" ", strip=True) for p in sec.find_all("p"))
        if not body:
            continue
        docs.append(
            Document(
                page_content=f"{heading_text}: {body}",
                metadata={
                    "version": version,
                    "doc_version": doc_version,
                    "last_updated": last_updated,
                    "title": title,
                    "section": heading_text,
                    "source": path.name,
                },
            )
        )
    return docs


def index_version(version: str) -> str:
    """Wipe the DB and index the given version. Returns a status message."""
    path = VERSIONS[version]
    docs = load_html(path, version)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=60
    ).split_documents(docs)

    # Wipe old embeddings so stale facts can never be retrieved.
    try:
        get_vectorstore().delete_collection()
    except Exception:
        pass  # collection did not exist yet

    Chroma.from_documents(
        chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )
    return f"Indexed {len(chunks)} chunks from {path.name} ({version})."


def clear_database() -> str:
    """Delete every chunk from the vector DB (the DB is then empty until a version is indexed)."""
    try:
        get_vectorstore().delete_collection()
    except Exception:
        pass  # collection did not exist
    return "Vector DB cleared (all chunks removed)."


def current_version() -> str | None:
    """Which version is currently in the DB (None if empty)."""
    try:
        data = get_vectorstore().get(limit=1, include=["metadatas"])
        metas = data.get("metadatas") or []
        return metas[0]["version"] if metas else None
    except Exception:
        return None


if __name__ == "__main__":
    import sys

    print(index_version(sys.argv[1] if len(sys.argv) > 1 else "v1"))
