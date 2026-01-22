from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import hashlib
from typing import Iterable

import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from openai import OpenAI

DATA_DIR = Path("data")
INDEX_DIR = Path("storage")
CACHE_DIR = Path("cache")
CACHE_PATH = CACHE_DIR / "embeddings.json"

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "medical_policies"

@dataclass
class Chunk:
    text: str
    source: str

@dataclass
class SearchResult:
    text: str
    source: str
    score: float

class EmbeddingCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, list[float]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            self._data = json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, key: str) -> list[float] | None:
        return self._data.get(key)

    def set(self, key: str, value: list[float]) -> None:
        self._data[key] = value

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data), encoding="utf-8")


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_documents() -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(DATA_DIR.glob("**/*")):
        if path.is_dir():
            continue
        if path.suffix.lower() in {".txt", ".md"}:
            text = _read_txt(path)
        elif path.suffix.lower() == ".pdf":
            text = _read_pdf(path)
        else:
            continue
        for chunk in split_text(text):
            chunks.append(Chunk(text=chunk, source=path.name))
    return chunks


def split_text(text: str, max_chars: int = 1000, overlap: int = 200) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        chunk = clean[start:end]
        chunks.append(chunk)
        if end == len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def embed_texts(client: OpenAI, texts: Iterable[str], cache: EmbeddingCache) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for text in texts:
        key = _hash_text(text)
        cached = cache.get(key)
        if cached:
            embeddings.append(cached)
            continue
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
        vector = response.data[0].embedding
        cache.set(key, vector)
        embeddings.append(vector)
    cache.save()
    return embeddings


def _get_collection() -> chromadb.api.models.Collection.Collection | None:
    if not INDEX_DIR.exists():
        return None
    client = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(chroma_db_impl="duckdb+parquet"))
    try:
        return client.get_collection(COLLECTION_NAME)
    except chromadb.errors.InvalidCollectionException:
        return None


def build_index(client: OpenAI) -> list[Chunk]:
    chunks = load_documents()
    if not chunks:
        raise ValueError("No documents found in data/")
    cache = EmbeddingCache(CACHE_PATH)
    embeddings = embed_texts(client, [c.text for c in chunks], cache)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chroma = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(chroma_db_impl="duckdb+parquet"))
    try:
        chroma.delete_collection(COLLECTION_NAME)
    except chromadb.errors.InvalidCollectionException:
        pass
    collection = chroma.create_collection(COLLECTION_NAME)
    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source} for c in chunks],
        embeddings=embeddings,
    )
    return chunks


def search(client: OpenAI, query: str, top_k: int = 4) -> list[SearchResult]:
    collection = _get_collection()
    if collection is None:
        build_index(client)
        collection = _get_collection()
    if collection is None:
        return []

    cache = EmbeddingCache(CACHE_PATH)
    vector = embed_texts(client, [query], cache)[0]
    results = collection.query(query_embeddings=[vector], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    output: list[SearchResult] = []
    for doc, meta, distance in zip(docs, metas, distances):
        if not doc or not meta:
            continue
        output.append(SearchResult(text=doc, source=meta.get("source", "unknown"), score=distance))
    return output
