"""Persistent vector index: chunk embeddings in a Chroma collection, rebuilt when the chunks change."""

import hashlib
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.config import Settings

from echosight.chunking import Chunk, chunk_sections
from echosight.config import DEVICE, INDEX_DIR, PDF_PATH, RetrievalConfig
from echosight.document import parse_pdf

_BGE_QUERY = "Represent this sentence for searching relevant passages: "
QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": _BGE_QUERY,
    "BAAI/bge-base-en-v1.5": _BGE_QUERY,
    "BAAI/bge-large-en-v1.5": _BGE_QUERY,
    "Snowflake/snowflake-arctic-embed-m-v1.5": _BGE_QUERY,
    "intfloat/e5-base-v2": "query: ",
}
DOC_PREFIX = {"intfloat/e5-base-v2": "passage: "}


@lru_cache(maxsize=1)
def load_sections() -> tuple:
    return tuple(parse_pdf(PDF_PATH))


@lru_cache(maxsize=None)
def load_chunks(chunk_size: int) -> tuple[Chunk, ...]:
    return tuple(chunk_sections(list(load_sections()), chunk_size))


@lru_cache(maxsize=1)
def quiet_model_loading() -> None:
    """Newer transformers versions print weight-loading progress bars; keep the CLI and server logs clean."""
    from transformers.utils import logging
    logging.disable_progress_bar()


def from_disk_first(load, name: str, **options):
    """Load a model without asking the internet when its files are already here. Offline, that question alone is retried
    for two minutes, and a voice app is silent meanwhile."""
    try:
        return load(name, local_files_only=True, **options)
    except (OSError, RuntimeError):         # not downloaded yet, or only in part
        return load(name, **options)


@lru_cache(maxsize=4)
def embedder(model_name: str):
    from huggingface_hub import try_to_load_from_cache
    from sentence_transformers import SentenceTransformer
    quiet_model_loading()
    if not isinstance(try_to_load_from_cache(model_name, "modules.json"), str):
        return SentenceTransformer(model_name, device=DEVICE)       # from disk without it, the vectors would be wrong
    return from_disk_first(SentenceTransformer, model_name, device=DEVICE)


def _collection_name(cfg: RetrievalConfig) -> str:
    model = cfg.embed_model.replace("/", "--")
    return f"{model}-{cfg.chunk_size}-{'h' if cfg.section_headers else 'n'}"[-63:].strip("-.")


def _collection(name: str, model_name: str, ids: list[str], texts: list[str], extra: dict, rebuild: bool):
    """A Chroma collection of these texts' embeddings, built again only when the model or a text has changed, or when an
    earlier build was interrupted."""
    client = chromadb.PersistentClient(str(INDEX_DIR / "chroma"), Settings(anonymized_telemetry=False))
    fingerprint = hashlib.sha1("\x00".join([model_name, *texts]).encode()).hexdigest()
    collection = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    if rebuild or (collection.metadata or {}).get("fingerprint") != fingerprint or collection.count() != len(texts):
        vectors = embedder(model_name).encode(texts, normalize_embeddings=True, batch_size=32)
        client.delete_collection(name)
        collection = client.create_collection(name, metadata={"hnsw:space": "cosine", "fingerprint": fingerprint})
        collection.add(ids=ids, embeddings=vectors.tolist(), **extra)
    return collection


class VectorIndex:
    def __init__(self, cfg: RetrievalConfig, rebuild: bool = False):
        self.cfg = cfg
        self.chunks = load_chunks(cfg.chunk_size)
        self.model = embedder(cfg.embed_model)
        self._position = {c.id: i for i, c in enumerate(self.chunks)}
        texts = [DOC_PREFIX.get(cfg.embed_model, "") + c.indexed_text(cfg.section_headers) for c in self.chunks]
        metadatas = [{"section": c.section, "path": c.breadcrumb, "page": c.page} for c in self.chunks]
        self.collection = _collection(_collection_name(cfg), cfg.embed_model, [c.id for c in self.chunks], texts,
                                      {"documents": [c.text for c in self.chunks], "metadatas": metadatas}, rebuild)

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        """(chunk position, cosine similarity), best first."""
        vector = self.model.encode(QUERY_PREFIX.get(self.cfg.embed_model, "") + query, normalize_embeddings=True)
        result = self.collection.query(query_embeddings=[vector.tolist()], n_results=min(n, len(self.chunks)))
        return [(self._position[i], 1 - d) for i, d in zip(result["ids"][0], result["distances"][0])]


class QuestionIndex:
    """The questions saved for each passage, as vectors. A passage counts as its best matching question."""

    def __init__(self, cfg: RetrievalConfig, questions: list[list[str]], rebuild: bool = False):
        self.model = embedder(cfg.embed_model)
        self.owner = np.array([i for i, mine in enumerate(questions) for _ in mine])
        self.passages = len(questions)
        texts = [q for mine in questions for q in mine]
        ids = [f"q{n}" for n in range(len(texts))]
        collection = _collection(f"{cfg.embed_model.replace('/', '--')}-{cfg.chunk_size}-questions"[-63:].strip("-."),
                                 cfg.embed_model, ids, texts, {"documents": texts}, rebuild)
        stored = collection.get(include=["embeddings"])
        vectors = dict(zip(stored["ids"], stored["embeddings"]))
        self.vectors = np.array([vectors[i] for i in ids])      # few enough to compare with every one of them

    def search(self, query: str, n: int) -> list[tuple[int, float]]:
        """(chunk position, similarity of its closest question), best first. Question against question, so no prefix."""
        vector = self.model.encode(query, normalize_embeddings=True)
        best = np.full(self.passages, -1.0)
        np.maximum.at(best, self.owner, self.vectors @ vector)
        return [(int(i), float(best[i])) for i in np.argsort(-best, kind="stable")[:n] if best[i] > -1]
