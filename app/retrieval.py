"""Chroma search over the policy chunks, plus a holder that hot-swaps the index
when ingestion publishes a new snapshot."""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app import index_store
from app.config import Settings
from app.embeddings import Embedder

log = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    source: str
    title: str
    section: str
    page: int | None
    text: str
    score: float

    def to_dict(self) -> dict:
        return asdict(self)


def open_collection(path: Path | str, name: str, create: bool = False):
    client = chromadb.PersistentClient(
        path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
    )
    if create:
        return client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    return client.get_collection(name)


class PolicyRetriever:
    def __init__(self, collection, embedder: Embedder, top_k: int, min_score: float):
        self.collection = collection
        self.embedder = embedder
        self.top_k = top_k
        self.min_score = min_score

    def search(self, query: str, apply_min_score: bool = True) -> list[Chunk]:
        query = query.strip()
        if not query:
            return []
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks: list[Chunk] = []
        for cid, doc, meta, dist in zip(
            res["ids"][0],
            res["documents"][0],
            res["metadatas"][0],
            res["distances"][0],
            strict=True,
        ):
            score = round(1.0 - float(dist), 4)  # cosine distance -> similarity
            if apply_min_score and score < self.min_score:
                continue
            page = meta.get("page")
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    source=meta.get("source", ""),
                    title=meta.get("title", ""),
                    section=meta.get("section", ""),
                    page=int(page) if page not in (None, -1, "") else None,
                    text=doc,
                    score=score,
                )
            )
        # Stable order: score desc, then id, so ties don't flip between runs.
        chunks.sort(key=lambda c: (-c.score, c.chunk_id))
        return chunks


class IndexHolder:
    """Loads the LATEST snapshot from GCS and swaps it in when it changes."""

    def __init__(self, settings: Settings, embedder: Embedder):
        self.s = settings
        self.embedder = embedder
        self._lock = threading.Lock()
        self._retriever: PolicyRetriever | None = None
        self.snapshot_id: str | None = None
        self._stop = threading.Event()

    @property
    def ready(self) -> bool:
        return self._retriever is not None

    def get(self) -> PolicyRetriever:
        with self._lock:
            if self._retriever is None:
                raise RuntimeError("index not loaded yet; run the ingestion job first")
            return self._retriever

    def set_local(self, path: Path, snapshot_id: str = "local") -> None:
        coll = open_collection(path, self.s.collection)
        retriever = PolicyRetriever(coll, self.embedder, self.s.top_k, self.s.min_score)
        with self._lock:
            self._retriever, self.snapshot_id = retriever, snapshot_id

    def refresh(self) -> bool:
        latest = index_store.read_latest_id(self.s)
        if latest is None or latest == self.snapshot_id:
            return False
        path = index_store.download_snapshot(self.s, latest, Path(self.s.local_index_dir))
        self.set_local(path, latest)
        log.info("serving index snapshot %s", latest)
        return True

    def start_background_refresh(self) -> None:
        def loop():
            while not self._stop.wait(self.s.index_refresh_seconds):
                try:
                    self.refresh()
                except Exception:  # keep serving the old index
                    log.exception("index refresh failed")

        threading.Thread(target=loop, daemon=True, name="index-refresh").start()

    def stop(self) -> None:
        self._stop.set()


_holder: IndexHolder | None = None
_holder_lock = threading.Lock()


def get_holder() -> IndexHolder:
    """Process-wide index, created lazily so `adk web` / `adk eval` also work."""
    global _holder
    with _holder_lock:
        if _holder is None:
            from app.config import get_settings
            from app.embeddings import VertexEmbedder

            s = get_settings()
            _holder = IndexHolder(s, VertexEmbedder(s))
            local = Path(s.local_index_dir) / "local"
            if local.exists():  # built by `python -m ingestion --local`
                _holder.set_local(local)
            else:
                _holder.refresh()
        return _holder


def set_holder(holder: IndexHolder | None) -> None:
    global _holder
    with _holder_lock:
        _holder = holder
