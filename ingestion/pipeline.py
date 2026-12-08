"""Ingestion: policy docs (GCS or a local folder) -> sections -> chunks -> embeddings
-> Chroma -> snapshot in GCS.

Incremental: a manifest (doc -> content hash + chunk ids) lives inside the index,
so only new or changed docs are re-embedded and deleted docs are removed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app import index_store
from app.config import Settings
from app.embeddings import Embedder
from app.retrieval import open_collection
from ingestion.chunking import chunk_sections
from ingestion.loaders import SUPPORTED, load

log = logging.getLogger(__name__)
MANIFEST = "manifest.json"


@dataclass
class Doc:
    name: str  # path relative to the docs prefix, e.g. "it-security.md"
    version: str  # content hash, used to detect changes

    def __hash__(self) -> int:
        return hash(self.name)


class DocSource(Protocol):
    def list(self) -> Iterator[Doc]: ...
    def read(self, doc: Doc) -> bytes: ...


class GcsSource:
    def __init__(self, settings: Settings, client=None):
        from google.cloud import storage

        self.s = settings
        self.client = client or storage.Client(project=settings.project or None)

    def list(self) -> Iterator[Doc]:
        for blob in self.client.list_blobs(self.s.docs_bucket, prefix=self.s.docs_prefix):
            name = blob.name[len(self.s.docs_prefix) :]
            if name and Path(name).suffix.lower() in SUPPORTED:
                yield Doc(name=name, version=blob.md5_hash or str(blob.generation))

    def read(self, doc: Doc) -> bytes:
        blob = self.client.bucket(self.s.docs_bucket).blob(self.s.docs_prefix + doc.name)
        return blob.download_as_bytes()


class LocalSource:
    def __init__(self, root: Path):
        self.root = root

    def list(self) -> Iterator[Doc]:
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED:
                yield Doc(p.relative_to(self.root).as_posix(), _sha(p.read_bytes()))

    def read(self, doc: Doc) -> bytes:
        return (self.root / doc.name).read_bytes()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class Report:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    unchanged: int = 0
    total_chunks: int = 0
    snapshot_id: str | None = None

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.deleted)


def run(
    settings: Settings,
    source: DocSource,
    embedder: Embedder,
    work_dir: Path,
    *,
    base_index: Path | None = None,
    full_rebuild: bool = False,
    publish: bool = True,
) -> Report:
    """Build or update the index in work_dir. Publishes a snapshot if anything changed."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if base_index and base_index.exists() and not full_rebuild:
        shutil.copytree(base_index, work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = work_dir / MANIFEST
    manifest: dict = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    coll = open_collection(work_dir, settings.collection, create=True)
    report = Report()

    docs = {d.name: d for d in source.list()}
    for name in sorted(set(manifest) - set(docs)):
        coll.delete(ids=manifest.pop(name)["chunk_ids"])
        report.deleted.append(name)

    for name in sorted(docs):
        doc = docs[name]
        old = manifest.get(name)
        if old and old["version"] == doc.version:
            report.unchanged += 1
            continue
        try:
            sections = load(name, source.read(doc))
            chunks = chunk_sections(name, sections, settings.chunk_size, settings.chunk_overlap)
            if not chunks:
                raise ValueError("no text extracted (scanned PDF or empty file?)")
            vectors = embedder.embed_documents([c.text for c in chunks])
        except Exception as e:  # one bad file must not stop the whole run
            log.exception("failed to ingest %s", name)
            report.failed[name] = str(e)
            continue
        if old:
            coll.delete(ids=old["chunk_ids"])
        coll.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=vectors,
        )
        manifest[name] = {"version": doc.version, "chunk_ids": [c.chunk_id for c in chunks]}
        (report.updated if old else report.added).append(name)
        log.info("indexed %s (%d chunks)", name, len(chunks))

    expected = sum(len(v["chunk_ids"]) for v in manifest.values())
    report.total_chunks = coll.count()
    if report.total_chunks != expected:
        raise RuntimeError(f"index check failed: {report.total_chunks} chunks, expected {expected}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    if publish and (report.changed or full_rebuild):
        if report.total_chunks == 0:
            raise RuntimeError("refusing to publish an empty index")
        report.snapshot_id = index_store.upload_snapshot(settings, work_dir)
    return report
