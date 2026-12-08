"""Chroma index snapshots in Cloud Storage.

Layout in the index bucket:
    gs://<INDEX_BUCKET>/<INDEX_PREFIX>/snapshots/<snapshot_id>.tar.gz
    gs://<INDEX_BUCKET>/<INDEX_PREFIX>/LATEST          (text: snapshot_id)

Ingestion is the only writer: it uploads a new snapshot, then flips LATEST.
The API only reads, so many Cloud Run instances can share one index safely.
"""

from __future__ import annotations

import logging
import shutil
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from google.cloud import storage

from app.config import Settings

log = logging.getLogger(__name__)


def _bucket(settings: Settings, client: storage.Client | None = None) -> storage.Bucket:
    client = client or storage.Client(project=settings.project or None)
    return client.bucket(settings.index_bucket)


def read_latest_id(settings: Settings, client: storage.Client | None = None) -> str | None:
    blob = _bucket(settings, client).blob(f"{settings.index_prefix}/LATEST")
    if not blob.exists():
        return None
    return blob.download_as_text().strip() or None


def download_snapshot(
    settings: Settings, snapshot_id: str, dest_dir: Path, client: storage.Client | None = None
) -> Path:
    """Download and extract a snapshot into dest_dir/<snapshot_id>; returns that path."""
    target = dest_dir / snapshot_id
    if target.exists():
        return target
    blob = _bucket(settings, client).blob(f"{settings.index_prefix}/snapshots/{snapshot_id}.tar.gz")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "snap.tar.gz"
        blob.download_to_filename(archive)
        staging = Path(tmp) / "extract"
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging), target)
    log.info("downloaded index snapshot %s", snapshot_id)
    return target


def upload_snapshot(
    settings: Settings, index_dir: Path, client: storage.Client | None = None
) -> str:
    """Tar index_dir, upload it, then point LATEST at it. Returns the snapshot id."""
    snapshot_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    bucket = _bucket(settings, client)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / f"{snapshot_id}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for p in sorted(index_dir.rglob("*")):
                tar.add(p, arcname=p.relative_to(index_dir), recursive=False)
        bucket.blob(f"{settings.index_prefix}/snapshots/{snapshot_id}.tar.gz").upload_from_filename(
            archive
        )
    # Flip the pointer last, so readers never see a half-uploaded snapshot.
    bucket.blob(f"{settings.index_prefix}/LATEST").upload_from_string(snapshot_id)
    log.info("published index snapshot %s", snapshot_id)
    return snapshot_id
