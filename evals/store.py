"""Where health-check runs are saved: Cloud Storage on GCP, a local folder otherwise.

Each run is one JSON file named by its run id (a sortable UTC timestamp), so the newest
runs sort last. The Cloud Run job and the API share the same bucket.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol

from app.config import Settings


class RunStore(Protocol):
    def save(self, run: dict) -> None: ...
    def get(self, run_id: str) -> dict | None: ...
    def list(self, limit: int = 30) -> list[dict]: ...


def _valid(run_id: str) -> bool:
    return bool(run_id) and all(c.isalnum() or c in "-_" for c in run_id)


class LocalRunStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, run: dict) -> None:
        tmp = self.root / f".{run['run_id']}.tmp"
        tmp.write_text(json.dumps(run, default=str))
        tmp.replace(self.root / f"{run['run_id']}.json")

    def get(self, run_id: str) -> dict | None:
        p = self.root / f"{run_id}.json"
        return json.loads(p.read_text()) if _valid(run_id) and p.exists() else None

    def list(self, limit: int = 30) -> list[dict]:
        files = sorted(self.root.glob("*.json"))[-limit:]
        return [json.loads(p.read_text()) for p in reversed(files)]


class GcsRunStore:
    def __init__(self, bucket: str, prefix: str = "runs/", client=None):
        from google.cloud import storage

        self.client = client or storage.Client()
        self.bucket = self.client.bucket(bucket)
        self.bucket_name, self.prefix = bucket, prefix

    def save(self, run: dict) -> None:
        blob = self.bucket.blob(f"{self.prefix}{run['run_id']}.json")
        blob.upload_from_string(json.dumps(run, default=str), content_type="application/json")

    def get(self, run_id: str) -> dict | None:
        if not _valid(run_id):
            return None
        blob = self.bucket.blob(f"{self.prefix}{run_id}.json")
        return json.loads(blob.download_as_text()) if blob.exists() else None

    def list(self, limit: int = 30) -> list[dict]:
        blobs = sorted(
            self.client.list_blobs(self.bucket_name, prefix=self.prefix), key=lambda b: b.name
        )[-limit:]
        return [json.loads(b.download_as_text()) for b in reversed(blobs)]


def get_store(settings: Settings) -> RunStore:
    """EVAL_STORE=gcs|local. Default: gcs on Cloud Run (K_SERVICE / CLOUD_RUN_JOB set)."""
    on_cloud_run = bool(os.getenv("K_SERVICE") or os.getenv("CLOUD_RUN_JOB"))
    kind = os.getenv("EVAL_STORE") or ("gcs" if on_cloud_run else "local")
    if kind == "gcs":
        return GcsRunStore(settings.eval_bucket)
    return LocalRunStore(Path(settings.local_eval_dir))
