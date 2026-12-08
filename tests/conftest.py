"""Shared fixtures. Unit tests never call GCP: embeddings and GCS are faked."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("GOOGLE_CLOUD_PROJECT", "test-project")

from app.config import get_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = ROOT / "sample_docs"


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: same text -> same vector."""

    dim = 2048
    stop = frozenset(
        "the and for are any all can may must not with from per its this that you your our "
        "into only one who has have been will out use used policy company".split()
    )

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) < 3 or word in self.stop:
                continue
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path):
    return replace(get_settings(), local_index_dir=str(tmp_path / "idx"), min_score=0.0)


@pytest.fixture
def built_index(settings, embedder, tmp_path):
    from ingestion import pipeline

    out = tmp_path / "index"
    report = pipeline.run(settings, pipeline.LocalSource(SAMPLE_DOCS), embedder, out, publish=False)
    assert not report.failed
    return out
