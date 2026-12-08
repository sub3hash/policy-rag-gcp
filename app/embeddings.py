"""Vertex AI embeddings through the google-genai SDK, with batching and retry."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Protocol

from google import genai
from google.genai import errors, types

from app.config import Settings

log = logging.getLogger(__name__)

RETRYABLE = {429, 500, 503}


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VertexEmbedder:
    def __init__(self, settings: Settings, client: genai.Client | None = None):
        self.s = settings
        self.client = client or genai.Client(
            vertexai=True, project=settings.project, location=settings.embed_location
        )

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        step = max(1, self.s.embed_batch_size)
        for i in range(0, len(texts), step):
            batch = list(texts[i : i + step])
            out.extend(self._call_with_retry(batch, task_type))
        return out

    def _call_with_retry(self, batch: list[str], task_type: str, attempts: int = 6):
        delay = 1.0
        for attempt in range(1, attempts + 1):
            try:
                resp = self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.s.embed_dim,
                    ),
                )
                return [e.values for e in resp.embeddings]
            except errors.APIError as e:
                if e.code not in RETRYABLE or attempt == attempts:
                    raise
                log.warning("embed retry %s after %s (code %s)", attempt, delay, e.code)
                time.sleep(delay)
                delay = min(delay * 2, 30)
        raise RuntimeError("unreachable")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
