"""Run ingestion.

python -m ingestion                       # GCS docs -> GCS index (Cloud Run job)
python -m ingestion --full                # rebuild from scratch
python -m ingestion --local sample_docs   # local folder -> $LOCAL_INDEX_DIR/local (no GCS)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from app import index_store
from app.config import get_settings
from app.embeddings import VertexEmbedder
from ingestion import pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Policy docs ingestion")
    parser.add_argument("--full", action="store_true", help="rebuild the index from scratch")
    parser.add_argument("--local", metavar="DIR", help="read docs from a local folder, skip GCS")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = get_settings()
    embedder = VertexEmbedder(s)

    if args.local:
        # Local runs always rebuild; they are for development and evals.
        out = Path(s.local_index_dir) / "local"
        report = pipeline.run(
            s,
            pipeline.LocalSource(Path(args.local)),
            embedder,
            out,
            full_rebuild=True,
            publish=False,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            base = None
            latest = index_store.read_latest_id(s)
            if latest and not args.full:
                base = index_store.download_snapshot(s, latest, Path(tmp) / "base")
            report = pipeline.run(
                s,
                pipeline.GcsSource(s),
                embedder,
                Path(tmp) / "work",
                base_index=base,
                full_rebuild=args.full,
            )

    # One JSON line: Cloud Logging parses it into structured fields.
    print(json.dumps({"event": "ingestion_report", **asdict(report)}))
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
