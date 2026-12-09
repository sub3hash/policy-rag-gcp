"""Run a health check from the command line or as the `policy-evals` Cloud Run job.

python -m evals                 # full run (agent evals included)
python -m evals --mode quick    # system + retrieval only
python -m evals --run-id X      # fill in a run the dashboard already created
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys

from app.config import get_settings
from evals.health import HealthCheck
from evals.store import get_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Policy agent health check")
    parser.add_argument("--mode", choices=["quick", "full"], default=os.getenv("EVAL_MODE", "full"))
    parser.add_argument("--run-id", default=os.getenv("EVAL_RUN_ID") or None)
    parser.add_argument("--trigger", default=os.getenv("EVAL_TRIGGER", "cli"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    s = get_settings()
    run = asyncio.run(
        HealthCheck(s, get_store(s)).run(args.mode, run_id=args.run_id, trigger=args.trigger)
    )
    print(json.dumps({"event": "health_check", "run_id": run["run_id"], **run["summary"]}))
    return 0 if run["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
