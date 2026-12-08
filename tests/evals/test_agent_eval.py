"""ADK agent evals: run the real agent (Gemini on Vertex AI) against the golden set.

Not run by default. Needs GCP credentials and an index:
    python -m ingestion --local sample_docs      # builds $LOCAL_INDEX_DIR/local
    pytest -m eval
The thresholds live in evals/data/test_config.json.
"""

from pathlib import Path

import pytest
from google.adk.evaluation.agent_evaluator import AgentEvaluator

DATA = Path(__file__).resolve().parents[2] / "evals" / "data"


@pytest.mark.eval
async def test_policy_agent_golden_set():
    await AgentEvaluator.evaluate(
        agent_module="policy_agent",
        eval_dataset_file_path_or_dir=str(DATA / "policy_golden.test.json"),
        num_runs=2,  # repeat each case to catch flaky (non-deterministic) answers
    )
