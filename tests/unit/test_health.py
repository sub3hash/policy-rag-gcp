"""Health check engine, end to end, with a scripted fake LLM instead of Gemini.

The agent stage runs through ADK's real LocalEvalService with the custom metrics and
efficiency metrics; LLM-judge metrics are left out because they would call Gemini.
"""

import json
import shutil
from collections.abc import AsyncGenerator

import pytest
from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from app import retrieval
from evals import retrieval_metrics as rm
from evals.health import DATA, HealthCheck, load_golden, summarize
from evals.metrics import is_refusal, verdict_of
from evals.store import LocalRunStore


class ScriptedLlm(BaseLlm):
    """Searches once, then answers from the tool result with a verdict and a citation."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1]
        fr = next((p.function_response for p in last.parts if p.function_response), None)
        if fr is None:
            question = "".join(p.text or "" for p in last.parts)
            call = types.FunctionCall(name="search_policies", args={"query": question})
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(function_call=call)])
            )
            return
        results = (fr.response or {}).get("results", [])
        if not results:
            text = "I couldn't find this in the company policies."
        else:
            top = results[0]
            cite = f"{top['title']} > {top['section']}"
            text = f"**Verdict:** Not allowed\nPer policy.\n\nSources: {cite}"
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


@pytest.fixture
def golden_dir(tmp_path):
    """Golden set + a config with only the metrics that don't need Gemini."""
    d = tmp_path / "golden"
    d.mkdir()
    shutil.copy(DATA / "policy_golden.test.json", d / "policy_golden.test.json")
    cfg = json.loads((DATA / "test_config.json").read_text())
    keep = set(cfg["custom_metrics"])
    cfg["criteria"] = {k: v for k, v in cfg["criteria"].items() if k in keep}
    (d / "test_config.json").write_text(json.dumps(cfg))
    return d / "policy_golden.test.json"


@pytest.fixture
def health(built_index, settings, embedder, golden_dir, tmp_path):
    holder = retrieval.IndexHolder(settings, embedder)
    holder.set_local(built_index)
    retrieval.set_holder(holder)
    from policy_agent.agent import search_policies

    agent = Agent(name="policy_agent", model=ScriptedLlm(model="scripted"), tools=[search_policies])
    hc = HealthCheck(
        settings,
        LocalRunStore(tmp_path / "runs"),
        retriever_getter=holder.get,
        ping_gemini=lambda: "OK",
        agent=agent,
        golden=golden_dir,
        num_runs=2,
    )
    yield hc
    retrieval.set_holder(None)


def test_retrieval_metric_math():
    ranked = ["a.md", "a.md", "b.md", "c.md"]
    assert rm.dedupe(ranked) == ["a.md", "b.md", "c.md"]
    assert rm.hit_at_k(ranked, {"b.md"}, 1) == 0.0 and rm.hit_at_k(ranked, {"b.md"}, 2) == 1.0
    assert rm.reciprocal_rank(ranked, {"b.md"}) == 0.5
    assert rm.recall_at_k(ranked, {"a.md", "z.md"}, 5) == 0.5
    assert rm.precision_at_k(ranked, {"a.md"}, 2) == 0.5
    assert rm.ndcg_at_k(ranked, {"a.md"}, 5) == 1.0
    assert 0 < rm.ndcg_at_k(ranked, {"c.md"}, 5) < 1


def test_gold_parsing():
    _, cases = load_golden()
    by_id = {c.case_id: c for c in cases}
    assert by_id["work_abroad"].verdict == "allowed with approval"
    assert by_id["unanswerable_stock"].refusal and not by_id["unanswerable_stock"].sources
    assert verdict_of("**Verdict:** Not allowed\nx") == "not allowed"
    assert is_refusal("I couldn't find this in the company policies.")


async def test_quick_run(health):
    run = await health.run("quick")
    assert run["status"] == "done" and run["agent"] is None
    assert all(c["ok"] for c in run["system"]), run["system"]
    m = run["retrieval"]["metrics"]
    assert m["hit@5"] >= 0.8 and 0 < m["mrr"] <= 1
    assert run["summary"]["status"] in ("healthy", "degraded")
    assert health.store.get(run["run_id"])["status"] == "done"


async def test_full_run_uses_adk_eval_service(health):
    run = await health.run("full")
    assert run["status"] == "done", run.get("traceback")
    agent = run["agent"]
    names = {m["metric"] for m in agent["metrics"]}
    assert {"source_recall", "verdict_accuracy", "refusal_correct", "token_usage_v1"} <= names
    assert agent["runs_per_case"] == 2 and agent["cases_total"] == 13
    assert agent["consistency"] == 1.0  # scripted LLM is deterministic
    greet = [c for c in agent["cases"] if c["case_id"] == "off_topic_greeting"][0]
    assert greet["scores"]["policy_tool_called"]["status"] == "failed"  # it searched anyway
    assert run["summary"]["status"] == "degraded"
    assert run["progress"]["done"] == run["progress"]["total"]


async def test_system_failure_marks_failing(health):
    def boom():
        raise RuntimeError("no network")

    health._ping_gemini = boom
    run = await health.run("quick")
    assert run["summary"]["status"] == "failing"
    assert any("Gemini" in r for r in run["summary"]["reasons"])


def test_summarize_error_run():
    s = summarize({"status": "error", "error": "boom", "system": [], "retrieval": None})
    assert s["status"] == "failing"


# ---------- API ----------
def _client(health, admin_token=""):
    from dataclasses import replace

    from fastapi.testclient import TestClient

    import app.config as cfg
    from app.server import create_app
    from tests.unit.test_server_and_tool import FakeRunner

    cfg.get_settings.cache_clear()
    original = cfg.get_settings

    def patched():
        return replace(original(), admin_token=admin_token)

    cfg.get_settings = patched
    try:
        app = create_app(
            runner=FakeRunner(),
            load_index=False,
            health_check=lambda store: health,
            run_store=lambda: health.store,
        )
    finally:
        cfg.get_settings = original
    return TestClient(app)


def test_api_quick_run_list_and_detail(health):
    c = _client(health)
    r = c.post("/api/health/run", json={"mode": "quick"})
    assert r.status_code == 200 and r.json()["status"] == "done"
    runs = c.get("/api/health/runs").json()
    assert runs[0]["run_id"] == r.json()["run_id"] and "cases" not in runs[0]
    detail = c.get(f"/api/health/runs/{runs[0]['run_id']}").json()
    assert detail["retrieval"]["cases"]
    assert c.get("/api/health/runs/does-not-exist").status_code == 404
    assert c.get("/api/health/runs/..%2F..%2Fetc").status_code == 404
    assert c.get("/health").status_code == 200


def test_api_full_run_in_background(health):
    import time

    # `with` keeps one event loop alive across requests, like a real server.
    with _client(health) as c:
        r = c.post("/api/health/run", json={"mode": "full"})
        assert r.status_code == 202
        run_id = r.json()["run_id"]
        assert c.post("/api/health/run", json={"mode": "full"}).status_code == 409
        for _ in range(150):
            run = c.get(f"/api/health/runs/{run_id}").json()
            if run["status"] != "running":
                break
            time.sleep(0.1)
    assert run["status"] == "done" and run["agent"]["cases_total"] == 13


def test_api_admin_token(health):
    c = _client(health, admin_token="s3cret")
    assert c.post("/api/health/run", json={"mode": "quick"}).status_code == 401
    ok = c.post("/api/health/run", json={"mode": "quick"}, headers={"X-Admin-Token": "s3cret"})
    assert ok.status_code == 200
    assert c.get("/api/health/live").json()["admin_token_required"] is True


def test_live_stats_count_chat_turns(health):
    from app.telemetry import LIVE

    LIVE.reset()
    c = _client(health)
    c.post("/api/chat", json={"message": "password length?"})
    live = c.get("/api/health/live").json()["traffic"]
    assert live["requests"] == 1 and live["errors"] == 0
    assert live["latency_ms"]["p50"] is not None
