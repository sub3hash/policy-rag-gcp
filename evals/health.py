"""Health check engine behind the /health dashboard and the `policy-evals` Cloud Run job.

Modes
    quick: system checks + retrieval metrics on the golden set (embeddings only, ~10 s)
    full:  quick + the real agent on every golden case through ADK's LocalEvalService,
           scored with every metric in evals/data/test_config.json (LLM judges, custom
           metrics, efficiency metrics), plus cross-run consistency.

A run is a JSON document saved after every stage, so the dashboard can show progress.
"""

from __future__ import annotations

import logging
import statistics
import time
import traceback
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from google.adk.evaluation.eval_set import EvalSet

from app.config import Settings
from evals import retrieval_metrics as rm
from evals.metrics import _sources, _text, is_refusal, verdict_of
from evals.store import RunStore

log = logging.getLogger(__name__)

DATA = Path(__file__).parent / "data"
GOLDEN = DATA / "policy_golden.test.json"
APP_NAME = "policy_agent"
K = 5
NUM_RUNS = 2
RETRIEVAL_THRESHOLDS = {"hit@5": 0.9, "recall@5": 0.9, "mrr": 0.7, "ndcg@5": 0.7}


@dataclass
class GoldCase:
    case_id: str
    question: str
    sources: set[str]
    verdict: str | None
    refusal: bool


def load_golden(path: Path = GOLDEN) -> tuple[EvalSet, list[GoldCase]]:
    eval_set = EvalSet.model_validate_json(path.read_text())
    cases = []
    for ec in eval_set.eval_cases:
        first = ec.conversation[0]
        cases.append(
            GoldCase(
                case_id=ec.eval_id,
                question="".join(p.text or "" for p in first.user_content.parts),
                sources=set(_sources(first)),
                verdict=verdict_of(_text(first)),
                refusal=is_refusal(_text(first)),
            )
        )
    return eval_set, cases


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")[:-4]


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


class HealthCheck:
    def __init__(
        self,
        settings: Settings,
        store: RunStore,
        retriever_getter: Callable | None = None,
        ping_gemini: Callable[[], str] | None = None,
        agent=None,
        golden: Path = GOLDEN,
        num_runs: int = NUM_RUNS,
    ):
        self.s = settings
        self.store = store
        self.golden = golden
        self.num_runs = num_runs
        self._retriever_getter = retriever_getter
        self._ping_gemini = ping_gemini
        self._agent = agent

    # ---- dependencies (lazy, so tests can inject fakes) ----
    def retriever(self):
        if self._retriever_getter:
            return self._retriever_getter()
        from app.retrieval import get_holder

        return get_holder().get()

    def ping_gemini(self) -> str:
        if self._ping_gemini:
            return self._ping_gemini()
        from google import genai
        from google.genai import types

        client = genai.Client(vertexai=True, project=self.s.project, location=self.s.location)
        resp = client.models.generate_content(
            model=self.s.chat_model,
            contents="Reply with the single word OK.",
            config=types.GenerateContentConfig(temperature=0, max_output_tokens=16),
        )
        return (resp.text or "").strip()

    def agent(self):
        if self._agent is not None:
            return self._agent
        from policy_agent.agent import root_agent

        return root_agent

    # ---- run ----
    async def run(self, mode: str = "quick", run_id: str | None = None, trigger: str = "manual"):
        run = {
            "run_id": run_id or new_run_id(),
            "mode": mode,
            "trigger": trigger,
            "status": "running",
            "stage": "system",
            "progress": {"done": 0, "total": 0},
            "started_at": _now(),
            "finished_at": None,
            "config": {
                "chat_model": self.s.chat_model,
                "embed_model": self.s.embed_model,
                "top_k": self.s.top_k,
                "num_runs": self.num_runs if mode == "full" else 0,
            },
            "system": None,
            "retrieval": None,
            "agent": None,
            "summary": None,
            "error": None,
        }
        self.store.save(run)
        try:
            run["system"] = self.system_checks()
            run["stage"] = "retrieval"
            self.store.save(run)
            run["retrieval"] = self.retrieval_eval()
            if mode == "full":
                run["stage"] = "agent"
                self.store.save(run)
                run["agent"] = await self.agent_eval(run)
            run["status"] = "done"
        except Exception as e:
            log.exception("health check failed")
            run["status"] = "error"
            run["error"] = f"{type(e).__name__}: {e}"
            run["traceback"] = traceback.format_exc(limit=6)
        run["stage"] = None
        run["finished_at"] = _now()
        run["summary"] = summarize(run)
        self.store.save(run)
        return run

    # ---- stage 1: system ----
    def system_checks(self) -> list[dict]:
        checks: list[dict] = []

        def check(name, fn):
            t = time.perf_counter()
            try:
                ok, detail = fn()
            except Exception as e:
                ok, detail = False, f"{type(e).__name__}: {e}"
            checks.append({"name": name, "ok": ok, "detail": detail, "ms": _ms(t)})
            return ok

        state = {}

        def index_loaded():
            r = self.retriever()
            state["r"] = r
            from app.retrieval import get_holder

            snap = None
            if not self._retriever_getter:
                snap = get_holder().snapshot_id
            return True, f"Index loaded (snapshot {snap or 'local'})"

        if not check("Index loaded", index_loaded):
            return checks
        coll = state["r"].collection

        def contents():
            n = coll.count()
            metas = coll.get(include=["metadatas"])["metadatas"]
            docs = len({m.get("source") for m in metas})
            state["docs"] = docs
            return n > 0 and docs > 0, f"{n} chunks from {docs} policy documents"

        def dim():
            stored = coll.get(limit=1, include=["embeddings"])["embeddings"]
            got = len(state["r"].embedder.embed_query("health check"))
            want = len(stored[0]) if len(stored) else got
            return got == want, f"Query vectors {got} dims, index vectors {want} dims"

        def freshness():
            from app.retrieval import get_holder

            snap = None if self._retriever_getter else get_holder().snapshot_id
            if not snap or snap == "local":
                return True, "Local index (no snapshot date)"
            built = datetime.strptime(snap, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            hours = (datetime.now(UTC) - built).total_seconds() / 3600
            return True, f"Built {hours:.1f} hours ago"

        def gemini():
            reply = self.ping_gemini()
            return bool(reply), f"{self.s.chat_model} replied: {reply[:40]!r}"

        check("Index has content", contents)
        check("Embeddings match index", dim)
        check("Index freshness", freshness)
        check("Gemini reachable", gemini)
        return checks

    # ---- stage 2: retrieval ----
    def retrieval_eval(self) -> dict:
        _, cases = load_golden(self.golden)
        r = self.retriever()
        rows, latencies = [], []
        for c in cases:
            if not c.question:
                continue
            t = time.perf_counter()
            chunks = r.search(c.question, apply_min_score=False)
            latencies.append(_ms(t))
            ranked = [ch.source for ch in chunks]
            top = chunks[0].score if chunks else 0.0
            row = {
                "case_id": c.case_id,
                "question": c.question,
                "gold": sorted(c.sources),
                "retrieved": rm.dedupe(ranked)[:K],
                "top_score": round(top, 4),
                "answerable": bool(c.sources),
            }
            if c.sources:
                row.update(
                    {
                        "hit@1": rm.hit_at_k(ranked, c.sources, 1),
                        "hit@5": rm.hit_at_k(ranked, c.sources, K),
                        "recall@5": rm.recall_at_k(ranked, c.sources, K),
                        "precision@5": rm.precision_at_k(ranked, c.sources, K),
                        "mrr": rm.reciprocal_rank(ranked, c.sources),
                        "ndcg@5": rm.ndcg_at_k(ranked, c.sources, K),
                    }
                )
            rows.append(row)
        ans = [x for x in rows if x["answerable"]]
        unans = [x for x in rows if not x["answerable"]]
        names = ["hit@1", "hit@5", "recall@5", "precision@5", "mrr", "ndcg@5"]
        metrics = {m: _mean(x[m] for x in ans) for m in names}
        top_a = _mean(x["top_score"] for x in ans)
        top_u = _mean(x["top_score"] for x in unans)
        metrics["score_gap"] = (
            round(top_a - top_u, 4) if top_a is not None and top_u is not None else None
        )
        metrics["below_cutoff_unanswerable"] = _mean(
            float(x["top_score"] < self.s.min_score) for x in unans
        )
        return {
            "metrics": metrics,
            "thresholds": RETRIEVAL_THRESHOLDS,
            "latency_ms": {
                "p50": int(statistics.median(latencies)) if latencies else None,
                "max": max(latencies) if latencies else None,
            },
            "cases": rows,
        }

    # ---- stage 3: agent (ADK eval service) ----
    async def agent_eval(self, run: dict) -> dict:
        from google.adk.evaluation.agent_evaluator import AgentEvaluator
        from google.adk.evaluation.base_eval_service import (
            EvaluateConfig,
            EvaluateRequest,
            InferenceConfig,
            InferenceRequest,
            InferenceStatus,
        )
        from google.adk.evaluation.eval_config import get_eval_metrics_from_config
        from google.adk.evaluation.in_memory_eval_sets_manager import InMemoryEvalSetsManager
        from google.adk.evaluation.local_eval_service import LocalEvalService
        from google.adk.evaluation.metric_evaluator_registry import (
            DEFAULT_METRIC_EVALUATOR_REGISTRY,
            register_custom_metrics_from_config,
        )

        eval_set, gold_cases = load_golden(self.golden)
        gold = {c.case_id: c for c in gold_cases}
        config = AgentEvaluator.find_config_for_test_file(str(self.golden))
        metrics = get_eval_metrics_from_config(config)

        mgr = InMemoryEvalSetsManager()
        mgr.create_eval_set(APP_NAME, eval_set.eval_set_id)
        for ec in eval_set.eval_cases:
            mgr.add_eval_case(APP_NAME, eval_set.eval_set_id, ec)
        # Same registry setup as AgentEvaluator: a fork with this config's custom metrics.
        registry = register_custom_metrics_from_config(
            config, DEFAULT_METRIC_EVALUATOR_REGISTRY.fork()
        )
        service = LocalEvalService(
            root_agent=self.agent(), eval_sets_manager=mgr, metric_evaluator_registry=registry
        )

        total = len(eval_set.eval_cases) * self.num_runs
        run["progress"] = {"done": 0, "total": total * 2}  # inference + scoring
        inferences, failures = [], []
        t = time.perf_counter()
        async for res in service.perform_inference(
            InferenceRequest(
                app_name=APP_NAME,
                eval_set_id=eval_set.eval_set_id,
                inference_config=InferenceConfig(num_runs=self.num_runs, parallelism=4),
            )
        ):
            if res.status == InferenceStatus.SUCCESS:
                inferences.append(res)
            else:
                failures.append({"case_id": res.eval_case_id, "error": res.error_message})
            self._tick(run)
        inference_s = round(time.perf_counter() - t, 1)

        case_results = []
        async for cr in service.evaluate(
            EvaluateRequest(
                inference_results=inferences,
                evaluate_config=EvaluateConfig(eval_metrics=metrics, parallelism=4),
            )
        ):
            case_results.append(cr)
            self._tick(run)

        return build_agent_report(case_results, failures, gold, metrics, inference_s)

    def _tick(self, run: dict) -> None:
        run["progress"]["done"] += 1
        if run["progress"]["done"] % 4 == 0:
            self.store.save(run)


def _metric_status(informational: bool, mean: float | None, threshold: float | None) -> str:
    # A metric passes on its average; the per-case pass rate is shown next to it.
    if informational or threshold is None or mean is None:
        return "info"
    return "passed" if mean >= threshold else "failed"


def build_agent_report(case_results, failures, gold, metrics, inference_s) -> dict:
    """Turn ADK EvalCaseResults into dashboard-friendly per-metric and per-case data."""
    thresholds = {}
    for m in metrics:
        th = m.criterion.threshold if m.criterion is not None else m.threshold
        thresholds[m.metric_name] = th

    per_metric = defaultdict(list)  # name -> [(score, status)]
    cases = []
    by_case = defaultdict(list)
    for cr in case_results:
        scores = {}
        for mr in cr.overall_eval_metric_results:
            status = mr.eval_status.name.lower()
            scores[mr.metric_name] = {"score": mr.score, "status": status}
            per_metric[mr.metric_name].append((mr.score, status))
        answers = []
        for inv in cr.eval_metric_result_per_invocation:
            answers.append(_text(inv.actual_invocation))
        answer = answers[0] if answers else ""
        g = gold.get(cr.eval_id)
        row = {
            "case_id": cr.eval_id,
            "repetition": cr.repetition_index,
            "status": cr.final_eval_status.name.lower(),
            "question": g.question if g else "",
            "answer": "\n---\n".join(answers),
            "verdict": verdict_of(answer),
            "gold_verdict": g.verdict if g else None,
            "refusal": is_refusal(answer),
            "sources": sorted(
                {
                    s
                    for inv in cr.eval_metric_result_per_invocation
                    for s in _sources(inv.actual_invocation)
                }
            ),
            "scores": scores,
        }
        cases.append(row)
        by_case[cr.eval_id].append(row)

    metric_rows = []
    for name, vals in per_metric.items():
        informational = all(st == "informational" for _, st in vals)
        evaluated = [v for v in vals if v[1] in ("passed", "failed")]
        metric_rows.append(
            {
                "metric": name,
                "mean": _mean(v[0] for v in vals),
                "threshold": thresholds.get(name),
                "pass_rate": _mean(float(v[1] == "passed") for v in evaluated)
                if evaluated
                else None,
                "informational": informational,
                "status": _metric_status(
                    informational, _mean(v[0] for v in vals), thresholds.get(name)
                ),
            }
        )
    metric_rows.sort(key=lambda r: (r["informational"], r["metric"]))

    # Consistency: same verdict, refusal and sources on every repetition of a case.
    consistent = [
        float(len({(r["verdict"], r["refusal"], tuple(r["sources"])) for r in rows}) == 1)
        for rows in by_case.values()
        if len(rows) > 1
    ]
    passed_cases = [float(r["status"] == "passed") for r in cases]
    return {
        "metrics": metric_rows,
        "consistency": _mean(consistent),
        "case_pass_rate": _mean(passed_cases),
        "cases_total": len(by_case),
        "runs_per_case": max((len(v) for v in by_case.values()), default=0),
        "inference_failures": failures,
        "inference_seconds": inference_s,
        "cases": sorted(cases, key=lambda r: (r["case_id"], r["repetition"] or 0)),
    }


def summarize(run: dict) -> dict:
    """Overall status for the dashboard: healthy, degraded or failing, with reasons."""
    reasons: list[str] = []
    status = "healthy"

    def worse(level: str):
        nonlocal status
        order = ["healthy", "degraded", "failing"]
        if order.index(level) > order.index(status):
            status = level

    if run.get("status") == "error":
        worse("failing")
        reasons.append(f"The check itself failed: {run.get('error')}")
    for c in run.get("system") or []:
        if not c["ok"]:
            worse("failing")
            reasons.append(f"{c['name']}: {c['detail']}")

    retrieval = run.get("retrieval") or {}
    for name, th in (retrieval.get("thresholds") or {}).items():
        v = (retrieval.get("metrics") or {}).get(name)
        if v is not None and v < th:
            worse("degraded")
            reasons.append(f"Retrieval {name} is {v:.2f}, below {th:.2f}")

    agent = run.get("agent") or {}
    for m in agent.get("metrics") or []:
        if m["status"] == "failed":
            worse("degraded")
            mean = f"{m['mean']:.2f}" if m["mean"] is not None else "n/a"
            reasons.append(f"{m['metric']} averaged {mean} (threshold {m['threshold']})")
    if agent.get("inference_failures"):
        worse("degraded")
        reasons.append(f"{len(agent['inference_failures'])} agent runs errored")
    if agent.get("consistency") is not None and agent["consistency"] < 0.9:
        worse("degraded")
        reasons.append(
            f"Answers changed between repeated runs ({agent['consistency']:.0%} consistent)"
        )

    key = {
        "hit@5": (retrieval.get("metrics") or {}).get("hit@5"),
        "mrr": (retrieval.get("metrics") or {}).get("mrr"),
        "case_pass_rate": agent.get("case_pass_rate"),
        "consistency": agent.get("consistency"),
    }
    for m in agent.get("metrics") or []:
        if m["metric"] in ("hallucinations_v1", "final_response_match_v2", "verdict_accuracy"):
            key[m["metric"]] = m["mean"]
        if m["metric"] == "invocation_duration_v1":
            key["seconds_per_answer"] = m["mean"]
    return {"status": status, "reasons": reasons, "key": key}
