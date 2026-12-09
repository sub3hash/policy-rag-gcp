"""Custom ADK eval metrics for the RAG agent (registered in evals/data/test_config.json).

The gold data lives in each eval case's expected invocation:
- expected `tool_uses`      -> the agent should call `search_policies`
- expected `tool_responses` -> the policy files (source + title) that hold the answer
An empty expected source list means the question is unanswerable or off-topic.

ADK passes these functions no threshold, so each one decides pass/fail itself.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from google.adk.evaluation.eval_case import (
    ConversationScenario,
    Invocation,
    get_all_tool_calls,
    get_all_tool_responses,
)
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult, PerInvocationResult

TOOL = "search_policies"
THRESHOLDS = {
    "policy_tool_called": 1.0,
    "source_recall": 0.8,
    "cites_sources": 0.8,
    "verdict_accuracy": 0.9,
    "refusal_correct": 1.0,
}
NOT_FOUND = re.compile(r"couldn.?t find|not (?:covered|found) in (?:the )?(?:company )?polic", re.I)
_VERDICT = re.compile(
    r"verdict:?\s*\**\s*(allowed with approval|not allowed|not covered|allowed)", re.I
)


def verdict_of(text: str) -> str | None:
    """'**Verdict:** Not allowed ...' -> 'not allowed'; None when there's no verdict line."""
    m = _VERDICT.search(text or "")
    return m.group(1).lower() if m else None


def is_refusal(text: str) -> bool:
    return bool(NOT_FOUND.search(text or ""))


def _sources(inv: Invocation | None) -> dict[str, str]:
    """source file -> policy title, from the tool responses of an invocation."""
    out: dict[str, str] = {}
    if inv is None:
        return out
    for fr in get_all_tool_responses(inv.intermediate_data):
        for r in (fr.response or {}).get("results", []):
            if r.get("source"):
                out[r["source"]] = r.get("title", "")
    return out


def _text(inv: Invocation) -> str:
    if not inv.final_response or not inv.final_response.parts:
        return ""
    return "".join(p.text or "" for p in inv.final_response.parts if not p.thought)


def _called_tool(inv: Invocation | None) -> bool:
    return bool(inv) and any(c.name == TOOL for c in get_all_tool_calls(inv.intermediate_data))


def _aggregate(
    name: str,
    actual: list[Invocation],
    expected: list[Invocation] | None,
    score_fn: Callable[[Invocation, Invocation | None], float],
) -> EvaluationResult:
    threshold = THRESHOLDS[name]
    expected = expected or [None] * len(actual)
    per = []
    for act, exp in zip(actual, expected, strict=False):
        s = score_fn(act, exp)
        per.append(
            PerInvocationResult(
                actual_invocation=act,
                expected_invocation=exp,
                score=s,
                eval_status=EvalStatus.PASSED if s >= threshold else EvalStatus.FAILED,
            )
        )
    if not per:
        return EvaluationResult(overall_eval_status=EvalStatus.NOT_EVALUATED)
    overall = sum(p.score for p in per) / len(per)
    return EvaluationResult(
        overall_score=overall,
        overall_eval_status=EvalStatus.PASSED if overall >= threshold else EvalStatus.FAILED,
        per_invocation_results=per,
    )


def policy_tool_called(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """1.0 when the agent searched exactly when the gold case says it should."""
    return _aggregate(
        "policy_tool_called",
        actual_invocations,
        expected_invocations,
        lambda a, e: float(_called_tool(a) == _called_tool(e)) if e else float(_called_tool(a)),
    )


def source_recall(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """Share of gold policy files that retrieval returned (recall over sources)."""

    def score(a: Invocation, e: Invocation | None) -> float:
        gold = set(_sources(e))
        if not gold:
            return 1.0  # unanswerable / off-topic: nothing to retrieve
        return len(gold & set(_sources(a))) / len(gold)

    return _aggregate("source_recall", actual_invocations, expected_invocations, score)


def cites_sources(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """Answer names each gold policy title. For unanswerable cases, it must not cite."""

    def score(a: Invocation, e: Invocation | None) -> float:
        gold_titles = [t for t in _sources(e).values() if t]
        answer = _text(a).lower()
        if not gold_titles:
            return 0.0 if "sources:" in answer else 1.0
        return sum(t.lower() in answer for t in gold_titles) / len(gold_titles)

    return _aggregate("cites_sources", actual_invocations, expected_invocations, score)


def verdict_accuracy(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """The verdict line matches the gold verdict. Cases without a gold verdict count as 1.0."""

    def score(a: Invocation, e: Invocation | None) -> float:
        gold = verdict_of(_text(e)) if e else None
        if gold is None:
            return 1.0
        return float(verdict_of(_text(a)) == gold)

    return _aggregate("verdict_accuracy", actual_invocations, expected_invocations, score)


def refusal_correct(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: list[Invocation] | None,
    conversation_scenario: ConversationScenario | None = None,
) -> EvaluationResult:
    """Says "couldn't find" exactly when the gold answer does (no guessing, no false refusals)."""

    def score(a: Invocation, e: Invocation | None) -> float:
        if e is None:
            return 1.0
        return float(is_refusal(_text(a)) == is_refusal(_text(e)))

    return _aggregate("refusal_correct", actual_invocations, expected_invocations, score)
