"""The custom eval metrics are code too, so they get unit tests."""

from google.adk.evaluation.eval_case import IntermediateData, Invocation
from google.adk.evaluation.eval_metrics import EvalMetric, EvalStatus
from google.genai import types

from evals.metrics import cites_sources, policy_tool_called, source_recall

M = EvalMetric(metric_name="x")


def inv(answer, sources, tool=True):
    return Invocation(
        user_content=types.Content(role="user", parts=[types.Part(text="q")]),
        final_response=types.Content(role="model", parts=[types.Part(text=answer)]),
        intermediate_data=IntermediateData(
            tool_uses=[types.FunctionCall(name="search_policies", args={"query": "q"})]
            if tool
            else [],
            tool_responses=[
                types.FunctionResponse(
                    name="search_policies",
                    response={"results": [{"source": s, "title": t} for s, t in sources]},
                )
            ]
            if tool
            else [],
        ),
    )


GOLD = inv("gold", [("leave-policy.md", "Leave Policy")])


def test_source_recall_hit_and_miss():
    hit = inv("a", [("leave-policy.md", "Leave Policy"), ("x.md", "X")])
    miss = inv("a", [("x.md", "X")])
    assert source_recall(M, [hit], [GOLD]).overall_score == 1.0
    r = source_recall(M, [miss], [GOLD])
    assert r.overall_score == 0.0 and r.overall_eval_status == EvalStatus.FAILED


def test_cites_sources():
    good = inv("12 days.\nSources: Leave Policy > Sick Leave", [])
    bad = inv("12 days.", [])
    assert cites_sources(M, [good], [GOLD]).overall_eval_status == EvalStatus.PASSED
    assert cites_sources(M, [bad], [GOLD]).overall_eval_status == EvalStatus.FAILED
    unanswerable = inv("gold", [])
    assert cites_sources(M, [inv("I couldn't find this.", [])], [unanswerable]).overall_score == 1


def test_policy_tool_called():
    no_tool_gold = inv("hi", [], tool=False)
    assert policy_tool_called(M, [inv("a", [])], [GOLD]).overall_score == 1.0
    assert policy_tool_called(M, [inv("a", [], tool=False)], [GOLD]).overall_score == 0.0
    assert policy_tool_called(M, [inv("hi", [], tool=False)], [no_tool_gold]).overall_score == 1
