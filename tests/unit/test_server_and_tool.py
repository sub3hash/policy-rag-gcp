from fastapi.testclient import TestClient
from google.adk.events import Event
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app import retrieval
from app.server import create_app


class FakeRunner:
    """Replays a tool call, a tool response and a final answer, like the real agent."""

    def __init__(self):
        self.session_service = InMemorySessionService()

    async def run_async(self, *, user_id, session_id, new_message, run_config=None):
        streaming = run_config is not None and run_config.streaming_mode.value == "sse"
        yield Event(
            author="policy_agent",
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        function_call=types.FunctionCall(
                            name="search_policies", args={"query": "password"}
                        )
                    )
                ],
            ),
        )
        yield Event(
            author="policy_agent",
            content=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            name="search_policies",
                            response={
                                "status": "ok",
                                "results": [
                                    {
                                        "title": "Information Security Policy",
                                        "section": "Passwords and Authentication",
                                        "source": "information-security-policy.md",
                                        "page": None,
                                        "score": 0.91,
                                        "text": "at least 14 characters",
                                    }
                                ],
                            },
                        )
                    )
                ],
            ),
        )
        if streaming:  # ADK SSE mode: partial chunks first, then the full text again
            for chunk in ["Passwords must ", "be at least ", "14 characters."]:
                yield Event(
                    author="policy_agent",
                    partial=True,
                    content=types.Content(role="model", parts=[types.Part(text=chunk)]),
                )
        yield Event(
            author="policy_agent",
            content=types.Content(
                role="model", parts=[types.Part(text="Passwords must be at least 14 characters.")]
            ),
        )


def client():
    return TestClient(create_app(runner=FakeRunner(), load_index=False))


def test_health():
    assert client().get("/healthz").json() == {"status": "ok"}


def test_ui_served():
    r = client().get("/")
    assert r.status_code == 200 and "Policy Desk" in r.text


def test_chat_returns_answer_sources_and_keeps_session():
    c = client()
    r = c.post("/api/chat", json={"message": "min password length?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Passwords must be at least 14 characters."
    assert body["sources"][0]["source"] == "information-security-policy.md"
    r2 = c.post("/api/chat", json={"message": "and MFA?", "session_id": body["session_id"]})
    assert r2.json()["session_id"] == body["session_id"]


def test_stream_sends_status_deltas_and_done_once():
    import json

    with client().stream("POST", "/api/chat/stream", json={"message": "min password?"}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    types_ = [e["type"] for e in events]
    assert types_[0] == "session" and types_[1] == "status" and types_[-1] == "done"
    deltas = "".join(e["text"] for e in events if e["type"] == "delta")
    assert deltas == "Passwords must be at least 14 characters."  # no duplicated final text
    assert events[-1]["sources"][0]["source"] == "information-security-policy.md"


def test_chat_validates_input():
    c = client()
    assert c.post("/api/chat", json={"message": ""}).status_code == 422
    assert c.post("/api/chat", json={"message": "x" * 2001}).status_code == 422


def test_search_tool_uses_index(built_index, settings, embedder):
    from policy_agent.agent import search_policies

    holder = retrieval.IndexHolder(settings, embedder)
    holder.set_local(built_index)
    retrieval.set_holder(holder)
    try:
        out = search_policies("personal laptop source code")
        assert out["status"] == "ok"
        assert out["results"][0]["source"] == "byod-acceptable-use-policy.md"
    finally:
        retrieval.set_holder(None)


def test_search_tool_reports_missing_index(settings, embedder):
    from policy_agent.agent import search_policies

    retrieval.set_holder(retrieval.IndexHolder(settings, embedder))  # empty
    try:
        assert search_policies("anything")["status"] == "error"
    finally:
        retrieval.set_holder(None)
