"""FastAPI server: chat API + web UI, running the ADK agent."""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from app.retrieval import get_holder

APP_NAME = "policy_agent"
STATIC = Path(__file__).parent / "static"


class JsonFormatter(logging.Formatter):
    """One JSON object per line, so Cloud Logging shows structured fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
        }
        payload.update(getattr(record, "fields", {}))
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)


log = logging.getLogger("policy_api")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=100)


class Source(BaseModel):
    title: str
    section: str
    source: str
    page: int | None = None
    score: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[Source]


def create_app(runner: Runner | None = None, load_index: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_index:
            holder = get_holder()
            holder.start_background_refresh()
        yield

    app = FastAPI(title="Policy Assistant", version="0.1.0", lifespan=lifespan)

    if runner is None:
        from policy_agent.agent import root_agent

        runner = Runner(
            app_name=APP_NAME, agent=root_agent, session_service=InMemorySessionService()
        )
    app.state.runner = runner

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        holder = get_holder() if load_index else None
        if holder is None or not holder.ready:
            return JSONResponse({"status": "index not loaded"}, status_code=503)
        return {"status": "ok", "index_snapshot": holder.snapshot_id}

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, request: Request):
        # Behind IAP, Cloud Run receives the signed-in user's email in this header.
        user_id = request.headers.get("X-Goog-Authenticated-User-Email", "anonymous")
        svc = runner.session_service
        session = None
        if req.session_id:
            session = await svc.get_session(
                app_name=APP_NAME, user_id=user_id, session_id=req.session_id
            )
        if session is None:
            session = await svc.create_session(
                app_name=APP_NAME, user_id=user_id, session_id=req.session_id or uuid.uuid4().hex
            )

        started = time.perf_counter()
        answer, sources, tool_calls, tokens = "", {}, 0, 0
        try:
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text=req.message)]),
            ):
                tool_calls += len(event.get_function_calls())
                for fr in event.get_function_responses():
                    for r in (fr.response or {}).get("results", []):
                        key = (r.get("source"), r.get("section"))
                        if key not in sources or r["score"] > sources[key]["score"]:
                            sources[key] = r
                if event.usage_metadata and event.usage_metadata.total_token_count:
                    tokens += event.usage_metadata.total_token_count
                if event.is_final_response() and event.content and event.content.parts:
                    answer = "".join(p.text or "" for p in event.content.parts if not p.thought)
        except Exception as e:
            log.exception("agent run failed")
            raise HTTPException(status_code=502, detail="The assistant failed to answer.") from e

        log.info(
            "chat",
            extra={
                "fields": {
                    "session_id": session.id,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "tool_calls": tool_calls,
                    "total_tokens": tokens,
                    "sources": [f"{k[0]}#{k[1]}" for k in sources],
                    "answer_chars": len(answer),
                }
            },
        )
        cited = [
            Source(**{k: v for k, v in s.items() if k in Source.model_fields})
            for s in sorted(sources.values(), key=lambda s: -s["score"])
        ]
        return ChatResponse(session_id=session.id, answer=answer.strip(), sources=cited)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


def main() -> None:  # pragma: no cover
    import os

    import uvicorn

    setup_logging()
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.getenv("PORT", "8080")), log_config=None)


if __name__ == "__main__":  # pragma: no cover
    main()
