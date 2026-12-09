"""FastAPI server: chat API (plain + streaming) and web UI, running the ADK agent."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from app.retrieval import get_holder
from app.telemetry import LIVE, Turn
from evals.metrics import is_refusal, verdict_of

APP_NAME = "policy_agent"
STATIC = Path(__file__).parent / "static"
# Pages always revalidate, so a new deploy's JS/CSS (versioned URLs) loads right away.
NO_CACHE = {"Cache-Control": "no-cache"}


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


_WORD = re.compile(r"\S+\s*|\s+")


def _words(text: str) -> list[str]:
    """Split a model chunk into words (each keeps its trailing space)."""
    return _WORD.findall(text)


def _text(event) -> str:
    if not event.content or not event.content.parts:
        return ""
    return "".join(p.text or "" for p in event.content.parts if p.text and not p.thought)


async def run_turn(
    runner: Runner, req: ChatRequest, user_id: str, streaming: bool
) -> AsyncIterator[dict]:
    """Run one chat turn and yield UI events:

    {"type": "session", "session_id"}        first, always
    {"type": "status", "text"}               the agent is searching
    {"type": "delta", "text"}                answer text as it is generated
    {"type": "done", "answer", "sources"}    last, with the full answer
    """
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
    yield {"type": "session", "session_id": session.id}

    started = time.perf_counter()
    first_token_ms = None
    answer, streamed, sources, tool_calls, tokens = "", "", {}, 0, 0
    run_config = RunConfig(streaming_mode=StreamingMode.SSE if streaming else StreamingMode.NONE)

    try:
        async for event in _events(runner, user_id, session.id, req.message, run_config):
            for call in event.get_function_calls():
                tool_calls += 1
                streamed = ""  # text before a tool call isn't the answer
                query = (call.args or {}).get("query", "")
                yield {"type": "status", "text": f"Searching the policies for “{query}”"}
            for fr in event.get_function_responses():
                for r in (fr.response or {}).get("results", []):
                    key = (r.get("source"), r.get("section"))
                    if key not in sources or r["score"] > sources[key]["score"]:
                        sources[key] = r
            if event.usage_metadata and event.usage_metadata.total_token_count:
                tokens += event.usage_metadata.total_token_count

            text = _text(event)
            if event.partial:
                # SSE mode: each partial event carries the next chunk of text.
                if text:
                    first_token_ms = first_token_ms or round((time.perf_counter() - started) * 1000)
                    streamed += text
                    for word in _words(text):
                        yield {"type": "delta", "text": word}
            elif event.is_final_response() and text:
                # The final event repeats the whole text; only send what wasn't streamed.
                if text.startswith(streamed):
                    rest = text[len(streamed) :]
                    for word in _words(rest):
                        yield {"type": "delta", "text": word}
                answer, streamed = text, ""
    except Exception:
        LIVE.record(
            Turn(
                time.time(),
                round((time.perf_counter() - started) * 1000),
                first_token_ms,
                tokens,
                tool_calls,
                streaming,
                error=True,
            )
        )
        raise

    cited = [
        Source(**{k: v for k, v in s.items() if k in Source.model_fields}).model_dump()
        for s in sorted(sources.values(), key=lambda s: -s["score"])
    ]
    log.info(
        "chat",
        extra={
            "fields": {
                "session_id": session.id,
                "streaming": streaming,
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "first_token_ms": first_token_ms,
                "tool_calls": tool_calls,
                "total_tokens": tokens,
                "sources": [f"{k[0]}#{k[1]}" for k in sources],
                "answer_chars": len(answer),
            }
        },
    )
    LIVE.record(
        Turn(
            ts=time.time(),
            latency_ms=round((time.perf_counter() - started) * 1000),
            first_token_ms=first_token_ms,
            tokens=tokens,
            tool_calls=tool_calls,
            streaming=streaming,
            refusal=is_refusal(answer),
            verdict=verdict_of(answer),
        )
    )
    yield {"type": "done", "answer": answer.strip(), "sources": cited}


def _events(runner: Runner, user_id: str, session_id: str, message: str, run_config: RunConfig):
    return runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=types.Content(role="user", parts=[types.Part(text=message)]),
        run_config=run_config,
    )


def create_app(
    runner: Runner | None = None,
    load_index: bool = True,
    health_check=None,
    run_store=None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_index:
            holder = get_holder()
            holder.start_background_refresh()
        yield

    app = FastAPI(title="Policy Assistant", version="0.2.0", lifespan=lifespan)

    if runner is None:
        from policy_agent.agent import root_agent

        runner = Runner(
            app_name=APP_NAME, agent=root_agent, session_service=InMemorySessionService()
        )
    app.state.runner = runner

    def user_of(request: Request) -> str:
        # Behind IAP, Cloud Run receives the signed-in user's email in this header.
        return request.headers.get("X-Goog-Authenticated-User-Email", "anonymous")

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
        """Whole answer in one response (used by scripts and evals)."""
        session_id, done = None, None
        try:
            async for ev in run_turn(runner, req, user_of(request), streaming=False):
                if ev["type"] == "session":
                    session_id = ev["session_id"]
                elif ev["type"] == "done":
                    done = ev
        except Exception as e:
            log.exception("agent run failed")
            raise HTTPException(status_code=502, detail="The assistant failed to answer.") from e
        return ChatResponse(session_id=session_id, answer=done["answer"], sources=done["sources"])

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest, request: Request):
        """Server-Sent Events: the answer arrives token by token."""
        user_id = user_of(request)

        async def sse():
            # ~2 KB comment first: some proxies hold a response until they have this much,
            # which would make the answer appear all at once.
            yield ": " + " " * 2048 + "\n\n"
            try:
                async for ev in run_turn(runner, req, user_id, streaming=True):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception:
                log.exception("agent run failed")
                err = {"type": "error", "message": "The assistant couldn't finish this answer."}
                yield f"data: {json.dumps(err)}\n\n"

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    # Health dashboard
    from app.config import get_settings
    from app.health_api import build_router
    from evals.health import HealthCheck
    from evals.store import get_store

    settings = get_settings()
    app.include_router(
        build_router(
            settings,
            make_check=health_check or (lambda store: HealthCheck(settings, store)),
            store_factory=run_store or (lambda: get_store(settings)),
            holder_getter=get_holder if load_index else None,
        )
    )

    @app.get("/health")
    def health_page():
        return FileResponse(STATIC / "health.html", headers=NO_CACHE)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers=NO_CACHE)

    return app


def main() -> None:  # pragma: no cover
    import os

    import uvicorn

    setup_logging()
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.getenv("PORT", "8080")), log_config=None)


if __name__ == "__main__":  # pragma: no cover
    main()
