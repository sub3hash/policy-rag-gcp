"""Health dashboard API.

GET  /api/health/live          live traffic stats + index info (no model calls)
GET  /api/health/runs          recent runs (summaries, for trends)
GET  /api/health/runs/{id}     one run with every metric and case
POST /api/health/run           {"mode": "quick" | "full"} start a health check

Quick checks run inside the request. Full evals take minutes: locally they run as a
background task; on Cloud Run (EVAL_EXECUTOR=cloudrun_job) they start the
`policy-evals` Cloud Run job, because a service gets no CPU between requests.
If ADMIN_TOKEN is set, starting a run needs the header `X-Admin-Token`.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import Settings
from app.telemetry import LIVE

log = logging.getLogger("policy_health")


class RunRequest(BaseModel):
    mode: Literal["quick", "full"] = "quick"


def _brief(run: dict) -> dict:
    """A run without its per-case detail, for lists and trend lines."""
    agent = run.get("agent") or {}
    return {
        k: run.get(k)
        for k in (
            "run_id",
            "mode",
            "trigger",
            "status",
            "stage",
            "progress",
            "started_at",
            "finished_at",
            "summary",
            "error",
        )
    } | {
        "retrieval": (run.get("retrieval") or {}).get("metrics"),
        "agent": {m["metric"]: m["mean"] for m in agent.get("metrics") or []},
    }


def _is_stale(run: dict, minutes: int = 45) -> bool:
    try:
        started = datetime.fromisoformat(run["started_at"])
    except (KeyError, TypeError, ValueError):
        return True
    return datetime.now(UTC) - started > timedelta(minutes=minutes)


def build_router(settings: Settings, make_check, store_factory, holder_getter=None) -> APIRouter:
    """make_check(store) -> HealthCheck; store_factory() -> RunStore (both injectable)."""
    router = APIRouter(prefix="/api/health")
    state: dict = {"task": None}

    def store():
        return store_factory()

    def authorize(token: str | None) -> None:
        if settings.admin_token and not hmac.compare_digest(token or "", settings.admin_token):
            raise HTTPException(status_code=401, detail="Admin token required to start a check.")

    @router.get("/live")
    def live():
        index = {"loaded": False}
        if holder_getter:
            try:
                h = holder_getter()
                index = {"loaded": h.ready, "snapshot": h.snapshot_id}
                if h.ready:
                    index["chunks"] = h.get().collection.count()
            except Exception as e:  # dashboard must load even if the index doesn't
                index = {"loaded": False, "error": str(e)}
        return {
            "traffic": LIVE.summary(),
            "index": index,
            "models": {"chat": settings.chat_model, "embeddings": settings.embed_model},
            "executor": settings.eval_executor,
            "admin_token_required": bool(settings.admin_token),
            "server_time": time.time(),
        }

    @router.get("/runs")
    def runs(limit: int = 30):
        return [_brief(r) for r in store().list(limit=max(1, min(limit, 100)))]

    @router.get("/runs/{run_id}")
    def run_detail(run_id: str):
        run = store().get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="No run with that id.")
        return run

    @router.post("/run")
    async def start(req: RunRequest, x_admin_token: str | None = Header(default=None)):
        authorize(x_admin_token)
        task = state["task"]
        if task is not None and not task.done():
            raise HTTPException(status_code=409, detail="A health check is already running.")
        st = store()
        recent = st.list(limit=1)
        if recent and recent[0]["status"] == "running" and not _is_stale(recent[0]):
            raise HTTPException(status_code=409, detail="A health check is already running.")

        check = make_check(st)
        if req.mode == "quick":
            # Seconds, and the request keeps CPU allocated on Cloud Run.
            run = await check.run("quick", trigger="dashboard")
            return _brief(run)

        if settings.eval_executor == "cloudrun_job":
            await asyncio.to_thread(_start_cloud_run_job, settings)
            return JSONResponse(
                {
                    "started": True,
                    "executor": "cloudrun_job",
                    "message": "Full eval started as a Cloud Run job. It appears here in a minute.",
                },
                status_code=202,
            )

        from evals.health import new_run_id

        run_id = new_run_id()
        state["task"] = asyncio.create_task(check.run("full", run_id=run_id, trigger="dashboard"))
        return JSONResponse(
            {"started": True, "executor": "inprocess", "run_id": run_id}, status_code=202
        )

    return router


def _start_cloud_run_job(settings: Settings) -> None:
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    url = (
        f"https://run.googleapis.com/v2/projects/{settings.project}/locations/"
        f"{settings.run_region}/jobs/{settings.eval_job}:run"
    )
    resp = AuthorizedSession(creds).post(url, json={}, timeout=30)
    if resp.status_code >= 300:
        log.error("starting eval job failed: %s %s", resp.status_code, resp.text[:500])
        raise HTTPException(
            status_code=502, detail=f"Couldn't start the eval job ({resp.status_code})."
        )
