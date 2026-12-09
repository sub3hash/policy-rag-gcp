# Policy RAG on GCP

A small, production-style RAG chat app that answers "am I allowed to…?" questions about an IT company's policies, with a verdict and citations.

- **Agent:** Google ADK + Gemini on Vertex AI (`gemini-3.5-flash`)
- **Vector DB:** Chroma (embedded), index snapshots stored in Cloud Storage
- **Embeddings:** Vertex AI `gemini-embedding-001` (768 dims)
- **Docs:** `.md`, `.txt`, `.pdf` in a Cloud Storage bucket
- **Runtime:** Cloud Run service (API + web UI) and a Cloud Run job (ingestion), triggered nightly by Cloud Scheduler
- **Quality:** pytest unit tests and ADK evals with custom retrieval metrics, run in GitHub Actions

The sample policies in `sample_docs/` belong to a fictional company, Nimbus Tech Solutions.

## Architecture

```
  policy docs ──► gs://<project>-policy-docs/policies/
                         │
     Cloud Scheduler ──► Cloud Run job: python -m ingestion
     (nightly) or        1. list docs, compare content hashes with the manifest
     manual run          2. load (md / txt / pdf) → clean → split by section
                         3. chunk (1200 chars, 200 overlap) → embed (Vertex AI)
                         4. upsert / delete in Chroma, check chunk counts
                         5. upload snapshot tar.gz, then flip LATEST
                         │
                         ▼
              gs://<project>-policy-index/chroma/{snapshots/, LATEST}
                         │  downloaded at startup, re-checked every 5 min
                         ▼
  browser ──► Cloud Run service (FastAPI)
              /                  chat UI (streams answers as they're generated)
              /api/chat/stream   Server-Sent Events: status, text chunks, sources
              /api/chat          whole answer as JSON (scripts, evals)
                     ADK Runner → policy_agent ──► search_policies tool ──► Chroma
                                       └─► Gemini: verdict + answer + "Sources:"
              /healthz /readyz
```

**Why embedded Chroma synced through GCS?** Cloud Run has no persistent disk. Ingestion is the only writer: it builds a new snapshot and switches `LATEST` only after the upload finishes. Each API instance downloads the snapshot read-only, so any number of instances can serve it, and no database server needs running. The trade-off is that new docs appear after the next ingestion run plus the refresh interval (5 minutes by default). That's fine for policies that change a few times a month.

## Repository layout

```
app/            config, embeddings, Chroma retrieval + GCS snapshot sync, FastAPI server, web UI
ingestion/      loaders (md/txt/pdf), chunking, incremental pipeline, CLI (python -m ingestion)
policy_agent/   ADK agent (root_agent) and the search_policies tool
evals/          custom ADK metrics + golden eval set and thresholds (evals/data/)
tests/unit/     fast tests, no GCP (fake embedder and fake GCS)
tests/evals/    ADK AgentEvaluator run against Gemini (pytest -m eval)
scripts/        setup_gcp.sh, upload_docs.sh, deploy.sh
sample_docs/    six sample policies
```

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
make install
make test                         # unit tests, no cloud access needed

cp .env.example .env              # set GOOGLE_CLOUD_PROJECT
set -a && source .env && set +a
gcloud auth application-default login
make index                        # sample_docs -> local Chroma index (calls Vertex AI embeddings)
make run                          # http://localhost:8080
make adk-web                      # optional: ADK dev UI with traces and eval recording
```

## Deploy to GCP

```bash
export PROJECT_ID=your-project REGION=us-central1
./scripts/setup_gcp.sh                 # APIs, buckets, Artifact Registry, service accounts
./scripts/upload_docs.sh sample_docs   # or your own policy folder
./scripts/deploy.sh                    # image, ingestion job (+ first run), API, nightly schedule
```

The service is private by default (`--no-allow-unauthenticated`). To open it to an organisation, put it behind IAP, or for a demo run `ALLOW_PUBLIC=true ./scripts/deploy.sh`. Behind IAP, the signed-in user's email is used as the session user.

Update policies at any time with `upload_docs.sh`, then wait for the nightly run or start one now with `gcloud run jobs execute policy-ingest --region $REGION --wait`.

## Production notes

| Concern | How it's handled |
|---|---|
| Repeatable answers | temperature 0, fixed seed, pinned model and embedding versions, stable ordering of tied results |
| Grounding | the agent must search before answering, answers only from excerpts, otherwise says it couldn't find it |
| Prompt injection | instruction to ignore instructions inside excerpts; covered by an eval case |
| Incremental ingestion | content hashes in a manifest; only changed docs are re-embedded, deleted docs are removed |
| Bad files | one failed file is logged and reported, and the rest still ingest; the job exits non-zero so it shows as failed |
| Safe publishing | chunk-count check, never publishes an empty index, `LATEST` flipped last; bucket versioning allows rollback |
| Rate limits | embedding calls retry with exponential backoff on 429/5xx |
| Least privilege | separate service accounts for API (read index), ingestion (read docs, write index) and scheduler |
| Observability | JSON logs with latency, tool calls, tokens and sources per chat turn; ingestion prints a JSON report |
| Health | `/healthz` liveness, `/readyz` returns 503 until an index is loaded (used as the startup probe) |
| Sessions | in-memory per instance with Cloud Run session affinity. For strict multi-instance chat history, switch to ADK `DatabaseSessionService` (Cloud SQL) |

`GOOGLE_CLOUD_LOCATION` is the Gemini endpoint and defaults to `global`, because `gemini-3.5-flash` isn't served from regions like `us-central1`. Embeddings use `EMBED_LOCATION` (default `us-central1`).

Gemini 3 models are tuned for the default temperature. If you see odd output at `TEMPERATURE=0`, raise it and rely on the evals to check consistency.

## Health dashboard

Open `/health` on the running app (for example http://localhost:8080/health).

- **Quick check** (about 10 seconds, no chat-model calls beyond one ping):
  - **System checks:** index loaded, chunk and policy counts, query and index vectors the same size, index age, Gemini reachable.
  - **Search quality on the golden set:** hit@1, hit@5, recall@5, precision@5, MRR and nDCG@5, plus how much higher answerable questions score than unanswerable ones.
- **Full eval** (a few minutes): the quick check plus the real agent on every golden case, twice. It runs through ADK's own eval engine (`LocalEvalService`) with every metric in `evals/data/test_config.json`:
  - **LLM-judge metrics:** correctness, groundedness, a quality and safety rubric, and a search-behaviour rubric.
  - **Custom metrics:** searched when needed, found the right policy, cites sources, correct verdict, correct "not found".
  - **Efficiency:** seconds, tokens, model calls and searches per answer.
  - **Consistency:** whether answers stay the same across the repeated runs.
- **Live traffic:** questions, errors, median and p95 answer time, time to first words, tokens, the "not found" rate and questions per minute. These are counted per server instance; Cloud Logging has the full history.
- **History and trends:** every run is saved, with trend lines and a per-question table you can open to read each answer.

Overall status is **Healthy**, **Degraded** (a quality metric is below target) or **Failing** (a system check failed or the check itself errored).

Where it runs:

| | Locally | On Cloud Run |
|---|---|---|
| Quick check | inside the request | inside the request |
| Full eval | background task in the app | `policy-evals` Cloud Run job (a service gets no CPU between requests) |
| Results | `/tmp/policy-evals` | `gs://<project>-policy-evals/runs/` |
| Schedule | none | full eval nightly at 03:00 (`EVAL_SCHEDULE`) |

From a terminal: `python -m evals --mode quick` or `python -m evals --mode full`.

Starting a check costs Gemini calls, so set `ADMIN_TOKEN` for any public deployment. `deploy.sh` generates one when `ALLOW_PUBLIC=true`, and the dashboard asks for it. Viewing results needs no token.

## Evaluation

Unit tests (`make test`) cover loaders, chunking, incremental ingestion, retrieval, the GCS snapshot round-trip, the API, the tool and the custom metrics. They need no cloud access.

ADK evals (`make eval`) run the real agent against `evals/data/policy_golden.test.json`: 13 cases, including unanswerable questions, a prompt-injection attempt, an off-topic greeting and a two-turn follow-up. Each case runs twice to catch unstable answers.

| Metric | Type | Threshold |
|---|---|---|
| `policy_tool_called` | custom: searched exactly when it should | 1.0 |
| `source_recall` | custom: gold policy files present in retrieval | 0.8 |
| `cites_sources` | custom: answer cites the gold policy titles; no citations when unanswerable | 0.8 |
| `final_response_match_v2` | LLM judge: same meaning as the gold answer | 0.7 |
| `hallucinations_v1` | LLM judge: sentences supported by the retrieved excerpts | 0.8 |
| `rubric_based_final_response_quality_v1` | LLM judge: verdict line, no guessing, concise | 0.8 |
| token usage, latency, tool and model calls | built-in efficiency metrics (informational) | - |

CI runs lint, unit tests and a Docker build on every push and PR. The eval job runs nightly or on demand once you set the repository variable `GCP_PROJECT_ID` and the secrets `GCP_WIF_PROVIDER` and `GCP_EVAL_SA` (Workload Identity Federation; the service account needs `roles/aiplatform.user`).

To add eval cases, record a good conversation in `adk web` and add it to the eval set, or copy an existing case in the JSON.
