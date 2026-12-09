#!/usr/bin/env bash
# Build the image, deploy the ingestion job + chat service, schedule nightly ingestion.
# Usage: PROJECT_ID=my-proj REGION=us-central1 ./scripts/deploy.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"                # Cloud Run, buckets, embeddings
MODEL_LOCATION="${MODEL_LOCATION:-global}"     # Gemini 3.x chat models are served from global/us/eu, not us-central1
REPO="${REPO:-policy-rag}"
DOCS_BUCKET="${DOCS_BUCKET:-${PROJECT_ID}-policy-docs}"
INDEX_BUCKET="${INDEX_BUCKET:-${PROJECT_ID}-policy-index}"
EVAL_BUCKET="${EVAL_BUCKET:-${PROJECT_ID}-policy-evals}"
EVAL_SCHEDULE="${EVAL_SCHEDULE:-0 3 * * *}"  # nightly full eval, after ingestion
SCHEDULE="${SCHEDULE:-0 2 * * *}"        # daily 02:00
TIME_ZONE="${TIME_ZONE:-Asia/Kolkata}"
ALLOW_PUBLIC="${ALLOW_PUBLIC:-false}"    # true = anyone with the URL can chat
TAG="${TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/policy-rag:${TAG}"

ENV_VARS="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=${MODEL_LOCATION},EMBED_LOCATION=${REGION},DOCS_BUCKET=${DOCS_BUCKET},INDEX_BUCKET=${INDEX_BUCKET}"
ENV_VARS="${ENV_VARS},EVAL_BUCKET=${EVAL_BUCKET},RUN_REGION=${REGION}"

echo "==> Building $IMAGE"
gcloud builds submit --tag "$IMAGE" .

echo "==> Ingestion job"
gcloud run jobs deploy policy-ingest \
  --image "$IMAGE" --region "$REGION" \
  --service-account "policy-ingest@${PROJECT_ID}.iam.gserviceaccount.com" \
  --command python --args=-m,ingestion \
  --set-env-vars "$ENV_VARS" \
  --memory 2Gi --cpu 1 --task-timeout 3600 --max-retries 1

echo "==> Running ingestion once (builds the first index)"
gcloud run jobs execute policy-ingest --region "$REGION" --wait

echo "==> Health-check job (full evals, started from the dashboard or the schedule)"
gcloud run jobs deploy policy-evals \
  --image "$IMAGE" --region "$REGION" \
  --service-account "policy-api@${PROJECT_ID}.iam.gserviceaccount.com" \
  --command python --args=-m,evals,--mode,full,--trigger,job \
  --set-env-vars "$ENV_VARS" \
  --memory 2Gi --cpu 2 --task-timeout 3600 --max-retries 0
# The chat service starts this job when someone selects "Full eval".
gcloud run jobs add-iam-policy-binding policy-evals --region "$REGION" \
  --member "serviceAccount:policy-api@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role roles/run.invoker >/dev/null

# Starting evals costs Gemini calls, so a public service needs an admin token.
if [[ "$ALLOW_PUBLIC" == "true" && -z "${ADMIN_TOKEN:-}" ]]; then
  ADMIN_TOKEN="$(openssl rand -hex 16)"
  echo "!! Generated ADMIN_TOKEN for the health dashboard: $ADMIN_TOKEN"
  echo "!! Save it, and pass ADMIN_TOKEN=... next time to keep the same one."
fi
SERVICE_ENV="${ENV_VARS},EVAL_EXECUTOR=cloudrun_job"
[[ -n "${ADMIN_TOKEN:-}" ]] && SERVICE_ENV="${SERVICE_ENV},ADMIN_TOKEN=${ADMIN_TOKEN}"

echo "==> Chat service"
AUTH_FLAG="--no-allow-unauthenticated"
[[ "$ALLOW_PUBLIC" == "true" ]] && AUTH_FLAG="--allow-unauthenticated"
gcloud run deploy policy-api \
  --image "$IMAGE" --region "$REGION" \
  --service-account "policy-api@${PROJECT_ID}.iam.gserviceaccount.com" \
  --set-env-vars "$SERVICE_ENV" \
  --memory 2Gi --cpu 1 --concurrency 20 \
  --min-instances 0 --max-instances 5 --timeout 120 \
  --session-affinity \
  --startup-probe httpGet.path=/readyz,initialDelaySeconds=5,periodSeconds=5,failureThreshold=24 \
  --liveness-probe httpGet.path=/healthz \
  "$AUTH_FLAG"

echo "==> Nightly ingestion schedule ($SCHEDULE $TIME_ZONE)"
JOB_URI="https://run.googleapis.com/v2/projects/${PROJECT_ID}/locations/${REGION}/jobs/policy-ingest:run"
if gcloud scheduler jobs describe policy-ingest-nightly --location "$REGION" >/dev/null 2>&1; then
  CMD=update
else
  CMD=create
fi
gcloud scheduler jobs "$CMD" http policy-ingest-nightly --location "$REGION" \
  --schedule "$SCHEDULE" --time-zone "$TIME_ZONE" \
  --uri "$JOB_URI" --http-method POST \
  --oauth-service-account-email "policy-scheduler@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Nightly full eval ($EVAL_SCHEDULE $TIME_ZONE)"
EVAL_URI="https://run.googleapis.com/v2/projects/${PROJECT_ID}/locations/${REGION}/jobs/policy-evals:run"
if gcloud scheduler jobs describe policy-evals-nightly --location "$REGION" >/dev/null 2>&1; then
  CMD=update
else
  CMD=create
fi
gcloud scheduler jobs "$CMD" http policy-evals-nightly --location "$REGION" \
  --schedule "$EVAL_SCHEDULE" --time-zone "$TIME_ZONE" \
  --uri "$EVAL_URI" --http-method POST \
  --oauth-service-account-email "policy-scheduler@${PROJECT_ID}.iam.gserviceaccount.com"

URL="$(gcloud run services describe policy-api --region "$REGION" --format='value(status.url)')"
echo "Chat:   $URL"
echo "Health: $URL/health"
echo "Done."
