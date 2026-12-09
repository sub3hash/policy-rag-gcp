#!/usr/bin/env bash
# One-time GCP setup: APIs, buckets, Artifact Registry, least-privilege service accounts.
# Usage: PROJECT_ID=my-proj REGION=us-central1 ./scripts/setup_gcp.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
DOCS_BUCKET="${DOCS_BUCKET:-${PROJECT_ID}-policy-docs}"
INDEX_BUCKET="${INDEX_BUCKET:-${PROJECT_ID}-policy-index}"
EVAL_BUCKET="${EVAL_BUCKET:-${PROJECT_ID}-policy-evals}"
REPO="${REPO:-policy-rag}"

gcloud config set project "$PROJECT_ID"

echo "==> Enabling APIs"
gcloud services enable run.googleapis.com aiplatform.googleapis.com storage.googleapis.com \
  artifactregistry.googleapis.com cloudbuild.googleapis.com cloudscheduler.googleapis.com

echo "==> Buckets (uniform access, versioning on so old docs/indexes can be restored)"
for b in "$DOCS_BUCKET" "$INDEX_BUCKET" "$EVAL_BUCKET"; do
  gcloud storage buckets describe "gs://$b" >/dev/null 2>&1 || \
    gcloud storage buckets create "gs://$b" --location="$REGION" --uniform-bucket-level-access
  gcloud storage buckets update "gs://$b" --versioning
done
# Old (overwritten/deleted) object versions in the index bucket are removed after 30 days.
cat > /tmp/lifecycle.json <<'EOF'
{"rule": [{"action": {"type": "Delete"}, "condition": {"daysSinceNoncurrentTime": 30}}]}
EOF
gcloud storage buckets update "gs://$INDEX_BUCKET" --lifecycle-file=/tmp/lifecycle.json

echo "==> Artifact Registry"
gcloud artifacts repositories describe "$REPO" --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION"

echo "==> Service accounts"
create_sa() {
  gcloud iam service-accounts describe "$1@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 || \
    gcloud iam service-accounts create "$1" --display-name="$2"
}
create_sa policy-api "Policy RAG chat API"
create_sa policy-ingest "Policy RAG ingestion job"
create_sa policy-scheduler "Policy RAG scheduler"

API_SA="policy-api@${PROJECT_ID}.iam.gserviceaccount.com"
INGEST_SA="policy-ingest@${PROJECT_ID}.iam.gserviceaccount.com"
SCHED_SA="policy-scheduler@${PROJECT_ID}.iam.gserviceaccount.com"

# API: read the index, call Gemini.
gcloud storage buckets add-iam-policy-binding "gs://$INDEX_BUCKET" \
  --member="serviceAccount:$API_SA" --role=roles/storage.objectViewer
# API + evals job: save and read health-check runs.
gcloud storage buckets add-iam-policy-binding "gs://$EVAL_BUCKET" \
  --member="serviceAccount:$API_SA" --role=roles/storage.objectAdmin
# Ingestion: read docs, write the index, call embeddings.
gcloud storage buckets add-iam-policy-binding "gs://$DOCS_BUCKET" \
  --member="serviceAccount:$INGEST_SA" --role=roles/storage.objectViewer
gcloud storage buckets add-iam-policy-binding "gs://$INDEX_BUCKET" \
  --member="serviceAccount:$INGEST_SA" --role=roles/storage.objectAdmin
for sa in "$API_SA" "$INGEST_SA"; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:$sa" --role=roles/aiplatform.user --condition=None >/dev/null
done
# Scheduler: allowed to start the ingestion job.
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$SCHED_SA" --role=roles/run.invoker --condition=None >/dev/null

echo "Done. Next: ./scripts/upload_docs.sh sample_docs && ./scripts/deploy.sh"
