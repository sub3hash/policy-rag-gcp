#!/usr/bin/env bash
# Sync a local folder of policy docs (.md, .txt, .pdf) to the docs bucket.
# Usage: PROJECT_ID=my-proj ./scripts/upload_docs.sh sample_docs
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
DOCS_BUCKET="${DOCS_BUCKET:-${PROJECT_ID}-policy-docs}"
DOCS_PREFIX="${DOCS_PREFIX:-policies/}"
SRC="${1:-sample_docs}"

# rsync mirrors the folder: removed files are deleted from the bucket too,
# and the next ingestion run removes them from the index.
gcloud storage rsync "$SRC" "gs://${DOCS_BUCKET}/${DOCS_PREFIX}" --recursive --delete-unmatched-destination-objects
echo "Uploaded."
echo "First time? Run ./scripts/deploy.sh next (it creates the ingestion job and runs it)."
echo "Already deployed? Re-index now with: gcloud run jobs execute policy-ingest --region \${REGION:-us-central1} --wait"
