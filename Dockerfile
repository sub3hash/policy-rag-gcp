# One image for both workloads:
#   Cloud Run service (default CMD): chat API + web UI
#   Cloud Run job (command override): python -m ingestion
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE \
    LOCAL_INDEX_DIR=/tmp/chroma \
    PORT=8080

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app ./app
COPY ingestion ./ingestion
COPY policy_agent ./policy_agent
COPY evals ./evals

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080
CMD ["python", "-m", "app.server"]
