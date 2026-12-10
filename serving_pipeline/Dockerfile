# syntax=docker/dockerfile:1
#
# Serving API image.
#
# The API depends on the churn_v2 package (ModelBundle classes are needed to
# unpickle the model bundle; the drift report comes from churn_v2.monitoring).
# churn_v2 lives outside this build context, so it is supplied as a *named*
# build context called "churn_v2" (requires BuildKit):
#   docker compose build api                     (see additional_contexts in docker-compose.yml)
#   docker buildx build --build-context churn_v2=../churn_v2 -f Dockerfile .
FROM python:3.11-slim

WORKDIR /app

# OS security updates. Build tools (gcc/g++/git) were removed: every runtime
# dependency ships manylinux wheels for Python 3.11, so they only added attack surface.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade "pip>=26.1.2" "setuptools>=84.1.0" "wheel>=0.46.2" \
 && pip install --no-cache-dir -r requirements.txt

# churn_v2 pins (scikit-learn<1.7, numpy<2.3, xgboost==2.1.4) must match the
# versions the bundle was trained with; requirements.txt is aligned to them.
COPY --from=churn_v2 pyproject.toml /opt/churn_v2/pyproject.toml
COPY --from=churn_v2 src /opt/churn_v2/src
# -c keeps every package already pinned in requirements.txt at its fixed version
RUN pip install --no-cache-dir -c requirements.txt /opt/churn_v2

# Service modules (service root = /app)
COPY service_config.py load_model.py pre_processing.py monitoring.py sample_retrieval.py ./
COPY api/ ./api/

# Default locations for the production log / reference data / model bundle
RUN mkdir -p ./api/data ./api/reports ./api/models

EXPOSE 8000

WORKDIR /app/api

ENV PYTHONUNBUFFERED=1

# Liveness only; use GET /health/ready for readiness (model loaded).
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
