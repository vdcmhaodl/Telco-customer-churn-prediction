# ---- base: dependencies + package, shared by the train and runtime stages ----
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements.txt

COPY pyproject.toml .
COPY src/ ./src/

RUN python -m pip install \
    --no-cache-dir \
    -e .

# ---- train: build the model from raw data inside the image build ----
# Fails the build (non-zero exit, nothing saved) if data validation or the
# hold-out ROC-AUC quality gate fails, so a bad model can never be shipped.
FROM base AS train

ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}

COPY data/raw/telco-churn.csv ./data/raw/telco-churn.csv

RUN python -m churn_prediction.model.train

# ---- runtime: API + the model trained above, without training data ----
FROM base AS runtime

COPY --from=train /app/artifacts/ ./artifacts/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "churn_prediction.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
