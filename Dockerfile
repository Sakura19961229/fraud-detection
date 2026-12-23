# One image for both the API and the Streamlit workbench.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN pip install --no-cache-dir uv

WORKDIR /app

# Dependencies first so that code changes do not invalidate this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --group ui --no-install-project

COPY src ./src
COPY data/fixtures ./data/fixtures
COPY config.example.json ./
RUN uv sync --frozen --no-default-groups --group ui

EXPOSE 8000 8501
CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000"]
