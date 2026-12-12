FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system build tools only if needed, then clean apt cache
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY data/ ./data/
COPY text_to_sql/ ./text_to_sql/
COPY evaluation/ ./evaluation/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY ml/ ./ml/

RUN pip install --upgrade pip && pip install --no-cache-dir -e .

EXPOSE 8000 8501

CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
