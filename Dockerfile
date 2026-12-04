FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CRAFT_RERANK_DATA_DIR=/app/data \
    CRAFT_RERANK_CONFIG_DIR=/app/configs

WORKDIR /app

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests

RUN mkdir -p /app/data/snapshots

EXPOSE 8000

CMD ["python", "-m", "craft_workshop_rerank", "serve", "--host", "0.0.0.0", "--port", "8000"]
