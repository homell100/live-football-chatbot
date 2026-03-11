FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src:/app

RUN apt-get update && apt-get install -y gcc && rm -rf /var/lib/apt/lists/*

COPY ingestion-worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -m spacy download en_core_web_sm
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY shared/ /app/shared/
COPY ingestion-worker/src/ /app/src/

CMD ["python", "src/main.py"]
