FROM python:3.11-slim

WORKDIR /app

ENV PYTHONPATH=/app/src:/app

COPY rag-api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY shared/ /app/shared/
COPY rag-api/src/ /app/src/

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
