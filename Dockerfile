FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/exp3_biencoder_listwise.onnx \
    BOOK_PATH=/app/data/book.txt \
    TOKENIZER_DIR=/app/tokenizer_cache

COPY requirements-app.txt .
RUN pip install --no-cache-dir --default-timeout=100 -r requirements-app.txt

# Запекаем токенизатор rubert-tiny2 в образ, чтобы контейнер стартовал офлайн и мгновенно
RUN python -c "from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('cointegrated/rubert-tiny2'); tok.save_pretrained('/app/tokenizer_cache')"

COPY src/ ./src/
COPY web/ ./web/
COPY tests/ ./tests/
COPY models/ ./models/
COPY data/book.txt ./data/book.txt

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
