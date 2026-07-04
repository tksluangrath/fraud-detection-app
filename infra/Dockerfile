# Serving image for the fraud-detection scoring API.
# Build context is the REPO ROOT so it can reach src/ and models/:
#   docker build -f infra/Dockerfile -t fraud-scoring:v1 .
# The model artifact (models/model.pkl) is baked in; Container Apps scales to zero.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_PATH=/app/models/model.pkl \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Serving code (score.py imports features.py; both sit at /app so `import
# features` resolves).
COPY src/features.py src/score.py ./
COPY models/ ./models/

EXPOSE 8000

# Bind to $PORT so the same image works locally and on Container Apps.
CMD ["sh", "-c", "uvicorn score:app --host 0.0.0.0 --port ${PORT}"]
