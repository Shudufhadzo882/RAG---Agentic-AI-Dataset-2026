# Use an official lightweight Python base image
FROM python:3.11-slim as builder

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install system utilities needed for building packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file first to leverage Docker cache
COPY requirements.txt .

# Install dependencies into a virtual environment or directly
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY rag_agentic_intelligence_corpus_v1_2026.csv.csv .

# Pre-bake the vector store index cache into the Docker image.
# This prevents rebuilding the TF-IDF vectorizer at pod startup,
# ensuring instant readiness probes and lower initial CPU utilization.
RUN python backend/vector_store.py

# Expose ports for FastAPI (8000) and Prometheus scraping (8000/api/metrics)
EXPOSE 8000

# Set user to a non-privileged system user for container security hardening
RUN useradd -u 8888 appuser && chown -R appuser:appuser /app
USER appuser

# Health check to ensure the container is running and healthy
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8000/api/mode || exit 1

# Command to run the application using Uvicorn
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
