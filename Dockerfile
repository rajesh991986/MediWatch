# MediWatch API - Production Docker Image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY src/api/requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Create necessary directories
RUN mkdir -p /app/models /app/logs /app/preprocessing

# Copy application code
COPY src/api/ /app/api/
COPY preprocessing/ /app/preprocessing/
COPY models/ /app/models/

# Copy any additional configuration files
COPY src/api/main.py /app/main.py

# Create non-root user for security
RUN groupadd -r mediwatch && useradd -r -g mediwatch mediwatch
RUN chown -R mediwatch:mediwatch /app
USER mediwatch

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Set environment variables
ENV PYTHONPATH="/app:/app/preprocessing"
ENV MLFLOW_TRACKING_URI="http://mlflow-server:5000"
ENV API_ENV="production"

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]