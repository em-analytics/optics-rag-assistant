# Start from an official lightweight Python image
FROM python:3.11-slim

# Work inside /app in the container
WORKDIR /app

# CPU-only PyTorch: the default Linux build pulls in several GB of GPU libraries we don't need
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the dependencies (Docker caches these steps)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time, so the container starts quickly
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Copy the application code
COPY src/ ./src/

# The app listens on port 8000
EXPOSE 8000

# Start the server; 0.0.0.0 makes it reachable from outside the container
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]