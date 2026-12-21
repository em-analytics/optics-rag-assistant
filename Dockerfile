# Start from an official lightweight Python image
FROM python:3.11-slim

# Work inside /app in the container
WORKDIR /app

# Install dependencies first (Docker caches this step)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY src/ ./src/

# The app listens on port 8000
EXPOSE 8000

# Start the server; 0.0.0.0 makes it reachable from outside the container
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]