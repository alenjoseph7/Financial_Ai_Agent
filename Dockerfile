# Financial AI Agent - Docker image
# Python 3.11 slim with dependencies for document loading and vector store

FROM python:3.11-slim

WORKDIR /app

# Install system deps for sentence-transformers (optional, for some models)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run Streamlit
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
