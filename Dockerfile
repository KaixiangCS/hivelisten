FROM python:3.11-slim

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY src src
COPY models models

ENV PYTHONPATH=/app
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]